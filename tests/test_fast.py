"""The lock-free fast path selects exactly the reference positions and falls back safely."""

import asyncio
import random
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tests.conftest import tiny_config
from transformers import Qwen3ForCausalLM

import rclc
from rclc._latent_fast import usable
from rclc.fast.select import cacheback_many, fast_supported
from rclc.fast.spans import select_spans
from rclc.selectors import _capture, _support, cacheback
from rclc.selectors.cacheback import cacheback_scores
from rclc.selectors.fixed_spans import keep_spans


def test_device_spans_match_the_reference_schedule_including_ties() -> None:
    rng = random.Random(5)
    for trial in range(1500):
        length = rng.randint(1, 120)
        latent = rng.randint(0, min(3, length - 1))
        span = rng.choice((1, 2, 3, 4, 5, 7, 16, 33))
        budget = rng.randint(latent + 1, length + 2)
        levels = rng.choice((1, 2, 3, 1000))
        scores = torch.randint(0, levels, (length,)).float() / levels
        if trial % 7 == 0:
            scores = torch.rand(length)
        sender: Any = SimpleNamespace(input_embeds=torch.empty(length, 1), latent_steps=latent)
        expected = (
            list(range(length))
            if budget >= length
            else keep_spans(sender, scores, budget, span_size=span)
        )
        found = select_spans(scores, budget, span_size=span, latent_steps=latent).tolist()
        assert found == expected, (length, latent, span, budget, levels)


def test_fast_cacheback_is_position_exact_through_selection_and_transfer(
    senders: list[rclc.SenderState],
) -> None:
    requests = ["Who owns Cedar ?", "When Birch launches ? Who owns Cedar ?"]
    for sender in senders:
        length = sender.input_embeds.shape[0]
        ids = [sender.request_ids(request) for request in requests]
        for request_ids in ids:
            fast = cacheback_many(sender, [request_ids], [length // 4])[0]
            reference = cacheback_scores(sender, request_ids)
            assert fast.device == sender.input_embeds.device
            for span in (1, 3, 4, 16):
                for budget in (sender.latent_steps + 1, length // 4, length // 2, length - 1):
                    found = cacheback(sender, request_ids, budget, span_size=span, backend="fast")
                    expected = keep_spans(sender, reference, budget, span_size=span)
                    assert found == expected
        budgets = [length // 4, length // 3]
        shared = cacheback_many(sender, ids, budgets, shared_forward=True)
        separate = cacheback_many(sender, ids, budgets)
        assert [s.tolist() for s in shared] == [s.tolist() for s in separate]

    async def deliver(backend: str) -> list[rclc.Delivery]:
        inbox: list[rclc.Delivery] = []
        selector = partial(cacheback, backend=backend)
        await rclc.transfer(senders, inbox.append, requests, ratio=4, selector=selector)
        return inbox

    fast, reference = asyncio.run(deliver("fast")), asyncio.run(deliver("reference"))
    for left, right in zip(fast, reference, strict=True):
        for a, b in zip(left.messages, right.messages, strict=True):
            assert torch.equal(a.continuous_rows, b.continuous_rows)


def test_backend_choice_falls_back_for_sliding_layers_and_rejects_unknown_names(
    senders: list[rclc.SenderState],
) -> None:
    config = tiny_config()
    config.use_sliding_window, config.sliding_window, config.max_window_layers = True, 8, 1
    config.layer_types = ["full_attention", "sliding_attention"]
    with torch.random.fork_rng():
        torch.manual_seed(3)
        sliding = Qwen3ForCausalLM(config).eval()
    state = rclc.sender_from_hf(sliding, senders[0].tokenizer, torch.arange(10, 60)[None])
    request = state.request_ids("Who owns Cedar ?")
    automatic = cacheback(state, request, 12)
    assert automatic == cacheback(state, request, 12, backend="reference")
    with pytest.raises(ValueError, match="dense Qwen3"):
        cacheback(state, request, 12, backend="fast")
    with pytest.raises(ValueError, match="backend must be"):
        cacheback(senders[0], request, 12, backend="turbo")  # type: ignore[arg-type]

    with torch.random.fork_rng():
        torch.manual_seed(3)
        eager = Qwen3ForCausalLM(tiny_config("eager")).eval()
    plain = rclc.sender_from_hf(eager, senders[0].tokenizer, torch.arange(10, 60)[None])
    assert not fast_supported(plain)
    assert cacheback(plain, request, 12) == cacheback(plain, request, 12, backend="reference")
    with pytest.raises(ValueError, match="dense Qwen3"):
        cacheback(plain, request, 12, backend="fast")

    seen: list[bool] = []
    fold = _support._SupportFold.__call__

    def observe(self: Any, *args: Any) -> None:
        swapped = senders[0].model.config._attn_implementation == _capture.CAPTURE_IMPL
        seen.append(swapped and fast_supported(senders[0]))
        fold(self, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_support._SupportFold, "__call__", observe)
        cacheback(senders[0], request, 12, backend="reference")
    assert seen and all(seen)
    layered = SimpleNamespace(layers=list(senders[0].past_key_values.layers))
    assert usable(senders[0]) and not usable(replace(senders[0], past_key_values=layered))


def test_lockstep_batch_split_attention_and_static_rollout_match_reference(
    senders: list[rclc.SenderState], monkeypatch: pytest.MonkeyPatch
) -> None:
    from rclc.fast.batch import FAST_BATCH_ENV, cacheback_batch
    from rclc.fast.runner import FUSED_PROJ_ENV, segment_mask, segments
    from rclc.fast.triton_attn import split_attention_torch
    from rclc.latent import latent_rollout
    from rclc.thoughts import norm_match

    requests = ["Who owns Cedar ?", "When Birch launches ? Who owns Cedar ?"]
    ids = [senders[0].request_ids(r) for r in requests]
    budgets = [[s.input_embeds.shape[0] // 4 for s in senders] for _ in requests]
    batched = cacheback_batch(senders, ids, budgets, span_size=16)
    for q_idx, req_ids in enumerate(ids):
        for s_idx, sender in enumerate(senders):
            expected = cacheback(sender, req_ids, budgets[q_idx][s_idx], backend="reference")
            assert batched[q_idx][s_idx].tolist() == expected

    async def deliver(batch_flag: str, fused_flag: str) -> list[rclc.Delivery]:
        inbox: list[rclc.Delivery] = []
        with monkeypatch.context() as patch:
            patch.setenv(FAST_BATCH_ENV, batch_flag)
            patch.setenv(FUSED_PROJ_ENV, fused_flag)
            await rclc.transfer(senders, inbox.append, requests, ratio=4)
        return inbox

    for layer in senders[0].model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        attn._rclc_qkv_weight = torch.cat(
            (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight)
        ).detach()
        mlp._rclc_gate_up_weight = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight)).detach()
    baseline = asyncio.run(deliver("0", "0"))
    turbo = asyncio.run(deliver("1", "1"))
    for left, right in zip(turbo, baseline, strict=True):
        for a, b in zip(left.messages, right.messages, strict=True):
            assert torch.equal(a.continuous_rows, b.continuous_rows)

    gen = torch.Generator().manual_seed(11)
    q = torch.randn(1, 8, 9, 16, generator=gen)
    mk, mv = torch.randn(1, 2, 40, 16, generator=gen), torch.randn(1, 2, 40, 16, generator=gen)
    rk, rv = torch.randn(1, 2, 9, 16, generator=gen), torch.randn(1, 2, 9, 16, generator=gen)
    bounds = segments([4, 5])
    out_split, _ = split_attention_torch(q, mk, mv, rk, rv, 0.25, bounds)
    k_all, v_all = torch.cat((mk, rk), dim=-2), torch.cat((mv, rv), dim=-2)
    mask = segment_mask(40, bounds, q.device)
    out_sdpa = torch.nn.functional.scaled_dot_product_attention(
        q, k_all.repeat_interleave(4, dim=1), v_all.repeat_interleave(4, dim=1), mask, scale=0.25
    ).transpose(1, 2)
    torch.testing.assert_close(out_split, out_sdpa, rtol=1e-5, atol=1e-5)

    static_out = latent_rollout(norm_match, steps=3, fast=True, static=True)(
        senders[0], max_positions=3
    )
    ref_out = rclc.latent_mass_sync(senders[0], steps=3)
    torch.testing.assert_close(static_out.input_embeds, ref_out.input_embeds, rtol=1e-5, atol=1e-5)
