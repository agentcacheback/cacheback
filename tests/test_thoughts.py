"""Pluggable thoughts: bitwise norm_match parity, the static fast path, stops and custom rows."""

import asyncio
import copy
from dataclasses import replace
from functools import partial
from itertools import product
from typing import Any

import pytest
import torch
from examples.custom_latent import blend, confident, handoff
from tests.conftest import tiny_config
from transformers import Qwen3ForCausalLM

import rclc
from rclc import Delivery, SenderState, latent_mass_sync, latent_rollout, transfer_sync
from rclc._cache import cache_kv, clone_cache
from rclc._latent_fast import rollout as fast_rollout
from rclc.latent import _seed_output, _thinker, forward_rows
from rclc.reasoning import is_trusted
from rclc.thoughts import ThoughtContext, norm_match, raw_hidden, soft_embedding

CONTEXTS = ("full", "full_with_request", "selected", "selected_with_request")


@torch.inference_mode()
def _previous(state: SenderState, steps: int, ids: torch.Tensor | None) -> tuple[torch.Tensor, Any]:
    """The latent_mass_sync loop before thoughts existed, frozen as the bitwise oracle."""
    length = len(state.input_embeds)
    extra = 0 if ids is None else ids.shape[1]
    output = _seed_output(state, ids)
    weight = state.model.get_input_embeddings().weight
    target = torch.linalg.vector_norm(weight, dim=-1, dtype=torch.float32).mean()
    target = target.to(output.last_hidden_state)
    thoughts = []
    for index in range(steps):
        hidden = output.last_hidden_state[:, -1:]
        thought = hidden / hidden.norm(dim=-1, keepdim=True).clamp_min(1e-6) * target
        thoughts.append(thought)
        output = forward_rows(state.model, thought, output.past_key_values, length + extra + index)
    added = torch.cat(thoughts, dim=1)
    if ids is not None:
        output = forward_rows(state.model, added, clone_cache(state.past_key_values), length)
    return added[0], output.past_key_values


def _snapshot(state: SenderState) -> list[torch.Tensor]:
    return [tensor.clone() for pair in cache_kv(state.past_key_values) for tensor in pair]


def _assert_same(state: SenderState, grown: SenderState, rows: torch.Tensor, past: Any) -> None:
    length = len(state.input_embeds)
    assert torch.equal(grown.input_embeds[:length], state.input_embeds)
    assert torch.equal(grown.input_embeds[length:], rows)
    assert grown.latent_steps == state.latent_steps + len(rows)
    assert torch.equal(grown.token_ids[length:], torch.full((len(rows),), -1))
    assert type(grown.past_key_values) is type(state.past_key_values)
    assert grown.past_key_values.get_seq_length() == len(grown.input_embeds)
    for actual, expected in zip(cache_kv(grown.past_key_values), cache_kv(past), strict=True):
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def _bfloat16(state: SenderState) -> SenderState:
    model = copy.deepcopy(state.model).to(torch.bfloat16)
    rows = state.input_embeds.to(torch.bfloat16)
    with torch.inference_mode():
        output = model.model(inputs_embeds=rows[None], use_cache=True)
        # Cached values from another kernel can differ by one representable value.
        key = cache_kv(output.past_key_values)[0][0][:, :, -1:, :1]
        key.copy_(torch.nextafter(key, torch.full_like(key, float("inf"))))
    return replace(state, model=model, input_embeds=rows, past_key_values=output.past_key_values)


def test_norm_match_rollouts_and_the_fast_path_reproduce_latent_mass_bit_for_bit(
    senders: list[SenderState], monkeypatch: Any
) -> None:
    for state in (*senders, _bfloat16(senders[0])):
        before = _snapshot(state)
        for request, steps in product((None, state.request_ids("Who owns Cedar ?")), (1, 3)):
            rows, past = _previous(state, steps, request)
            grown = [
                latent_mass_sync(state, steps=steps, request=request),
                latent_rollout(norm_match, steps=steps, fast=False)(
                    state, max_positions=steps, request=request
                ),
            ]
            with monkeypatch.context() as patch:
                patch.setattr(state.model.model, "forward", lambda **kw: pytest.fail("HF forward"))
                for fast in (None, True):
                    rollout = latent_rollout(norm_match, steps=steps, fast=fast)
                    grown.append(rollout(state, max_positions=steps, request=request))
            for result in grown:
                _assert_same(state, result, rows, past)
        assert all(torch.equal(a, b) for a, b in zip(_snapshot(state), before, strict=True))

    state = senders[1]
    think = _thinker(state.model, norm_match, None)
    with torch.inference_mode():
        for request in (None, state.request_ids("When Birch launches ?")):
            rows, past = _previous(state, 4, request)
            added, static = fast_rollout(state, request, 4, think, static=True)
            torch.testing.assert_close(added[0], rows, rtol=1e-5, atol=1e-6)
            for actual, expected in zip(cache_kv(static), cache_kv(past), strict=True):
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    seen: list[tuple[int, torch.Tensor]] = []

    def second(hidden: torch.Tensor, row: torch.Tensor, context: ThoughtContext) -> object:
        seen.append((context.step, row))
        row.zero_()
        return torch.tensor(context.step == 1)

    for request, fast in product((None, state.request_ids("Who owns Cedar ?")), (False, True)):
        seen.clear()
        rows, past = _previous(state, 2, request)
        stopped = latent_rollout(norm_match, steps=5, stop=second, fast=fast)
        _assert_same(state, stopped(state, max_positions=5, request=request), rows, past)
        assert [step for step, _ in seen] == [0, 1]
        assert is_trusted(stopped) and is_trusted(partial(latent_mass_sync, steps=2))
    for answer in ("yes", torch.ones(2)):
        rollout = latent_rollout(norm_match, steps=2, stop=lambda *args, answer=answer: answer)
        with pytest.raises(ValueError, match="stop must return"):
            rollout(state, max_positions=2)
    inbox: list[Delivery] = []
    rollout = latent_rollout(norm_match, steps=3, stop=lambda h, r, c: c.step == 0)
    transfer_sync(state, inbox.append, "Who owns Cedar ?", reasoning=rollout, ratio=1)
    assert inbox[0].messages[0].positions == len(state.input_embeds) + 1


def _recorded(thought: Any, calls: list[list[torch.Tensor]]) -> Any:
    """Wrap a custom thought so each rollout's rows are recorded in call order."""

    def custom(hidden: torch.Tensor, context: ThoughtContext) -> torch.Tensor:
        if context.step == 0:
            calls.append([])
        row = thought(hidden, context)
        calls[-1].append(row.clone())
        return row

    return custom


def test_custom_thoughts_reason_in_every_context_and_invalid_rows_fail(
    senders: list[SenderState],
) -> None:
    queries = ["Who owns Cedar ?", "When Birch launches ?"]
    steps = 3
    calls: list[list[torch.Tensor]] = []
    custom = _recorded(blend, calls)
    assert not is_trusted(latent_rollout(custom, steps=steps))
    for context in CONTEXTS:
        delivered = []
        for fast in (None, False):
            calls.clear()
            inbox: list[Delivery] = []
            reasoning = latent_rollout(custom, steps=steps, stop=confident, fast=fast)
            options = {"reasoning_context": context, "reasoning_budget": steps}
            transfer_sync(senders, inbox.append, queries, reasoning=reasoning, **options)
            assert len(calls) == (2 if context == "full" else 4)
            for index, delivery in enumerate(inbox):
                for sender, message in enumerate(delivery.messages):
                    rows = calls[sender if context == "full" else index * 2 + sender]
                    assert torch.equal(message.continuous_rows[-steps:], torch.cat(rows, 1)[0])
            delivered.append([m.continuous_rows for d in inbox for m in d.messages])
        assert all(torch.equal(a, b) for a, b in zip(*delivered, strict=True))

    state = senders[0]
    before, inbox = _snapshot(state), []
    hidden = state.model.config.hidden_size
    bad = {
        "a tensor": lambda h, c: h.tolist(),
        "shape": lambda h, c: h.expand(1, 2, hidden),
        "dtype and device": lambda h, c: h.double(),
        "finite": lambda h, c: h * float("nan"),
    }
    for message, thought in bad.items():
        reasoning = latent_rollout(thought, steps=2)
        with pytest.raises(ValueError, match=message):
            reasoning(state, max_positions=2)
        with pytest.raises(ValueError, match=message):
            transfer_sync(state, inbox.append, queries[0], reasoning=reasoning)
    steps_seen: list[int] = []

    def later(hidden: torch.Tensor, context: ThoughtContext) -> torch.Tensor:
        steps_seen.append(context.step)
        return hidden if context.step == 0 else hidden * float("inf")

    infinite = latent_rollout(later, steps=2, fast=False)
    with pytest.raises(ValueError, match="finite"):
        transfer_sync(state, inbox.append, queries[0], reasoning=infinite, ratio=1)
    assert steps_seen == [0, 1]
    assert inbox == []
    assert all(torch.equal(a, b) for a, b in zip(_snapshot(state), before, strict=True))

    cooled = partial(soft_embedding, temperature=0.5)
    for thought in (raw_hidden, soft_embedding, cooled):
        rollout = latent_rollout(thought, steps=2)
        assert not is_trusted(rollout)
        grown = rollout(state, max_positions=2)
        assert torch.isfinite(grown.input_embeds).all() and grown.latent_steps == 4
    assert not is_trusted(latent_rollout(partial(soft_embedding, state), steps=1))
    for temperature in (0, -1.0, float("inf"), True):
        with pytest.raises(ValueError, match="temperature"):
            latent_rollout(partial(soft_embedding, temperature=temperature), steps=1)(
                state, max_positions=1
            )
    for options in (
        {"thought": "norm_match", "steps": 1},
        {"thought": norm_match, "steps": -1},
        {"thought": norm_match, "steps": True},
        {"thought": norm_match, "steps": 1, "stop": 3},
        {"thought": norm_match, "steps": 1, "fast": "yes"},
    ):
        with pytest.raises(ValueError):
            latent_rollout(**options)
    with pytest.raises(ValueError, match="exceed max_positions"):
        latent_rollout(norm_match, steps=3)(state, max_positions=2)
    assert latent_rollout(norm_match, steps=0)(state, max_positions=0) is state

    with torch.random.fork_rng():
        torch.manual_seed(17)
        eager = Qwen3ForCausalLM(tiny_config("eager")).eval()
    other = rclc.sender_from_hf(eager, state.tokenizer, torch.arange(10, 40)[None])
    with pytest.raises(ValueError, match="dense Qwen3 with SDPA"):
        latent_rollout(norm_match, steps=1, fast=True)(other, max_positions=1)
    automatic = latent_rollout(norm_match, steps=2)(other, max_positions=2)
    assert torch.equal(automatic.input_embeds, latent_mass_sync(other, steps=2).input_embeds)

    tokenizer = state.tokenizer
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}?"
    assert isinstance(asyncio.run(handoff(state.model, tokenizer, steps=2)), str)
