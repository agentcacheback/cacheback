"""Real Qwen sender capture, broadcast handoff and vLLM receiver continuation.

Includes zero-copy PagedKV capture checks (`_check_zero_copy`); see docs/development.md for the
A100 validation record and open `--prefix-caching` tolerance item.
"""

import argparse
import asyncio
import threading
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from rclc import Delivery, SenderState, bind, latent_mass, transfer
from rclc._cache import cache_kv
from rclc.capture.connector import require_runtime
from rclc.reasoning import ReasoningContext
from rclc.selectors import cacheback
from rclc.vllm import (
    capture_params,
    discard_capture,
    engine_args,
    release,
    request_capture,
    sender,
    sender_from_vllm,
)

KV = list[tuple[torch.Tensor, torch.Tensor]]


def _greedy(tokens: int) -> Any:
    from vllm import SamplingParams

    return SamplingParams(max_tokens=tokens, temperature=0, ignore_eos=True)


def _free_blocks(llm: Any) -> int:
    """Read the in-process scheduler's free KV block count."""
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def _marked(llm: Any, prompts: list[Any]) -> list[Any]:
    """Generate ordinary greedy requests, each marked for zero-copy capture."""
    params = [capture_params(_greedy(4)) for _ in prompts]
    outputs = llm.generate(prompts, params, use_tqdm=False)
    assert all(out.kv_transfer_params["rclc_pinned"] for out in outputs), "capture not pinned"
    return outputs


def _snapshot(state: SenderState) -> KV:
    return [(k.clone(), v.clone()) for k, v in cache_kv(state.past_key_values)]


def _compare(actual: KV, expected: KV, exact: bool) -> None:
    for pair, reference in zip(actual, expected, strict=True):
        for a, b in zip(pair, reference, strict=True):
            if exact:
                assert torch.equal(a, b), "paged KV differs from the dense capture"
            else:
                torch.testing.assert_close(a, b, rtol=1.6e-2, atol=1e-2)


def _check_release(llm: Any, ids: list[int], allow_unstable: bool) -> None:
    """Pinned blocks stay out of the pool until release, then return after one step."""
    probe = [{"prompt_token_ids": ids[:8]}]
    llm.generate(probe, _greedy(1), use_tqdm=False)
    baseline = _free_blocks(llm)
    for cycle in range(3):
        (output,) = _marked(llm, [{"prompt_token_ids": ids}])
        assert _free_blocks(llm) < baseline, "a finished marked request must keep its blocks"
        state = sender(llm, output, allow_unstable=allow_unstable)
        if cycle == 2:
            del state
        else:
            release(state)
        llm.generate(probe, _greedy(1), use_tqdm=False)
        assert _free_blocks(llm) == baseline, f"cycle {cycle} leaked pinned blocks"


async def _check_concurrent(llm: Any, state: SenderState, request: torch.Tensor) -> None:
    """Select and transfer while another thread serves generation; nothing changes."""
    prompts = [{"prompt_token_ids": list(range(100, 400))}] * 4
    alone = [o.outputs[0].token_ids for o in llm.generate(prompts, _greedy(32), use_tqdm=False)]
    before = _snapshot(state)
    served: list[Any] = []
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            served.extend(llm.generate(prompts, _greedy(32), use_tqdm=False))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=serve)
    worker.start()
    inbox: list[Delivery] = []
    for _ in range(4):
        await transfer(state, inbox.append, request, ratio=4)
    worker.join()
    if errors:
        raise errors[0]
    assert [o.outputs[0].token_ids for o in served] == alone, "concurrent serving changed"
    _compare(cache_kv(state.past_key_values), before, True)


def _check_capture_guards(llm: Any, ids: list[int]) -> None:
    """Check plugin registration, duplicate IDs, n=2 rejection and discard_capture."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    registry = getattr(KVConnectorFactory, "_registry", {})
    assert "RCCCaptureConnector" in registry, "vllm.general_plugins did not register connector"
    try:
        capture_params(n=2)
    except ValueError:
        pass
    else:
        raise AssertionError("capture_params(n=2) must fail")
    probe = [{"prompt_token_ids": ids[:8]}]
    llm.generate(probe, _greedy(1), use_tqdm=False)
    baseline = _free_blocks(llm)
    dup = capture_params(_greedy(2), capture_id="rclc-dup-check")
    outs = llm.generate(
        [{"prompt_token_ids": ids[:32]}, {"prompt_token_ids": ids[:24]}],
        [dup, dup.clone()],
        use_tqdm=False,
    )
    assert outs[1].kv_transfer_params["rclc_pinned"] is False
    discard_capture("rclc-dup-check")
    (unclaimed,) = _marked(llm, [{"prompt_token_ids": ids[:32]}])
    assert _free_blocks(llm) < baseline
    discard_capture(unclaimed.kv_transfer_params["rclc_capture"])
    llm.generate(probe, _greedy(1), use_tqdm=False)
    assert _free_blocks(llm) == baseline, "discard_capture leaked pinned blocks"


async def _check_dense_parity(
    llm: Any, prompt: list[int], senders: list[SenderState], snapshot: KV, unstable: bool
) -> None:
    """Embeds capture, concurrency and block release, run once on the dense engine."""
    weight = senders[0].model.get_input_embeddings().weight
    with torch.inference_mode():
        rows = torch.nn.functional.embedding(torch.tensor(prompt, device=weight.device), weight)
    (embedded,) = _marked(llm, [{"prompt_embeds": rows.cpu()}])
    state = sender(llm, embedded, torch.tensor(prompt), input_embeds=rows, allow_unstable=unstable)
    _compare(cache_kv(state.past_key_values), snapshot, False)
    release(state)
    await _check_concurrent(llm, senders[0], torch.tensor([prompt[:4]]))
    _check_release(llm, prompt, unstable)
    _check_capture_guards(llm, prompt)


async def _check_zero_copy(
    llm: Any,
    prompts: list[list[int]],
    requests: list[str],
    sampling: Any,
    *,
    reference: list[KV] | None = None,
    dense: list[SenderState] | None = None,
    allow_unstable: bool = False,
) -> tuple[list[list[int]], list[KV]]:
    """Capture marked user requests in place and check them against dense capture.

    Each prompt runs alone, like the one-token capture, so chunked prefill schedules match.
    """
    outputs = [_marked(llm, [{"prompt_token_ids": ids}])[0] for ids in prompts]
    senders = [sender(llm, out, allow_unstable=allow_unstable) for out in outputs]
    snapshots = [_snapshot(state) for state in senders]
    for index, state in enumerate(senders):
        if reference is not None:
            _compare(snapshots[index], reference[index], dense is not None)
        request = state.request_ids(requests[index])
        for budget in (len(state.input_embeds) // 4, len(state.input_embeds) // 2):
            found = [cacheback(state, request, budget, backend=b) for b in ("fast", "reference")]
            assert found[0] == found[1], "fast and reference selections differ on paged KV"
            if dense is not None:
                assert found[0] == cacheback(dense[index], request, budget), "paged != dense"
    if dense is not None:
        await _check_dense_parity(llm, prompts[0], senders, snapshots[0], allow_unstable)
    tokens = await _check_latents(llm, sampling, senders, requests)
    for state in senders:
        release(state)
    return tokens, snapshots


async def _latent_prompts(
    state: SenderState, inboxes: list[list[Delivery]]
) -> list[dict[str, torch.Tensor]]:
    """Prepare both receivers, with two local latent steps on the second receiver."""
    model = state.model
    weight = model.get_input_embeddings().weight
    prompts = []
    for receiver_index, inbox in enumerate(inboxes):
        for delivery in inbox:
            with torch.inference_mode():
                query = model.get_input_embeddings()(state.request_ids(delivery.request))[0]
                rows = torch.cat((delivery.for_vllm(weight)["prompt_embeds"].to(weight), query))
                if receiver_index == 1:
                    output = model.model(inputs_embeds=rows[None], use_cache=True)
                    receiver = SenderState(model, output.past_key_values, rows)
            if receiver_index == 1:
                rows = (await latent_mass(receiver, steps=2)).input_embeds
            assert torch.isfinite(rows).all(), "receiver prompt contains nonfinite rows"
            prompts.append({"prompt_embeds": rows.cpu()})
    return prompts


async def _check_latents(
    llm: Any, sampling: Any, senders: list[SenderState], requests: list[str | torch.Tensor]
) -> list[list[int]]:
    """Check every latent mode and budget through dense/mixed delivery and real decoding."""
    snapshots = [[(k.clone(), v.clone()) for k, v in cache_kv(s.past_key_values)] for s in senders]
    contexts: tuple[ReasoningContext, ...] = (
        "full",
        "full_with_request",
        "selected",
        "selected_with_request",
    )
    results = []
    for context in contexts:
        for bounded in (False, True):
            outputs, encoded_prompts = [], []
            for representation in ("embeddings", "token_ids+continuous"):
                inboxes: list[list[Delivery]] = [[], []]
                await transfer(
                    senders,
                    [inbox.append for inbox in inboxes],
                    requests,
                    reasoning=partial(latent_mass, steps=2),
                    reasoning_context=context,
                    reasoning_budget=2,
                    representation=representation,
                    **({"budget": 32} if bounded else {"ratio": 4}),
                )
                assert [len(inbox) for inbox in inboxes] == [2, 2]
                assert all(a is b for a, b in zip(*inboxes, strict=True))
                for delivery in inboxes[0]:
                    for state, message in zip(senders, delivery.messages, strict=True):
                        length = state.input_embeds.shape[0] + 2
                        inherited = state.inherited_positions
                        count = (
                            min(32, length)
                            if bounded
                            else inherited + (length - inherited + 3) // 4
                        )
                        assert message.positions == count
                        if message.token_ids is not None:
                            assert bool((message.token_ids[-2:] == -1).all())
                prompts = await _latent_prompts(senders[0], inboxes)
                output = llm.generate(prompts, sampling, use_tqdm=False)
                tokens = [item.outputs[0].token_ids for item in output]
                assert len(tokens) == 4 and all(len(sequence) == 4 for sequence in tokens)
                encoded_prompts.append(prompts)
                outputs.append(tokens)
                results.extend(tokens)
            assert all(
                torch.equal(dense["prompt_embeds"], mixed["prompt_embeds"])
                for dense, mixed in zip(*encoded_prompts, strict=True)
            ), f"{context}: dense and mixed receiver inputs differ"
            assert outputs[0] == outputs[1], f"{context}: dense and mixed continuations differ"
    for state, snapshot in zip(senders, snapshots, strict=True):
        for actual, expected in zip(cache_kv(state.past_key_values), snapshot, strict=True):
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    return results


async def _check_bind(llm: Any, ids: torch.Tensor, *, allow_unstable: bool = False) -> SenderState:
    """Use two bound agents through capture, native decoding and a return handoff."""
    x = bind(llm, backend="vllm", prompt=ids[None], max_new_tokens=4, allow_unstable=allow_unstable)
    y = bind(llm, backend="vllm", max_new_tokens=4, allow_unstable=allow_unstable)
    original = x.sender_state()
    query = ids[:2][None]
    await transfer(x, y, query, ratio=4, reasoning=partial(latent_mass, steps=2))
    assert y.inspect()["queued_requests"] == 1
    inputs = y.pop()
    inputs["sampling_params"].temperature = 0
    inputs["sampling_params"].ignore_eos = True
    output = llm.generate(**inputs)
    tokens = output[0].outputs[0].token_ids
    assert len(tokens) == 4
    y.update(inputs=inputs, generation=output)
    state = y.sender_state()
    weight = state.model.get_input_embeddings().weight
    expected = torch.cat(
        (
            inputs["prompts"]["prompt_embeds"].to(weight),
            torch.nn.functional.embedding(torch.tensor(tokens, device=weight.device), weight),
        )
    )
    assert torch.equal(state.input_embeds, expected)
    assert state.past_key_values.get_seq_length() == len(expected)
    assert state.inherited_positions == len(expected) - len(tokens) - query.numel()
    await y.append(query)
    appended = y.sender_state()
    assert torch.equal(appended.input_embeds[: -query.numel()], state.input_embeds)
    assert appended.inherited_positions == state.inherited_positions
    assert state.past_key_values.get_seq_length() == len(expected)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agent.safetensors"
        await y.save(path)
        restored = bind(llm, backend="vllm", max_new_tokens=4, allow_unstable=allow_unstable)
        await restored.load(path)
    assert torch.equal(restored.sender_state().input_embeds, appended.input_embeds)
    continued = await restored.inputs()
    continued["sampling_params"].temperature = 0
    continued["sampling_params"].ignore_eos = True
    restored.update(inputs=continued, generation=llm.generate(**continued))
    assert restored.sender_state().inherited_positions == appended.inherited_positions
    await transfer(restored, x, query, ratio=2)
    returned = x.pop()
    returned["sampling_params"].temperature = 0
    returned["sampling_params"].ignore_eos = True
    assert len(llm.generate(**returned)[0].outputs[0].token_ids) == 4
    assert original.past_key_values.get_seq_length() == ids.numel()
    return restored.sender_state()


async def _prefix_cached(llm: Any, prompts: list[list[int]], requests: list[str]) -> list[Any]:
    """Zero-copy capture only: a second capture reuses the first one's cached prefix blocks."""
    first, snapshots = await _check_zero_copy(llm, prompts, requests, _greedy(4))
    outputs = _marked(llm, [{"prompt_token_ids": ids} for ids in prompts])
    assert all((out.num_cached_tokens or 0) > 0 for out in outputs), "prefix cache was not hit"
    for output in outputs:
        discard_capture(output.kv_transfer_params["rclc_capture"])
    second, _ = await _check_zero_copy(llm, prompts, requests, _greedy(4), reference=snapshots)
    return first + second


async def run(
    *,
    allow_unstable: bool = False,
    model: str = "Qwen/Qwen3-0.6B",
    revision: str = "main",
    prefix_caching: bool = False,
) -> list[list[int]]:
    """Check native-token parity and every latent handoff mode in one engine session."""
    pin = require_runtime(allow_unstable)
    setup = engine_args(allow_unstable=allow_unstable, prefix_caching=prefix_caching)
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        revision=revision,
        dtype="bfloat16",
        enable_chunked_prefill=True,
        max_num_batched_tokens=64,
        max_model_len=2048,
        gpu_memory_utilization=0.45,
        max_num_seqs=4,
        **setup,
    )
    tokenizer = llm.get_tokenizer()
    documents = [
        "Cedar is owned by Maya Chen and launches October 12. " * 12,
        "Birch is owned by Luis Ortega and launches November 8. " * 12,
    ]
    questions = ["Who owns Cedar?", "When does Birch launch?"]
    if prefix_caching:
        return await _prefix_cached(llm, [tokenizer.encode(d) for d in documents], questions)
    senders = []
    for index, document in enumerate(documents):
        ids = tokenizer.encode(document)
        external_id = f"sender-{index}"
        capture_id = external_id
        try:
            if pin == "0.11.1":
                request_capture(capture_id)
            internal_id = llm.llm_engine.add_request(
                external_id,
                {"prompt_token_ids": ids},
                SamplingParams(max_tokens=1, temperature=0, ignore_eos=True),
            )
            if pin == "0.26.0":
                capture_id = internal_id
                request_capture(capture_id)
            while llm.llm_engine.has_unfinished_requests():
                llm.llm_engine.step()
            senders.append(
                sender_from_vllm(
                    llm,
                    capture_id,
                    torch.tensor(ids, dtype=torch.long),
                    allow_unstable=allow_unstable,
                )
            )
        finally:
            discard_capture(capture_id)
    inboxes: list[list[Delivery]] = [[], []]
    await transfer(
        senders,
        [inbox.append for inbox in inboxes],
        ["Who owns Cedar?", "When does Birch launch?"],
        ratio=4,
    )
    assert [len(inbox) for inbox in inboxes] == [2, 2]
    weight = senders[0].model.get_input_embeddings().weight
    prompts, native_prompts = [], []
    for inbox in inboxes:
        for delivery in inbox:
            query_ids = tokenizer.encode(delivery.request, add_special_tokens=False)
            with torch.inference_mode():
                query_rows = torch.nn.functional.embedding(
                    torch.tensor(query_ids, device=weight.device), weight
                ).cpu()
            rows = delivery.for_vllm(weight)["prompt_embeds"]
            prompts.append({"prompt_embeds": torch.cat((rows, query_rows))})
            reference_ids = []
            for state, message in zip(senders, delivery.messages, strict=True):
                source = state.input_embeds.cpu()
                for row in message.materialize(weight).cpu():
                    matches = (source == row).all(dim=1).nonzero()
                    assert matches.numel(), "handoff contains a row outside its sender"
                    reference_ids.append(int(state.token_ids[int(matches[0].item())]))
            native_prompts.append({"prompt_token_ids": reference_ids + query_ids})
    sampling = SamplingParams(max_tokens=4, temperature=0, ignore_eos=True)
    actual = [item.outputs[0].token_ids for item in llm.generate(prompts, sampling, use_tqdm=False)]
    reference = [
        item.outputs[0].token_ids for item in llm.generate(native_prompts, sampling, use_tqdm=False)
    ]
    assert actual == reference, "transport and native token-input continuations differ"
    assert len(actual) == 4 and all(len(tokens) == 4 for tokens in actual)
    await _check_bind(
        llm, torch.tensor(tokenizer.encode(documents[0])), allow_unstable=allow_unstable
    )
    latents = await _check_latents(llm, sampling, senders, questions)
    zero_copy, _ = await _check_zero_copy(
        llm,
        [tokenizer.encode(document) for document in documents],
        questions,
        sampling,
        reference=[_snapshot(state) for state in senders],
        dense=senders,
        allow_unstable=allow_unstable,
    )
    assert zero_copy == latents, "zero-copy and dense senders continue differently"
    return actual + latents


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unstable", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prefix-caching", action="store_true")
    options = parser.parse_args()
    outputs = asyncio.run(
        run(
            allow_unstable=options.allow_unstable,
            model=options.model,
            revision=options.revision,
            prefix_caching=options.prefix_caching,
        )
    )
    print(f"{len(outputs)} receiver continuations passed.")
