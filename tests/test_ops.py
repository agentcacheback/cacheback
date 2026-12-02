"""The public ops fold, its paged reader and the opt-in Triton kernel agree with the torch fold."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import rclc
from rclc import ops
from rclc.capture.pages import LayerPages, _gather_layer
from rclc.fast.fold import BACKEND_ENV, SupportFold, fold_layer, resolve_backend
from rclc.fast.runner import run_requests
from rclc.fast.select import cacheback_many
from rclc.selectors import cacheback
from rclc.selectors.cacheback import support_score

HAS_TRITON = importlib.util.find_spec("triton") is not None
# Triton fixes interpreter mode when first imported, so only a fresh process can switch it.
INTERPRETING = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(
    not (HAS_TRITON and INTERPRETING), reason="runs in the TRITON_INTERPRET=1 child process"
)


def _case(kv: int, groups: int, rows: int, memory: int, dim: int, seed: int) -> Any:
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(1, kv * groups, rows, dim, generator=generator)
    keys = torch.randn(1, kv, memory + rows, dim, generator=generator)
    return query, keys


def _close(found: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> None:
    for left, right in zip(found, expected, strict=True):
        assert left.shape == right.shape and left.dtype == right.dtype == torch.float32
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6 * float(right.abs().max()))


def _same(found: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(found, expected, strict=True))


def _pages(keys: torch.Tensor, block_size: int, layout: str, seed: int) -> Any:
    """Scatter dense ``[1, KV, M, D]`` keys into shuffled pages with a partial last block."""
    _, kv, memory, dim = keys.shape
    needed = -(-memory // block_size)
    generator = torch.Generator().manual_seed(seed)
    table = (torch.randperm(needed + 3, generator=generator)[:needed] + 1).to(torch.int32)
    padded = torch.zeros(1, kv, needed * block_size, dim)
    padded[:, :, :memory] = keys
    blocks = padded[0].view(kv, needed, block_size, dim)
    if layout == "legacy":
        pages = torch.randn(2, needed + 4, block_size, kv, dim, generator=generator)
        pages[0, table.long()] = blocks.permute(1, 2, 0, 3)
    else:
        pages = torch.randn(needed + 4, kv, block_size, 2 * dim, generator=generator)
        pages[table.long(), :, :, :dim] = blocks.permute(1, 0, 2, 3)
    return pages, table


def _paged_case(layout: str) -> Any:
    query, keys = _case(2, 2, 5, 75, 16, 7)
    pages, table = _pages(keys[:, :, :75], 16, layout, 3)
    return query, keys, (query, pages, table, 75, keys[:, :, 75:], 0.25)


@pytest.mark.parametrize("layout", ["legacy", "packed"])
def test_paged_fold_reads_shuffled_blocks_like_the_dense_fold(layout: str) -> None:
    query, keys, args = _paged_case(layout)
    record = LayerPages(0, "model.layers.0.self_attn.attn", 16, 2, 16, args[1])
    gathered, _ = _gather_layer(record, args[2].long(), 75)
    assert torch.equal(gathered, keys[:, :, :75])
    expected = fold_layer(query, keys, 75, 0.25)
    assert _same(ops.paged_support_fold_layer(*args, layout=layout), expected)
    assert _same(ops.torch_paged_support_fold_layer(*args, layout=layout), expected)
    short = (*args[:2], args[2][:2], *args[3:])
    with pytest.raises(ValueError, match="cover"):
        ops.paged_support_fold_layer(*short, layout=layout)
    with pytest.raises(ValueError, match="pages must be"):
        ops.paged_support_fold_layer(*args, layout="packed" if layout == "legacy" else "legacy")


def test_auto_backend_is_torch_unless_the_environment_opts_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query, keys = _case(1, 2, 3, 9, 16, 1)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    assert resolve_backend("auto") == "torch"
    assert _same(ops.support_fold_layer(query, keys, 9, 0.25), fold_layer(query, keys, 9, 0.25))
    monkeypatch.setenv(BACKEND_ENV, "triton")
    assert resolve_backend("auto") == "triton"
    assert resolve_backend("torch") == "torch"
    monkeypatch.setenv(BACKEND_ENV, "turbo")
    with pytest.raises(ValueError, match="fold backend"):
        resolve_backend()
    with pytest.raises(ValueError, match="memory"):
        ops.support_fold_layer(query, keys, 8, 0.25, backend="torch")
    if HAS_TRITON and not INTERPRETING:
        with pytest.raises(RuntimeError, match="TRITON_INTERPRET"):
            ops.support_fold_layer(query, keys, 9, 0.25, backend="triton")


@pytest.mark.skipif(not HAS_TRITON or INTERPRETING, reason="needs Triton and a compiled parent")
def test_triton_kernels_pass_under_the_cpu_interpreter() -> None:
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-k", "interpreted"]
    environment = {**os.environ, "TRITON_INTERPRET": "1"}
    result = subprocess.run(
        [*command, str(Path(__file__).relative_to(root))],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0 and "4 passed" in result.stdout, result.stdout + result.stderr


@interpreted
def test_interpreted_fold_matches_torch_across_groups_rows_tiles_and_edges() -> None:
    # A tile keeps 58 positions: M covers one key, below, at and across tile edges, and about 300.
    shapes = [
        (1, 1, 1, 1),
        (2, 2, 5, 2),
        (2, 4, 17, 13),
        (1, 1, 5, 57),
        (2, 2, 17, 58),
        (1, 4, 1, 59),
        (2, 1, 17, 116),
        (1, 2, 1, 117),
        (2, 4, 5, 300),
        (2, 3, 5, 61),
    ]
    for index, (kv, groups, rows, memory) in enumerate(shapes):
        query, keys = _case(kv, groups, rows, memory, 16, index)
        expected = fold_layer(query, keys, memory, 0.25)
        _close(ops.support_fold_layer(query, keys, memory, 0.25, backend="triton"), expected)
    # Spikes on the first and last memory keys exercise the pooling halo at both sequence edges.
    query, keys = _case(2, 2, 5, 70, 16, 99)
    keys[:, :, [0, 69]] = query[:, ::2].mean(dim=2, keepdim=True) * 4
    expected = fold_layer(query, keys, 70, 0.25)
    _close(ops.support_fold_layer(query, keys, 70, 0.25, backend="triton"), expected)
    # bfloat16 logits are rounded as torch rounds them; D=24 makes the scaling inexact in bf16.
    query, keys = _case(2, 2, 5, 70, 24, 5)
    query, keys = query.bfloat16(), keys.bfloat16()
    expected = fold_layer(query, keys, 70, 24**-0.5)
    _close(ops.support_fold_layer(query, keys, 70, 24**-0.5, backend="triton"), expected)


@interpreted
@pytest.mark.parametrize("layout", ["legacy", "packed"])
def test_interpreted_paged_fold_equals_the_dense_kernel(layout: str) -> None:
    query, keys, args = _paged_case(layout)
    dense = ops.support_fold_layer(query, keys, 75, 0.25, backend="triton")
    paged = ops.paged_support_fold_layer(*args, layout=layout, backend="triton")
    assert _same(paged, dense)
    _close(paged, fold_layer(query, keys, 75, 0.25))


def _selections(sender: rclc.SenderState, fold: SupportFold, request: torch.Tensor) -> Any:
    run_requests(sender.model, sender.past_key_values, [request], fold)
    scores = support_score(*fold.requests[0].result())
    length = scores.numel()
    return [
        ops.select_spans(scores, budget, span_size=span, latent_steps=sender.latent_steps).tolist()
        for span in (1, 4, 16)
        for budget in (sender.latent_steps + 1, length // 4, length // 2, length - 1)
    ]


@interpreted
def test_interpreted_support_fold_selects_the_torch_positions(
    senders: list[rclc.SenderState], monkeypatch: pytest.MonkeyPatch
) -> None:
    with torch.inference_mode():
        for sender in senders:
            request = sender.request_ids("When Birch launches ? Who owns Cedar ?")
            expected = _selections(sender, SupportFold(), request)
            assert _selections(sender, SupportFold(backend="triton"), request) == expected
    monkeypatch.setenv(BACKEND_ENV, "triton")
    sender = senders[0]
    request = sender.request_ids("Who owns Cedar ?")
    found = cacheback_many(sender, [request], [20])[0]
    assert found.tolist() == cacheback(sender, request, 20, backend="reference")


class _CountingLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor, reads: list[str]) -> None:
        self._keys, self._values, self._reads = keys, values, reads

    @property
    def keys(self) -> torch.Tensor:
        self._reads.append("k")
        return self._keys.clone()

    @property
    def values(self) -> torch.Tensor:
        self._reads.append("v")
        return self._values.clone()


class _LazyCache:
    """A cache-shaped view like PagedKV: every read gathers one layer half."""

    def __init__(self, past: Any, reads: list[str]) -> None:
        self.layers = [_CountingLayer(layer.keys, layer.values, reads) for layer in past.layers]
        self._length = past.get_seq_length()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._length


def test_support_scores_reads_lazy_caches_one_layer_at_a_time(
    senders: list[rclc.SenderState],
) -> None:
    from rclc.selectors.cacheback import cacheback_scores

    sender = senders[0]
    request = sender.request_ids("Who owns Cedar ?")
    reads: list[str] = []
    lazy = _LazyCache(sender.past_key_values, reads)
    found = ops.support_scores(sender.model, lazy, request)
    dense = ops.support_scores(sender.model, sender.past_key_values, request)
    assert torch.equal(found, dense)
    torch.testing.assert_close(found, cacheback_scores(sender, request), rtol=1e-5, atol=0)
    layers = len(lazy.layers)
    assert reads == ["k", "v"] * (layers - 1) + ["k"]
    with pytest.raises(ValueError, match="dense Qwen3"):
        ops.support_scores(torch.nn.Linear(2, 2), lazy, request)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["legacy", "packed"])
def test_cuda_triton_fold_and_split_attention_match_torch(dtype: torch.dtype, layout: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from rclc.fast.runner import segments
    from rclc.fast.triton_attn import (
        dense_source,
        paged_source,
        split_attention_torch,
        split_attention_triton,
    )
    from rclc.fast.triton_fold import triton_fold_with_lse

    device = torch.device("cuda")
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    for kv, groups, rows, memory in ((2, 4, 1, 513), (4, 4, 17, 1030)):
        q, k_all = _case(kv, groups, rows, memory, 128, rows + memory)
        v_all = torch.randn_like(k_all)
        q, k_all, v_all = q.to(device, dtype), k_all.to(device, dtype), v_all.to(device, dtype)
        scale = 128**-0.5
        expected = fold_layer(q, k_all, memory, scale)
        found = ops.support_fold_layer(q, k_all, memory, scale, backend="triton")
        for left, right in zip(found, expected, strict=True):
            torch.testing.assert_close(
                left, right, rtol=rtol, atol=atol * max(1.0, float(right.abs().max()))
            )
        pages, table = _pages(k_all[:, :, :memory].cpu().float(), 16, layout, 9)
        v_pages, _ = _pages(v_all[:, :, :memory].cpu().float(), 16, layout, 9)
        if layout == "legacy":
            pages[1] = v_pages[0]
        else:
            pages[..., 128:] = v_pages[..., :128]
        pages, table = pages.to(device, dtype), table.to(device)
        paged_found = ops.paged_support_fold_layer(
            q, pages, table, memory, k_all[:, :, memory:], scale, layout=layout, backend="triton"
        )
        for left, right in zip(paged_found, expected, strict=True):
            torch.testing.assert_close(
                left, right, rtol=rtol, atol=atol * max(1.0, float(right.abs().max()))
            )
        bounds = segments([rows])
        ref_out, _ = split_attention_torch(
            q,
            k_all[:, :, :memory],
            v_all[:, :, :memory],
            k_all[:, :, memory:],
            v_all[:, :, memory:],
            scale,
            bounds,
        )
        for src in (
            dense_source(k_all[:, :, :memory], v_all[:, :, :memory]),
            paged_source(pages, table, memory, layout=layout, kv_heads=kv, dim=128),
        ):
            tri_out, tri_lse = split_attention_triton(
                q, src, k_all[:, :, memory:], v_all[:, :, memory:], scale, bounds
            )
            torch.testing.assert_close(tri_out, ref_out, rtol=rtol, atol=atol)
            lse_found = triton_fold_with_lse(q, src, tri_lse, scale)
            for left, right in zip(lse_found, expected, strict=True):
                torch.testing.assert_close(
                    left, right, rtol=rtol, atol=atol * max(1.0, float(right.abs().max()))
                )


@pytest.mark.gpu
def test_cuda_triton_high_logit_bf16_lse_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from rclc.fast.runner import segments
    from rclc.fast.triton_attn import dense_source, split_attention_triton
    from rclc.fast.triton_fold import triton_fold_with_lse

    torch.manual_seed(0)
    kv, groups, rows, memory, dim = 8, 2, 32, 300, 128
    q = torch.randn(1, kv * groups, rows, dim, device="cuda", dtype=torch.bfloat16) * 2.5
    k_all = torch.randn(1, kv, memory + rows, dim, device="cuda", dtype=torch.bfloat16) * 2.5
    v_all = torch.randn(1, kv, memory + rows, dim, device="cuda", dtype=torch.bfloat16)
    scale = dim**-0.5
    expected = fold_layer(q, k_all, memory, scale)
    src = dense_source(k_all[:, :, :memory], v_all[:, :, :memory])
    _, lse = split_attention_triton(
        q, src, k_all[:, :, memory:], v_all[:, :, memory:], scale, segments([rows])
    )
    found = triton_fold_with_lse(q, src, lse, scale)
    for left, right in zip(found, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-3, atol=5e-3)


@pytest.mark.gpu
def test_cuda_triton_multi_sender_matches_single() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from rclc.fast._triton_attn_kernel import run_memory_attention, run_memory_attention_multi
    from rclc.fast.triton_attn import dense_source
    from rclc.fast.triton_fold import triton_fold_dense_raw, triton_fold_multi_raw

    torch.manual_seed(7)
    senders, req_count, seg_len, memory, kv, groups, dim = 3, 2, 16, 513, 4, 4, 128
    heads = kv * groups
    rows_per_sender = req_count * seg_len
    scale = dim**-0.5
    q = torch.randn(1, heads, senders * rows_per_sender, dim, device="cuda", dtype=torch.bfloat16)
    ks = [
        torch.randn(1, kv, memory, dim, device="cuda", dtype=torch.bfloat16) for _ in range(senders)
    ]
    vs = [
        torch.randn(1, kv, memory, dim, device="cuda", dtype=torch.bfloat16) for _ in range(senders)
    ]
    k_ptrs = torch.tensor([k[0].data_ptr() for k in ks], dtype=torch.int64, device="cuda")
    v_ptrs = torch.tensor([v[0].data_ptr() for v in vs], dtype=torch.int64, device="cuda")
    k0, v0 = ks[0][0], vs[0][0]
    k_strides = (0, int(k0.stride(1)), int(k0.stride(0)), int(k0.stride(2)))
    v_strides = (0, int(v0.stride(1)), int(v0.stride(0)), int(v0.stride(2)))
    o_multi, lse_multi = run_memory_attention_multi(
        q, k_ptrs, v_ptrs, k_strides, v_strides, kv, memory, senders, scale
    )
    parts_multi = triton_fold_multi_raw(
        q, k_ptrs, k_strides, kv, memory, senders, req_count, seg_len, lse_multi, scale
    )
    for s_idx in range(senders):
        lo, hi = s_idx * rows_per_sender, (s_idx + 1) * rows_per_sender
        q_s = q[:, :, lo:hi]
        o_s, lse_s = run_memory_attention(q_s, dense_source(ks[s_idx], vs[s_idx]), scale)
        torch.testing.assert_close(o_multi[:, lo:hi], o_s, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(lse_multi[:, lo:hi], lse_s, rtol=1e-4, atol=1e-4)
        p_s = triton_fold_dense_raw(q_s, ks[s_idx], lse_s, req_count, seg_len, scale)
        plo, phi = s_idx * req_count, (s_idx + 1) * req_count
        torch.testing.assert_close(parts_multi[:, plo:phi], p_s, rtol=1e-4, atol=1e-4)
