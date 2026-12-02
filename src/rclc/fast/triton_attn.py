"""Split-KV mask-free attention with exact log-sum-exp return for dense and paged caches.

Memory keys and values are read in place (no `torch.cat`, no `gather_half` copy) via a Split-K
Triton FlashDecoding kernel; the tiny causal request suffix runs in PyTorch and merges with exact
online LSE. The merged LSE feeds the Triton support fold directly, skipping its first pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from rclc.fast.paged import PageLayout, check_table, key_view

KEY_TILE = 64
_CAUSAL_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _causal_mask(device: torch.device, rows: int) -> torch.Tensor:
    """Return a cached strictly-upper-triangular ``[rows, rows]`` boolean mask."""
    key = (device, rows)
    mask = _CAUSAL_CACHE.get(key)
    if mask is None:
        mask = torch.ones(rows, rows, dtype=torch.bool, device=device).triu(1)
        _CAUSAL_CACHE[key] = mask
    return mask


def _value_view(pages: torch.Tensor, layout: PageLayout, kv_heads: int, dim: int) -> torch.Tensor:
    """Return the value half of either vLLM layout as a ``[blocks, block_size, kv, dim]`` view."""
    if layout == "legacy":
        if pages.ndim != 5 or pages.shape[0] != 2:
            raise ValueError("legacy pages must be [2, blocks, block_size, kv_heads, head_dim]")
        view = pages[1]
    elif layout == "packed":
        if pages.ndim != 4 or pages.shape[3] != 2 * dim:
            raise ValueError("packed pages must be [blocks, kv_heads, block_size, 2 * head_dim]")
        view = pages[..., dim:].permute(0, 2, 1, 3)
    else:
        raise ValueError("layout must be 'legacy' or 'packed'")
    if tuple(view.shape[2:]) != (kv_heads, dim):
        raise ValueError("page KV heads and head dim must match the request keys")
    return view


@dataclass(frozen=True)
class KVSource:
    """Dense or paged memory KV descriptor passed straight to Split-KV attention and fold."""

    k_base: torch.Tensor
    k_strides: tuple[int, int, int, int]
    v_base: torch.Tensor | None
    v_strides: tuple[int, int, int, int]
    memory: int
    table: torch.Tensor | None = None
    block_size: int = 1
    layout: PageLayout | None = None

    def k_args(self) -> tuple[Any, ...]:
        """Return kernel arguments for memory keys."""
        table = self.k_base if self.table is None else self.table
        return (self.k_base, *self.k_strides, table, self.block_size)

    def v_args(self) -> tuple[Any, ...]:
        """Return kernel arguments for memory values."""
        if self.v_base is None:
            raise RuntimeError("KVSource has no value tensor")
        return (self.v_base, *self.v_strides)


def dense_source(keys: torch.Tensor, values: torch.Tensor | None) -> KVSource:
    """Wrap dense ``[1, KV, M, D]`` memory tensors as a zero-copy KVSource."""
    k = keys[0]
    k_strides = (0, k.stride(1), k.stride(0), k.stride(2))
    v_base = None if values is None else values[0]
    v_strides = (
        (0, 0, 0, 0)
        if v_base is None
        else (0, v_base.stride(1), v_base.stride(0), v_base.stride(2))
    )
    return KVSource(k, k_strides, v_base, v_strides, int(keys.shape[2]))


def paged_source(
    pages: torch.Tensor,
    block_table: torch.Tensor,
    memory: int,
    *,
    layout: PageLayout,
    kv_heads: int,
    dim: int,
    need_values: bool = True,
) -> KVSource:
    """Wrap pinned vLLM pages as a zero-copy KVSource."""
    kv = key_view(pages, layout, kv_heads, dim)
    block_size = int(kv.shape[1])
    check_table(block_table, block_size, memory)
    k_strides = (kv.stride(0), kv.stride(1), kv.stride(2), kv.stride(3))
    vv = _value_view(pages, layout, kv_heads, dim) if need_values else None
    v_strides = (
        (0, 0, 0, 0) if vv is None else (vv.stride(0), vv.stride(1), vv.stride(2), vv.stride(3))
    )
    table = block_table.to(device=kv.device).contiguous()
    return KVSource(kv, k_strides, vv, v_strides, memory, table, block_size, layout)


def _power(value: int, floor: int = 1) -> int:
    return max(floor, 1 << max(0, value - 1).bit_length())


def attn_tiles(groups: int, rows: int, dim: int, *, max_m: int = 128) -> dict[str, int]:
    """Choose power-of-two tile dimensions; larger M tiles cut redundant KV HBM reads."""
    group_pad = _power(groups)
    least = max(1, 16 // group_pad)
    cap = max(least, max_m // group_pad)
    row_tile = max(least, min(cap, _power(rows)))
    return {"group_pad": group_pad, "row_tile": row_tile, "dim_pad": _power(dim, 16)}


_SM_CACHE: dict[int, int] = {}


def _sm_count(device: torch.device | None) -> int:
    """Return cached multiprocessor count for a CUDA device (default 108)."""
    if device is None or device.type != "cuda":
        return 64
    idx = 0 if device.index is None else int(device.index)  # pyright: ignore[reportUnnecessaryComparison]
    count = _SM_CACHE.get(idx)
    if count is None:
        props = cast(Any, torch.cuda).get_device_properties(idx)
        count = int(props.multi_processor_count)
        _SM_CACHE[idx] = count
    return count


def split_count(
    memory: int,
    kv_heads: int,
    row_blocks: int,
    *,
    senders: int = 1,
    device: torch.device | None = None,
) -> int:
    """Pick Split-K partitions targeting ~2 full SM waves without tiny chunks."""
    if memory <= 256:
        return 1
    base = max(1, senders * kv_heads * row_blocks)
    target = max(1, (2 * _sm_count(device)) // base)
    return max(1, min(32, target, (memory + 255) // 256))


def memory_attention_triton(
    query: torch.Tensor, source: KVSource, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend ``[1, H, R, D]`` queries to dense or paged memory KV; return ``(out_fp32, lse)``."""
    from rclc.fast._triton_attn_kernel import run_memory_attention

    return run_memory_attention(query, source, scaling)


def _self_attention_segment(
    query: torch.Tensor, req_k: torch.Tensor, req_v: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact causal self-attention ``(out_fp32, lse_fp32)`` over one request suffix."""
    heads, rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    kv_heads = int(req_k.shape[1])
    groups = heads // kv_heads
    q = query[0].reshape(kv_heads, groups * rows, dim)
    logits = torch.matmul(q, req_k[0].transpose(1, 2))
    logits = (logits * scaling).view(heads, rows, rows).float()
    if rows > 1:
        logits.masked_fill_(_causal_mask(query.device, rows), float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.exp(logits - lse.unsqueeze(-1))
    v = req_v[0].unsqueeze(1).expand(kv_heads, groups, rows, dim).reshape(heads, rows, dim).float()
    return torch.matmul(probs, v), lse


def _uniform_segment_length(bounds: Sequence[tuple[int, int]]) -> int | None:
    """Return the shared segment length if all segments match, else None."""
    first = bounds[0][1] - bounds[0][0]
    return first if all(end - start == first for start, end in bounds) else None


def _self_attention_batched(
    query: torch.Tensor,
    req_k: torch.Tensor,
    req_v: torch.Tensor,
    scaling: float,
    bounds: Sequence[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal self-attention across all segments in one batched op when uniform."""
    heads, total_rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    kv_heads = int(req_k.shape[1])
    groups = heads // kv_heads
    seg_len = _uniform_segment_length(bounds)
    if seg_len is not None and len(bounds) == 1:
        return _self_attention_segment(query, req_k, req_v, scaling)
    if seg_len is not None:
        count = len(bounds)
        q_b = query[0].reshape(kv_heads, groups, count, seg_len, dim).permute(2, 0, 1, 3, 4)
        k_b = req_k[0].reshape(kv_heads, count, seg_len, dim).permute(1, 0, 2, 3)
        v_b = req_v[0].reshape(kv_heads, count, seg_len, dim).permute(1, 0, 2, 3)
        q_m = q_b.reshape(count * kv_heads, groups * seg_len, dim)
        k_t = k_b.reshape(count * kv_heads, seg_len, dim).transpose(1, 2)
        logits = (torch.matmul(q_m, k_t) * scaling).view(count, heads, seg_len, seg_len).float()
        if seg_len > 1:
            logits.masked_fill_(_causal_mask(query.device, seg_len), float("-inf"))
        lse_b = torch.logsumexp(logits, dim=-1)
        probs = torch.exp(logits - lse_b.unsqueeze(-1))
        v_exp = (
            v_b.unsqueeze(2)
            .expand(count, kv_heads, groups, seg_len, dim)
            .reshape(count, heads, seg_len, dim)
            .float()
        )
        out_b = torch.matmul(probs, v_exp)
        out = out_b.transpose(0, 1).reshape(heads, total_rows, dim)
        lse = lse_b.transpose(0, 1).reshape(heads, total_rows)
        return out, lse
    o_req = torch.empty(heads, total_rows, dim, dtype=torch.float32, device=query.device)
    lse_req = torch.empty(heads, total_rows, dtype=torch.float32, device=query.device)
    for start, end in bounds:
        seg_o, seg_lse = _self_attention_segment(
            query[:, :, start:end], req_k[:, :, start:end], req_v[:, :, start:end], scaling
        )
        o_req[:, start:end] = seg_o
        lse_req[:, start:end] = seg_lse
    return o_req, lse_req


def merge_split_attention(
    o_mem: torch.Tensor,
    lse_mem: torch.Tensor,
    o_req: torch.Tensor,
    lse_req: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge memory and self-request attention via exact online log-sum-exp."""
    lse = torch.logaddexp(lse_mem, lse_req)
    w_mem = torch.exp(lse_mem - lse).unsqueeze(-1)
    w_req = torch.exp(lse_req - lse).unsqueeze(-1)
    out = (w_mem * o_mem + w_req * o_req).to(dtype).transpose(0, 1).unsqueeze(0)
    return out, lse


def split_attention_torch(
    query: torch.Tensor,
    mem_k: torch.Tensor,
    mem_v: torch.Tensor,
    req_k: torch.Tensor,
    req_v: torch.Tensor,
    scaling: float,
    bounds: Sequence[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch Split-KV LSE attention reference for CPU tests and verification."""
    heads, rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    kv_heads = int(mem_k.shape[1])
    groups = heads // kv_heads
    q_grp = query[0].reshape(kv_heads, groups * rows, dim)
    logits_m = (torch.matmul(q_grp, mem_k[0].transpose(1, 2)) * scaling).view(heads, rows, -1)
    logits_f = logits_m.float()
    lse_mem = torch.logsumexp(logits_f, dim=-1)
    probs_m = torch.exp(logits_f - lse_mem.unsqueeze(-1))
    v_exp = mem_v[0].unsqueeze(1).expand(kv_heads, groups, -1, dim).reshape(heads, -1, dim).float()
    o_mem = torch.matmul(probs_m, v_exp)
    o_req, lse_req = _self_attention_batched(query, req_k, req_v, scaling, bounds)
    return merge_split_attention(o_mem, lse_mem, o_req, lse_req, query.dtype)


def split_attention_triton(
    query: torch.Tensor,
    source: KVSource,
    req_k: torch.Tensor,
    req_v: torch.Tensor,
    scaling: float,
    bounds: Sequence[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-KV Triton memory attention + causal self-request merge; returns ``(out, lse)``."""
    o_mem, lse_mem = memory_attention_triton(query, source, scaling)
    o_req, lse_req = _self_attention_batched(query, req_k, req_v, scaling, bounds)
    return merge_split_attention(o_mem, lse_mem, o_req, lse_req, query.dtype)
