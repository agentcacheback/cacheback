"""Triton Split-K FlashDecoding kernel for dense, paged and multi-sender memory KV caches."""

import importlib
from typing import TYPE_CHECKING, Any, TypeAlias

import torch

from rclc.fast.triton_attn import KVSource, attn_tiles, split_count

# Triton is an untyped DSL held as Any; compiled kernels resolve runtime tl.constexpr objects.
triton: Any = importlib.import_module("triton")
tl: Any = importlib.import_module("triton.language")
if TYPE_CHECKING:
    Value: TypeAlias = Any
    constexpr: TypeAlias = Any
else:
    Value, constexpr = tl.tensor, tl.constexpr


def _mem_attn_split(
    q_ptr: Value,
    q_head: Value,
    q_row: Value,
    q_dim: Value,
    k_ptr: Value,
    k_block: Value,
    k_offset: Value,
    k_head: Value,
    k_dim: Value,
    table_ptr: Value,
    block_size: Value,
    v_ptr: Value,
    v_block: Value,
    v_offset: Value,
    v_head: Value,
    v_dim: Value,
    out_ptr: Value,
    lse_ptr: Value,
    scaling: Value,
    memory: Value,
    rows: Value,
    total_rows: Value,
    groups: Value,
    dim: Value,
    chunk: Value,
    n_splits: Value,
    paged: constexpr,
    multi: constexpr,
    need_v: constexpr,
    upcast: constexpr,
    bf16_soft: constexpr,
    use_ieee: constexpr,
    group_pad: constexpr,
    row_tile: constexpr,
    dim_pad: constexpr,
    key_tile: constexpr,
) -> None:
    """Compute one Split-K partition of memory attention ``(out_fp32, lse_fp32)``."""
    kv = tl.program_id(0)
    row_block = tl.program_id(1)
    pid2 = tl.program_id(2)
    if multi:
        sender = pid2 // n_splits
        split = pid2 % n_splits
        k_base = tl.cast(tl.load(k_ptr + sender), tl.pointer_type(q_ptr.dtype.element_ty))
        v_base = tl.cast(tl.load(v_ptr + sender), tl.pointer_type(q_ptr.dtype.element_ty))
    else:
        sender = 0
        split = pid2
        k_base = k_ptr
        v_base = v_ptr
    lane = tl.arange(0, row_tile * group_pad)
    local_row = row_block * row_tile + lane // group_pad
    row = sender * rows + local_row
    head = kv * groups + lane % group_pad
    live = (lane % group_pad < groups) & (local_row < rows)
    d = tl.arange(0, dim_pad)
    inside = d[None, :] < dim
    q_at = q_ptr + head[:, None] * q_head + row[:, None] * q_row + d[None, :] * q_dim
    q = tl.load(q_at, mask=live[:, None] & inside, other=0.0)
    low = q.dtype
    if upcast:
        q = q.to(tl.float32)
    begin = split * chunk
    stop = tl.minimum(begin + chunk, memory)
    peak = tl.full([row_tile * group_pad], -1.0e38, tl.float32)
    total = tl.zeros([row_tile * group_pad], tl.float32)
    acc = tl.zeros([row_tile * group_pad, dim_pad], tl.float32)
    for start in range(begin, stop, key_tile):
        p = start + tl.arange(0, key_tile)
        stored = p < stop
        if paged:
            block = tl.load(table_ptr + p // block_size, mask=stored, other=0).to(tl.int64)
            off = p % block_size
            k_at = block * k_block + off * k_offset
            v_at = block * v_block + off * v_offset
        else:
            k_at = p * k_offset
            v_at = p * v_offset
        k_ptr_i = k_base + k_at[:, None] + kv * k_head + d[None, :] * k_dim
        keys = tl.load(k_ptr_i, mask=stored[:, None] & inside, other=0.0)
        if upcast:
            keys = keys.to(tl.float32)
        if use_ieee:
            logits = tl.dot(q, tl.trans(keys), input_precision="ieee")
        else:
            logits = tl.dot(q, tl.trans(keys))
        if bf16_soft:
            bits = logits.to(tl.uint32, bitcast=True)
            logits = (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).to(
                tl.float32, bitcast=True
            )
            bits = (logits * scaling).to(tl.uint32, bitcast=True)
            logits = (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).to(
                tl.float32, bitcast=True
            )
        else:
            logits = (logits.to(low).to(tl.float32) * scaling).to(low).to(tl.float32)
        logits = tl.where(stored[None, :], logits, float("-inf"))
        top = tl.maximum(peak, tl.max(logits, axis=1))
        alpha = tl.exp(peak - top)
        probs = tl.exp(logits - top[:, None])
        total = total * alpha + tl.sum(probs, axis=1)
        if need_v:
            v_ptr_i = v_base + v_at[:, None] + kv * v_head + d[None, :] * v_dim
            vals = tl.load(v_ptr_i, mask=stored[:, None] & inside, other=0.0)
            if upcast:
                vals = vals.to(tl.float32)
            acc = acc * alpha[:, None]
            if use_ieee:
                acc += tl.dot(probs, vals, input_precision="ieee")
            else:
                acc += tl.dot(probs.to(vals.dtype), vals)
        peak = top
    safe_total = tl.where(total > 0.0, total, 1.0)
    lse = tl.where(total > 0.0, peak + tl.log(safe_total), float("-inf"))
    heads = tl.num_programs(0) * groups
    lse_off = split * heads * total_rows + head * total_rows + row
    tl.store(lse_ptr + lse_off, lse, mask=live)
    if need_v:
        out = acc / safe_total[:, None]
        out_off = (lse_off[:, None]) * dim + d[None, :]
        tl.store(out_ptr + out_off, out, mask=live[:, None] & inside)


def _reduce_splits_kernel(
    part_out_ptr: Value,
    part_lse_ptr: Value,
    out_ptr: Value,
    lse_ptr: Value,
    hr_stride: Value,
    dim: Value,
    splits: Value,
    need_v: constexpr,
    dim_pad: constexpr,
    split_pad: constexpr,
) -> None:
    """Fuse Split-K LSE + weighted output reduction into one single kernel without temp buffers."""
    hr = tl.program_id(0)
    s = tl.arange(0, split_pad)
    valid = s < splits
    lse_vals = tl.load(part_lse_ptr + s * hr_stride + hr, mask=valid, other=float("-inf"))
    peak = tl.max(lse_vals, axis=0)
    exps = tl.where(valid, tl.exp(lse_vals - peak), 0.0)
    denom = tl.sum(exps, axis=0)
    lse = tl.where(denom > 0.0, peak + tl.log(tl.where(denom > 0.0, denom, 1.0)), float("-inf"))
    tl.store(lse_ptr + hr, lse)
    if need_v:
        d = tl.arange(0, dim_pad)
        inside = d < dim
        acc = tl.zeros([dim_pad], tl.float32)
        for i in range(0, splits):
            wi = tl.load(part_lse_ptr + i * hr_stride + hr)
            wt = tl.where(denom > 0.0, tl.exp(wi - lse), 0.0)
            row_val = tl.load(part_out_ptr + (i * hr_stride + hr) * dim + d, mask=inside, other=0.0)
            acc += wt * row_val
        tl.store(out_ptr + hr * dim + d, acc, mask=inside)


_is_interpreting: bool | None = None
_kernel_cache: Any = None
_reduce_cache: Any = None


def _interpreting() -> bool:
    global _is_interpreting
    if _is_interpreting is None:
        interpreter = importlib.import_module("triton.runtime.interpreter")
        _is_interpreting = isinstance(tl.sum, interpreter.InterpretedFunction)
    return _is_interpreting


def _kernel() -> Any:
    global _kernel_cache
    if _kernel_cache is None:
        if _interpreting():
            interpreter = importlib.import_module("triton.runtime.interpreter")
            _kernel_cache = interpreter.InterpretedFunction(_mem_attn_split)
        else:
            _kernel_cache = triton.runtime.jit.JITFunction(_mem_attn_split)
    return _kernel_cache


def _reduce_kernel() -> Any:
    global _reduce_cache
    if _reduce_cache is None:
        if _interpreting():
            interpreter = importlib.import_module("triton.runtime.interpreter")
            _reduce_cache = interpreter.InterpretedFunction(_reduce_splits_kernel)
        else:
            _reduce_cache = triton.runtime.jit.JITFunction(_reduce_splits_kernel)
    return _reduce_cache


def _power2(value: int, floor: int = 1) -> int:
    return max(floor, 1 << max(0, value - 1).bit_length())


def _reduce_attention(
    part_out: torch.Tensor, part_lse: torch.Tensor, *, need_v: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    splits = int(part_lse.shape[0])
    if splits == 1:
        return part_out[0], part_lse[0]
    heads, total_rows = int(part_lse.shape[1]), int(part_lse.shape[2])
    dim = int(part_out.shape[3]) if need_v else 1
    if _interpreting():
        lse = torch.logsumexp(part_lse, dim=0)
        if not need_v:
            return part_out[0], lse
        weights = torch.exp(part_lse - lse.unsqueeze(0)).unsqueeze(-1)
        return (weights * part_out).sum(dim=0), lse
    lse = torch.empty(heads, total_rows, dtype=torch.float32, device=part_lse.device)
    out = (
        torch.empty(heads, total_rows, dim, dtype=torch.float32, device=part_out.device)
        if need_v
        else part_out[0]
    )
    hr = heads * total_rows
    _reduce_kernel()[(hr,)](
        part_out,
        part_lse,
        out,
        lse,
        hr,
        dim,
        splits,
        need_v=need_v,
        dim_pad=_power2(dim, 16),
        split_pad=_power2(splits, 16),
        num_warps=4,
    )
    return out, lse


def _launch_split_attn(
    query: torch.Tensor,
    k_args: tuple[Any, ...],
    v_args: tuple[Any, ...],
    kv_heads: int,
    memory: int,
    senders: int,
    scaling: float,
    *,
    paged: bool,
    multi: bool,
    need_v: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    interpreting = _interpreting()
    heads, total_rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    rows = total_rows // senders
    groups = heads // kv_heads
    is_fp32 = query.dtype == torch.float32
    key_tile = 32 if is_fp32 else 128
    tiles = attn_tiles(groups, rows, dim, max_m=32 if is_fp32 else 128)
    row_blocks = triton.cdiv(rows, tiles["row_tile"])
    splits = split_count(memory, kv_heads, row_blocks, senders=senders, device=query.device)
    chunk = triton.cdiv(triton.cdiv(memory, splits), key_tile) * key_tile
    splits = max(1, triton.cdiv(memory, chunk))
    device = query.device
    part_out = (
        torch.empty(splits, heads, total_rows, dim, dtype=torch.float32, device=device)
        if need_v
        else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=device)
    )
    part_lse = torch.empty(splits, heads, total_rows, dtype=torch.float32, device=device)
    q = query[0]
    q_args = (q, q.stride(0), q.stride(1), q.stride(2))
    grid = (kv_heads, row_blocks, senders * splits)
    launch_opts: dict[str, Any] = (
        {}
        if interpreting
        else {
            "num_stages": 2,
            "num_warps": 4 if is_fp32 else 8,
            "enable_fp_fusion": False,
        }
    )
    _kernel()[grid](
        *q_args,
        *k_args,
        *v_args,
        part_out,
        part_lse,
        scaling,
        memory,
        rows,
        total_rows,
        groups,
        dim,
        chunk,
        splits,
        paged=paged,
        multi=multi,
        need_v=need_v,
        upcast=interpreting,
        bf16_soft=interpreting and query.dtype == torch.bfloat16,
        use_ieee=interpreting or is_fp32,
        key_tile=key_tile,
        **tiles,
        **launch_opts,
    )
    return _reduce_attention(part_out, part_lse, need_v=need_v)


def run_memory_attention(
    query: torch.Tensor, source: KVSource, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Split-K memory attention and reduce partials into ``(out_fp32, lse_fp32)``."""
    kv_heads = int(source.k_base.shape[2] if source.table is not None else source.k_base.shape[0])
    return _launch_split_attn(
        query,
        source.k_args(),
        source.v_args(),
        kv_heads,
        source.memory,
        1,
        scaling,
        paged=source.table is not None,
        multi=False,
        need_v=True,
    )


def run_memory_attention_multi(
    query: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    k_strides: tuple[int, int, int, int],
    v_strides: tuple[int, int, int, int],
    kv_heads: int,
    memory: int,
    senders: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Split-K memory attention across ``senders`` uniform dense caches in one grid."""
    k_args = (k_ptrs, *k_strides, k_ptrs, 1)
    v_args = (v_ptrs, *v_strides)
    return _launch_split_attn(
        query,
        k_args,
        v_args,
        kv_heads,
        memory,
        senders,
        scaling,
        paged=False,
        multi=True,
        need_v=True,
    )


def run_memory_lse_multi(
    query: torch.Tensor,
    k_ptrs: torch.Tensor,
    k_strides: tuple[int, int, int, int],
    kv_heads: int,
    memory: int,
    senders: int,
    scaling: float,
) -> torch.Tensor:
    """Compute exact memory LSE across ``senders`` uniform dense caches without reading V."""
    k_args = (k_ptrs, *k_strides, k_ptrs, 1)
    v_args = (k_ptrs, *k_strides)
    _, lse = _launch_split_attn(
        query,
        k_args,
        v_args,
        kv_heads,
        memory,
        senders,
        scaling,
        paged=False,
        multi=True,
        need_v=False,
    )
    return lse
