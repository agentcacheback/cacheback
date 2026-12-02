"""Fused Triton support fold that never materializes the ``[heads, rows, memory]`` weights.

Pass one (Split-K over memory + request keys) finds each query row's softmax max and normalizer,
and is skipped entirely when exact attention LSE is passed from Split-KV attention. Pass two
recomputes memory logits per KV head, memory tile and request segment, with a three-position
halo for the seven-wide max pool, and reduces votes, row sums and pooled row energy in registers.
"""

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import torch

from rclc.fast.paged import PageLayout, check_table, key_view
from rclc.fast.triton_attn import KVSource
from rclc.selectors._support import (
    MOMENT_SCALE,
    POOL_KERNEL,
    _moment,  # pyright: ignore[reportPrivateUsage]
    pool,
)

# Triton is an untyped DSL held as Any; compiled kernels resolve runtime tl.constexpr objects.
triton: Any = importlib.import_module("triton")
tl: Any = importlib.import_module("triton.language")
if TYPE_CHECKING:
    Value: TypeAlias = Any
    constexpr: TypeAlias = Any
else:
    Value, constexpr = tl.tensor, tl.constexpr

HALO = POOL_KERNEL // 2
WINDOW = 128
KEY_TILE = 64
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _first_pass(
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
    r_ptr: Value,
    r_head: Value,
    r_row: Value,
    r_dim: Value,
    max_ptr: Value,
    sum_ptr: Value,
    scaling: Value,
    memory: Value,
    rows: Value,
    groups: Value,
    dim: Value,
    chunk: Value,
    paged: constexpr,
    upcast: constexpr,
    bf16_soft: constexpr,
    use_ieee: constexpr,
    group_pad: constexpr,
    row_tile: constexpr,
    dim_pad: constexpr,
    key_tile: constexpr,
) -> None:
    """Store one Split-K partition's max and exp-sum of each (head, row)."""
    kv = tl.program_id(0)
    split = tl.program_id(2)
    lane = tl.arange(0, row_tile * group_pad)
    row = tl.program_id(1) * row_tile + lane // group_pad
    head = kv * groups + lane % group_pad
    live = (lane % group_pad < groups) & (row < rows)
    d = tl.arange(0, dim_pad)
    inside = d[None, :] < dim
    q_at = q_ptr + head[:, None] * q_head + row[:, None] * q_row + d[None, :] * q_dim
    q = tl.load(q_at, mask=live[:, None] & inside, other=0.0)
    low = q.dtype
    if upcast:
        q = q.to(tl.float32)
    begin = split * chunk
    stop = tl.minimum(begin + chunk, memory + rows)
    peak = tl.full([row_tile * group_pad], -1.0e38, tl.float32)
    total = tl.zeros([row_tile * group_pad], tl.float32)
    for start in range(begin, stop, key_tile):
        p = start + tl.arange(0, key_tile)
        stored = (p < memory) & (p < stop)
        own = (p >= memory) & (p < stop)
        if paged:
            block = tl.load(table_ptr + p // block_size, mask=stored, other=0).to(tl.int64)
            k_at = block * k_block + (p % block_size) * k_offset
        else:
            k_at = p * k_offset
        k_at = k_ptr + k_at[:, None] + kv * k_head + d[None, :] * k_dim
        r_at = r_ptr + (p - memory)[:, None] * r_row + kv * r_head + d[None, :] * r_dim
        keys = tl.where(
            stored[:, None],
            tl.load(k_at, mask=stored[:, None] & inside, other=0.0),
            tl.load(r_at, mask=own[:, None] & inside, other=0.0),
        )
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
        seen = stored[None, :] | (own[None, :] & ((p - memory)[None, :] <= row[:, None]))
        logits = tl.where(seen, logits, float("-inf"))
        top = tl.maximum(peak, tl.max(logits, axis=1))
        total = total * tl.exp(peak - top) + tl.sum(tl.exp(logits - top[:, None]), axis=1)
        peak = top
    heads = tl.num_programs(0) * groups
    offset = split * heads * rows + head * rows + row
    tl.store(max_ptr + offset, peak, mask=live)
    tl.store(sum_ptr + offset, total, mask=live)


def _second_pass(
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
    max_ptr: Value,
    sum_ptr: Value,
    stat_head: Value,
    votes_ptr: Value,
    rowsum_ptr: Value,
    energy_ptr: Value,
    scaling: Value,
    memory: Value,
    rows: Value,
    groups: Value,
    dim: Value,
    req_per_sender: Value,
    paged: constexpr,
    multi: constexpr,
    upcast: constexpr,
    bf16_soft: constexpr,
    use_ieee: constexpr,
    use_lse: constexpr,
    group_pad: constexpr,
    row_tile: constexpr,
    dim_pad: constexpr,
    window: constexpr,
    halo: constexpr,
    moment_scale: constexpr,
) -> None:
    """Store one (KV head, request) slice's votes, row sums and pooled row energy for a tile."""
    kv = tl.program_id(0)
    req_idx = tl.program_id(2)
    kv_count = tl.num_programs(0)
    if multi:
        sender = req_idx // req_per_sender
        k_base = tl.cast(tl.load(k_ptr + sender), tl.pointer_type(q_ptr.dtype.element_ty))
    else:
        k_base = k_ptr
    x = tl.arange(0, window)
    p = tl.program_id(1) * (window - 2 * halo) - halo + x
    stored = (p >= 0) & (p < memory)
    d = tl.arange(0, dim_pad)
    inside = d[None, :] < dim
    if paged:
        p_safe = tl.maximum(p, 0)
        block = tl.load(table_ptr + p_safe // block_size, mask=stored, other=0).to(tl.int64)
        k_at = block * k_block + (p_safe % block_size) * k_offset
    else:
        k_at = p * k_offset
    k_at = k_base + k_at[:, None] + kv * k_head + d[None, :] * k_dim
    keys = tl.load(k_at, mask=stored[:, None] & inside, other=0.0)
    low = keys.dtype
    if upcast:
        keys = keys.to(tl.float32)
    votes = tl.zeros([window], tl.float32)
    rowsum = tl.zeros([window], tl.float32)
    energy = tl.zeros([window], tl.float32)
    lane = tl.arange(0, row_tile * group_pad)
    left1 = tl.broadcast_to(tl.maximum(x - 1, 0)[None, :], [row_tile, window])
    right1 = tl.broadcast_to(tl.minimum(x + 1, window - 1)[None, :], [row_tile, window])
    left2 = tl.broadcast_to(tl.maximum(x - 2, 0)[None, :], [row_tile, window])
    right2 = tl.broadcast_to(tl.minimum(x + 2, window - 1)[None, :], [row_tile, window])
    row_base = req_idx * rows
    for start in range(0, rows, row_tile):
        local_row = start + lane // group_pad
        row = row_base + local_row
        head = kv * groups + lane % group_pad
        live = (lane % group_pad < groups) & (local_row < rows)
        q_at = q_ptr + head[:, None] * q_head + row[:, None] * q_row + d[None, :] * q_dim
        q = tl.load(q_at, mask=live[:, None] & inside, other=0.0)
        if upcast:
            q = q.to(tl.float32)
        stat_at = head * stat_head + row
        peak = tl.load(max_ptr + stat_at, mask=live, other=0.0)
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
        if use_lse:
            weights = tl.exp(logits - peak[:, None])
        else:
            total = tl.load(sum_ptr + stat_at, mask=live, other=1.0)
            weights = tl.exp(logits - peak[:, None]) / total[:, None]
        weights = tl.where(live[:, None] & stored[None, :], weights, 0.0)
        votes += tl.sum(weights, axis=0)
        grouped = tl.sum(tl.reshape(weights, [row_tile, group_pad, window]), axis=1) / groups
        rowsum += tl.sum(grouped, axis=0)
        w3 = tl.maximum(grouped, tl.gather(grouped, left1, axis=1))
        w3 = tl.maximum(w3, tl.gather(grouped, right1, axis=1))
        pooled = tl.maximum(w3, tl.gather(w3, left2, axis=1))
        pooled = tl.maximum(pooled, tl.gather(w3, right2, axis=1))
        scaled = pooled * moment_scale
        energy += tl.sum(scaled * scaled, axis=0)
    interior = stored & (x >= halo) & (x < window - halo)
    out_at = (req_idx * kv_count + kv) * memory + p
    tl.store(votes_ptr + out_at, votes, mask=interior)
    tl.store(rowsum_ptr + out_at, rowsum, mask=interior)
    tl.store(energy_ptr + out_at, energy, mask=interior)


_is_interpreting: bool | None = None
_kernel_pair: tuple[Any, Any] | None = None


def interpreting() -> bool:
    """Return whether Triton runs in its CPU interpreter, a mode fixed when it was imported."""
    global _is_interpreting
    if _is_interpreting is None:
        interpreter = importlib.import_module("triton.runtime.interpreter")
        _is_interpreting = isinstance(tl.sum, interpreter.InterpretedFunction)
    return _is_interpreting


def _kernels() -> tuple[Any, Any]:
    """Wrap both passes in the same mode as Triton's own library functions."""
    global _kernel_pair
    if _kernel_pair is None:
        if interpreting():
            interpreter = importlib.import_module("triton.runtime.interpreter")
            factory = interpreter.InterpretedFunction
        else:
            factory = triton.runtime.jit.JITFunction
        _kernel_pair = (factory(_first_pass), factory(_second_pass))
    return _kernel_pair


@dataclass(frozen=True)
class _Memory:
    """Memory keys as a base tensor, element strides (block, offset, head, dim) and pages."""

    base: torch.Tensor
    strides: tuple[int, int, int, int]
    table: torch.Tensor | None = None
    block_size: int = 1

    def args(self) -> tuple[Any, ...]:
        """Return the kernel's memory-key arguments; dense keys reuse the base as a dummy table."""
        table = self.base if self.table is None else self.table
        return (self.base, *self.strides, table, self.block_size)


def _power(value: int, floor: int = 1) -> int:
    """Return the smallest power of two at least ``value`` and ``floor``."""
    return max(floor, 1 << max(0, value - 1).bit_length())


def _tiles(groups: int, rows: int, dim: int, *, max_m: int = 32) -> dict[str, int]:
    """Choose padded group, row and head-dim tiles; dot operands need 16 rows or more."""
    group_pad = _power(groups)
    least = max(1, 16 // group_pad)
    cap = max(least, max_m // group_pad)
    row_tile = max(least, min(cap, _power(rows)))
    return {"group_pad": group_pad, "row_tile": row_tile, "dim_pad": _power(dim, 16)}


def _split_count(total_keys: int, kv_heads: int, row_blocks: int) -> int:
    """Choose Split-K partitions so pass one saturates GPU SMs on short requests."""
    if total_keys <= 256:
        return 1
    target = max(1, 128 // max(1, kv_heads * row_blocks))
    return max(1, min(32, target, (total_keys + 255) // 256))


def _check(query: torch.Tensor, request_keys: torch.Tensor, memory: int, dtype: Any) -> None:
    """Validate shapes, dtypes and that a Triton runtime can execute on this device."""
    if query.ndim != 4 or query.shape[0] != 1 or request_keys.ndim != 4:
        raise ValueError("query must be [1, heads, rows, dim] and request keys [1, kv, rows, dim]")
    heads, rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    kv_heads = int(request_keys.shape[1])
    if heads % kv_heads or tuple(request_keys.shape[2:]) != (rows, dim) or memory < 1:
        raise ValueError("heads must group over KV heads, request keys must match the rows")
    if query.dtype != request_keys.dtype or query.dtype != dtype or dtype not in _DTYPES:
        raise ValueError("query and keys must share one float16, bfloat16 or float32 dtype")
    if query.device.type == "cpu" and not interpreting():
        raise RuntimeError(
            "the Triton fold needs CUDA tensors, or TRITON_INTERPRET=1 before Triton loads"
        )


def _reduce_splits(
    part_max: torch.Tensor, part_sum: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge Split-K ``(max, exp-sum)`` partitions into one exact ``(max, sum)`` pair."""
    if part_max.shape[0] == 1:
        return part_max[0], part_sum[0]
    peak = part_max.max(dim=0).values
    total = (part_sum * torch.exp(part_max - peak.unsqueeze(0))).sum(dim=0)
    return peak, total


def _launch_second_raw(
    query: torch.Tensor,
    k_args: tuple[Any, ...],
    memory: int,
    kv_heads: int,
    total_reqs: int,
    req_per_sender: int,
    req_rows: int,
    scaling: float,
    max_or_lse: torch.Tensor,
    total: torch.Tensor,
    stat_head: int,
    *,
    paged: bool,
    multi: bool,
    use_lse: bool,
) -> torch.Tensor:
    """Run pass two across ``total_reqs`` uniform requests; return ``[3, total_reqs, KV, M]``."""
    heads, dim = int(query.shape[1]), int(query.shape[3])
    groups = heads // kv_heads
    upcast = interpreting()
    is_fp32 = query.dtype == torch.float32
    tiles = _tiles(groups, req_rows, dim, max_m=32 if (upcast or is_fp32) else 64)
    _, second = _kernels()
    q = query[0]
    q_args = (q, q.stride(0), q.stride(1), q.stride(2))
    flags: dict[str, Any] = {
        "paged": paged,
        "multi": multi,
        "upcast": upcast,
        "bf16_soft": upcast and query.dtype == torch.bfloat16,
        "use_ieee": upcast or is_fp32,
        "use_lse": use_lse,
        "enable_fp_fusion": False,
        **tiles,
    }
    if not upcast:
        flags["num_stages"] = 2
    parts = torch.empty(3, total_reqs, kv_heads, memory, dtype=torch.float32, device=query.device)
    grid = (kv_heads, triton.cdiv(memory, WINDOW - 2 * HALO), total_reqs)
    second[grid](
        *q_args,
        *k_args,
        max_or_lse,
        total,
        stat_head,
        *parts,
        scaling,
        memory,
        req_rows,
        groups,
        dim,
        req_per_sender,
        window=WINDOW,
        halo=HALO,
        moment_scale=MOMENT_SCALE,
        **flags,
    )
    return parts


def _run_second_batched(
    query: torch.Tensor,
    source: _Memory,
    memory: int,
    kv_heads: int,
    req_count: int,
    req_rows: int,
    scaling: float,
    max_or_lse: torch.Tensor,
    total: torch.Tensor,
    stat_head: int,
    *,
    use_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run pass two across ``req_count`` uniform requests; return ``[Q, M]`` stats."""
    parts = _launch_second_raw(
        query,
        source.args(),
        memory,
        kv_heads,
        req_count,
        req_count,
        req_rows,
        scaling,
        max_or_lse,
        total,
        stat_head,
        paged=source.table is not None,
        multi=False,
        use_lse=use_lse,
    )
    energy = _moment(pool(parts[1] / req_rows)).sum(dim=1)
    return parts[0].sum(dim=1), energy, parts[2].sum(dim=1) / req_rows


def triton_fold_dense_raw(
    query: torch.Tensor,
    mem_k: torch.Tensor,
    lse: torch.Tensor,
    req_count: int,
    req_rows: int,
    scaling: float,
) -> torch.Tensor:
    """Run pass two over one dense ``[1, KV, M, D]`` cache; return raw ``[3, Q, KV, M]``."""
    k = mem_k[0]
    k_args = (k, 0, k.stride(1), k.stride(0), k.stride(2), k, 1)
    lse_c = lse.contiguous()
    return _launch_second_raw(
        query,
        k_args,
        int(mem_k.shape[2]),
        int(mem_k.shape[1]),
        req_count,
        req_count,
        req_rows,
        scaling,
        lse_c.view(-1),
        lse_c.view(-1),
        int(lse_c.shape[1]),
        paged=False,
        multi=False,
        use_lse=True,
    )


def triton_fold_multi_raw(
    query: torch.Tensor,
    k_ptrs: torch.Tensor,
    k_strides: tuple[int, int, int, int],
    kv_heads: int,
    memory: int,
    senders: int,
    req_count: int,
    req_rows: int,
    lse: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Run pass two across ``senders * req_count`` uniform dense pairs in one kernel launch."""
    k_args = (k_ptrs, *k_strides, k_ptrs, 1)
    lse_c = lse.contiguous()
    return _launch_second_raw(
        query,
        k_args,
        memory,
        kv_heads,
        senders * req_count,
        req_count,
        req_rows,
        scaling,
        lse_c.view(-1),
        lse_c.view(-1),
        int(lse_c.shape[1]),
        paged=False,
        multi=True,
        use_lse=True,
    )


def _fold(
    query: torch.Tensor, source: _Memory, request_keys: torch.Tensor, memory: int, scaling: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Split-K pass one and pass two, reducing per-KV-head partials."""
    _check(query, request_keys, memory, source.base.dtype)
    heads, rows, dim = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    kv_heads = int(request_keys.shape[1])
    groups = heads // kv_heads
    upcast = interpreting()
    is_fp32 = query.dtype == torch.float32
    key_tile = 32 if is_fp32 else KEY_TILE
    tiles = _tiles(groups, rows, dim, max_m=32)
    first, _ = _kernels()
    row_blocks = triton.cdiv(rows, tiles["row_tile"])
    total_keys = memory + rows
    splits = _split_count(total_keys, kv_heads, row_blocks)
    chunk = triton.cdiv(triton.cdiv(total_keys, splits), key_tile) * key_tile
    splits = max(1, triton.cdiv(total_keys, chunk))
    part_max = torch.empty(splits, heads * rows, dtype=torch.float32, device=query.device)
    part_sum = torch.empty(splits, heads * rows, dtype=torch.float32, device=query.device)
    q, keys = query[0], request_keys[0]
    q_args = (q, q.stride(0), q.stride(1), q.stride(2))
    r_args = (keys, keys.stride(0), keys.stride(1), keys.stride(2))
    flags: dict[str, Any] = {
        "paged": source.table is not None,
        "upcast": upcast,
        "bf16_soft": upcast and query.dtype == torch.bfloat16,
        "use_ieee": upcast or is_fp32,
        "enable_fp_fusion": False,
        **tiles,
    }
    if not upcast:
        flags["num_stages"] = 2
    grid = (kv_heads, row_blocks, splits)
    first[grid](
        *q_args,
        *source.args(),
        *r_args,
        part_max,
        part_sum,
        scaling,
        memory,
        rows,
        groups,
        dim,
        chunk,
        key_tile=key_tile,
        **flags,
    )
    peak, total = _reduce_splits(part_max, part_sum)
    v, e, re = _run_second_batched(
        query, source, memory, kv_heads, 1, rows, scaling, peak, total, rows, use_lse=False
    )
    return v[0], e[0], re[0]


def triton_fold_batch_lse(
    query: torch.Tensor,
    source: KVSource,
    lse: torch.Tensor,
    req_count: int,
    req_rows: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run pass two across ``req_count`` uniform requests from ``lse`` shaped ``[H, Q*R]``."""
    if query.device.type == "cpu" and not interpreting():
        raise RuntimeError(
            "the Triton fold needs CUDA tensors, or TRITON_INTERPRET=1 before Triton loads"
        )
    kv_heads = int(source.k_base.shape[2] if source.table is not None else source.k_base.shape[0])
    mem = _Memory(source.k_base, source.k_strides, source.table, source.block_size)
    lse_c = lse.contiguous()
    return _run_second_batched(
        query,
        mem,
        source.memory,
        kv_heads,
        req_count,
        req_rows,
        scaling,
        lse_c.view(-1),
        lse_c.view(-1),
        int(lse_c.shape[1]),
        use_lse=True,
    )


def triton_fold_with_lse(
    query: torch.Tensor, source: KVSource, lse: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run only pass two from exact attention ``lse`` shaped ``[heads, rows]``, dense or paged."""
    v, e, re = triton_fold_batch_lse(query, source, lse, 1, int(query.shape[2]), scaling)
    return v[0], e[0], re[0]


def triton_fold_source(
    query: torch.Tensor, source: KVSource, request_keys: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run full Split-K Triton fold directly on a dense or paged KVSource."""
    mem = _Memory(source.k_base, source.k_strides, source.table, source.block_size)
    return _fold(query, mem, request_keys, source.memory, scaling)


def triton_fold_layer(
    query: torch.Tensor, keys: torch.Tensor, memory: int, scaling: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `fold_layer`'s votes, energy and row energy from dense ``[1, KV, M + R, D]`` keys."""
    if query.ndim != 4 or keys.ndim != 4 or keys.shape[2] != memory + query.shape[2]:
        raise ValueError("keys must be [1, kv, memory + rows, dim]")
    dense = keys[0, :, :memory]
    source = _Memory(dense, (0, dense.stride(1), dense.stride(0), dense.stride(2)))
    return _fold(query, source, keys[:, :, memory:], memory, scaling)


def triton_paged_fold_layer(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    block_table: torch.Tensor,
    memory: int,
    request_keys: torch.Tensor,
    scaling: float,
    *,
    layout: PageLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold memory keys read through ``block_table`` from pages, then dense request keys."""
    if request_keys.ndim != 4:
        raise ValueError("request keys must be [1, kv, rows, dim]")
    view = key_view(key_pages, layout, int(request_keys.shape[1]), int(request_keys.shape[3]))
    block_size = int(view.shape[1])
    check_table(block_table, block_size, memory)
    strides = (view.stride(0), view.stride(1), view.stride(2), view.stride(3))
    source = _Memory(view, strides, block_table.to(view.device).contiguous(), block_size)
    return _fold(query, source, request_keys, memory, scaling)
