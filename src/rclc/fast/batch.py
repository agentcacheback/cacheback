"""Lockstep cross-sender and cross-request CacheBack scoring in one pass over model weights.

For S senders sharing one dense Qwen3 model and Q requests, each layer's linear projections
(Q/K/V, O and MLP) run as one batched GEMM over all S * sum(R_q) rows, reading model weights
once instead of S * Q times. Each sender's KV cache is read once across all Q requests.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from rclc._cache import get_backbone
from rclc.fast.fold import FoldBackend, SupportFold
from rclc.fast.runner import (
    LayerView,
    _Cached,  # pyright: ignore[reportPrivateUsage]
    _kv_source,  # pyright: ignore[reportPrivateUsage]
    _rotate,  # pyright: ignore[reportPrivateUsage]
    _use_split_kv,  # pyright: ignore[reportPrivateUsage]
    apply_mlp,
    cached_layers,
    project_qkv,
    segment_mask,
    segments,
)
from rclc.fast.spans import select_spans

if TYPE_CHECKING:
    from rclc.transport import SenderState

FAST_BATCH_ENV = "RCLC_FAST_BATCH"


def batch_enabled() -> bool:
    """Return whether opt-in lockstep cross-sender/cross-request batching is active."""
    return os.environ.get(FAST_BATCH_ENV) == "1"


def _attend_sender_split(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor | None,
    cached: _Cached,
    fold: SupportFold,
    bounds: Sequence[tuple[int, int]],
    scale: float,
    last: bool,
) -> torch.Tensor | None:
    """Run one sender's Q requests against its layer cache via zero-copy Split-KV Triton."""
    from rclc.fast.triton_attn import split_attention_triton

    source = _kv_source(cached, need_values=not last)
    if last:
        fold.add_from_source(query, source, key, bounds, scale)
        return None
    assert value is not None
    output, lse = split_attention_triton(query, source, key, value, scale, bounds)
    fold.add_from_lse(query, source, lse, bounds, scale)
    return output


def _attend_sender_sdpa(
    attention: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor | None,
    cached: _Cached,
    fold: SupportFold,
    memory: int,
    mask: torch.Tensor | None,
    bounds: tuple[tuple[int, int], ...],
    layer_idx: int,
    last: bool,
) -> torch.Tensor | None:
    """Run one sender's Q requests against its layer cache via SDPA + SupportFold."""
    keys = torch.cat((cached.keys, key), dim=-2)
    fold(LayerView(layer_idx, query, keys, memory, bounds, float(attention.scaling)))
    if last:
        return None
    assert value is not None
    values = torch.cat((cached.values, value), dim=-2)
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=mask,
        dropout_p=0.0,
        scale=float(attention.scaling),
        enable_gqa=query.shape[1] != keys.shape[1],
    ).transpose(1, 2)


def _build_inputs(
    backbone: Any,
    memories: Sequence[int],
    requests: Sequence[torch.Tensor],
    bounds: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Build concatenated request embeddings and per-sender-offset RoPE tables."""
    device = backbone.embed_tokens.weight.device
    one_ids = torch.cat([request[0].to(device) for request in requests])
    ids = one_ids.repeat(len(memories))[None]
    pos_parts = [
        torch.arange(mem, mem + end - start, device=device)
        for mem in memories
        for start, end in bounds
    ]
    positions = torch.cat(pos_parts)[None]
    hidden = backbone.embed_tokens(ids)
    return hidden, backbone.rotary_emb(hidden, positions)


def _step_layer(
    layer: Any,
    layer_idx: int,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    memories: Sequence[int],
    per_sender_layers: Sequence[Sequence[_Cached]],
    folds: Sequence[SupportFold],
    masks: Sequence[torch.Tensor | None],
    bounds: tuple[tuple[int, int], ...],
    *,
    split: bool,
    last: bool,
) -> torch.Tensor:
    """Run one decoder layer in lockstep across all S senders and Q requests."""
    from rclc.fast._compiled import compile_enabled, compiled_post_attn, compiled_pre_attn

    attention = layer.self_attn
    use_compiled = compile_enabled(hidden.device)
    if use_compiled:
        query, key, value = compiled_pre_attn(layer, hidden, rotary, need_value=not last)
    else:
        normed = layer.input_layernorm(hidden)
        query, key, value = project_qkv(attention, normed, need_value=not last)
        query, key = _rotate(query, key, *rotary)
    span = bounds[-1][1]
    scale = float(attention.scaling)
    outputs: list[torch.Tensor] = []
    for s_idx, (mem, s_layers, fold, mask) in enumerate(
        zip(memories, per_sender_layers, folds, masks, strict=True)
    ):
        lo, hi = s_idx * span, (s_idx + 1) * span
        q_s = query[:, :, lo:hi]
        k_s = key[:, :, lo:hi]
        v_s = None if value is None else value[:, :, lo:hi]
        if split:
            out = _attend_sender_split(
                q_s, k_s, v_s, s_layers[layer_idx], fold, bounds, scale, last
            )
        else:
            out = _attend_sender_sdpa(
                attention,
                q_s,
                k_s,
                v_s,
                s_layers[layer_idx],
                fold,
                mem,
                mask,
                bounds,
                layer_idx,
                last,
            )
        if out is not None:
            outputs.append(out)
    if last:
        return hidden
    merged = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    if use_compiled:
        return compiled_post_attn(layer, hidden, merged)
    hidden = hidden + attention.o_proj(merged.reshape(*hidden.shape[:-1], -1).contiguous())
    return hidden + apply_mlp(layer.mlp, layer.post_attention_layernorm(hidden))


def _can_multi_compiled(
    backbone: Any,
    device: torch.device,
    memories: Sequence[int],
    per_sender_layers: Sequence[Sequence[_Cached]],
    bounds: Sequence[tuple[int, int]],
) -> tuple[bool, int]:
    """Check whether all senders can share one compiled multi-sender Triton graph."""
    from rclc.fast._compiled import can_compile_layers, compile_enabled
    from rclc.fast.triton_attn import _uniform_segment_length  # pyright: ignore[reportPrivateUsage]

    if not compile_enabled(device):
        return False, 0
    seg_len = _uniform_segment_length(bounds)
    if seg_len is None or len(set(memories)) != 1:
        return False, 0
    if not can_compile_layers(backbone.layers):
        return False, 0
    for s_layers in per_sender_layers:
        if any(callable(getattr(layer, "page_binding", None)) for layer in s_layers):
            return False, 0
    if len(per_sender_layers) > 1:
        ref_k = per_sender_layers[0][0].keys[0]
        ref_v = per_sender_layers[0][0].values[0]
        ref_ks, ref_vs = ref_k.stride(), ref_v.stride()
        for s_layers in per_sender_layers:
            for cached in s_layers:
                if cached.keys[0].stride() != ref_ks or cached.values[0].stride() != ref_vs:
                    return False, 0
    return True, seg_len


def _fold_last_multi(
    q_last: torch.Tensor,
    k_last: torch.Tensor,
    mask: torch.Tensor,
    per_sender_layers: Sequence[Sequence[_Cached]],
    folds: Sequence[SupportFold],
    bounds: tuple[tuple[int, int], ...],
    memory: int,
    seg_len: int,
    heads: int,
    scale: float,
    final: int,
) -> None:
    """Fold the final layer across all S x Q pairs in two multi-sender Triton launches."""
    from rclc.fast._triton_attn_kernel import run_memory_lse_multi
    from rclc.fast.triton_fold import triton_fold_multi_raw
    from rclc.selectors._support import _moment, pool  # pyright: ignore[reportPrivateUsage]

    senders = len(per_sender_layers)
    req_count = len(bounds)
    k_last_ptrs = torch.tensor(
        [s_layers[final].keys[0].data_ptr() for s_layers in per_sender_layers],
        dtype=torch.int64,
        device=q_last.device,
    )
    k0 = per_sender_layers[0][final].keys[0]
    kv_heads = int(k0.shape[0])
    ks4 = (0, int(k0.stride(1)), int(k0.stride(0)), int(k0.stride(2)))
    lse_mem = run_memory_lse_multi(q_last, k_last_ptrs, ks4, kv_heads, memory, senders, scale)
    count = senders * req_count
    groups = heads // kv_heads
    q_b = q_last[0].reshape(kv_heads, groups, count, seg_len, -1).permute(2, 0, 1, 3, 4)
    k_b = k_last[0].reshape(kv_heads, count, seg_len, -1).permute(1, 0, 2, 3)
    q_m = q_b.reshape(count * kv_heads, groups * seg_len, -1)
    k_t = k_b.reshape(count * kv_heads, seg_len, -1).transpose(1, 2)
    logits = (torch.matmul(q_m, k_t) * scale).view(count, heads, seg_len, seg_len).float()
    logits = logits.masked_fill(mask, float("-inf"))
    lse_req = torch.logsumexp(logits, dim=-1).transpose(0, 1).reshape(heads, -1)
    lse_all = torch.logaddexp(lse_mem, lse_req)
    parts = triton_fold_multi_raw(
        q_last, k_last_ptrs, ks4, kv_heads, memory, senders, req_count, seg_len, lse_all, scale
    )
    lv = parts[0].sum(dim=1)
    le = _moment(pool(parts[1] / seg_len)).sum(dim=1)
    lre = parts[2].sum(dim=1) / seg_len
    for s_idx, fold in enumerate(folds):
        lo, hi = s_idx * req_count, (s_idx + 1) * req_count
        fold.add_batch(lv[lo:hi], le[lo:hi], lre[lo:hi], heads, bounds)


def _run_multi_compiled(
    backbone: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    memories: Sequence[int],
    per_sender_layers: Sequence[Sequence[_Cached]],
    folds: Sequence[SupportFold],
    bounds: tuple[tuple[int, int], ...],
    seg_len: int,
) -> None:
    """Execute lockstep S x Q layers via one compiled full-layer graph per layer."""
    from rclc.fast._compiled import (
        compiled_full_layer_dense,
        compiled_full_layer_multi,
        compiled_pre_attn,
    )
    from rclc.fast.triton_attn import _causal_mask  # pyright: ignore[reportPrivateUsage]

    device = hidden.device
    senders = len(memories)
    req_count = len(bounds)
    memory = memories[0]
    final = len(backbone.layers) - 1
    mask = (
        _causal_mask(device, seg_len)
        if seg_len > 1
        else torch.zeros(1, 1, dtype=torch.bool, device=device)
    )
    acc_v = torch.zeros(senders * req_count, memory, dtype=torch.float32, device=device)
    acc_e = torch.zeros_like(acc_v)
    acc_re = torch.zeros_like(acc_v)
    if senders == 1:
        for index in range(final):
            cached = per_sender_layers[0][index]
            hidden, acc_v, acc_e, acc_re = compiled_full_layer_dense(
                backbone.layers[index],
                hidden,
                rotary,
                mask,
                cached.keys,
                cached.values,
                req_count,
                seg_len,
                acc_v,
                acc_e,
                acc_re,
            )
    else:
        k0 = per_sender_layers[0][0].keys[0]
        v0 = per_sender_layers[0][0].values[0]
        kv_heads = int(k0.shape[0])
        k_strides = (int(k0.stride(1)), int(k0.stride(0)), int(k0.stride(2)))
        v_strides = (int(v0.stride(1)), int(v0.stride(0)), int(v0.stride(2)))
        ptr_table = torch.tensor(
            [
                [
                    [s_layers[i].keys[0].data_ptr() for s_layers in per_sender_layers],
                    [s_layers[i].values[0].data_ptr() for s_layers in per_sender_layers],
                ]
                for i in range(final)
            ],
            dtype=torch.int64,
            device=device,
        )
        for index in range(final):
            hidden, acc_v, acc_e, acc_re = compiled_full_layer_multi(
                backbone.layers[index],
                hidden,
                rotary,
                mask,
                ptr_table[index, 0],
                ptr_table[index, 1],
                k_strides,
                v_strides,
                kv_heads,
                memory,
                senders,
                req_count,
                seg_len,
                acc_v,
                acc_e,
                acc_re,
            )
    heads = int(backbone.config.num_attention_heads)
    if final > 0:
        for s_idx, fold in enumerate(folds):
            lo, hi = s_idx * req_count, (s_idx + 1) * req_count
            fold.add_batch(acc_v[lo:hi], acc_e[lo:hi], acc_re[lo:hi], heads, bounds)
    last_layer = backbone.layers[final]
    q_last, k_last, _ = compiled_pre_attn(last_layer, hidden, rotary, need_value=False)
    scale = float(last_layer.self_attn.scaling)
    if senders > 1:
        _fold_last_multi(
            q_last,
            k_last,
            mask,
            per_sender_layers,
            folds,
            bounds,
            memory,
            seg_len,
            heads,
            scale,
            final,
        )
        return
    source = _kv_source(per_sender_layers[0][final], need_values=False)
    folds[0].add_from_source(q_last, source, k_last, bounds, scale)


def cacheback_scores_batch(
    senders: Sequence[SenderState],
    requests: Sequence[torch.Tensor],
    *,
    backend: FoldBackend = "auto",
) -> list[list[torch.Tensor]]:
    """Score every sender against every request in one lockstep pass over shared model weights.

    Returns ``scores[sender_idx][request_idx]`` on the sender device.
    """
    from rclc.selectors.cacheback import check_context, finite, support_score

    if not senders or not requests:
        raise ValueError("cacheback_scores_batch requires at least one sender and request")
    model = senders[0].model
    if not all(sender.model is model for sender in senders):
        raise ValueError("lockstep batching requires all senders to share one model")
    for sender in senders:
        for req in requests:
            check_context(sender, req)
    backbone = get_backbone(model)
    device = backbone.embed_tokens.weight.device
    bounds = segments([int(req.shape[1]) for req in requests])
    parsed = [cached_layers(sender.past_key_values) for sender in senders]
    memories = [mem for mem, _ in parsed]
    per_sender_layers = [layers for _, layers in parsed]
    folds = [SupportFold(backend=backend) for _ in senders]
    split = _use_split_kv(folds[0], device)
    final = len(backbone.layers) - 1
    with torch.inference_mode():
        hidden, rotary = _build_inputs(backbone, memories, requests, bounds)
        ok_multi, seg_len = (
            _can_multi_compiled(backbone, device, memories, per_sender_layers, bounds)
            if split
            else (False, 0)
        )
        if ok_multi:
            _run_multi_compiled(
                backbone, hidden, rotary, memories, per_sender_layers, folds, bounds, seg_len
            )
        else:
            masks = [None if split else segment_mask(mem, bounds, device) for mem in memories]
            for index, layer in enumerate(backbone.layers):
                hidden = _step_layer(
                    layer,
                    index,
                    hidden,
                    rotary,
                    memories,
                    per_sender_layers,
                    folds,
                    masks,
                    bounds,
                    split=split,
                    last=index == final,
                )
        scored = [[support_score(*moments.result()) for moments in fold.requests] for fold in folds]
        finite(torch.cat([item for row in scored for item in row]), "CacheBack")
    return scored


def cacheback_batch(
    senders: Sequence[SenderState],
    requests: Sequence[torch.Tensor],
    budgets: Sequence[Sequence[int]],
    *,
    span_size: int = 16,
    backend: FoldBackend = "auto",
) -> list[list[torch.Tensor]]:
    """Select ``budgets[request_idx][sender_idx]`` for all senders and requests in lockstep.

    Returns ``selected[request_idx][sender_idx]`` as sorted int64 device tensors.
    """
    from rclc.selectors.fixed_spans import selects

    need = [
        any(selects(sender, budgets[q][s], span_size) for q in range(len(requests)))
        for s, sender in enumerate(senders)
    ]
    active_idx = [s for s, flag in enumerate(need) if flag]
    scored_map: dict[int, list[torch.Tensor]] = {}
    if active_idx:
        active_scores = cacheback_scores_batch(
            [senders[s] for s in active_idx], requests, backend=backend
        )
        scored_map = dict(zip(active_idx, active_scores, strict=True))
    results: list[list[torch.Tensor]] = []
    for q_idx in range(len(requests)):
        row: list[torch.Tensor] = []
        for s_idx, sender in enumerate(senders):
            budget = budgets[q_idx][s_idx]
            length = sender.input_embeds.shape[0]
            if selects(sender, budget, span_size):
                scores = scored_map[s_idx][q_idx]
                row.append(
                    select_spans(
                        scores, budget, span_size=span_size, latent_steps=sender.latent_steps
                    )
                )
            else:
                row.append(torch.arange(length, device=sender.input_embeds.device))
        results.append(row)
    return results
