"""Run one or more requests over a read-only dense Qwen3 sender cache without a cache copy.

Each decoder layer repeats the Transformers Qwen3 arithmetic and SDPA call, so query and key
rows match the reference capture. When the Triton fold or Split-KV mode is enabled on CUDA,
memory keys and values are read in place (dense or paged) via Split-K attention with exact
LSE reuse, skipping `torch.cat`, `gather_half` and the fold's first pass.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
import torch.nn.functional as functional

from rclc._cache import cache_kv, get_backbone

if TYPE_CHECKING:
    from rclc.fast.fold import SupportFold
    from rclc.fast.triton_attn import KVSource

SPLIT_KV_ENV = "RCLC_SPLIT_KV"
FUSED_PROJ_ENV = "RCLC_FUSED_PROJ"


@dataclass(frozen=True)
class LayerView:
    """One layer's rotated request queries and the memory-plus-request keys they attend to."""

    index: int
    query: torch.Tensor
    keys: torch.Tensor
    memory: int
    segments: tuple[tuple[int, int], ...]
    scaling: float


LayerFold = Callable[[LayerView], None]


def supports(model: Any) -> bool:
    """Return whether the fast runner reproduces this model's forward: dense Qwen3 only."""
    config = getattr(get_backbone(model), "config", None)
    if getattr(config, "model_type", None) != "qwen3":
        return False
    kinds = getattr(config, "layer_types", None) or ()
    return not any("sliding" in str(kind) or "chunked" in str(kind) for kind in kinds)


def segments(lengths: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return the [start, end) row range of each concatenated request."""
    bounds: list[tuple[int, int]] = []
    start = 0
    for length in lengths:
        bounds.append((start, start + length))
        start += length
    return tuple(bounds)


def segment_mask(memory: int, bounds: Sequence[tuple[int, int]], device: torch.device) -> Any:
    """Allow every memory key and each request's own causal prefix, as SDPA booleans."""
    rows = bounds[-1][1]
    if len(bounds) == 1 and rows == 1:
        return None
    allowed = torch.zeros(rows, memory + rows, dtype=torch.bool, device=device)
    allowed[:, :memory] = True
    for start, end in bounds:
        block = torch.ones(end - start, end - start, dtype=torch.bool, device=device).tril()
        allowed[start:end, memory + start : memory + end] = block
    return allowed[None, None]


def _rotate(query: torch.Tensor, key: torch.Tensor, cos: Any, sin: Any) -> Any:
    from transformers.models.qwen3 import modeling_qwen3

    return cast(Callable[..., Any], vars(modeling_qwen3)["apply_rotary_pos_emb"])(
        query, key, cos, sin
    )


class _Cached(Protocol):
    """One cached layer whose keys and values may be gathered only when read."""

    @property
    def keys(self) -> torch.Tensor:
        """Return ``[1, kv_heads, memory, dim]`` keys."""
        ...

    @property
    def values(self) -> torch.Tensor:
        """Return ``[1, kv_heads, memory, dim]`` values."""
        ...


@dataclass(frozen=True)
class _Pair:
    """An already materialized cached layer."""

    keys: torch.Tensor
    values: torch.Tensor


def cached_layers(past: Any) -> tuple[int, Sequence[_Cached]]:
    """Return the cached length and per-layer views, reading lazy layers one at a time."""
    layers = getattr(past, "layers", None)
    if layers is not None and hasattr(past, "get_seq_length"):
        return int(past.get_seq_length()), cast(Sequence[_Cached], layers)
    pairs = [_Pair(keys, values) for keys, values in cache_kv(past)]
    return (int(pairs[0].keys.shape[-2]) if pairs else 0), pairs


def _kv_source(cached: _Cached, *, need_values: bool) -> KVSource:
    """Build a zero-copy KVSource from a dense layer or a pinned vLLM PagedLayer."""
    from rclc.fast.triton_attn import dense_source, paged_source

    binder = getattr(cached, "page_binding", None)
    if callable(binder):
        pages, index, length = cast(tuple[Any, torch.Tensor, int], binder())
        layout = "legacy" if pages.pages.ndim == 5 else "packed"
        return paged_source(
            pages.pages,
            index,
            length,
            layout=layout,
            kv_heads=pages.kv_heads,
            dim=pages.head_dim,
            need_values=need_values,
        )
    return dense_source(cached.keys, cached.values if need_values else None)


def _use_split_kv(fold: LayerFold, device: torch.device) -> bool:
    """Enable zero-copy Split-KV + LSE reuse when Triton fold runs on CUDA or via opt-in."""
    from rclc.fast.fold import SupportFold, resolve_backend

    if not isinstance(fold, SupportFold):
        return False
    flag = os.environ.get(SPLIT_KV_ENV)
    if flag == "0":
        return False
    if resolve_backend(fold.backend) != "triton":
        return False
    return device.type == "cuda" or flag == "1"


def project_qkv(
    attention: Any, normed: torch.Tensor, *, need_value: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Project Q, K and optional V, reusing vLLM's fused QKV matrix when opted in."""
    shape = (*normed.shape[:-1], -1, attention.head_dim)
    fused = getattr(attention, "_rclc_qkv_weight", None)
    if fused is not None and os.environ.get(FUSED_PROJ_ENV) == "1" and need_value:
        q_dim = int(attention.q_proj.weight.shape[0])
        kv_dim = int(attention.k_proj.weight.shape[0])
        qkv = functional.linear(normed, cast(torch.Tensor, fused))
        q_raw, k_raw, v_raw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        query = cast(torch.Tensor, attention.q_norm(q_raw.view(shape)).transpose(1, 2))
        key = cast(torch.Tensor, attention.k_norm(k_raw.view(shape)).transpose(1, 2))
        return query, key, v_raw.view(shape).transpose(1, 2)
    query = attention.q_norm(attention.q_proj(normed).view(shape)).transpose(1, 2)
    key = attention.k_norm(attention.k_proj(normed).view(shape)).transpose(1, 2)
    value = attention.v_proj(normed).view(shape).transpose(1, 2) if need_value else None
    return query, key, value


def apply_mlp(mlp: Any, normed: torch.Tensor) -> torch.Tensor:
    """Apply the Qwen3 SwiGLU MLP, reusing vLLM's fused gate-up matrix when opted in."""
    fused = getattr(mlp, "_rclc_gate_up_weight", None)
    if fused is not None and os.environ.get(FUSED_PROJ_ENV) == "1":
        gate, up = functional.linear(normed, fused).chunk(2, dim=-1)
        return cast(torch.Tensor, mlp.down_proj(mlp.act_fn(gate) * up))
    return cast(torch.Tensor, mlp(normed))


def _layer_split(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    cached: _Cached,
    fold: SupportFold,
    bounds: Sequence[tuple[int, int]],
    last: bool,
) -> torch.Tensor:
    """Run one layer with zero-copy Split-KV Triton attention and LSE-driven fold."""
    from rclc.fast._compiled import compile_enabled, compiled_post_attn, compiled_pre_attn
    from rclc.fast.triton_attn import split_attention_triton

    attention = layer.self_attn
    use_compiled = compile_enabled(hidden.device)
    if use_compiled:
        query, key, value = compiled_pre_attn(layer, hidden, rotary, need_value=not last)
    else:
        normed = layer.input_layernorm(hidden)
        query, key, value = project_qkv(attention, normed, need_value=not last)
        query, key = _rotate(query, key, *rotary)
    source = _kv_source(cached, need_values=not last)
    scale = float(attention.scaling)
    if last:
        fold.add_from_source(query, source, key, bounds, scale)
        return hidden
    assert value is not None
    output, lse = split_attention_triton(query, source, key, value, scale, bounds)
    fold.add_from_lse(query, source, lse, bounds, scale)
    if use_compiled:
        return compiled_post_attn(layer, hidden, output)
    hidden = hidden + attention.o_proj(output.reshape(*hidden.shape[:-1], -1).contiguous())
    return hidden + apply_mlp(layer.mlp, layer.post_attention_layernorm(hidden))


def _layer(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None,
    cached: _Cached,
    fold: Callable[[torch.Tensor, torch.Tensor, float], None],
    last: bool,
) -> torch.Tensor:
    """Apply one Qwen3 decoder layer to request rows, folding its query and keys aside."""
    attention = layer.self_attn
    normed = layer.input_layernorm(hidden)
    query, key, value = project_qkv(attention, normed, need_value=not last)
    query, key = _rotate(query, key, *rotary)
    keys = torch.cat((cached.keys, key), dim=-2)
    fold(query, keys, float(attention.scaling))
    if last:
        return hidden
    assert value is not None
    values = torch.cat((cached.values, value), dim=-2)
    output = functional.scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=mask,
        dropout_p=0.0,
        scale=float(attention.scaling),
        enable_gqa=query.shape[1] != keys.shape[1],
    ).transpose(1, 2)
    hidden = hidden + attention.o_proj(output.reshape(*normed.shape[:-1], -1).contiguous())
    return hidden + apply_mlp(layer.mlp, layer.post_attention_layernorm(hidden))


def _dense_uniform_compiled(
    backbone: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    layers: Sequence[_Cached],
    fold: SupportFold,
    bounds: Sequence[tuple[int, int]],
    memory: int,
) -> bool:
    """Run all layers via fused full-layer Inductor graph when dense and uniform."""
    from rclc.fast._compiled import (
        can_compile_layers,
        compile_enabled,
        compiled_full_layer_dense,
        compiled_pre_attn,
    )
    from rclc.fast.triton_attn import (
        _causal_mask,  # pyright: ignore[reportPrivateUsage]
        _uniform_segment_length,  # pyright: ignore[reportPrivateUsage]
    )

    if not compile_enabled(hidden.device):
        return False
    seg_len = _uniform_segment_length(bounds)
    if seg_len is None or any(callable(getattr(layer, "page_binding", None)) for layer in layers):
        return False
    if not can_compile_layers(backbone.layers):
        return False
    req_count = len(bounds)
    mask = (
        _causal_mask(hidden.device, seg_len)
        if seg_len > 1
        else torch.zeros(1, 1, dtype=torch.bool, device=hidden.device)
    )
    acc_v = torch.zeros(req_count, memory, dtype=torch.float32, device=hidden.device)
    acc_e = torch.zeros_like(acc_v)
    acc_re = torch.zeros_like(acc_v)
    final = len(backbone.layers) - 1
    for index in range(final):
        layer = backbone.layers[index]
        cached = layers[index]
        hidden, acc_v, acc_e, acc_re = compiled_full_layer_dense(
            layer,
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
    heads = int(backbone.config.num_attention_heads)
    if final > 0:
        fold.add_batch(acc_v, acc_e, acc_re, heads, bounds)
    last_layer = backbone.layers[final]
    q_last, k_last, _ = compiled_pre_attn(last_layer, hidden, rotary, need_value=False)
    source = _kv_source(layers[final], need_values=False)
    fold.add_from_source(q_last, source, k_last, bounds, float(last_layer.self_attn.scaling))
    return True


def run_requests(model: Any, past: Any, requests: Sequence[torch.Tensor], fold: LayerFold) -> None:
    """Forward ``[1, tokens]`` requests after the whole sender cache, never writing to it."""
    backbone = get_backbone(model)
    memory, layers = cached_layers(past)
    if not requests or len(layers) != len(backbone.layers) or memory < 1:
        raise ValueError("fast capture needs requests and one cached layer per decoder layer")
    device = backbone.embed_tokens.weight.device
    bounds = segments([int(request.shape[1]) for request in requests])
    ids = torch.cat([request[0].to(device) for request in requests])[None]
    positions = torch.cat(
        [torch.arange(memory, memory + end - start, device=device) for start, end in bounds]
    )[None]
    hidden = backbone.embed_tokens(ids)
    rotary = backbone.rotary_emb(hidden, positions)
    split = _use_split_kv(fold, device)
    if split and _dense_uniform_compiled(
        backbone, hidden, rotary, layers, cast("SupportFold", fold), bounds, memory
    ):
        return
    mask = None if split else segment_mask(memory, bounds, device)
    final = len(backbone.layers) - 1
    for index, layer in enumerate(backbone.layers):
        if split:
            hidden = _layer_split(
                layer,
                hidden,
                rotary,
                layers[index],
                cast("SupportFold", fold),
                bounds,
                index == final,
            )
            continue

        def view(query: torch.Tensor, keys: torch.Tensor, scale: float, index: int = index) -> None:
            fold(LayerView(index, query, keys, memory, bounds, scale))

        hidden = _layer(layer, hidden, rotary, mask, layers[index], view, index == final)
