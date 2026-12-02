"""Fused Qwen3 layer blocks compiled with Inductor to eliminate per-op CPU and HBM overhead.

Enabled via ``RCLC_COMPILE=1`` (part of ``turbo`` mode on CUDA). Wraps the Split-KV Triton
memory-attention and LSE-fold kernels as custom ops so one dynamic Inductor graph fuses
RMSNorm, Q/K/V, RoPE, causal self-attention, online LSE merge, support-fold reduction,
O-proj and SwiGLU MLP across every layer and every ``S x Q`` sender-request pair.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as functional

from rclc.selectors._support import _moment, pool  # pyright: ignore[reportPrivateUsage]

COMPILE_ENV = "RCLC_COMPILE"
_COMPILED: dict[str, Any] = {}
_ops_registered = False


def compile_enabled(device: torch.device) -> bool:
    """Return whether Inductor layer compilation is enabled for this device."""
    return device.type == "cuda" and os.environ.get(COMPILE_ENV) == "1"


def _ensure_custom_ops() -> None:
    """Register Triton attention and fold kernels as torch custom ops once."""
    global _ops_registered
    if _ops_registered:
        return
    custom_op = cast(Any, torch.library).custom_op

    @custom_op("rclc::mem_attn_dense", mutates_args=())
    def _mem_attn_dense(
        q: torch.Tensor, mk: torch.Tensor, mv: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rclc.fast._triton_attn_kernel import run_memory_attention
        from rclc.fast.triton_attn import dense_source

        return run_memory_attention(q, dense_source(mk, mv), scale)

    def _mem_attn_dense_fake(
        q: torch.Tensor, mk: torch.Tensor, mv: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del mk, mv, scale
        h, r, d = q.shape[1], q.shape[2], q.shape[3]
        return q.new_empty(h, r, d, dtype=torch.float32), q.new_empty(h, r, dtype=torch.float32)

    _mem_attn_dense.register_fake(_mem_attn_dense_fake)

    @custom_op("rclc::mem_attn_multi", mutates_args=())
    def _mem_attn_multi(
        q: torch.Tensor,
        k_ptrs: torch.Tensor,
        v_ptrs: torch.Tensor,
        k_s1: int,
        k_s0: int,
        k_s2: int,
        v_s1: int,
        v_s0: int,
        v_s2: int,
        kv_heads: int,
        memory: int,
        senders: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rclc.fast._triton_attn_kernel import run_memory_attention_multi

        return run_memory_attention_multi(
            q,
            k_ptrs,
            v_ptrs,
            (0, k_s1, k_s0, k_s2),
            (0, v_s1, v_s0, v_s2),
            kv_heads,
            memory,
            senders,
            scale,
        )

    def _mem_attn_multi_fake(
        q: torch.Tensor,
        k_ptrs: torch.Tensor,
        v_ptrs: torch.Tensor,
        k_s1: int,
        k_s0: int,
        k_s2: int,
        v_s1: int,
        v_s0: int,
        v_s2: int,
        kv_heads: int,
        memory: int,
        senders: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del k_ptrs, v_ptrs, k_s1, k_s0, k_s2, v_s1, v_s0, v_s2, kv_heads, memory, senders, scale
        h, r, d = q.shape[1], q.shape[2], q.shape[3]
        return q.new_empty(h, r, d, dtype=torch.float32), q.new_empty(h, r, dtype=torch.float32)

    _mem_attn_multi.register_fake(_mem_attn_multi_fake)

    @custom_op("rclc::fold_lse_dense", mutates_args=())
    def _fold_lse_dense(
        q: torch.Tensor,
        mk: torch.Tensor,
        lse: torch.Tensor,
        req_count: int,
        req_rows: int,
        scale: float,
    ) -> torch.Tensor:
        from rclc.fast.triton_fold import triton_fold_dense_raw

        return triton_fold_dense_raw(q, mk, lse, req_count, req_rows, scale)

    def _fold_lse_dense_fake(
        q: torch.Tensor,
        mk: torch.Tensor,
        lse: torch.Tensor,
        req_count: int,
        req_rows: int,
        scale: float,
    ) -> torch.Tensor:
        del lse, req_rows, scale
        return q.new_empty(3, req_count, mk.shape[1], mk.shape[2], dtype=torch.float32)

    _fold_lse_dense.register_fake(_fold_lse_dense_fake)

    @custom_op("rclc::fold_lse_multi", mutates_args=())
    def _fold_lse_multi(
        q: torch.Tensor,
        k_ptrs: torch.Tensor,
        k_s1: int,
        k_s0: int,
        k_s2: int,
        kv_heads: int,
        memory: int,
        senders: int,
        req_count: int,
        req_rows: int,
        lse: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        from rclc.fast.triton_fold import triton_fold_multi_raw

        return triton_fold_multi_raw(
            q,
            k_ptrs,
            (0, k_s1, k_s0, k_s2),
            kv_heads,
            memory,
            senders,
            req_count,
            req_rows,
            lse,
            scale,
        )

    def _fold_lse_multi_fake(
        q: torch.Tensor,
        k_ptrs: torch.Tensor,
        k_s1: int,
        k_s0: int,
        k_s2: int,
        kv_heads: int,
        memory: int,
        senders: int,
        req_count: int,
        req_rows: int,
        lse: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        del k_ptrs, k_s1, k_s0, k_s2, req_rows, lse, scale
        return q.new_empty(3, senders * req_count, kv_heads, memory, dtype=torch.float32)

    _fold_lse_multi.register_fake(_fold_lse_multi_fake)
    _ops_registered = True


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    f = x.float()
    return weight * (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _pre_attn_impl(
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ln_w: torch.Tensor,
    ln_eps: float,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    qn_eps: float,
    kn_eps: float,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normed = _rms_norm(hidden, ln_w, ln_eps)
    shape = (*normed.shape[:-1], -1, head_dim)
    q = _rms_norm(functional.linear(normed, q_w).view(shape), qn_w, qn_eps).transpose(1, 2)
    k = _rms_norm(functional.linear(normed, k_w).view(shape), kn_w, kn_eps).transpose(1, 2)
    v = functional.linear(normed, v_w).view(shape).transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    q_rot = (q * c) + (_rotate_half(q) * s)
    k_rot = (k * c) + (_rotate_half(k) * s)
    return q_rot, k_rot, v


def _pre_attn_last_impl(
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ln_w: torch.Tensor,
    ln_eps: float,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    qn_eps: float,
    kn_eps: float,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    normed = _rms_norm(hidden, ln_w, ln_eps)
    shape = (*normed.shape[:-1], -1, head_dim)
    q = _rms_norm(functional.linear(normed, q_w).view(shape), qn_w, qn_eps).transpose(1, 2)
    k = _rms_norm(functional.linear(normed, k_w).view(shape), kn_w, kn_eps).transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _post_attn_impl(
    hidden: torch.Tensor,
    attn_out: torch.Tensor,
    o_w: torch.Tensor,
    ln_w: torch.Tensor,
    ln_eps: float,
    g_w: torch.Tensor,
    u_w: torch.Tensor,
    d_w: torch.Tensor,
) -> torch.Tensor:
    flat = attn_out.reshape(*hidden.shape[:-1], -1)
    h = hidden + functional.linear(flat, o_w)
    normed = _rms_norm(h, ln_w, ln_eps)
    mlp = functional.linear(
        functional.silu(functional.linear(normed, g_w)) * functional.linear(normed, u_w), d_w
    )
    return h + mlp


def _self_attn_merge(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o_mem: torch.Tensor,
    lse_mem: torch.Tensor,
    mask: torch.Tensor,
    count: int,
    seg_len: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, total_rows, dim = q.shape[1], q.shape[2], q.shape[3]
    kv_heads = k.shape[1]
    groups = heads // kv_heads
    q_b = q[0].reshape(kv_heads, groups, count, seg_len, dim).permute(2, 0, 1, 3, 4)
    k_b = k[0].reshape(kv_heads, count, seg_len, dim).permute(1, 0, 2, 3)
    v_b = v[0].reshape(kv_heads, count, seg_len, dim).permute(1, 0, 2, 3)
    q_m = q_b.reshape(count * kv_heads, groups * seg_len, dim)
    k_t = k_b.reshape(count * kv_heads, seg_len, dim).transpose(1, 2)
    logits = (torch.matmul(q_m, k_t) * scale).view(count, heads, seg_len, seg_len).float()
    logits = logits.masked_fill(mask, float("-inf"))
    lse_b = torch.logsumexp(logits, dim=-1)
    probs = torch.exp(logits - lse_b.unsqueeze(-1)).to(v.dtype)
    p_m = probs.reshape(count * kv_heads, groups * seg_len, seg_len)
    v_m = v_b.reshape(count * kv_heads, seg_len, dim)
    out_b = torch.matmul(p_m, v_m).float().view(count, heads, seg_len, dim)
    o_req = out_b.transpose(0, 1).reshape(heads, total_rows, dim)
    lse_req = lse_b.transpose(0, 1).reshape(heads, total_rows)
    lse = torch.logaddexp(lse_mem, lse_req)
    w_mem = torch.exp(lse_mem - lse).unsqueeze(-1)
    w_req = torch.exp(lse_req - lse).unsqueeze(-1)
    out = (w_mem * o_mem + w_req * o_req).to(q.dtype).transpose(0, 1).unsqueeze(0)
    return out, lse


def _fold_reduce_add(
    parts: torch.Tensor,
    seg_len: int,
    acc_v: torch.Tensor,
    acc_e: torch.Tensor,
    acc_re: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v_p = parts[0].sum(dim=1)
    e_p = _moment(pool(parts[1] / seg_len)).sum(dim=1)
    re_p = parts[2].sum(dim=1) / seg_len
    return acc_v + v_p, acc_e + e_p, acc_re + re_p


def _full_layer_dense_impl(
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor,
    mk: torch.Tensor,
    mv: torch.Tensor,
    ln_w: torch.Tensor,
    ln_eps: float,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    qn_eps: float,
    kn_eps: float,
    o_w: torch.Tensor,
    pln_w: torch.Tensor,
    pln_eps: float,
    g_w: torch.Tensor,
    u_w: torch.Tensor,
    d_w: torch.Tensor,
    head_dim: int,
    scale: float,
    req_count: int,
    seg_len: int,
    acc_v: torch.Tensor,
    acc_e: torch.Tensor,
    acc_re: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _pre_attn_impl(
        hidden, cos, sin, ln_w, ln_eps, q_w, k_w, v_w, qn_w, kn_w, qn_eps, kn_eps, head_dim
    )
    ops = cast(Any, torch.ops).rclc
    o_mem, lse_mem = ops.mem_attn_dense(q, mk, mv, scale)
    out, lse = _self_attn_merge(q, k, v, o_mem, lse_mem, mask, req_count, seg_len, scale)
    parts = ops.fold_lse_dense(q, mk, lse, req_count, seg_len, scale)
    next_v, next_e, next_re = _fold_reduce_add(parts, seg_len, acc_v, acc_e, acc_re)
    next_h = _post_attn_impl(hidden, out, o_w, pln_w, pln_eps, g_w, u_w, d_w)
    return next_h, next_v, next_e, next_re


def _full_layer_multi_impl(
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    k_s1: int,
    k_s0: int,
    k_s2: int,
    v_s1: int,
    v_s0: int,
    v_s2: int,
    kv_heads: int,
    memory: int,
    senders: int,
    ln_w: torch.Tensor,
    ln_eps: float,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    qn_eps: float,
    kn_eps: float,
    o_w: torch.Tensor,
    pln_w: torch.Tensor,
    pln_eps: float,
    g_w: torch.Tensor,
    u_w: torch.Tensor,
    d_w: torch.Tensor,
    head_dim: int,
    scale: float,
    req_count: int,
    seg_len: int,
    acc_v: torch.Tensor,
    acc_e: torch.Tensor,
    acc_re: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _pre_attn_impl(
        hidden, cos, sin, ln_w, ln_eps, q_w, k_w, v_w, qn_w, kn_w, qn_eps, kn_eps, head_dim
    )
    ops = cast(Any, torch.ops).rclc
    o_mem, lse_mem = ops.mem_attn_multi(
        q, k_ptrs, v_ptrs, k_s1, k_s0, k_s2, v_s1, v_s0, v_s2, kv_heads, memory, senders, scale
    )
    out, lse = _self_attn_merge(q, k, v, o_mem, lse_mem, mask, senders * req_count, seg_len, scale)
    parts = ops.fold_lse_multi(
        q, k_ptrs, k_s1, k_s0, k_s2, kv_heads, memory, senders, req_count, seg_len, lse, scale
    )
    next_v, next_e, next_re = _fold_reduce_add(parts, seg_len, acc_v, acc_e, acc_re)
    next_h = _post_attn_impl(hidden, out, o_w, pln_w, pln_eps, g_w, u_w, d_w)
    return next_h, next_v, next_e, next_re


def _get(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    compiled = _COMPILED.get(name)
    if compiled is None:
        _ensure_custom_ops()
        compiled = torch.compile(fn, dynamic=True)
        _COMPILED[name] = compiled
    return cast(Callable[..., Any], compiled)


def has_no_bias(layer: Any) -> bool:
    """Return whether all linear projections in a Qwen3 decoder layer have no bias."""
    attn, mlp = layer.self_attn, layer.mlp
    return all(
        getattr(mod, "bias", None) is None
        for mod in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        )
    )


def can_compile_layers(layers: Sequence[Any]) -> bool:
    """Return whether every decoder layer is bias-free and eligible for full-layer compile."""
    return all(has_no_bias(layer) for layer in layers)


def _layer_weights(layer: Any) -> tuple[Any, ...]:
    attn, mlp = layer.self_attn, layer.mlp
    ln, pln = layer.input_layernorm, layer.post_attention_layernorm
    return (
        ln.weight,
        float(ln.variance_epsilon),
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.v_proj.weight,
        attn.q_norm.weight,
        attn.k_norm.weight,
        float(attn.q_norm.variance_epsilon),
        float(attn.k_norm.variance_epsilon),
        attn.o_proj.weight,
        pln.weight,
        float(pln.variance_epsilon),
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        int(attn.head_dim),
        float(attn.scaling),
    )


def compiled_full_layer_dense(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    mem_k: torch.Tensor,
    mem_v: torch.Tensor,
    req_count: int,
    seg_len: int,
    acc_v: torch.Tensor,
    acc_e: torch.Tensor,
    acc_re: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one complete dense Qwen3 layer + Split-KV Triton attention + LSE fold in one graph."""
    cos, sin = rotary
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _get("full_dense", _full_layer_dense_impl)(
            hidden,
            cos,
            sin,
            mask,
            mem_k,
            mem_v,
            *_layer_weights(layer),
            req_count,
            seg_len,
            acc_v,
            acc_e,
            acc_re,
        ),
    )


def compiled_full_layer_multi(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    k_strides: tuple[int, int, int],
    v_strides: tuple[int, int, int],
    kv_heads: int,
    memory: int,
    senders: int,
    req_count: int,
    seg_len: int,
    acc_v: torch.Tensor,
    acc_e: torch.Tensor,
    acc_re: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one complete lockstep multi-sender Qwen3 layer + attention + fold in one graph."""
    cos, sin = rotary
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _get("full_multi", _full_layer_multi_impl)(
            hidden,
            cos,
            sin,
            mask,
            k_ptrs,
            v_ptrs,
            *k_strides,
            *v_strides,
            kv_heads,
            memory,
            senders,
            *_layer_weights(layer),
            req_count,
            seg_len,
            acc_v,
            acc_e,
            acc_re,
        ),
    )


def compiled_pre_attn(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    *,
    need_value: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused input RMSNorm + Q/K/V projections + Q/K norms + RoPE."""
    if not has_no_bias(layer):
        raise RuntimeError("compiled_pre_attn requires bias-free Qwen3 projections")
    attn = layer.self_attn
    ln = layer.input_layernorm
    cos, sin = rotary
    if need_value:
        q, k, v = _get("pre", _pre_attn_impl)(
            hidden,
            cos,
            sin,
            ln.weight,
            float(ln.variance_epsilon),
            attn.q_proj.weight,
            attn.k_proj.weight,
            attn.v_proj.weight,
            attn.q_norm.weight,
            attn.k_norm.weight,
            float(attn.q_norm.variance_epsilon),
            float(attn.k_norm.variance_epsilon),
            int(attn.head_dim),
        )
        return cast(torch.Tensor, q), cast(torch.Tensor, k), cast(torch.Tensor, v)
    q, k = _get("pre_last", _pre_attn_last_impl)(
        hidden,
        cos,
        sin,
        ln.weight,
        float(ln.variance_epsilon),
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.q_norm.weight,
        attn.k_norm.weight,
        float(attn.q_norm.variance_epsilon),
        float(attn.k_norm.variance_epsilon),
        int(attn.head_dim),
    )
    return cast(torch.Tensor, q), cast(torch.Tensor, k), None


def compiled_post_attn(layer: Any, hidden: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
    """Run fused O-proj + residual + post-attention RMSNorm + SwiGLU MLP + residual."""
    attn, mlp, ln = layer.self_attn, layer.mlp, layer.post_attention_layernorm
    return cast(
        torch.Tensor,
        _get("post", _post_attn_impl)(
            hidden,
            attn_out,
            attn.o_proj.weight,
            ln.weight,
            float(ln.variance_epsilon),
            mlp.gate_proj.weight,
            mlp.up_proj.weight,
            mlp.down_proj.weight,
        ),
    )
