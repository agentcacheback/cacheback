"""Experimental lock-free latent rollout over a read-only dense Qwen3 sender cache.

Each layer repeats the Transformers Qwen3 arithmetic and SDPA call against one preallocated
K/V buffer per layer. With ``static=True`` on CUDA, the one-token decode step is captured into
a CUDA Graph over a fixed buffer with one masked scratch slot, collapsing ~360 launches per
step into a single graph replay.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as functional

from rclc._cache import cache_kv, get_backbone
from rclc.fast.runner import apply_mlp, project_qkv, supports

if TYPE_CHECKING:
    from rclc.transport import SenderState

Think = Callable[[torch.Tensor, int], tuple[torch.Tensor, bool]]
CUDA_GRAPH_ENV = "RCLC_CUDA_GRAPHS"


def usable(state: SenderState) -> bool:
    """Return whether the static rollout reproduces this forward: dense Qwen3 SDPA, cache layers."""
    from transformers import Cache

    from rclc.selectors._capture import attention_implementation

    past = state.past_key_values
    layers = getattr(past, "layers", None)
    implementation = attention_implementation(state.model.config)
    if not supports(state.model) or implementation != "sdpa" or layers is None:
        return False
    if not isinstance(past, Cache):
        return False
    backbone = get_backbone(state.model)
    return len(cast(list[object], layers)) == len(backbone.layers) and all(
        isinstance(getattr(layer, "keys", None), torch.Tensor) for layer in layers
    )


def _rotate(query: torch.Tensor, key: torch.Tensor, cos: Any, sin: Any) -> Any:
    from transformers.models.qwen3 import modeling_qwen3

    return cast(Callable[..., Any], vars(modeling_qwen3)["apply_rotary_pos_emb"])(
        query, key, cos, sin
    )


class StaticRollout:
    """Per-layer ``[sender | extra]`` K/V buffers and a forward that writes rows in place."""

    def __init__(self, state: SenderState, extra: int) -> None:
        """Copy the sender cache once into buffers with ``extra`` zeroed rows after it."""
        self.backbone = get_backbone(state.model)
        self.length = int(state.input_embeds.shape[0])
        capacity = self.length + extra
        self.kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for pair in cache_kv(state.past_key_values):
            buffers: list[torch.Tensor] = []
            for tensor in pair:
                buffer = tensor.new_zeros((*tensor.shape[:2], capacity, tensor.shape[-1]))
                buffer[:, :, : self.length].copy_(tensor)
                buffers.append(buffer)
            self.kv.append((buffers[0], buffers[1]))
        self.slots = torch.arange(capacity, device=state.input_embeds.device)

    def forward(
        self, rows: torch.Tensor, positions: torch.Tensor, live: int | None = None
    ) -> torch.Tensor:
        """Write ``[1, R, hidden]`` rows at ``positions``; return their final hidden rows.

        With ``live=None`` attention spans the whole buffer under a mask, so shapes are static.
        With ``live`` it reads the exact live prefix, which matches Transformers bit for bit.
        """
        width = self.slots.shape[0] if live is None else live
        mask = None
        if live is None or rows.shape[1] > 1:
            mask = (self.slots[None, :width] <= positions[:, None])[None, None]
        rotary = self.backbone.rotary_emb(rows, positions[None])
        hidden = rows
        for layer, (keys, values) in zip(self.backbone.layers, self.kv, strict=True):
            view = (keys[:, :, :width], values[:, :, :width])
            hidden = _layer(layer, hidden, rotary, mask, keys, values, view, positions)
        return cast(torch.Tensor, self.backbone.norm(hidden))

    def restore(self, past: Any, slot: int) -> None:
        """Copy one original sender cache row back over its recomputed value."""
        for (keys, values), (key, value) in zip(self.kv, cache_kv(past), strict=True):
            keys[:, :, slot].copy_(key[:, :, slot])
            values[:, :, slot].copy_(value[:, :, slot])

    def cache(self, template: Any, total: int) -> Any:
        """Wrap the first ``total`` buffer rows in a shallow copy of the sender's cache object."""
        result = copy.copy(template)
        layers: list[Any] = []
        for layer, (keys, values) in zip(template.layers, self.kv, strict=True):
            clone = copy.copy(layer)
            full = keys.shape[-2] == total
            clone.keys = keys if full else keys[:, :, :total].contiguous()
            clone.values = values if full else values[:, :, :total].contiguous()
            layers.append(clone)
        result.layers = layers
        return result


def _layer(
    layer: Any,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None,
    keys: torch.Tensor,
    values: torch.Tensor,
    view: tuple[torch.Tensor, torch.Tensor],
    positions: torch.Tensor,
) -> torch.Tensor:
    """Apply one Qwen3 decoder layer, writing new K/V rows into the buffers it then views."""
    attention = layer.self_attn
    normed = layer.input_layernorm(hidden)
    query, key, value = project_qkv(attention, normed, need_value=True)
    assert value is not None
    query, key = _rotate(query, key, *rotary)
    keys.index_copy_(2, positions, key)
    values.index_copy_(2, positions, value)
    output = functional.scaled_dot_product_attention(
        query,
        view[0],
        view[1],
        attn_mask=mask,
        dropout_p=0.0,
        scale=float(attention.scaling),
        enable_gqa=query.shape[1] != view[0].shape[1],
    ).transpose(1, 2)
    hidden = hidden + attention.o_proj(output.reshape(*normed.shape[:-1], -1).contiguous())
    return hidden + apply_mlp(layer.mlp, layer.post_attention_layernorm(hidden))


def _span(start: int, count: int, device: torch.device) -> torch.Tensor:
    """Return the dense slot indices ``[start, start + count)``."""
    return torch.arange(start, start + count, device=device)


class _StepGraph:
    """Captured CUDA Graph for static one-token decode steps over preallocated KV buffers."""

    def __init__(self, buffers: StaticRollout, sample: torch.Tensor, scratch_slot: int) -> None:
        self.row_buf = sample.detach().clone()
        self.pos_buf = torch.tensor([scratch_slot], dtype=torch.long, device=sample.device)
        stream = torch.cuda.Stream(device=sample.device)
        stream.wait_stream(torch.cuda.current_stream(sample.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                buffers.forward(self.row_buf, self.pos_buf, None)
        torch.cuda.current_stream(sample.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out_buf = buffers.forward(self.row_buf, self.pos_buf, None)

    def run(self, row: torch.Tensor, pos: int) -> torch.Tensor:
        """Copy inputs into static buffers, replay the graph and return the hidden row."""
        self.row_buf.copy_(row)
        self.pos_buf.fill_(pos)
        self.graph.replay()
        return self.out_buf


def _use_cuda_graph(device: torch.device, static: bool, steps: int) -> bool:
    """Capture a CUDA Graph for static CUDA rollouts of multiple steps unless disabled."""
    if device.type != "cuda" or not static or steps < 2:
        return False
    return os.environ.get(CUDA_GRAPH_ENV) != "0"


def rollout(
    state: SenderState, ids: torch.Tensor | None, steps: int, think: Think, static: bool = False
) -> tuple[torch.Tensor, Any]:
    """Match the reference rollout bit for bit, or within roundoff with static attention shapes."""

    def live(end: int) -> int | None:
        return None if static else end

    length = int(state.input_embeds.shape[0])
    request = 0 if ids is None else int(ids.shape[1])
    device = state.input_embeds.device
    graphed = _use_cuda_graph(device, static, steps)
    extra = request + steps + (1 if graphed else 0)
    buffers = StaticRollout(state, extra)
    if ids is None:
        seed = buffers.forward(
            state.input_embeds[-1:][None], _span(length - 1, 1, device), live(length)
        )
        buffers.restore(state.past_key_values, length - 1)
    else:
        embedded = state.model.get_input_embeddings()(ids)
        seed = buffers.forward(embedded, _span(length, request, device), live(length + request))
    hidden = seed[:, -1:]
    position = length + request
    step_graph = _StepGraph(buffers, hidden, length + extra - 1) if graphed else None
    rows: list[torch.Tensor] = []
    for index in range(steps):
        row, halt = think(hidden, index)
        rows.append(row)
        final = halt or index + 1 == steps
        if ids is None or not final:
            if step_graph is not None:
                hidden = step_graph.run(row, position + index)
            else:
                slot = _span(position + index, 1, device)
                hidden = buffers.forward(row, slot, live(position + index + 1))
        if final:
            break
    added = torch.cat(rows, dim=1)
    total = length + added.shape[1]
    if ids is not None:
        buffers.forward(added, _span(length, added.shape[1], device), live(total))
    return added, buffers.cache(state.past_key_values, total)
