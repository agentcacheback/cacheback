"""Per-request support statistics folded layer by layer, in the reference arithmetic.

The torch backend matches `_support._SupportFold` without expanding grouped keys. Other
backends implement `fold_layer` with the same contract and are checked against this one.
The Triton backend is opt-in via `RCLC_FOLD_BACKEND=triton`; "auto" resolves to torch.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from rclc.fast.runner import LayerView
from rclc.selectors._support import ROW_CHUNK, _moment, pool  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from rclc.fast.triton_attn import KVSource


@dataclass
class Moments:
    """One request's accumulated votes, pooled energy and pooled row energy."""

    rows: int
    votes: torch.Tensor | None = None
    energy: torch.Tensor | None = None
    row_energy: torch.Tensor | None = None
    heads: int = 1

    def add(self, votes: torch.Tensor, energy: torch.Tensor, row_energy: torch.Tensor) -> None:
        """Accumulate one layer's summed statistics."""
        self.votes = votes if self.votes is None else self.votes + votes
        self.energy = energy if self.energy is None else self.energy + energy
        self.row_energy = row_energy if self.row_energy is None else self.row_energy + row_energy

    def result(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return mean votes, energy and row energy as the reference reports them."""
        if self.votes is None or self.energy is None or self.row_energy is None:
            raise RuntimeError("support capture scored no layer")
        return self.votes / (self.heads * self.rows), self.energy, self.row_energy


def _segment_keys(view: LayerView, start: int, end: int) -> torch.Tensor:
    """Return the memory keys followed by one request's own keys, copying only when batched."""
    keys, memory = view.keys, view.memory
    if len(view.segments) == 1:
        return keys
    return torch.cat((keys[..., :memory, :], keys[..., memory + start : memory + end, :]), dim=-2)


def fold_layer(
    query: torch.Tensor, keys: torch.Tensor, memory: int, scaling: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one layer's summed votes, energy and per-row energy for ``[1, H, rows, D]``."""
    heads, rows, kv_heads = int(query.shape[1]), int(query.shape[2]), int(keys.shape[1])
    groups = heads // kv_heads
    grouped_query = query[0].reshape(kv_heads, groups * rows, -1)
    key_t = keys[0].transpose(1, 2)
    future = torch.ones(rows, rows, dtype=torch.bool, device=query.device).triu(1)
    votes = rowsum = row_energy = None
    for start in range(0, rows, ROW_CHUNK):
        end = min(start + ROW_CHUNK, rows)
        chunk = grouped_query.view(kv_heads, groups, rows, -1)[:, :, start:end]
        logits = torch.matmul(chunk.reshape(kv_heads, -1, chunk.shape[-1]), key_t) * scaling
        logits = logits.view(heads, end - start, -1)
        logits[..., memory:].masked_fill_(future[start:end], float("-inf"))
        weights = torch.softmax(logits, dim=-1, dtype=torch.float32)[..., :memory]
        part = weights.sum(dim=(0, 1))
        votes = part if votes is None else votes + part
        grouped = weights.view(kv_heads, groups, end - start, memory).mean(dim=1)
        total = grouped.sum(dim=1)
        rowsum = total if rowsum is None else rowsum + total
        energy_part = _moment(pool(grouped)).sum(dim=(0, 1))
        row_energy = energy_part if row_energy is None else row_energy + energy_part
    if votes is None or rowsum is None or row_energy is None:
        raise RuntimeError("a scored layer had no request rows")
    return votes, _moment(pool(rowsum / rows)).sum(dim=0), row_energy / rows


FoldBackend = Literal["auto", "torch", "triton"]
Stats = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
LayerFn = Callable[[torch.Tensor, torch.Tensor, int, float], Stats]
BACKEND_ENV = "RCLC_FOLD_BACKEND"


def resolve_backend(backend: FoldBackend = "auto") -> Literal["torch", "triton"]:
    """Resolve a fold backend; auto reads ``RCLC_FOLD_BACKEND`` and otherwise means torch."""
    chosen = (os.environ.get(BACKEND_ENV) or "torch") if backend == "auto" else backend
    if chosen not in ("torch", "triton"):
        raise ValueError(f"fold backend must be 'auto', 'torch' or 'triton', got {chosen!r}")
    return chosen


def layer_fold(backend: FoldBackend = "auto") -> LayerFn:
    """Return the `fold_layer` implementation for a backend, importing Triton only on request."""
    if resolve_backend(backend) == "torch":
        return fold_layer
    try:
        from rclc.fast.triton_fold import triton_fold_layer
    except ImportError as error:
        raise ImportError("the Triton fold needs Triton: pip install 'rclc[kernels]'") from error
    return triton_fold_layer


@dataclass
class SupportFold:
    """Fold every layer of a batched request forward into per-request moments."""

    requests: list[Moments] = field(default_factory=lambda: list[Moments]())
    backend: FoldBackend = "auto"

    def _init_segments(self, bounds: Sequence[tuple[int, int]]) -> None:
        if not self.requests:
            self.requests = [Moments(end - start) for start, end in bounds]

    def add_batch(
        self,
        votes: torch.Tensor,
        energy: torch.Tensor,
        row_energy: torch.Tensor,
        heads: int,
        bounds: Sequence[tuple[int, int]],
    ) -> None:
        """Add pre-accumulated ``[Q, memory]`` statistics to each request."""
        self._init_segments(bounds)
        for idx, moments in enumerate(self.requests):
            moments.add(votes[idx], energy[idx], row_energy[idx])
            moments.heads = heads

    def __call__(self, view: LayerView) -> None:
        """Add one layer to each request segment."""
        self._init_segments(view.segments)
        fold = layer_fold(self.backend)
        for moments, (start, end) in zip(self.requests, view.segments, strict=True):
            query = view.query[:, :, start:end]
            keys = _segment_keys(view, start, end)
            moments.add(*fold(query, keys, view.memory, view.scaling))
            moments.heads = int(view.query.shape[1])

    def add_from_lse(
        self,
        query: torch.Tensor,
        source: KVSource,
        lse: torch.Tensor,
        bounds: Sequence[tuple[int, int]],
        scaling: float,
    ) -> None:
        """Fold one layer directly from exact attention LSE, skipping pass one."""
        from rclc.fast.triton_fold import triton_fold_batch_lse, triton_fold_with_lse

        self._init_segments(bounds)
        first = bounds[0][1] - bounds[0][0]
        if len(bounds) > 1 and all(end - start == first for start, end in bounds):
            votes, energy, row_energy = triton_fold_batch_lse(
                query, source, lse, len(bounds), first, scaling
            )
            heads = int(query.shape[1])
            for idx, moments in enumerate(self.requests):
                moments.add(votes[idx], energy[idx], row_energy[idx])
                moments.heads = heads
            return
        for moments, (start, end) in zip(self.requests, bounds, strict=True):
            moments.add(
                *triton_fold_with_lse(query[:, :, start:end], source, lse[:, start:end], scaling)
            )
            moments.heads = int(query.shape[1])

    def add_from_source(
        self,
        query: torch.Tensor,
        source: KVSource,
        request_keys: torch.Tensor,
        bounds: Sequence[tuple[int, int]],
        scaling: float,
    ) -> None:
        """Fold the final layer directly over a dense or paged KVSource without copying."""
        from rclc.fast.triton_fold import triton_fold_source

        self._init_segments(bounds)
        for moments, (start, end) in zip(self.requests, bounds, strict=True):
            moments.add(
                *triton_fold_source(
                    query[:, :, start:end], source, request_keys[:, :, start:end], scaling
                )
            )
            moments.heads = int(query.shape[1])
