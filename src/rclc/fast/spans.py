"""Device span selection identical to `fixed_spans.keep_spans`, with static shapes and no syncs.

Whole spans are taken in stable descending mean order while they fit; the first span that
overflows contributes the contiguous free window nearest its peak, ranked by exact integers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def protected_mask(length: int, latent_steps: int, device: torch.device) -> torch.Tensor:
    """Mark the first position and the latent tail that every built-in selector keeps."""
    protected = torch.zeros(length, dtype=torch.bool, device=device)
    protected[0] = True
    if latent_steps:
        protected[length - latent_steps :] = True
    return protected


def _span_order(values: torch.Tensor, span_size: int) -> torch.Tensor:
    """Rank spans by mean score, highest first, ties by earlier span as `sorted` does."""
    length = values.numel()
    sums = functional.pad(values, (0, -length % span_size)).view(-1, span_size).sum(1)
    sizes = torch.full_like(sums, span_size, dtype=torch.long)
    sizes[-1] = length - span_size * (sums.numel() - 1)
    return torch.sort(sums / sizes, descending=True, stable=True).indices


def _free_per_span(protected: torch.Tensor, span_size: int) -> torch.Tensor:
    """Count unprotected positions in each span; padding counts as unavailable."""
    free = functional.pad((~protected).long(), (0, -protected.numel() % span_size))
    return free.view(-1, span_size).sum(1)


def _window(
    values: torch.Tensor, protected: torch.Tensor, span: torch.Tensor, room: torch.Tensor, size: int
) -> torch.Tensor:
    """Mark the ``room`` consecutive free positions of ``span`` nearest its score peak."""
    length = values.numel()
    offsets = torch.arange(size, device=values.device)
    positions = span * size + offsets
    inside = positions < length
    clipped = positions.clamp(max=length - 1)
    free = inside & ~protected[clipped]
    peak = span * size + torch.where(inside, values[clipped], -torch.inf).argmax()
    ordered = torch.sort(torch.where(free, positions, length + offsets)).values
    count = free.sum()
    last = (offsets + room - 1).clamp(max=size - 1)
    first_pos, last_pos = ordered, ordered[last]
    valid = offsets + room <= count
    scale = length + 1
    rank = ((first_pos + last_pos - 2 * peak).abs() * scale + last_pos - first_pos) * scale
    best = torch.where(valid, rank + first_pos, torch.iinfo(torch.long).max).argmin()
    rank_of = torch.cumsum(free.long(), 0) - 1
    chosen = free & (rank_of >= best) & (rank_of < best + room)
    window = torch.zeros(length, dtype=torch.bool, device=values.device)
    window[clipped[chosen]] = True
    return window


def select_spans(
    scores: torch.Tensor, budget: int, *, span_size: int, latent_steps: int
) -> torch.Tensor:
    """Return the reference selection as sorted int64 device positions, without host syncs."""
    length = scores.numel()
    if budget >= length:
        return torch.arange(length, device=scores.device)
    if budget < latent_steps + 1:
        raise ValueError("protected positions exceed the selection budget")
    pinned = scores.detach().clone()
    pinned[0] = pinned.max()
    values = pinned.float()
    protected = protected_mask(length, latent_steps, scores.device)
    order = _span_order(values, span_size)
    taken = torch.cumsum(_free_per_span(protected, span_size)[order], 0)
    room = budget - 1 - latent_steps
    whole = torch.zeros_like(taken, dtype=torch.bool)
    whole[order] = taken <= room
    keep = protected | whole.repeat_interleave(span_size)[:length]
    rank = (taken <= room).sum()
    before = torch.where(rank > 0, taken[(rank - 1).clamp(min=0)], 0)
    partial = order[rank.clamp(max=order.numel() - 1)]
    remaining = torch.where(rank < order.numel(), room - before, 0)
    keep |= _window(values, protected, partial, remaining, span_size) & (remaining > 0)
    index = torch.arange(length, device=scores.device)
    return torch.sort(torch.where(keep, index, length + index)).values[:budget]
