"""Key views over the two pinned vLLM page layouts that `capture.pages._gather_layer` reads.

Legacy pages are ``[2, blocks, block_size, kv_heads, head_dim]`` with keys at index 0. Packed
pages are ``[blocks, kv_heads, block_size, 2 * head_dim]`` with keys in the first half.
"""

from __future__ import annotations

from typing import Literal

import torch

PageLayout = Literal["legacy", "packed"]


def key_view(key_pages: torch.Tensor, layout: PageLayout, kv_heads: int, dim: int) -> torch.Tensor:
    """Return the key half of either layout as a ``[blocks, block_size, kv, dim]`` view."""
    if layout == "legacy":
        if key_pages.ndim != 5 or key_pages.shape[0] != 2:
            raise ValueError("legacy pages must be [2, blocks, block_size, kv_heads, head_dim]")
        view = key_pages[0]
    elif layout == "packed":
        if key_pages.ndim != 4 or key_pages.shape[3] != 2 * dim:
            raise ValueError("packed pages must be [blocks, kv_heads, block_size, 2 * head_dim]")
        view = key_pages[..., :dim].permute(0, 2, 1, 3)
    else:
        raise ValueError("layout must be 'legacy' or 'packed'")
    if tuple(view.shape[2:]) != (kv_heads, dim):
        raise ValueError("page KV heads and head dim must match the request keys")
    return view


def check_table(block_table: torch.Tensor, block_size: int, memory: int) -> None:
    """Require a one-dimensional integer block table covering ``memory`` positions."""
    if block_table.ndim != 1 or block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("the block table must be a one-dimensional int32 or int64 tensor")
    if memory < 1 or block_table.numel() * block_size < memory:
        raise ValueError("the block table must cover at least one memory position")


def gather_keys(
    key_pages: torch.Tensor,
    block_table: torch.Tensor,
    memory: int,
    *,
    layout: PageLayout,
    kv_heads: int,
    dim: int,
) -> torch.Tensor:
    """Gather the first ``memory`` logical key positions as dense ``[1, kv, memory, dim]``."""
    view = key_view(key_pages, layout, kv_heads, dim)
    block_size = int(view.shape[1])
    check_table(block_table, block_size, memory)
    needed = -(-memory // block_size)
    picked = view.index_select(0, block_table[:needed].to(device=view.device, dtype=torch.long))
    return picked.reshape(-1, kv_heads, dim)[:memory].permute(1, 0, 2).unsqueeze(0)
