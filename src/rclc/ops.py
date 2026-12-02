"""Engine-agnostic CacheBack support statistics for servers that hold their own queries and keys.

`support_scores(model, past, request_ids)` runs the whole request forward over a dense or paged
sender cache. Engines that already hold per-layer queries and keys can instead call one fold per
scored layer with the rotated request queries and the sender's keys, sum the results over
layers, then score and select::

    votes, energy, row_energy = support_fold_layer(query, keys, memory, scaling)
    scores = support_score(votes_sum / (heads * rows), energy_sum, row_energy_sum)
    positions = select_spans(scores, budget, span_size=16, latent_steps=0)

``backend="auto"`` means the torch fold on every device. The Triton kernel is opt-in with
``backend="triton"`` or ``RCLC_FOLD_BACKEND=triton`` until it passes the GPU oracle.
"""

from __future__ import annotations

from typing import Any

import torch

from rclc.fast.fold import (
    FoldBackend,
    Stats,
    SupportFold,
    fold_layer,
    layer_fold,
    resolve_backend,
)
from rclc.fast.paged import PageLayout, gather_keys
from rclc.fast.spans import select_spans
from rclc.selectors.cacheback import support_score

__all__ = [
    "FoldBackend",
    "PageLayout",
    "paged_support_fold_layer",
    "select_spans",
    "support_fold_layer",
    "support_score",
    "support_scores",
    "torch_paged_support_fold_layer",
]


def support_scores(
    model: Any, past: Any, request_ids: torch.Tensor, *, backend: FoldBackend = "auto"
) -> torch.Tensor:
    """Score every cached sender position against one ``[1, tokens]`` request.

    ``model`` is a dense Qwen3 and ``past`` any cache-shaped object: a Transformers cache, or
    `rclc.capture.paged.PagedKV` over pinned vLLM pages, read one layer at a time. The cache
    is never written or copied. Scores are the fast CacheBack path's, ready for `select_spans`.
    """
    from rclc.fast.runner import run_requests, supports

    if not supports(model):
        raise ValueError("support_scores needs a dense Qwen3 model")
    fold = SupportFold(backend=backend)
    with torch.inference_mode():
        run_requests(model, past, [request_ids], fold)
        return support_score(*fold.requests[0].result())


def _check(query: torch.Tensor, request_keys: torch.Tensor, memory: int) -> None:
    """Require ``[1, H, R, D]`` queries over ``[1, KV, R, D]`` request keys and some memory."""
    if query.ndim != 4 or query.shape[0] != 1 or request_keys.ndim != 4:
        raise ValueError("query must be [1, heads, rows, dim] and keys [1, kv_heads, n, dim]")
    rows, dim = int(query.shape[2]), int(query.shape[3])
    if int(query.shape[1]) % int(request_keys.shape[1]) or rows < 1 or memory < 1:
        raise ValueError("query heads must be a multiple of KV heads, with rows and memory")
    if tuple(request_keys.shape[2:]) != (rows, dim):
        raise ValueError("request keys must hold one key per query row")


def support_fold_layer(
    query: torch.Tensor,
    keys: torch.Tensor,
    memory: int,
    scaling: float,
    *,
    backend: FoldBackend = "auto",
) -> Stats:
    """Return one layer's summed votes, energy and row energy over the ``memory`` positions.

    ``query`` is ``[1, H, R, D]`` rotated request queries; ``keys`` is ``[1, KV, M + R, D]``,
    the ``M`` memory keys followed by the request's own keys, with head ``h`` in KV group
    ``h // (H // KV)``. Request rows attend causally to the request keys.
    """
    if keys.ndim != 4 or keys.shape[2] != memory + query.shape[2]:
        raise ValueError("keys must be [1, kv_heads, memory + rows, dim]")
    _check(query, keys[:, :, memory:], memory)
    return layer_fold(backend)(query, keys, memory, scaling)


def torch_paged_support_fold_layer(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    block_table: torch.Tensor,
    memory: int,
    request_keys: torch.Tensor,
    scaling: float,
    *,
    layout: PageLayout,
) -> Stats:
    """Gather the paged memory keys densely, then run the torch `fold_layer`."""
    _check(query, request_keys, memory)
    kv_heads, dim = int(request_keys.shape[1]), int(request_keys.shape[3])
    memory_keys = gather_keys(
        key_pages, block_table, memory, layout=layout, kv_heads=kv_heads, dim=dim
    )
    return fold_layer(query, torch.cat((memory_keys, request_keys), dim=-2), memory, scaling)


def paged_support_fold_layer(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    block_table: torch.Tensor,
    memory: int,
    request_keys: torch.Tensor,
    scaling: float,
    *,
    layout: PageLayout,
    backend: FoldBackend = "auto",
) -> Stats:
    """Fold memory keys read from vLLM-style pages through ``block_table``.

    ``layout="legacy"`` reads ``[2, blocks, block_size, kv_heads, head_dim]`` pages and
    ``layout="packed"`` reads ``[blocks, kv_heads, block_size, 2 * head_dim]``. Logical memory
    position ``p`` lives in block ``block_table[p // block_size]``. ``request_keys`` is dense
    ``[1, KV, R, D]``; the other arguments follow `support_fold_layer`.
    """
    args = (query, key_pages, block_table, memory, request_keys, scaling)
    if resolve_backend(backend) == "torch":
        return torch_paged_support_fold_layer(*args, layout=layout)
    _check(query, request_keys, memory)
    try:
        from rclc.fast.triton_fold import triton_paged_fold_layer
    except ImportError as error:
        raise ImportError("the Triton fold needs Triton: pip install 'rclc[kernels]'") from error
    return triton_paged_fold_layer(*args, layout=layout)
