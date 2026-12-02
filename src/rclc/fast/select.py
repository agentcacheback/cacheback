"""Fast CacheBack selection for one sender and any number of requests in one forward."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from rclc.fast.fold import SupportFold
from rclc.fast.runner import run_requests, supports
from rclc.fast.spans import select_spans

if TYPE_CHECKING:
    from rclc.transport import SenderState


def fast_supported(sender: SenderState) -> bool:
    """Return whether the fast path reproduces the reference: dense Qwen3 with SDPA attention."""
    from rclc._cache import get_backbone
    from rclc.selectors._capture import attention_implementation

    config = getattr(get_backbone(sender.model), "config", None)
    return supports(sender.model) and attention_implementation(config) == "sdpa"


def _forward(sender: SenderState, requests: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    from rclc.selectors.cacheback import support_score

    fold = SupportFold()
    run_requests(sender.model, sender.past_key_values, requests, fold)
    return [support_score(*moments.result()) for moments in fold.requests]


def cacheback_scores_many(
    sender: SenderState, requests: Sequence[torch.Tensor], *, shared_forward: bool = False
) -> list[torch.Tensor]:
    """Score every sender position against each request.

    Each request runs at the reference shapes, so scores stay position-exact. The experimental
    ``shared_forward`` batches all requests into one forward; low-precision rounding then
    depends on batch shape, and it is position-exact only in float32 on the oracle.
    """
    from rclc.selectors.cacheback import check_context, finite

    for request_ids in requests:
        check_context(sender, request_ids)
    with torch.inference_mode():
        if shared_forward:
            scores = _forward(sender, requests)
        else:
            scores = [_forward(sender, [request_ids])[0] for request_ids in requests]
        finite(torch.cat(scores), "CacheBack")
    return scores


def cacheback_many(
    sender: SenderState,
    requests: Sequence[torch.Tensor],
    budgets: Sequence[int],
    *,
    span_size: int = 16,
    shared_forward: bool = False,
) -> list[torch.Tensor]:
    """Select each request's budget; positions stay on the sender device."""
    from rclc.selectors.fixed_spans import selects

    length = sender.input_embeds.shape[0]
    active = [selects(sender, budget, span_size) for budget in budgets]
    chosen = [request for request, keep in zip(requests, active, strict=True) if keep]
    scores = iter(
        cacheback_scores_many(sender, chosen, shared_forward=shared_forward) if chosen else []
    )
    device = sender.input_embeds.device
    return [
        select_spans(next(scores), budget, span_size=span_size, latent_steps=sender.latent_steps)
        if keep
        else torch.arange(length, device=device)
        for budget, keep in zip(budgets, active, strict=True)
    ]
