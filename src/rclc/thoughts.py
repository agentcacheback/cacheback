"""Pluggable latent thoughts: map the last hidden row to the next continuous input row.

``norm_match`` is the paper's rule behind ``rclc.latent_mass``. ``raw_hidden`` and
``soft_embedding`` are experimental and untested for answer quality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import torch


def _target_norm(weight: torch.Tensor) -> torch.Tensor:
    """Return the mean embedding norm; recomputed per rollout so weight updates are seen."""
    return cast(
        torch.Tensor,
        torch.linalg.vector_norm(weight.detach(), dim=-1, dtype=torch.float32).mean(),  # pyright: ignore[reportUnknownMemberType]
    )


@dataclass(frozen=True)
class ThoughtContext:
    """What a thought sees besides the hidden row: its step and read-only model access."""

    step: int
    model: Any
    _norm: list[torch.Tensor] = field(default_factory=lambda: list[torch.Tensor](), repr=False)

    @property
    def embedding(self) -> torch.Tensor:
        """Return the model's input embedding weight, ``[vocab, hidden]``; do not modify it."""
        return cast(torch.Tensor, self.model.get_input_embeddings().weight)

    def embedding_norm(self) -> torch.Tensor:
        """Return the float32 mean input-embedding norm, computed once per rollout."""
        if not self._norm:
            self._norm.append(_target_norm(self.embedding))
        return self._norm[0]

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the model's output head to hidden rows."""
        head = self.model.get_output_embeddings()
        if head is None:
            raise ValueError("this model exposes no output head for logits")
        return cast(torch.Tensor, head(hidden))


class Thought(Protocol):
    """Return the next continuous input row ``[1, 1, hidden]`` from the last hidden row."""

    def __call__(self, hidden: torch.Tensor, context: ThoughtContext, /) -> torch.Tensor:
        """Map the final-norm hidden row ``[1, 1, hidden]`` to the next input row."""
        ...


def norm_match(hidden: torch.Tensor, context: ThoughtContext, /) -> torch.Tensor:
    """Rescale the hidden row to the mean input-embedding norm, as ``latent_mass`` does."""
    norm = cast(torch.Tensor, hidden.norm(dim=-1, keepdim=True).clamp_min(1e-6))  # pyright: ignore[reportUnknownMemberType]
    return hidden / norm * context.embedding_norm().to(hidden)


def raw_hidden(hidden: torch.Tensor, context: ThoughtContext, /) -> torch.Tensor:
    """Experimental, untested for quality: feed the hidden row back unchanged."""
    return hidden


def soft_embedding(
    hidden: torch.Tensor, context: ThoughtContext, /, *, temperature: float = 1.0
) -> torch.Tensor:
    """Experimental, untested for quality: mix input embeddings by next-token probabilities."""
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("soft_embedding temperature must be a positive finite number")
    weight = context.embedding
    probabilities = torch.softmax(context.logits(hidden).float() / temperature, dim=-1)
    return torch.matmul(probabilities.to(weight.dtype), weight)


def check_row(row: object, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reject a custom thought's row unless it is a finite ``[1, 1, hidden]`` embedding row."""
    if not isinstance(row, torch.Tensor):
        raise ValueError("a thought must return a tensor")
    if row.shape != hidden.shape:
        raise ValueError(
            f"a thought must return shape {tuple(hidden.shape)}, got {tuple(row.shape)}"
        )
    if row.dtype != weight.dtype or row.device != weight.device:
        raise ValueError("a thought must return the embedding table's dtype and device")
    if not bool(torch.isfinite(row).all()):
        raise ValueError("a thought must return finite values")
    return row
