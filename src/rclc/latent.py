"""Continuous rollouts: any thought as a reasoning callable, with the paper's rule built in."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import torch

from rclc import _latent_fast
from rclc._async import run_in_worker
from rclc._cache import ATTENTION_LOCK, cache_kv, clone_cache, get_backbone
from rclc.thoughts import Thought, ThoughtContext, check_row, norm_match

if TYPE_CHECKING:
    from rclc.transport import SenderState

Stop = Callable[[torch.Tensor, torch.Tensor, ThoughtContext], object]
Think = Callable[[torch.Tensor, int], tuple[torch.Tensor, bool]]


def _validate_count(value: int, name: str) -> None:
    """Require an explicit nonnegative count, excluding booleans."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def forward_rows(model: Any, rows: torch.Tensor, past: Any, start: int) -> Any:
    """Append exact input rows at dense positions to a private cache."""
    stop = start + rows.shape[1]
    with ATTENTION_LOCK:
        return get_backbone(model)(
            inputs_embeds=rows,
            past_key_values=past,
            position_ids=torch.arange(start, stop, device=rows.device)[None],
            attention_mask=torch.ones((1, stop), dtype=torch.long, device=rows.device),
            use_cache=True,
            return_dict=True,
        )


def _seed_output(state: SenderState, ids: torch.Tensor | None) -> Any:
    """Read the rollout seed without replacing any existing KV positions."""
    length = state.input_embeds.shape[0]
    past = cast(Any, clone_cache(state.past_key_values))
    if ids is not None:
        return forward_rows(state.model, state.model.get_input_embeddings()(ids), past, length)
    past.crop(length - 1)
    output = forward_rows(state.model, state.input_embeds[-1:][None], past, length - 1)
    # Reuse the original seed KV; recomputing one token can round differently.
    for original, updated in zip(
        cache_kv(state.past_key_values), cache_kv(output.past_key_values), strict=True
    ):
        for source, target in zip(original, updated, strict=True):
            target[:, :, -1:].copy_(source[:, :, -1:])
    return output


def _halt(decision: object) -> bool:
    """Read a stop rule's answer: a bool or a one-element tensor."""
    if type(decision) is bool:
        return decision
    if isinstance(decision, torch.Tensor) and decision.numel() == 1:
        return bool(decision)
    raise ValueError("stop must return a bool or a one-element tensor")


def _thinker(model: Any, thought: Thought, stop: Stop | None) -> Think:
    """Wrap a thought and stop rule; custom thoughts are validated at every step."""
    context = ThoughtContext(0, model)
    checked = thought is not norm_match

    def think(hidden: torch.Tensor, step: int) -> tuple[torch.Tensor, bool]:
        current = replace(context, step=step)
        row = thought(hidden, current)
        if checked:
            row = check_row(row, hidden, current.embedding)
        return row, stop is not None and _halt(stop(hidden.clone(), row.clone(), current))

    return think


def _reference_rollout(
    state: SenderState, ids: torch.Tensor | None, steps: int, think: Think
) -> tuple[torch.Tensor, Any]:
    """Roll out through the model's own forward on a private growing cache."""
    length = state.input_embeds.shape[0]
    offset = length + (0 if ids is None else ids.shape[1])
    output = _seed_output(state, ids)
    rows: list[torch.Tensor] = []
    for index in range(steps):
        row, halt = think(cast(torch.Tensor, output.last_hidden_state[:, -1:]), index)
        rows.append(row)
        final = halt or index + 1 == steps
        if ids is None or not final:
            output = forward_rows(state.model, row, output.past_key_values, offset + index)
        if final:
            break
    added = torch.cat(rows, dim=1)
    if ids is not None:
        # Replay only the latent rows so the returned cache excludes conditioning tokens.
        del output
        output = forward_rows(state.model, added, clone_cache(state.past_key_values), length)
    return added, output.past_key_values


def _request(
    state: SenderState, steps: int, request: str | torch.Tensor | None, max_positions: int | None
) -> torch.Tensor | None:
    """Validate rollout settings and state before any model work; return request IDs."""
    _validate_count(steps, "latent steps")
    if max_positions is not None:
        _validate_count(max_positions, "max_positions")
        if steps > max_positions:
            raise ValueError("latent steps exceed max_positions")
    state.validate()
    ids = None if request is None else state.request_ids(request)
    request_length = 0 if ids is None else ids.shape[1]
    limit = state.model.config.max_position_embeddings
    if steps and state.input_embeds.shape[0] + request_length + steps > limit:
        raise ValueError("latent rollout exceeds the model's context limit")
    return ids


@torch.inference_mode()
def rollout_sync(
    state: SenderState,
    thought: Thought,
    *,
    steps: int,
    request: str | torch.Tensor | None = None,
    max_positions: int | None = None,
    stop: Stop | None = None,
    fast: bool | None = None,
    static: bool = False,
) -> SenderState:
    """Append up to ``steps`` thought rows, ending early when ``stop`` returns true."""
    ids = _request(state, steps, request, max_positions)
    usable = _latent_fast.usable(state)
    if fast and not usable:
        raise ValueError("fast rollout needs dense Qwen3 with SDPA attention and a layered cache")
    if steps == 0:
        return state
    think = _thinker(state.model, thought, stop)
    if usable and fast is not False:
        added, past = _latent_fast.rollout(state, ids, steps, think, static=static)
    else:
        added, past = _reference_rollout(state, ids, steps, think)
    count = added.shape[1]
    token_ids = state.token_ids
    if token_ids is not None:
        token_ids = torch.cat((token_ids, token_ids.new_full((count,), -1)))
    return replace(
        state,
        past_key_values=past,
        input_embeds=torch.cat((state.input_embeds, added[0])),
        token_ids=token_ids,
        latent_steps=state.latent_steps + count,
    )


def latent_mass_sync(
    state: SenderState,
    *,
    steps: int,
    request: str | torch.Tensor | None = None,
    max_positions: int | None = None,
) -> SenderState:
    """Return extended state without changing the agent; optional request rows are not retained."""
    return rollout_sync(
        state, norm_match, steps=steps, request=request, max_positions=max_positions, fast=False
    )


async def latent_mass(
    state: SenderState,
    *,
    steps: int,
    request: str | torch.Tensor | None = None,
    max_positions: int | None = None,
) -> SenderState:
    """Await a private latent rollout without blocking the caller's event loop."""
    return await run_in_worker(
        latent_mass_sync, state, steps=steps, request=request, max_positions=max_positions
    )


@dataclass(frozen=True)
class LatentRollout:
    """A synchronous reasoning callable that rolls a thought out for up to ``steps`` rows."""

    thought: Thought
    steps: int
    stop: Stop | None = None
    fast: bool | None = None
    static: bool = False

    def __call__(
        self, state: SenderState, *, max_positions: int, request: torch.Tensor | None = None
    ) -> SenderState:
        """Extend a private copy of ``state`` within ``max_positions`` new rows."""
        return rollout_sync(
            state,
            self.thought,
            steps=self.steps,
            request=request,
            max_positions=max_positions,
            stop=self.stop,
            fast=self.fast,
            static=self.static,
        )


def latent_rollout(
    thought: Thought,
    *,
    steps: int,
    stop: Stop | None = None,
    fast: bool | None = None,
    static: bool = False,
) -> LatentRollout:
    """Turn a thought into ``reasoning=``; ``fast=None`` uses the static path when supported."""
    if not callable(thought):
        raise ValueError("thought must be a callable")
    _validate_count(steps, "latent steps")
    if stop is not None and not callable(stop):
        raise ValueError("stop must be a callable or None")
    if fast is not None and type(fast) is not bool:
        raise ValueError("fast must be None, True or False")
    if type(static) is not bool:
        raise ValueError("static must be a bool")
    return LatentRollout(thought, steps, stop, fast, static)


@torch.inference_mode()
def selected_state(
    state: SenderState, rows: torch.Tensor, token_ids: torch.Tensor | None
) -> SenderState:
    """Prefill selected rows as a fresh rollout prompt at dense positions."""
    if rows.shape[0] > state.model.config.max_position_embeddings:
        raise ValueError("selected context exceeds the model's context limit")
    output = forward_rows(state.model, rows[None], None, 0)
    return replace(
        state,
        past_key_values=output.past_key_values,
        input_embeds=rows,
        token_ids=token_ids,
        latent_steps=0,
        inherited_positions=0,
    )
