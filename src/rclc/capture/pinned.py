"""Pinned zero-copy captures shared by one engine's scheduler and worker connectors.

The scheduler connector delays the free of a marked request's blocks when it finishes; rclc
claims the pin as a paged view and releases it; the worker connector then reports the request
from ``get_finished`` so the scheduler frees the blocks at its next step. See docs/api.md.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from rclc.capture.pages import LayerPages

CAPTURE_KEY = "rclc_capture"
PINNED_KEY = "rclc_pinned"


@dataclass(eq=False)
class Pin:
    """One finished request's retained block table, owned by a single paged view."""

    capture_id: str
    request_id: str
    num_prompt_tokens: int
    block_ids: tuple[int, ...]
    claimed: bool = False


class EngineCaptures:
    """Thread-safe pins of one engine; every method is cheap and never raises into vLLM."""

    def __init__(self) -> None:
        """Start with no registered pages and no pins."""
        # Reentrant: a view's finalizer can run from GC while this thread holds the lock.
        self._lock = threading.RLock()
        self.pages: tuple[LayerPages, ...] = ()
        self._pins: dict[str, Pin] = {}
        self._conflicts: set[str] = set()
        self._held: set[str] = set()
        self._releasable: set[str] = set()
        self._finished: set[str] = set()

    def finish(
        self,
        request_id: str,
        capture_id: str,
        num_prompt_tokens: int,
        computed_tokens: int,
        block_ids: tuple[int, ...],
    ) -> bool:
        """Pin a finished marked request; return True when vLLM must delay freeing its blocks."""
        with self._lock:
            if capture_id in self._pins or capture_id in self._conflicts:
                existing = self._pins.get(capture_id)
                if existing is not None and not existing.claimed:
                    del self._pins[capture_id]
                    self._releasable.add(existing.request_id)
                self._conflicts.add(capture_id)
                return False
            if num_prompt_tokens < 1 or computed_tokens < num_prompt_tokens or not block_ids:
                return False
            self._pins[capture_id] = Pin(capture_id, request_id, num_prompt_tokens, block_ids)
            self._held.add(request_id)
            return True

    def claim(self, capture_id: str) -> Pin:
        """Hand the pin to exactly one paged view."""
        with self._lock:
            if capture_id in self._conflicts:
                raise ValueError(
                    f"capture {capture_id!r} marked more than one request; "
                    "give each prompt its own capture_params and use n=1"
                )
            pin = self._pins.get(capture_id)
            if pin is None:
                raise RuntimeError(f"capture {capture_id!r} is not pinned on this engine")
            if pin.claimed:
                raise RuntimeError(f"capture {capture_id!r} is already held by a sender view")
            pin.claimed = True
            return pin

    def has(self, capture_id: str) -> bool:
        """Return whether a capture is pinned or conflicted here."""
        with self._lock:
            return capture_id in self._pins or capture_id in self._conflicts

    def release(self, pin: Pin) -> None:
        """Let the worker report this pin's request; idempotent and safe from finalizers."""
        with self._lock:
            if self._pins.get(pin.capture_id) is pin:
                del self._pins[pin.capture_id]
                self._releasable.add(pin.request_id)

    def discard(self, capture_id: str) -> None:
        """Release an unclaimed pin and forget a conflicted capture ID."""
        with self._lock:
            self._conflicts.discard(capture_id)
            pin = self._pins.get(capture_id)
        if pin is not None and not pin.claimed:
            self.release(pin)

    def finished(self, finished_req_ids: Iterable[str] | None) -> set[str]:
        """Return held requests that vLLM reported finished and rclc released."""
        with self._lock:
            self._finished.update(str(item) for item in finished_req_ids or ())
            self._finished &= self._held
            done = self._releasable & self._finished
            self._releasable -= done
            self._finished -= done
            self._held -= done
            return done

    def sending(self, finished_req_ids: Iterable[str] | None) -> set[str] | None:
        """Return :meth:`finished` as vLLM's ``finished_sending``, None when empty."""
        return self.finished(finished_req_ids) or None

    def counts(self) -> dict[str, int]:
        """Return pinned, held and awaiting-free counts for inspection and tests."""
        with self._lock:
            return {
                "pinned": len(self._pins),
                "held": len(self._held),
                "releasable": len(self._releasable),
            }


# Connectors and live views hold each registry, so a deleted engine's page pool can be freed.
_ENGINES: weakref.WeakValueDictionary[str, EngineCaptures] = weakref.WeakValueDictionary()
_ENGINES_LOCK = threading.Lock()


def engine_key(vllm_config: Any) -> str:
    """Name an engine by its KV transfer engine ID, shared by both connector roles."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return str(getattr(transfer, "engine_id", None) or "default")


def engine_captures(key: str) -> EngineCaptures:
    """Return the one registry for an engine key, creating it on first use."""
    with _ENGINES_LOCK:
        return _ENGINES.setdefault(key, EngineCaptures())


def find_capture(capture_id: str) -> EngineCaptures | None:
    """Return the engine registry holding a capture ID, if any."""
    with _ENGINES_LOCK:
        engines = list(_ENGINES.values())
    return next((engine for engine in engines if engine.has(capture_id)), None)


def marked_capture(request: Any) -> str | None:
    """Read rclc's capture ID from a vLLM request's ``kv_transfer_params``."""
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict):
        return None
    value = cast(dict[str, Any], params).get(CAPTURE_KEY)
    return value if isinstance(value, str) and value else None


def pin_finished(
    captures: EngineCaptures, request: Any, groups: tuple[list[int], ...]
) -> tuple[bool, dict[str, Any] | None]:
    """Implement ``request_finished``: delay the free of a marked, fully prefilled request."""
    capture_id = marked_capture(request)
    if capture_id is None:
        return False, None
    pinned = False
    if len(groups) == 1:
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        computed -= int(getattr(request, "num_in_flight_tokens", 0) or 0)
        pinned = captures.finish(
            str(request.request_id),
            capture_id,
            int(getattr(request, "num_prompt_tokens", 0) or 0),
            computed,
            tuple(int(block) for block in groups[0]),
        )
    return pinned, {CAPTURE_KEY: capture_id, PINNED_KEY: pinned}


__all__ = (
    "CAPTURE_KEY",
    "PINNED_KEY",
    "EngineCaptures",
    "Pin",
    "engine_captures",
    "engine_key",
    "find_capture",
    "marked_capture",
    "pin_finished",
)
