"""A lazy, read-only HF-cache-shaped view of one request's pinned vLLM pages."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import Any, NoReturn

import torch

from rclc.capture.pages import LayerPages, gather_half


def _keep() -> None:
    return None


class _Liveness:
    """Shared flag that layer views check, so no layer keeps its parent view alive."""

    __slots__ = ("alive",)

    def __init__(self) -> None:
        self.alive = True


def _release(liveness: _Liveness, release: Callable[[], None]) -> None:
    liveness.alive = False
    release()


class PagedLayer:
    """One decoder layer; each ``keys`` or ``values`` access gathers that half from pages."""

    __slots__ = ("_index", "_length", "_liveness", "_pages")

    def __init__(
        self, pages: LayerPages, index: torch.Tensor, length: int, liveness: _Liveness
    ) -> None:
        """Bind one layer's page pool to the request's retained block index."""
        self._pages, self._index, self._length, self._liveness = pages, index, length, liveness

    def _gather(self, half: int) -> torch.Tensor:
        if not self._liveness.alive:
            raise ValueError("this paged vLLM capture was released; its blocks may be reused")
        return gather_half(self._pages, self._index, self._length, half)

    @property
    def keys(self) -> torch.Tensor:
        """Return a fresh ``[1, kv_heads, length, head_dim]`` key tensor."""
        return self._gather(0)

    @property
    def values(self) -> torch.Tensor:
        """Return a fresh ``[1, kv_heads, length, head_dim]`` value tensor."""
        return self._gather(1)

    def page_binding(self) -> tuple[LayerPages, torch.Tensor, int]:
        """Return raw pinned pages, block table and logical length without gathering."""
        if not self._liveness.alive:
            raise ValueError("this paged vLLM capture was released; its blocks may be reused")
        return self._pages, self._index, self._length


class PagedKV:
    """Prompt KV read in place from pinned engine pages, without a dense copy.

    It exposes ``get_seq_length()`` and ``layers[i].keys/.values`` like a Transformers cache,
    gathering one tensor per access. ``copy.deepcopy`` returns an independent dense
    ``DynamicCache``. ``release()``, or garbage collection, returns the blocks to vLLM.
    """

    def __init__(
        self,
        pages: Sequence[LayerPages],
        index: torch.Tensor,
        length: int,
        release: Callable[[], None] | None = None,
        *,
        check: bool = True,
    ) -> None:
        """Wrap validated pages; ``release`` runs exactly once, on release or collection."""
        self._length = int(length)
        liveness = _Liveness()
        self.layers: tuple[PagedLayer, ...] = tuple(
            PagedLayer(layer, index, self._length, liveness) for layer in pages
        )
        self._finalizer = weakref.finalize(self, _release, liveness, release or _keep)
        if check:
            self._check_finite()

    def _check_finite(self) -> None:
        """Read every layer once, keeping at most one gathered tensor alive at a time."""
        checks = [torch.isfinite(layer.keys).all() for layer in self.layers]
        checks += [torch.isfinite(layer.values).all() for layer in self.layers]
        if checks and not bool(torch.stack([item.to(checks[0].device) for item in checks]).all()):
            self.release()
            raise RuntimeError("paged capture contains a non-finite value")

    @property
    def released(self) -> bool:
        """Return whether the view gave its blocks back to the engine."""
        return not self._finalizer.alive

    def release(self) -> None:
        """Return the pinned blocks to vLLM at its next step; later reads raise ``ValueError``."""
        self._finalizer()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the captured prompt length, as a Transformers cache does."""
        return self._length

    def __len__(self) -> int:
        """Return the number of decoder layers."""
        return len(self.layers)

    def materialize(self) -> Any:
        """Gather every layer into a new dense ``DynamicCache`` that outlives this view."""
        from transformers import DynamicCache

        dense: Any = DynamicCache()
        for index, layer in enumerate(self.layers):
            dense.update(layer.keys, layer.values, index)
        return dense

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        """Copy by materializing, so reference selectors get an ordinary private cache."""
        return self.materialize()

    def __copy__(self) -> PagedKV:
        """Share the read-only view; one owner releases it."""
        return self

    def __reduce__(self) -> NoReturn:
        """Refuse pickling; pages exist only inside the engine process."""
        raise TypeError("a paged vLLM capture cannot be pickled; deepcopy it to a DynamicCache")

    def __repr__(self) -> str:
        """Summarize the view without gathering it."""
        state = "released" if self.released else "pinned"
        return f"PagedKV(layers={len(self.layers)}, length={self._length}, {state})"


__all__ = ("PagedKV", "PagedLayer")
