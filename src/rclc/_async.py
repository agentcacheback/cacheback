"""Await blocking model work without abandoning its cleanup on cancellation."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import ParamSpec, TypeVar, cast

_P = ParamSpec("_P")
_T = TypeVar("_T")


async def run_in_worker(function: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Wait for a started worker to restore state before propagating cancellation."""
    work = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not work.cancelled() and work.exception() is None:
            result = work.result()
            if inspect.iscoroutine(result):
                result.close()
        raise


async def _drain(tasks: Sequence[asyncio.Future[_T]]) -> None:
    """Cancel tasks and wait until each has restored its state, even under repeated cancels."""
    for task in tasks:
        task.cancel()
    while not all(task.done() for task in tasks):
        try:
            await asyncio.wait(tasks)
        except asyncio.CancelledError:
            continue
    for task in tasks:
        if not task.cancelled():
            task.exception()


async def gather_all(work: Sequence[Awaitable[_T]]) -> list[_T]:
    """Await work concurrently in order; on failure or cancellation drain the rest first."""
    tasks = [asyncio.ensure_future(item) for item in work]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    except asyncio.CancelledError:
        await _drain(tasks)
        raise
    failed = [t for t in tasks if t.done() and not t.cancelled() and t.exception() is not None]
    if failed:
        await _drain([task for task in tasks if not task.done()])
        raise cast(BaseException, failed[0].exception())
    return [task.result() for task in tasks]
