"""Helpers for running asyncio tasks that must all end together.

Work done in threads, such as running a model, cannot be cancelled. These
helpers make sure such work has ended before an error or a cancellation
reaches the caller.
"""

import asyncio
from collections.abc import Awaitable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


async def finish_if_cancelled(call: Awaitable[T]) -> T:
    """Await a model call, and if cancelled, let the call end first.

    The model runs in a thread, which cannot be stopped. Waiting for it means
    that once the run has ended, no model is still at work on its device.
    """
    task = asyncio.ensure_future(call)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                pass  # Cancelled again: the call still has to end.
        if not task.cancelled():
            task.exception()  # Retrieved, so that asyncio does not report it.
        raise


async def cancel_and_wait(tasks: Sequence[asyncio.Future[Any]]) -> None:
    """Cancel tasks and wait until every one has ended.

    Cancelling the caller again meanwhile does not cut the wait short, so no
    model call is left running; the cancellation is raised afterwards.
    """
    for task in tasks:
        task.cancel()
    ending = asyncio.gather(*tasks, return_exceptions=True)
    cancelled = False
    while not ending.done():
        try:
            await asyncio.shield(ending)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def supervise(tasks: Sequence[asyncio.Future[Any]]) -> None:
    """Wait for every task to succeed; raise at the first that does not.

    A task cancelled from elsewhere, as by an executor shutting down, counts
    as a failure, since the others could otherwise wait on it forever.
    """
    pending = set(tasks)
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if task.cancelled():
                raise RuntimeError("An embedding task was cancelled")
            task.result()
