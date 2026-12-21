"""Run the work of a stage in threads and hand the results over one by one."""

import contextlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

Item = TypeVar("Item")
Result = TypeVar("Result")


@contextlib.contextmanager
def finished_work(
    work: Callable[[Item], Result], items: Iterable[Item], jobs: int
) -> Iterator[Iterator[tuple[Item, Result]]]:
    """Apply a function to every item in threads.

    When the block ends early, for example because a result cannot be stored,
    the work that has not started is cancelled, so an error in the caller does
    not wait for the whole stage.

    Args:
        work: Function of one item; it must not raise.
        items: Items to work on.
        jobs: Number of threads.

    Yields:
        An iterator of items with their results, in the order they finish.
    """
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        futures = {pool.submit(work, item): item for item in items}
        yield (
            (futures.pop(future), future.result()) for future in as_completed(futures)
        )
    finally:
        pool.shutdown(cancel_futures=True)
