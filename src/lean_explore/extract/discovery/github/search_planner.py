"""Split a GitHub repository search into queries under the result cap.

GitHub returns at most 1,000 results for one search query. The planner halves
the creation-time range of a query until each part counts at most that many
repositories. A part that cannot be split further in time, one second wide, is
split by repository size instead.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

logger = logging.getLogger(__name__)

SEARCH_RESULT_CAP = 1000
MAX_SIZE_KILOBYTES = 2**31 - 1


def format_timestamp(seconds: int) -> str:
    """Format Unix seconds as the UTC timestamp GitHub search accepts."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


@dataclass(frozen=True)
class SearchPartition:
    """A creation-time range, and optionally a size range, of one query.

    Attributes:
        created_start: First creation second, inclusive (Unix time).
        created_end: Last creation second, inclusive (Unix time).
        size_low: Smallest size in kilobytes, inclusive, or None for no bound.
        size_high: Largest size in kilobytes, inclusive, or None for no bound.
    """

    created_start: int
    created_end: int
    size_low: int | None = None
    size_high: int | None = None

    def qualifiers(self) -> str:
        """Return the search qualifiers that select this partition."""
        created = (
            f"created:{format_timestamp(self.created_start)}"
            f"..{format_timestamp(self.created_end)}"
        )
        if self.size_low is None and self.size_high is None:
            return created
        return f"{created} size:{self.size_low or 0}..{self._size_high()}"

    def _size_high(self) -> int:
        return MAX_SIZE_KILOBYTES if self.size_high is None else self.size_high

    def split(self) -> tuple["SearchPartition", "SearchPartition"] | None:
        """Halve the partition: by time if possible, else by size.

        Returns:
            The two halves, or None if the partition is one second and one
            kilobyte wide.
        """
        if self.created_end > self.created_start:
            middle = (self.created_start + self.created_end) // 2
            return (
                replace(self, created_end=middle),
                replace(self, created_start=middle + 1),
            )
        low, high = self.size_low or 0, self._size_high()
        if high <= low:
            return None
        middle = (low + high) // 2
        return (
            replace(self, size_low=low, size_high=middle),
            replace(self, size_low=middle + 1, size_high=high),
        )


def build_query(base_query: str, partition: SearchPartition) -> str:
    """Join the base qualifiers with a partition's qualifiers."""
    return f"{base_query} {partition.qualifiers()}".strip()


def plan_partitions(
    base_query: str,
    created_start: int,
    created_end: int,
    count: Callable[[str], int],
    cap: int = SEARCH_RESULT_CAP,
) -> list[tuple[SearchPartition, int]]:
    """Split a search into partitions that each return at most ``cap`` results.

    Args:
        base_query: Qualifiers shared by every partition, such as
            ``language:Lean``.
        created_start: First creation second to cover (Unix time).
        created_end: Last creation second to cover (Unix time).
        count: Returns the ``total_count`` GitHub reports for a query.
        cap: Most results one query may return.

    Returns:
        Partitions in creation order with their counts. Partitions with no
        results are left out. A partition that cannot be split is kept even if
        it exceeds the cap, and a warning is logged.
    """
    pending = [SearchPartition(created_start, created_end)]
    planned: list[tuple[SearchPartition, int]] = []
    while pending:
        partition = pending.pop()
        total = count(build_query(base_query, partition))
        if total == 0:
            continue
        halves = partition.split() if total > cap else None
        if halves is None:
            if total > cap:
                logger.warning(
                    "Partition %s has %d results and cannot be split; only %d are "
                    "listed",
                    partition,
                    total,
                    cap,
                )
            planned.append((partition, total))
            continue
        pending.extend(reversed(halves))
    return sorted(
        planned,
        key=lambda item: (item[0].created_start, item[0].size_low or 0),
    )
