"""Tests for the partitioned search planner, against a synthetic search index."""

import calendar
import random
import re

import pytest

from lean_explore.extract.discovery.search_planner import (
    MAX_SIZE_KILOBYTES,
    SearchPartition,
    build_query,
    format_timestamp,
    plan_partitions,
)

_CREATED = re.compile(r"created:(\S+)\.\.(\S+)")
_SIZE = re.compile(r"size:(\d+)\.\.(\d+)")


def _seconds(timestamp: str) -> int:
    return calendar.timegm(
        tuple(int(part) for part in re.findall(r"\d+", timestamp)) + (0, 0, 0)
    )


class FakeIndex:
    """Count repositories by creation second and size, as GitHub search would."""

    def __init__(self, repositories: list[tuple[int, int]]):
        """Index repositories given as (creation second, size) pairs."""
        self.repositories = repositories
        self.queries: list[str] = []

    def count(self, query: str) -> int:
        """Return how many repositories a query matches."""
        self.queries.append(query)
        start, end = (_seconds(value) for value in _CREATED.search(query).groups())
        low, high = 0, MAX_SIZE_KILOBYTES
        size = _SIZE.search(query)
        if size:
            low, high = (int(value) for value in size.groups())
        return sum(
            1
            for created, kilobytes in self.repositories
            if start <= created <= end and low <= kilobytes <= high
        )


START = calendar.timegm((2020, 1, 1, 0, 0, 0))
END = calendar.timegm((2026, 12, 31, 23, 59, 59))


def _covered(plan: list[tuple[SearchPartition, int]], created: int, size: int) -> int:
    return sum(
        1
        for partition, _ in plan
        if partition.created_start <= created <= partition.created_end
        and (partition.size_low or 0) <= size
        and size <= (partition.size_high or MAX_SIZE_KILOBYTES)
    )


class TestSearchPartition:
    """Qualifiers and splitting of one partition."""

    def test_time_qualifiers(self):
        """A time-only partition prints a UTC created range."""
        partition = SearchPartition(START, START + 59)
        assert partition.qualifiers() == (
            "created:2020-01-01T00:00:00Z..2020-01-01T00:00:59Z"
        )

    def test_size_qualifiers(self):
        """A partition with a size range prints both qualifiers."""
        partition = SearchPartition(START, START, size_low=10, size_high=20)
        assert partition.qualifiers().endswith(" size:10..20")

    def test_split_by_time_first(self):
        """A partition wider than one second is halved in time."""
        first, second = SearchPartition(0, 9).split()
        assert (first.created_start, first.created_end) == (0, 4)
        assert (second.created_start, second.created_end) == (5, 9)

    def test_split_by_size_when_one_second(self):
        """A one-second partition is halved by size instead."""
        first, second = SearchPartition(5, 5).split()
        assert (first.size_low, first.size_high) == (0, MAX_SIZE_KILOBYTES // 2)
        assert second.size_low == MAX_SIZE_KILOBYTES // 2 + 1

    def test_unsplittable(self):
        """One second and one kilobyte cannot be split."""
        assert SearchPartition(5, 5, size_low=3, size_high=3).split() is None

    def test_build_query(self):
        """The base qualifiers come first."""
        query = build_query("language:Lean", SearchPartition(START, START))
        assert query.startswith("language:Lean created:")
        assert format_timestamp(START) in query


class TestPlanPartitions:
    """Planning against a synthetic index."""

    def test_small_search_is_one_partition(self):
        """A search under the cap needs no split."""
        index = FakeIndex([(START + 10, 5)] * 20)
        plan = plan_partitions("language:Lean", START, END, index.count, cap=100)
        assert [count for _, count in plan] == [20]
        assert len(index.queries) == 1

    def test_partitions_cover_every_repository_once(self):
        """Skewed creation dates are split until each part is under the cap."""
        generator = random.Random(1)
        recent = calendar.timegm((2026, 6, 1, 0, 0, 0))
        repositories = [
            (generator.randint(START, END), generator.randint(0, 5000))
            for _ in range(800)
        ] + [(generator.randint(recent, END), 1) for _ in range(2200)]
        index = FakeIndex(repositories)
        plan = plan_partitions("language:Lean", START, END, index.count, cap=250)
        assert all(count <= 250 for _, count in plan)
        assert sum(count for _, count in plan) == len(repositories)
        for created, size in repositories[::50]:
            assert _covered(plan, created, size) == 1
        starts = [partition.created_start for partition, _ in plan]
        assert starts == sorted(starts)

    def test_one_crowded_second_is_split_by_size(self):
        """Repositories created in the same second are split by size."""
        repositories = [(START + 100, size) for size in range(300)]
        index = FakeIndex(repositories)
        plan = plan_partitions("language:Lean", START, END, index.count, cap=100)
        assert all(count <= 100 for _, count in plan)
        assert sum(count for _, count in plan) == 300
        assert all(partition.size_high is not None for partition, _ in plan)

    def test_unsplittable_partition_is_kept(self, caplog):
        """A partition that cannot be split is kept with a warning."""
        index = FakeIndex([(START, 7)] * 5)
        plan = plan_partitions("language:Lean", START, START, index.count, cap=2)
        assert sum(count for _, count in plan) == 5
        assert "cannot be split" in caplog.text

    @pytest.mark.parametrize("cap", [1, 10])
    def test_empty_partitions_are_dropped(self, cap):
        """Empty ranges produce no partition."""
        index = FakeIndex([(START, 1), (END, 1)])
        plan = plan_partitions("language:Lean", START, END, index.count, cap=cap)
        assert sum(count for _, count in plan) == 2
        assert all(count > 0 for _, count in plan)
