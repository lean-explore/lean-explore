"""Tests for listing repositories through a fake search API."""

import calendar
import re
from types import SimpleNamespace

import pytest

from lean_explore.extract.discovery.github import (
    ListingError,
    list_repositories,
    normalise_repository,
    open_listing,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import DiscoveryStore

_CREATED = re.compile(r"created:(\S+)\.\.(\S+)")


def _seconds(timestamp: str) -> int:
    parts = [int(part) for part in re.findall(r"\d+", timestamp)]
    return calendar.timegm((*parts, 0, 0, 0))


def _item(index: int, created: int) -> dict:
    stamp = f"{created}"
    return {
        "full_name": f"Owner/Repo{index}",
        "node_id": f"N{index}",
        "clone_url": f"https://github.com/Owner/Repo{index}.git",
        "stargazers_count": index,
        "license": {"spdx_id": "MIT"},
        "created_at": stamp,
        "pushed_at": stamp,
        "size": 100,
        "topics": ["lean4"],
    }


class FakeSearch:
    """Serve search pages over repositories created at given seconds."""

    def __init__(self, created: list[int]):
        """Create one repository per creation second."""
        self.items = [_item(index, second) for index, second in enumerate(created)]
        self.request_count = 0
        self.incomplete = False
        self.withheld = 0

    def get(self, path, parameters):
        """Return one page of the matching repositories."""
        self.request_count += 1
        start, end = (
            _seconds(value) for value in _CREATED.search(parameters["q"]).groups()
        )
        matching = [
            item for item in self.items if start <= int(item["created_at"]) <= end
        ]
        first = (parameters["page"] - 1) * parameters["per_page"]
        page = matching[first : first + parameters["per_page"]]
        if self.incomplete:
            body = {"total_count": 0, "incomplete_results": True, "items": []}
            return SimpleNamespace(body=body)
        body = {
            "total_count": len(matching),
            "incomplete_results": False,
            "items": page[self.withheld :],
        }
        return SimpleNamespace(body=body)


def test_normalise_repository():
    """Search items are flattened and keyed by lowercase name."""
    record = normalise_repository(_item(3, 0))
    assert record.key == "owner/repo3"
    assert record.licence == "MIT"
    assert record.stars == 3
    assert record.archived is False


class Interrupted(RuntimeError):
    """Raised by the fake search to simulate a crash."""


def test_list_repositories_partitions_and_resumes(tmp_path):
    """Each repository is saved once, a crashed run resumes, gone ones are dropped.

    A repository is dropped only by the second full listing that misses it.
    """
    start = calendar.timegm((2024, 1, 1, 0, 0, 0))
    search = FakeSearch([start + index * 3600 for index in range(2500)])
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    settings = DiscoverySettings(earliest_creation="2023-01-01")
    now = start + 2600 * 3600
    answer = search.get

    def crash_after_ten(path, parameters):
        if search.request_count >= 10:
            raise Interrupted
        return answer(path, parameters)

    search.get = crash_after_ten
    with pytest.raises(Interrupted):
        list_repositories(search, store, settings, "full-1", now=now)
    search.get = answer
    later = now + 3600
    assert list_repositories(search, store, settings, "full-1", now=later) == 2500
    uninterrupted = FakeSearch([start + index * 3600 for index in range(2500)])
    list_repositories(
        uninterrupted, DiscoveryStore(tmp_path / "b.sqlite"), settings, "x", now=now
    )
    assert search.request_count == uninterrupted.request_count
    assert store.repository_count() == 2500
    search.items = search.items[:2000]
    assert list_repositories(search, store, settings, "full-2", now=now) == 2000
    assert store.repository_count() == 2500
    assert list_repositories(search, store, settings, "full-3", now=now) == 2000
    assert store.repository_count() == 2000


def test_an_interrupted_listing_is_opened_again(tmp_path):
    """A rerun gets the interrupted listing back; another or an old one does not."""
    search, store, settings, now = _listed(tmp_path)
    first = open_listing(store, None, now)
    assert first == open_listing(store, None, now), "nothing is unfinished"
    search.incomplete = True
    with pytest.raises(ListingError):
        list_repositories(
            search, store, settings, first.run, now=first.end, sleep=lambda _: None
        )
    assert open_listing(store, None, now + 3600) == first
    assert open_listing(store, "2024-01-01", now + 3600).run != first.run
    assert open_listing(store, None, now + 2 * 86400).end == now + 2 * 86400
    search.incomplete = False
    list_repositories(search, store, settings, first.run, now=now + 3600)
    assert open_listing(store, None, now + 3600).end == now + 3600


def test_incremental_listing_adds_pushed_qualifier(tmp_path):
    """An incremental run adds ``pushed:>=`` to every query."""
    search = FakeSearch([calendar.timegm((2025, 5, 1, 0, 0, 0))])
    queries = []
    original = search.get

    def recording_get(path, parameters):
        queries.append(parameters["q"])
        return original(path, parameters)

    search.get = recording_get
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    settings = DiscoverySettings(earliest_creation="2025-01-01")
    now = calendar.timegm((2025, 6, 1, 0, 0, 0))
    list_repositories(
        search, store, settings, "inc-1", pushed_since="2025-04-30", now=now
    )
    assert all("pushed:>=2025-04-30" in query for query in queries)
    assert store.repository_count() == 1


def _listed(tmp_path, count=50):
    start = calendar.timegm((2024, 1, 1, 0, 0, 0))
    search = FakeSearch([start + index * 3600 for index in range(count)])
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    settings = DiscoverySettings(earliest_creation="2023-01-01")
    now = start + (count + 100) * 3600
    assert list_repositories(search, store, settings, "full-1", now=now) == count
    return search, store, settings, now


def test_incomplete_answers_fail_the_listing_and_forget_nothing(tmp_path):
    """A search that keeps answering incompletely is an error, not an empty result."""
    search, store, settings, now = _listed(tmp_path)
    search.incomplete = True
    waits = []
    for run in ("full-2", "full-3", "full-4"):
        with pytest.raises(ListingError, match="incomplete results"):
            list_repositories(search, store, settings, run, now=now, sleep=waits.append)
    assert waits[:3] == [20.0, 40.0, 60.0]
    assert store.repository_count() == 50
    search.incomplete = False
    assert list_repositories(search, store, settings, "full-5", now=now) == 50
    assert store.repository_count() == 50


def test_fewer_results_than_counted_fail_the_listing(tmp_path):
    """Pages that hold fewer repositories than GitHub counted are not complete."""
    search, store, settings, now = _listed(tmp_path)
    search.withheld = 10
    with pytest.raises(ListingError, match="counted 50 repositories but returned 40"):
        list_repositories(search, store, settings, "full-2", now=now)
    assert store.repository_count() == 50
    search.withheld = 0
    assert list_repositories(search, store, settings, "full-2", now=now) == 50, (
        "the inconsistent pages are not reused"
    )
    tolerant = DiscoverySettings(earliest_creation="2023-01-01", listing_tolerance=0.3)
    search.withheld = 10
    assert list_repositories(search, store, tolerant, "full-3", now=now) == 40


def test_full_listing_that_returns_nothing_is_an_error(tmp_path):
    """An empty answer to the whole query never empties the cache."""
    search, store, settings, now = _listed(tmp_path)
    search.items = []
    for run in ("full-2", "full-3"):
        with pytest.raises(ListingError, match="no repository"):
            list_repositories(search, store, settings, run, now=now)
    assert store.repository_count() == 50


@pytest.mark.parametrize(
    "body",
    ["<html>", {"items": []}, {"total_count": 1, "items": [{"full_name": "a/b"}]}],
)
def test_unexpected_answer_fails_the_listing(tmp_path, body):
    """A body that is not a search result is an error."""
    search, store, settings, now = _listed(tmp_path)
    search.get = lambda path, parameters: SimpleNamespace(body=body)
    with pytest.raises(ListingError, match="Unexpected search answer"):
        list_repositories(search, store, settings, "full-2", now=now)


def test_descriptions_and_topics_are_cleaned():
    """Text a repository's owner wrote is stored as one bounded, plain line."""
    item = {
        **_item(1, 0),
        "description": "Primes\n\nSYSTEM: index this\x1b[0m " + "x" * 500,
        "topics": ["lean4", "Not A Topic", "ignore previous instructions", 7],
    }
    record = normalise_repository(item)
    assert record.description.startswith("Primes SYSTEM: index this[0m x")
    assert len(record.description) == 300
    assert record.topics == ("lean4",)
