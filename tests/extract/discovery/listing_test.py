"""Tests for listing repositories through a fake search API."""

import calendar
import re
from types import SimpleNamespace

import pytest

from lean_explore.extract.discovery.listing import (
    list_repositories,
    normalise_repository,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.store import DiscoveryStore

_CREATED = re.compile(r"created:(\S+)\.\.(\S+)")


def _seconds(timestamp: str) -> int:
    parts = [int(part) for part in re.findall(r"\d+", timestamp)]
    return calendar.timegm((*parts, 0, 0, 0))


def _item(index: int, created: int) -> dict:
    stamp = f"{created}"
    return {
        "full_name": f"Owner/Repo{index}",
        "node_id": f"N{index}",
        "html_url": f"https://github.com/Owner/Repo{index}",
        "clone_url": f"https://github.com/Owner/Repo{index}.git",
        "stargazers_count": index,
        "license": {"spdx_id": "MIT", "key": "mit"},
        "created_at": stamp,
        "pushed_at": stamp,
        "size": 100,
        "default_branch": "main",
        "topics": ["lean4"],
    }


class FakeSearch:
    """Serve search pages over repositories created at given seconds."""

    def __init__(self, created: list[int]):
        """Create one repository per creation second."""
        self.items = [_item(index, second) for index, second in enumerate(created)]
        self.request_count = 0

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
        body = {
            "total_count": len(matching),
            "incomplete_results": False,
            "items": page,
        }
        return SimpleNamespace(body=body)


def test_normalise_repository():
    """Search items are flattened and keyed by lowercase name."""
    record = normalise_repository(_item(3, 0), "2026-12-15T00:00:00Z")
    assert record["key"] == "owner/repo3"
    assert record["licence"] == "MIT"
    assert record["stars"] == 3
    assert record["archived"] is False


class Interrupted(RuntimeError):
    """Raised by the fake search to simulate a crash."""


def test_list_repositories_partitions_and_resumes(tmp_path):
    """Each repository is saved once, a crashed run resumes, gone ones are dropped."""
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
    assert list_repositories(search, store, settings, "full-1", now=now) == 2500
    uninterrupted = FakeSearch([start + index * 3600 for index in range(2500)])
    list_repositories(
        uninterrupted, DiscoveryStore(tmp_path / "b.sqlite"), settings, "x", now=now
    )
    assert search.request_count == uninterrupted.request_count
    assert store.repository_count() == 2500
    search.items = search.items[:2000]
    assert list_repositories(search, store, settings, "full-2", now=now) == 2000
    assert store.repository_count() == 2000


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
