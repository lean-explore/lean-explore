"""Tests for the discovery cache: renames, forgetting and old caches."""

import json
import sqlite3

import pytest

from lean_explore.extract.discovery.storage import DiscoveryStore, Failure
from tests.extract.discovery.helpers import repository_record


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """An empty cache."""
    return DiscoveryStore(tmp_path / "cache.sqlite")


def _fill_stages(store: DiscoveryStore, name: str) -> None:
    store.save_stage("probes", name, "p", {"commit": "c"})
    store.save_stage("sources", name, "c", {"revision": "c"})
    store.save_stage("classifications", name, "f", {"category": "library"})


def _stage_names(store: DiscoveryStore) -> set[str]:
    names: set[str] = set()
    for table in ("probes", "sources", "classifications"):
        names |= set(store.stage(table))
    return names | set(store.failures("sources"))


def test_forgetting_needs_two_full_listings_in_a_row(store):
    """One listing that misses a repository does not drop it; two do."""
    store.save_repositories(
        [repository_record("a/Kept"), repository_record("a/Gone")], "full-1"
    )
    _fill_stages(store, "a/gone")
    store.save_failure("sources", "a/gone", Failure("c", 1, "2026-12-19", "x", ""))
    store.save_repositories([repository_record("a/Kept")], "full-2")
    assert store.forget_unseen("full-2") == 0
    assert store.repository_count() == 2
    store.save_repositories([repository_record("a/Kept")], "full-3")
    assert store.forget_unseen("full-3") == 1
    assert [record["key"] for record in store.repositories()] == ["a/kept"]
    assert _stage_names(store) == set()


def test_being_listed_again_starts_the_count_anew(store):
    """A repository an incremental listing sees is not on its way out."""
    store.save_repositories([repository_record("a/Flaky")], "full-1")
    assert store.forget_unseen("full-2") == 0
    store.save_repositories([repository_record("a/Flaky")], "incremental-3")
    assert store.forget_unseen("full-4") == 0
    assert store.forget_unseen("full-5") == 1


def test_renamed_repository_replaces_its_old_name(store):
    """A repository listed under a new name keeps one row, by node identifier."""
    store.save_repositories([repository_record("a/Old", node_id="N1")], "run-1")
    _fill_stages(store, "a/old")
    store.save_repositories([repository_record("b/New", node_id="N1")], "run-2")
    assert [record["key"] for record in store.repositories()] == ["b/new"]
    assert _stage_names(store) == set()


def test_cache_of_an_older_version_is_upgraded(tmp_path):
    """Missing columns are added and node identifiers are filled in."""
    path = tmp_path / "cache.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE repositories (name TEXT PRIMARY KEY, record TEXT NOT NULL, "
        "last_seen_run TEXT NOT NULL)"
    )
    record = repository_record("a/Old", node_id="N1")
    connection.execute(
        "INSERT INTO repositories VALUES (?, ?, ?)",
        ("a/old", json.dumps(record), "full-1"),
    )
    connection.commit()
    connection.close()
    store = DiscoveryStore(path)
    assert store.repository_count() == 1
    store.save_repositories([repository_record("b/New", node_id="N1")], "full-2")
    assert [item["key"] for item in store.repositories()] == ["b/new"]
    store.close()
    assert DiscoveryStore(path).repository_count() == 1


def test_failures_round_trip_and_unknown_stage(store):
    """Failures are stored per stage and repository."""
    failure = Failure("c1", 2, "2026-12-19T00:00:00+00:00", "fetch-failed", "boom")
    store.save_failure("sources", "a/one", failure)
    assert store.failures("sources") == {"a/one": failure}
    assert store.failures("probes") == {}
    with pytest.raises(ValueError, match="Unknown stage"):
        store.save_failure("listing", "a/one", failure)


def test_search_pages_of_other_runs_can_be_dropped(store):
    """Pages of the current run survive; those of earlier runs do not."""
    store.save_search_page("run-1", "q", 1, {"items": []})
    store.save_search_page("run-2", "q", 1, {"items": [1]})
    store.drop_search_pages(keep_run="run-2")
    assert store.search_page("run-1", "q", 1) is None
    assert store.search_page("run-2", "q", 1) == {"items": [1]}
    store.drop_search_pages()
    assert store.search_page("run-2", "q", 1) is None
