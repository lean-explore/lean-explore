"""Tests for the discovery cache: records, renames, forgetting and failures."""

import json
from dataclasses import asdict

import pytest

from lean_explore.extract.discovery.classify import CLASSIFICATIONS
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.records import Refusal, SourceLimits
from lean_explore.extract.discovery.sources import SOURCES
from lean_explore.extract.discovery.storage import (
    DiscoveryStore,
    Failure,
    StageResult,
    current_record,
)
from tests.extract.discovery.helpers import (
    classification_record,
    probe_record,
    repository_record,
    sources_record,
)


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """An empty cache."""
    return DiscoveryStore(tmp_path / "cache.sqlite")


def _fill_stages(store: DiscoveryStore, name: str) -> None:
    store.save_result(PROBES, name, "p", probe_record("c"))
    store.save_result(SOURCES, name, "c", sources_record("c", 40))
    store.save_result(CLASSIFICATIONS, name, "f", classification_record())


def _stage_names(store: DiscoveryStore) -> set[str]:
    names: set[str] = set()
    for stage in (PROBES, SOURCES, CLASSIFICATIONS):
        names |= set(store.results(stage))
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
    assert list(store.repositories()) == ["a/kept"]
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
    assert list(store.repositories()) == ["b/new"]
    assert _stage_names(store) == set()


def test_records_round_trip(store):
    """What is read back equals what was stored, nested types included."""
    limits = SourceLimits(1, 2, 3, 4, 5)
    repository = repository_record("A/One", topics=("lean4",), mirror_url="https://x")
    summary = sources_record("c", 40, refusal=Refusal("too-large", "x", limits))
    store.save_repositories([repository], "run")
    store.save_result(PROBES, "a/one", None, probe_record("c", readme="é \x00 ∀"))
    store.save_result(SOURCES, "a/one", "c", summary)
    store.save_result(CLASSIFICATIONS, "a/one", "f", classification_record())
    assert store.repositories() == {"a/one": repository}
    probe = StageResult(None, probe_record("c", readme="é \x00 ∀"))
    assert store.results(PROBES) == {"a/one": probe}
    assert store.results(SOURCES) == {"a/one": StageResult("c", summary)}
    verdict = StageResult("f", classification_record())
    assert store.results(CLASSIFICATIONS) == {"a/one": verdict}


@pytest.mark.parametrize(
    "text",
    ["{ truncated", "null", '{"stars": 1, "missing": "no"}', "[" * 200_000],
    ids=["syntax", "null", "type", "nesting"],
)
def test_record_of_another_form_counts_as_no_result(store, text):
    """A row that cannot be read is left out; the others are returned."""
    names = ("a/one", "a/two")
    store.save_repositories([repository_record(name) for name in names], "run")
    for name in names:
        store.save_result(PROBES, name, "p", probe_record("c"))
    with store.connection as connection:
        for table in ("repositories", "probes"):
            connection.execute(
                f"UPDATE {table} SET record = ? WHERE name = 'a/one'", (text,)
            )
    assert store.repositories() == {"a/one": None, "a/two": repository_record("a/two")}
    assert set(store.results(PROBES)) == {"a/two"}


def test_fields_a_record_does_not_have_are_ignored(store):
    """A record with one more field, as an older version wrote it, is read."""
    probe = probe_record("c")
    store.save_result(PROBES, "a/one", "p", probe)
    text = json.dumps({**asdict(probe), "pushed_at": "p"})
    with store.connection as connection:
        connection.execute("UPDATE probes SET record = ?", (text,))
    assert store.results(PROBES)["a/one"].record == probe


def test_current_record():
    """A result counts only for the input it was computed from."""
    result = StageResult("c1", probe_record("c1"))
    assert current_record(result, "c1") is result.record
    assert current_record(result, "c2") is None
    assert current_record(None, None) is None


def test_failures_round_trip(store):
    """Failures are stored per stage and repository."""
    failure = Failure("c1", 2, "2026-12-19T00:00:00+00:00", "fetch-failed", "boom")
    store.save_failure("sources", "a/one", failure)
    assert store.failures("sources") == {"a/one": failure}
    assert store.failures("probes") == {}


def test_search_pages_of_other_runs_can_be_dropped(store):
    """Pages of the current run survive; those of earlier runs do not."""
    store.save_search_page("run-1", "q", 1, '{"items": []}')
    store.save_search_page("run-2", "q", 1, '{"items": [1]}')
    store.drop_search_pages(keep_run="run-2")
    assert store.search_page("run-1", "q", 1) is None
    assert store.search_page("run-2", "q", 1) == '{"items": [1]}'
    store.drop_search_pages()
    assert store.search_page("run-2", "q", 1) is None
