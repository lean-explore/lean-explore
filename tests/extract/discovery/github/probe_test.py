"""Tests for the probe stage: batches, failures and cached probes."""

import json
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.github import (
    PROBES,
    GithubClient,
    GithubError,
    GraphqlAnswer,
    GraphqlError,
    probe_repositories,
)
from lean_explore.extract.discovery.github import probe as probe_module
from lean_explore.extract.discovery.records import MISSING_PROBE, ListedRepository
from lean_explore.extract.discovery.selection import filter_probes
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import DiscoveryStore, StageError
from tests.extract.discovery.helpers import PROBE_NODE, repository_record

SETTINGS = DiscoverySettings()


class FakeGraphql:
    """Answer probe and README queries; fail batches larger than a limit."""

    def __init__(self, limit: int = 100, broken: set[str] | None = None):
        """Fail probe batches over ``limit``; return ``broken`` nodes as empty."""
        self.limit = limit
        self.broken = broken or set()
        self.calls = 0

    def graphql(self, query, variables):
        """Return one node per id, with a not-found error for ``gone``."""
        self.calls += 1
        if "ids" not in variables:
            readmes = {
                name: {"object": {"text": "Other README"}}
                for name in (f"r{index}" for index in range(len(variables)))
            }
            return GraphqlAnswer(readmes)
        if len(variables["ids"]) > self.limit:
            raise GithubError(502, "timeout")
        nodes, errors = [], []
        for position, node_id in enumerate(variables["ids"]):
            if node_id == "gone":
                nodes.append(None)
                errors.append(GraphqlError("NOT_FOUND", ("nodes", position)))
            elif node_id in self.broken:
                nodes.append(None)
                errors.append(GraphqlError("SERVICE_UNAVAILABLE", ("nodes", position)))
            else:
                nodes.append(PROBE_NODE)
        return GraphqlAnswer({"nodes": nodes}, tuple(errors))


def _record(name: str, node_id: str) -> ListedRepository:
    return repository_record(name, node_id=node_id, pushed_at="2026-12-01")


def _records(count: int) -> list[ListedRepository]:
    return [_record(f"o/r{index}", f"n{index}") for index in range(count)]


def test_probe_repositories_halves_and_caches(tmp_path):
    """Batches are halved on timeouts and cached by push date."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = [*_records(5), _record("o/gone", "gone")]
    client = FakeGraphql(limit=2)
    outcome = probe_repositories(client, store, records, SETTINGS)
    assert (outcome.attempted, outcome.failed) == (6, 0)
    probes = store.results(PROBES)
    assert probes["o/r0"].record.readme == "Other README"
    assert probes["o/gone"].record == MISSING_PROBE
    calls = client.calls
    assert probe_repositories(client, store, records, SETTINGS).attempted == 0
    assert client.calls == calls


def test_empty_node_without_not_found_is_not_cached(tmp_path):
    """A node GitHub could not serve is a failure, not a deleted repository."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = _records(3)
    client = FakeGraphql(broken={"n1"})
    outcome = probe_repositories(client, store, records, SETTINGS)
    assert (outcome.attempted, outcome.failed) == (3, 1)
    assert set(store.results(PROBES)) == {"o/r0", "o/r2"}
    failure = store.failures("probes")["o/r1"]
    assert (failure.attempts, failure.reason) == (1, "probe-failed")
    calls = client.calls
    probe_repositories(client, store, records, SETTINGS)
    assert client.calls == calls, "the backoff holds the repository back"
    client.broken = set()
    later = datetime.now(timezone.utc) + timedelta(days=3)
    outcome = probe_repositories(client, store, records, SETTINGS, now=later)
    assert outcome.attempted == 1
    assert "o/r1" in store.results(PROBES)
    assert store.failures("probes") == {}


@pytest.mark.parametrize(
    "answer",
    [
        GithubError(502, "timeout"),
        GraphqlAnswer({"r0": None}),
        GraphqlAnswer(
            {"r0": {"object": None}}, (GraphqlError("INTERNAL", ("r0", "object")),)
        ),
    ],
)
def test_probe_whose_readme_could_not_be_read_is_not_cached(tmp_path, answer):
    """A README that failed to load is a failure, not an empty README."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    class WithoutReadmes(FakeGraphql):
        def graphql(self, query, variables):
            if "ids" in variables:
                return super().graphql(query, variables)
            if isinstance(answer, GithubError):
                raise answer
            return answer

    outcome = probe_repositories(WithoutReadmes(), store, _records(1), SETTINGS)

    assert (outcome.attempted, outcome.failed) == (1, 1)
    assert store.results(PROBES) == {}
    assert store.failures("probes")["o/r0"].reason == "probe-failed"


def test_gh_without_a_response_caches_nothing(tmp_path):
    """When gh cannot reach GitHub, no repository is recorded as missing."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command, 1, stdout="", stderr="error connecting to api.github.com"
        )

    client = GithubClient(runner=runner, sleep=lambda seconds: None)
    records = [repository_record(f"o/r{index}") for index in range(60)]
    store.save_repositories(records, "run")
    outcome = probe_repositories(client, store, records, SETTINGS, abort_after=20)
    # Batches of 25, 25 and 10 finish in any order; 20 repositories stop the stage.
    assert outcome.aborted and outcome.failed >= 25
    assert store.results(PROBES) == {}
    assert store.failures("probes") == {}, "an outage is not held against anyone"
    assert len(calls) <= 3 * 3, "no halving and a bounded number of retries"
    with pytest.raises(StageError):
        outcome.check("probe", SETTINGS)
    funnel, _ = filter_probes(store, SETTINGS)
    assert funnel.steps[-1].rejected == {"not-probed": 60}
    client.runner = lambda command, **kwargs: subprocess.CompletedProcess(
        command, 0, stdout=_graphql_output(command, kwargs), stderr=""
    )
    again = probe_repositories(client, store, records, SETTINGS)
    assert (again.attempted, again.failed) == (60, 0)


def _graphql_output(command, kwargs) -> str:
    """Answer a probe or README query as ``gh api --include`` prints it."""
    variables = json.loads(kwargs["input"])["variables"]
    if "ids" in variables:
        data = {"nodes": [PROBE_NODE for _ in variables["ids"]]}
    else:
        data = {
            name.replace("id", "r"): {"object": {"text": "R"}} for name in variables
        }
    return "HTTP/2.0 200 OK\n\n" + json.dumps({"data": data})


def test_unexpected_error_costs_one_repository(tmp_path, monkeypatch):
    """Whatever reading one node raises, the rest of its batch is saved."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    original = probe_module.normalise_probe
    seen = []

    def explode_once(node):
        seen.append(node)
        if len(seen) == 1:
            raise KeyError("unexpected shape")
        return original(node)

    monkeypatch.setattr(probe_module, "normalise_probe", explode_once)
    outcome = probe_repositories(FakeGraphql(), store, _records(6), SETTINGS, jobs=1)
    assert (outcome.attempted, outcome.failed) == (6, 1)
    assert len(store.results(PROBES)) == 5
    assert "unexpected shape" in store.failures("probes")["o/r0"].detail


class PoisonedGraphql(FakeGraphql):
    """Change the node of one repository, or fail every query that names it."""

    def __init__(self, changes: dict | None = None, status: int | None = None):
        """Set what is special about the repository ``n7``."""
        super().__init__()
        self.changes = changes or {}
        self.status = status

    def graphql(self, query, variables):
        """Answer as usual, except about ``n7``."""
        if self.status is not None and "n7" in str(variables):
            raise GithubError(self.status, "something went wrong")
        answer = super().graphql(query, variables)
        if "ids" not in variables:
            return answer
        nodes = [
            {**node, **self.changes} if name == "n7" else node
            for name, node in zip(variables["ids"], answer.data["nodes"])
        ]
        return replace(answer, data={"nodes": nodes})


@pytest.mark.parametrize(
    "manifest",
    [
        '{"packages": 5}',
        '{"packages": [{"git": "x"}, {"name": 7}, 3]}',
        "[" * 200_000,
        '{"version": ' + "9" * 5000 + "}",
    ],
    ids=["packages", "entries", "nesting", "digits"],
)
def test_malformed_manifest_says_nothing_and_harms_nobody(tmp_path, manifest):
    """The whole batch is probed, the repository with the manifest included."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    client = PoisonedGraphql({"manifest": {"text": manifest}, "lakefileToml": None})
    outcome = probe_repositories(client, store, _records(25), SETTINGS)
    assert (outcome.attempted, outcome.failed) == (25, 0)
    assert store.results(PROBES)["o/r7"].record.mathlib is None


@pytest.mark.parametrize(
    "changes",
    [
        {"toolchain": {"text": 5}},
        {"root": {"entries": [{"type": "blob"}]}},
        {"root": {"entries": "none"}},
        {"defaultBranchRef": "main"},
    ],
    ids=["text", "entry", "entries", "branch"],
)
def test_node_of_unexpected_form_is_a_failure_of_its_own(tmp_path, changes):
    """A field of another type is not taken for a missing file."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    client = PoisonedGraphql(changes)
    outcome = probe_repositories(client, store, _records(10), SETTINGS)
    assert (outcome.attempted, outcome.failed) == (10, 1)
    assert set(store.failures("probes")) == {"o/r7"}


@pytest.mark.parametrize("status", [200, 500, 502, 504])
def test_repository_that_breaks_its_query_fails_alone(tmp_path, status):
    """A batch that fails is halved until the repository at fault is alone."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    client = PoisonedGraphql(status=status)
    outcome = probe_repositories(client, store, _records(25), SETTINGS)
    assert (outcome.attempted, outcome.failed) == (25, 1)
    assert set(store.failures("probes")) == {"o/r7"}
    assert len(store.results(PROBES)) == 24


def test_part_of_a_node_that_could_not_be_read_is_a_failure(tmp_path):
    """A field that is null because of an error is not taken for a missing file."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    class PartialGraphql(PoisonedGraphql):
        def graphql(self, query, variables):
            answer = super().graphql(query, variables)
            if "ids" not in variables:
                return answer
            path = ("nodes", variables["ids"].index("n7"), "toolchain")
            error = GraphqlError("SERVICE_UNAVAILABLE", path)
            return replace(answer, errors=(error,))

    client = PartialGraphql({"toolchain": None})
    outcome = probe_repositories(client, store, _records(10), SETTINGS)
    assert (outcome.attempted, outcome.failed) == (10, 1)
    assert "o/r7" not in store.results(PROBES)


def test_answer_that_does_not_match_the_query_is_a_failure(tmp_path):
    """Nodes that cannot be assigned to repositories are never stored."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    class Short(FakeGraphql):
        def graphql(self, query, variables):
            return GraphqlAnswer({"nodes": []})

    outcome = probe_repositories(Short(), store, _records(4), SETTINGS)
    assert (outcome.attempted, outcome.failed) == (4, 4)
    assert store.results(PROBES) == {}


@pytest.mark.parametrize("count", [9, 350])
def test_outage_of_any_size_is_an_error_and_delays_nothing(tmp_path, count):
    """No repository is blamed, and a rerun attempts all of them at once."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    class Offline(FakeGraphql):
        def graphql(self, query, variables):
            raise GithubError(0, "could not resolve host")

    now = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
    records = _records(count)
    outcome = probe_repositories(Offline(), store, records, SETTINGS, now=now)
    with pytest.raises(StageError):
        outcome.check("probe", SETTINGS)
    assert store.failures("probes") == {}
    later = now + timedelta(minutes=5)
    again = probe_repositories(FakeGraphql(), store, records, SETTINGS, now=later)
    assert (again.attempted, again.failed) == (count, 0)


def test_a_push_makes_a_cached_probe_stale(tmp_path):
    """A repository pushed since its probe is probed again, and only that one."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = _records(3)
    probe_repositories(FakeGraphql(), store, records, SETTINGS)
    records[1] = replace(records[1], pushed_at="2026-12-02")
    assert probe_repositories(FakeGraphql(), store, records, SETTINGS).attempted == 1
    assert store.results(PROBES)["o/r1"].input_key == "2026-12-02"


def test_stage_that_cannot_store_a_result_does_not_go_on(tmp_path, monkeypatch):
    """A local error ends the stage without asking about the other batches."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    def full(*arguments):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save_result", full)
    client = FakeGraphql()
    original = client.graphql

    def slow(query, variables):
        time.sleep(0.05)
        return original(query, variables)

    client.graphql = slow
    with pytest.raises(OSError, match="disk full"):
        probe_repositories(client, store, _records(1000), SETTINGS, jobs=1)
    assert client.calls < 40, "two queries for each of forty batches otherwise"
