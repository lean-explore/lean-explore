"""Tests for the probe stage: batches, failures and cached probes."""

import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.github import (
    GithubClient,
    GithubError,
    probe_repositories,
)
from lean_explore.extract.discovery.github import probe as probe_module
from lean_explore.extract.discovery.selection import evaluate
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
        """Return README texts for a README query."""
        return self.graphql_with_errors(query, variables)[0]

    def graphql_with_errors(self, query, variables):
        """Return one node per id, with a not-found error for ``gone``."""
        self.calls += 1
        if "ids" not in variables:
            readmes = {
                name: {"object": {"text": "Other README"}}
                for name in ("r0", "r1", "r2", "r3", "r4")
            }
            return readmes, []
        if len(variables["ids"]) > self.limit:
            raise GithubError(502, "timeout")
        nodes, errors = [], []
        for position, node_id in enumerate(variables["ids"]):
            if node_id == "gone":
                nodes.append(None)
                errors.append({"type": "NOT_FOUND", "path": ["nodes", position]})
            elif node_id in self.broken:
                nodes.append(None)
                errors.append(
                    {"type": "SERVICE_UNAVAILABLE", "path": ["nodes", position]}
                )
            else:
                nodes.append(PROBE_NODE)
        return {"nodes": nodes}, errors


def _records(count: int) -> list[dict]:
    return [
        {"key": f"o/r{index}", "node_id": f"n{index}", "pushed_at": "2026-12-01"}
        for index in range(count)
    ]


def test_probe_repositories_halves_and_caches(tmp_path):
    """Batches are halved on timeouts and cached by push date."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = [
        *_records(5),
        {"key": "o/gone", "node_id": "gone", "pushed_at": "2026-12-01"},
    ]
    client = FakeGraphql(limit=2)
    outcome = probe_repositories(client, store, records, SETTINGS)
    assert (outcome.attempted, outcome.failed) == (6, 0)
    probes = store.stage("probes")
    assert probes["o/r0"][1]["readme"] == "Other README"
    assert probes["o/gone"][1]["missing"] is True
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
    assert set(store.stage("probes")) == {"o/r0", "o/r2"}
    failure = store.failures("probes")["o/r1"]
    assert (failure.attempts, failure.reason) == (1, "probe-failed")
    calls = client.calls
    probe_repositories(client, store, records, SETTINGS)
    assert client.calls == calls, "the backoff holds the repository back"
    client.broken = set()
    later = datetime.now(timezone.utc) + timedelta(days=3)
    outcome = probe_repositories(client, store, records, SETTINGS, now=later)
    assert outcome.attempted == 1
    assert "o/r1" in store.stage("probes")
    assert store.failures("probes") == {}


@pytest.mark.parametrize("answer", [GithubError(502, "timeout"), {"r0": None}])
def test_probe_whose_readme_could_not_be_read_is_not_cached(tmp_path, answer):
    """A README that failed to load is a failure, not an empty README."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")

    class WithoutReadmes(FakeGraphql):
        def graphql(self, query, variables):
            if isinstance(answer, GithubError):
                raise answer
            return answer

    outcome = probe_repositories(WithoutReadmes(), store, _records(1), SETTINGS)

    assert (outcome.attempted, outcome.failed) == (1, 1)
    assert store.stage("probes") == {}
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
    outcome = probe_repositories(client, store, records, SETTINGS, abort_after=2)
    # Batches of 25, 25 and 10 finish in any order; two of them stop the stage.
    assert outcome.aborted and outcome.failed >= 35
    assert store.stage("probes") == {}
    assert store.failures("probes") == {}, "an outage is not held against anyone"
    assert len(calls) <= 3 * 3, "no halving and a bounded number of retries"
    with pytest.raises(StageError):
        outcome.check("probe", SETTINGS)
    funnel, _ = evaluate(store, SETTINGS, through="probe")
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


def test_unexpected_error_in_a_batch_does_not_end_the_stage(tmp_path, monkeypatch):
    """A batch that raises is counted as failed; the other batches are saved."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    monkeypatch.setattr(probe_module, "BATCH_SIZE", 2)
    original = probe_module.normalise_probe
    seen = []

    def explode_once(node, pushed_at):
        seen.append(pushed_at)
        if len(seen) == 1:
            raise KeyError("unexpected shape")
        return original(node, pushed_at)

    monkeypatch.setattr(probe_module, "normalise_probe", explode_once)
    outcome = probe_repositories(FakeGraphql(), store, _records(6), SETTINGS, jobs=1)
    assert (outcome.attempted, outcome.failed) == (6, 2)
    assert len(store.stage("probes")) == 4
