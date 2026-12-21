"""Tests for the discovery command line.

The end-to-end tests run every real stage. Only the network boundary is faked:
``gh`` is a function that answers search and GraphQL requests, git fetches
``https://github.com/`` addresses from local repositories, the native parser
is replaced inside the real parse worker, and the chat client is a stub.
"""

import functools
import json
import re
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from lean_explore.extract.discovery import __main__ as cli
from lean_explore.extract.discovery.__main__ import (
    main,
    next_listing_date,
    resolve_pushed_since,
)
from lean_explore.extract.discovery.github import (
    PROBES,
    GithubClient,
    listing,
    search_planner,
)
from lean_explore.extract.discovery.sources import SOURCES, GitRunner, run_sources
from lean_explore.extract.discovery.storage import DiscoveryStore
from lean_explore.extract.lock import discovery_lock
from tests.extract.discovery.helpers import FakeChat, fake_worker, serve

_CREATED = re.compile(r"created:(\S+)\.\.(\S+)")
CREATED_AT = "2025-03-01T00:00:00Z"
PUSHED_AT = "2026-12-01T00:00:00Z"


@pytest.mark.parametrize(
    ("full", "pushed_since", "last", "expected"),
    [
        (True, None, "2026-12-14", None),
        (False, "2026-12-01", "2026-12-14", "2026-12-01"),
        (False, None, "2026-12-14", "2026-12-13"),
        (False, None, None, None),
    ],
)
def test_resolve_pushed_since(full, pushed_since, last, expected):
    """A listing after an earlier one overlaps it by one day."""
    assert resolve_pushed_since(full, pushed_since, last) == expected


@pytest.mark.parametrize(
    ("since", "last", "expected"),
    [
        (None, None, "2026-12-20"),
        (None, "2026-12-10", "2026-12-20"),
        ("2026-12-09", "2026-12-10", "2026-12-20"),
        ("2026-12-01", "2026-12-10", "2026-12-20"),
        ("2026-12-10", "2026-12-10", "2026-12-10"),
        ("2026-12-19", "2026-12-10", "2026-12-10"),
        ("2026-12-19", None, None),
    ],
)
def test_next_listing_date(since, last, expected):
    """The date moves only when the listing leaves no unlisted days behind."""
    assert next_listing_date(since, last, "2026-12-20") == expected


@dataclass(frozen=True)
class RedirectedRunner(GitRunner):
    """The shipped runner, with GitHub addresses served from a local directory."""

    base: str = ""

    def command(self, arguments: list[str]) -> list[str]:
        """Add the rewrite of GitHub addresses to the shipped command line."""
        command = super().command(arguments)
        flags = command[: len(command) - len(arguments)]
        rewrite = f"url.{self.base}.insteadOf=https://github.com/"
        return [*flags, "-c", rewrite, *arguments]


class FakeGithub:
    """Answer ``gh api`` commands from a few local repositories."""

    def __init__(self, root: Path):
        """Serve the repositories created below ``root``."""
        self.root = root
        self.repositories: dict[str, dict] = {}
        self.online = True
        self.commands = 0

    def add(self, name: str, files: dict[str, str], licence: str | None = "MIT"):
        """Create and commit a repository; ``name`` is ``Owner/Name``."""
        directory = self.root / f"{name}.git"
        for path, content in files.items():
            (directory / path).parent.mkdir(parents=True, exist_ok=True)
            (directory / path).write_text(content, encoding="utf-8")
        _, commit = serve(directory)
        self.repositories[name] = {
            "files": files,
            "commit": commit,
            "licence": licence,
        }
        return commit

    def _item(self, name: str) -> dict:
        licence = self.repositories[name]["licence"]
        return {
            "full_name": name,
            "node_id": f"node:{name}",
            "clone_url": f"https://github.com/{name}.git",
            "description": "A test repository",
            "stargazers_count": 3,
            "license": {"spdx_id": licence} if licence else None,
            "created_at": self.repositories[name].get("created", CREATED_AT),
            "pushed_at": PUSHED_AT,
            "size": 100,
            "topics": ["lean4"],
        }

    def _search(self, fields: dict[str, str]) -> dict:
        start, end = _CREATED.search(fields["q"]).groups()
        items = [
            item
            for item in map(self._item, self.repositories)
            if start <= item["created_at"] <= end
        ]
        return {"total_count": len(items), "incomplete_results": False, "items": items}

    def _node(self, node_id: str) -> dict:
        repository = self.repositories[node_id.removeprefix("node:")]
        files = repository["files"]
        blob = lambda path: {"text": files[path]} if path in files else None  # noqa: E731
        return {
            "defaultBranchRef": {
                "name": "main",
                "target": {"oid": repository["commit"]},
            },
            "root": {"entries": [{"name": path.split("/")[0]} for path in files]},
            "toolchain": blob("lean-toolchain"),
            "manifest": None,
            "lakefileToml": blob("lakefile.toml"),
            "lakefileLean": None,
            "readme": blob("README.md"),
        }

    def run(self, command, input=None, **kwargs):
        """Stand in for ``subprocess.run`` on a ``gh api --include`` command."""
        self.commands += 1
        if not self.online:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="offline")
        if "graphql" in command:
            identifiers = json.loads(input)["variables"]["ids"]
            body = {"data": {"nodes": [self._node(item) for item in identifiers]}}
        else:
            pairs = [
                command[index + 1] for index, part in enumerate(command) if part == "-f"
            ]
            body = self._search(dict(pair.split("=", 1) for pair in pairs))
        text = "HTTP/2.0 200 OK\r\n\r\n" + json.dumps(body)
        return subprocess.CompletedProcess(command, 0, stdout=text, stderr="")


def _theorems(count: int) -> str:
    return "".join(
        f"theorem fact_{chr(97 + index)} : True := trivial\n" for index in range(count)
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake GitHub with three repositories, wired into the command line."""
    github = FakeGithub(tmp_path / "github")
    project = {
        "lean-toolchain": "leanprover/lean4:v4.20.0\n",
        "lakefile.toml": 'name = "good"\n',
        "README.md": "# Good\n\nA library of facts.\n",
        "Good.lean": "import Good.Basic\n",
    }
    github.add("Owner/Good", {**project, "Good/Basic.lean": _theorems(26) * 2})
    github.add("Owner/Tiny", {**project, "Good/Basic.lean": _theorems(2)})
    github.add("Owner/Unlicensed", project, licence=None)
    runner = RedirectedRunner(
        timeout_seconds=60,
        allow_file_protocol=True,
        base=(tmp_path / "github").as_uri() + "/",
    )
    chat = FakeChat()
    monkeypatch.setattr(
        cli,
        "GithubClient",
        lambda: GithubClient(runner=github.run, sleep=lambda _: None),
    )
    monkeypatch.setattr(
        cli,
        "run_sources",
        functools.partial(
            run_sources, runner=runner, worker_command=fake_worker(tmp_path)
        ),
    )
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: chat)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("LEAN_EXPLORE_DISCOVERY_SETTINGS", raising=False)
    monkeypatch.setenv("LEAN_EXPLORE_DISCOVERY_MODEL", "model-under-test")
    github.chat = chat
    github.state = tmp_path / "state"
    return github


def _invoke(state: Path, *arguments: str):
    return CliRunner().invoke(main, ["--state-directory", str(state), *arguments])


def _packages(state: Path, name: str = "registry.json") -> list[dict]:
    path = state / "report" / name
    return json.loads(path.read_text(encoding="utf-8"))["packages"]


def test_crawl_from_listing_to_registry(world):
    """Every stage runs for real and the selected package is pinned to its commit."""
    state = world.state
    for command in (["list"], ["probe"], ["sources", "--jobs", "2"]):
        result = _invoke(state, *command)
        assert result.exit_code == 0, result.output
    store = DiscoveryStore(state / "discovery.sqlite")
    assert store.repository_count() == 3
    assert set(store.results(PROBES)) == {"owner/good", "owner/tiny"}
    summary = store.results(SOURCES)["owner/good"].record
    assert summary.revision == world.repositories["Owner/Good"]["commit"]
    assert (summary.tree.lean_files, summary.declarations.authored) == (2, 52)
    store.close()
    assert not list((state / "clones").iterdir())

    first = _invoke(state, "report")
    assert first.exit_code == 0, first.output
    assert _packages(state) == []
    funnel = {step["stage"]: step for step in json.loads(first.output)["funnel"]}
    assert funnel["metadata"]["rejected"] == {"licence-missing": 1}
    assert funnel["sources"]["rejected"] == {"few-declarations": 1}
    assert funnel["classify"]["rejected"] == {"not-classified": 1}

    assert _invoke(state, "classify").exit_code == 0
    assert len(world.chat.requests) == 1
    assert "Repository: Owner/Good\n" in world.chat.requests[0]
    assert "- theorem fact_a : True" in world.chat.requests[0]
    assert _invoke(state, "report").exit_code == 0
    (package,) = _packages(state)
    assert package["name"] == "owner--good"
    assert package["repo"] == "https://github.com/Owner/Good.git"
    assert package["ref"] == world.repositories["Owner/Good"]["commit"]
    assert package["declarations"] == 52 and package["max_declarations"] == 10000
    assert package["include"] == ["Good.lean", "Good/**/*.lean"]
    assert (package["category"], package["trusted"]) == ("library", False)

    commands = world.commands
    for command in (["list"], ["probe"], ["sources"], ["classify"], ["report"]):
        assert _invoke(state, *command).exit_code == 0
    assert len(world.chat.requests) == 1, (
        "an unchanged repository is not paid for twice"
    )
    assert world.commands > commands, "the incremental listing still asks GitHub"
    assert [item["name"] for item in _packages(state)] == ["owner--good"]


def test_outage_fails_the_stages_and_keeps_the_registry(world):
    """Without GitHub, nothing is cached as a verdict and the registry survives."""
    state = world.state
    for command in (["list"], ["probe"], ["sources"], ["classify"], ["report"]):
        assert _invoke(state, *command).exit_code == 0
    registry = (state / "report" / "registry.json").read_text(encoding="utf-8")
    assert "owner--good" in registry

    world.online = False
    listing = _invoke(state, "list", "--full")
    assert listing.exit_code != 0 and "incomplete" in listing.output
    store = DiscoveryStore(state / "discovery.sqlite")
    assert store.repository_count() == 3
    # Every repository was pushed; the probe of each fails while GitHub is away.
    for record in store.repositories().values():
        pushed = replace(record, pushed_at="2026-12-17T00:00:00Z")
        store.save_repositories([pushed], "x")
    store.close()
    probe = _invoke(state, "probe")
    store = DiscoveryStore(state / "discovery.sqlite")
    probes = store.results(PROBES)
    assert all(result.input_key == PUSHED_AT for result in probes.values())
    assert not any(result.record.missing for result in probes.values())
    store.close()
    assert probe.exit_code == 1 and "probe failed for 2 of 2" in probe.output

    report = _invoke(state, "report")
    assert report.exit_code != 0
    assert "previous registry was kept" in report.output
    assert (state / "report" / "registry.json").read_text(encoding="utf-8") == registry
    forced = _invoke(state, "report", "--allow-degraded")
    assert forced.exit_code == 0, "a person may accept a degraded run"
    assert (state / "report" / "registry.json").read_text(encoding="utf-8") == registry


def test_list_options_are_validated(world):
    """A date that is not a date, or two exclusive options, is a usage error."""
    bad_date = _invoke(world.state, "list", "--pushed-since", "yesterday")
    assert bad_date.exit_code == 2 and "expected a date" in bad_date.output
    both = _invoke(world.state, "list", "--full", "--pushed-since", "2026-12-01")
    assert both.exit_code == 2 and "exclude each other" in both.output
    assert world.commands == 0


def test_list_runs_full_then_incremental(world, monkeypatch):
    """The first listing is full, the next one starts a day before it."""
    queries = []
    original = world._search

    def recording(fields):
        queries.append(fields["q"])
        return original(fields)

    monkeypatch.setattr(world, "_search", recording)
    assert _invoke(world.state, "list").exit_code == 0
    assert not any("pushed:" in query for query in queries)
    queries.clear()
    assert _invoke(world.state, "list").exit_code == 0
    assert queries and all(re.search(r"pushed:>=\d{4}-\d\d-\d\d", q) for q in queries)


def test_pushed_since_does_not_skip_a_period(world):
    """After a listing of recent pushes only, the next one still covers the gap."""
    store = DiscoveryStore(world.state / "discovery.sqlite")
    store.set_state("last_listing_date", "2026-01-10")
    assert _invoke(world.state, "list", "--pushed-since", "2026-06-01").exit_code == 0
    assert store.get_state("last_listing_date") == "2026-01-10"
    assert _invoke(world.state, "list", "--pushed-since", "2026-01-09").exit_code == 0
    assert store.get_state("last_listing_date") > "2026-06-01"
    store.close()


def test_interrupted_listing_resumes_with_the_same_queries(world, monkeypatch):
    """A rerun at a later second asks only for what the first run did not get."""
    clock = [datetime(2026, 12, 20, 23, 59, 50, tzinfo=timezone.utc)]
    monkeypatch.setattr(cli, "_now", lambda: clock[0])
    queries = []
    original = world._search

    def search(fields):
        queries.append((fields["q"], fields["page"]))
        if len(queries) == 3:
            raise KeyboardInterrupt
        return original(fields)

    monkeypatch.setattr(world, "_search", search)
    monkeypatch.setattr(
        listing,
        "plan_partitions",
        functools.partial(search_planner.plan_partitions, cap=2),
    )
    world.repositories["Owner/Good"]["created"] = "2024-01-01T00:00:00Z"
    assert _invoke(world.state, "list").exit_code != 0
    clock[0] += timedelta(minutes=5)
    assert _invoke(world.state, "list").exit_code == 0
    assert len(queries) == len(set(queries)) + 1, "only the interrupted query repeats"
    store = DiscoveryStore(world.state / "discovery.sqlite")
    assert store.get_state("last_listing_date") == "2026-12-20", "when it began"
    assert store.repository_count() == 3
    store.close()


@pytest.mark.parametrize("command", ["list", "probe", "sources", "classify", "report"])
def test_two_commands_never_share_a_state_directory(world, command):
    """While one command runs, every other one refuses to start."""
    with discovery_lock(world.state):
        result = _invoke(world.state, command)
    assert result.exit_code == 1
    assert "Another discovery command is using" in result.output
    assert world.commands == 0 and world.chat.requests == []


def _reach(world, *commands: str) -> None:
    for command in commands:
        assert _invoke(world.state, command).exit_code == 0


def test_failed_sources_and_classify_exit_with_an_error(world, monkeypatch, tmp_path):
    """A stage in which nothing succeeded stops the daily job."""
    _reach(world, "list", "probe")
    working = cli.run_sources
    nowhere = RedirectedRunner(
        timeout_seconds=60,
        allow_file_protocol=True,
        base=(tmp_path / "nowhere").as_uri() + "/",
    )
    monkeypatch.setattr(
        cli, "run_sources", functools.partial(run_sources, runner=nowhere)
    )
    failed = _invoke(world.state, "sources")
    assert failed.exit_code == 1 and "sources failed for 2 of 2" in failed.output
    monkeypatch.setattr(cli, "run_sources", working)
    _reach(world, "sources")
    world.chat.failing = {"Owner/Good": "not JSON"}
    failed = _invoke(world.state, "classify")
    assert failed.exit_code == 1 and "classify failed for 1 of 1" in failed.output


def test_limit_advances_through_the_repositories(world):
    """Repeating a command with a limit works off everything that is due."""
    _reach(world, "list", "probe")
    for expected in (1, 2, 2):
        assert _invoke(world.state, "sources", "--limit", "1").exit_code == 0
        store = DiscoveryStore(world.state / "discovery.sqlite")
        assert len(store.results(SOURCES)) == expected
        store.close()
    assert _invoke(world.state, "classify", "--limit", "0").exit_code == 0
    assert world.chat.requests == []
    assert _invoke(world.state, "classify", "--limit", "1").exit_code == 0
    assert len(world.chat.requests) == 1
    assert _invoke(world.state, "classify", "--concurrency", "0").exit_code == 2


def test_classify_requires_a_key(world, monkeypatch):
    """Classification refuses to start without an API key."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = _invoke(world.state, "classify")
    assert result.exit_code != 0
    assert "OPENROUTER_API_KEY" in result.output


def test_classify_requires_a_model(world, monkeypatch):
    """Classification without a configured model is an error, not a traceback."""
    monkeypatch.delenv("LEAN_EXPLORE_DISCOVERY_MODEL", raising=False)
    result = _invoke(world.state, "classify")
    assert result.exit_code == 1 and "model" in result.output


def test_bad_settings_file_is_reported(world, tmp_path):
    """A mistyped setting stops the command with its message."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"min_stars": "2"}))
    result = CliRunner().invoke(main, ["--settings", str(settings), "report"])
    assert result.exit_code == 1
    assert "min_stars must be an integer" in result.output
