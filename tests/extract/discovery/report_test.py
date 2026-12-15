"""Tests for the funnel, the registry entries and the written report."""

import json
import re
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from lean_explore.extract.discovery.funnel import declaration_volume, evaluate
from lean_explore.extract.discovery.registry import (
    package_name,
    registry_entry,
    source_globs,
    summary_table,
)
from lean_explore.extract.discovery.report import write_report
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SUMMARY_VERSION
from lean_explore.extract.discovery.stages import (
    Prompt,
    build_prompts,
    classify_prompts,
    is_current,
    run_sources,
)
from lean_explore.extract.discovery.store import DiscoveryStore

SETTINGS = DiscoverySettings(min_declarations=10, declaration_cap=100)


def _record(name: str, **overrides) -> dict:
    record = {
        "key": name.lower(),
        "full_name": name,
        "clone_url": f"https://github.com/{name}.git",
        "description": "",
        "topics": [],
        "licence": "MIT",
        "size_kilobytes": 100,
        "stars": 2,
        "forks": 0,
        "created_at": "2025-01-01T00:00:00Z",
        "pushed_at": "2026-12-01T00:00:00Z",
        "default_branch": "main",
        "archived": False,
    }
    return {**record, **overrides}


def _probe(commit: str, **overrides) -> dict:
    probe = {
        "pushed_at": "2026-12-01T00:00:00Z",
        "commit": commit,
        "branch": "main",
        "toolchain": "leanprover/lean4:v4.20.0",
        "has_lakefile": True,
        "root_entries": ["Lib", "Lib.lean"],
        "mathlib": {"rev": "abc", "input_rev": "v4.20.0"},
        "readme": "A library.",
    }
    return {**probe, **overrides}


def _sources(commit: str, declarations: int) -> dict:
    return {
        "revision": commit,
        "lean_files": 5,
        "top_level_sources": {"Lib": 4, "Lib.lean": 1},
        "vendored_directories": [".lake"],
        "registered_shares": {},
        "numbered_file_share": 0.0,
        "numbered_name_share": 0.0,
        "declarations": declarations + 5,
        "indexed_declarations": declarations,
        "summary_version": SUMMARY_VERSION,
        "samples": ["theorem a : True"],
    }


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """A cache with one repository stopped at each stage."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = [
        _record("a/Big"),
        _record("a/Small"),
        _record("a/Unlicensed", licence=None),
        _record("a/Old"),
        _record("a/Unprobed"),
        _record("a/Unparsed"),
    ]
    store.save_repositories(records, "run")
    for name, commit in [("a/big", "c1"), ("a/small", "c2"), ("a/unparsed", "c4")]:
        store.save_stage("probes", name, "2026-12-01T00:00:00Z", _probe(commit))
    old = _probe("c3", toolchain="leanprover/lean4:v4.2.0")
    store.save_stage("probes", "a/old", "2026-12-01T00:00:00Z", old)
    store.save_stage("sources", "a/big", "c1", _sources("c1", 250))
    store.save_stage("sources", "a/small", "c2", _sources("c2", 3))
    return store


def test_funnel(store):
    """Each stage counts what it removed, including unfinished work."""
    funnel, candidates = evaluate(store, SETTINGS)
    rows = {step.stage: (step.remaining, dict(step.rejected)) for step in funnel.steps}
    assert rows["listed"] == (6, {})
    assert rows["metadata"] == (5, {"licence-missing": 1})
    assert rows["probe"] == (3, {"not-probed": 1, "toolchain-old": 1})
    assert rows["sources"] == (1, {"not-parsed": 1, "few-declarations": 1})
    assert [candidate.record["key"] for candidate in candidates] == ["a/big"]
    assert "licence-missing 1" in funnel.render()
    assert funnel.as_dict()[1]["rejected"] == {"licence-missing": 1}


def test_declaration_volume(store):
    """Volumes are summed with and without the cap."""
    _, candidates = evaluate(store, SETTINGS)
    assert declaration_volume(candidates, 100) == {
        "repositories": 1,
        "authored": 255,
        "declarations": 250,
        "declarations_capped": 100,
        "cap": 100,
        "over_cap": 1,
    }


def test_registry_entry_and_globs():
    """Entries carry the parsed commit, globs and no trust."""
    sources = _sources("c1", 250)
    sources["top_level_sources"]["Mathlib"] = 3
    assert source_globs(sources) == (
        ["Lib.lean", "Lib/**/*.lean"],
        [".lake/**", "Mathlib/**"],
    )
    entry = registry_entry(_record("a/Big"), _probe("c1"), sources, None)
    assert entry["name"] == "a--big"
    assert entry["ref"] == "c1"
    assert entry["trusted"] is False
    assert entry["mathlib"] == "v4.20.0"
    assert entry["classified"] is False and entry["category"] is None
    assert package_name("Some-Owner/My.Repo") == "some-owner--my.repo"
    long_name = package_name("owner/" + "r" * 120)
    assert len(long_name) == 100
    assert re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,99}", long_name)


def test_summary_table_escapes_cells():
    """Pipes in cells are escaped and rows are ordered by declarations."""
    entries = [
        {
            "name": "x",
            "stars": 1,
            "decls": 5,
            "licence": "MIT",
            "toolchain": "t:v4.1.0",
            "category": None,
            "area": None,
            "score": None,
            "reason": "a | b",
        },
        {
            "name": "y",
            "stars": 1,
            "decls": 50,
            "licence": "MIT",
            "toolchain": None,
            "category": None,
            "area": None,
            "score": None,
            "reason": None,
        },
    ]
    table = summary_table(entries)
    lines = table.splitlines()
    assert lines[2].startswith("| y |")
    assert "a \\| b" in lines[3]
    assert "| v4.1.0 |" in lines[3]


class FakeChat:
    """Answer every request with the same verdict."""

    async def generate(self, model, messages, **kwargs):
        """Return a library verdict."""
        content = json.dumps(
            {
                "category": "library",
                "area": "algebra",
                "quality": 4,
                "index": True,
                "reason": "Reusable algebra lemmas.",
            }
        )
        message = SimpleNamespace(content=content)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=message)])


async def test_classify_then_report(store, tmp_path):
    """Verdicts move candidates into the registry; the report files are written."""
    _, candidates = evaluate(store, SETTINGS)
    prompts = build_prompts(candidates, SETTINGS, date(2026, 12, 15))
    with pytest.raises(ValueError, match="model"):
        await classify_prompts(store, prompts, SETTINGS, FakeChat())
    settings = DiscoverySettings(min_declarations=10, model="model-under-test")
    assert await classify_prompts(store, prompts, settings, FakeChat()) == 1
    assert await classify_prompts(store, prompts, settings, FakeChat()) == 0
    output = tmp_path / "report"
    report = write_report(store, settings, output, date(2026, 12, 15), prompt_sample=5)
    document = json.loads((output / "registry.json").read_text(encoding="utf-8"))
    assert document["version"] == 1
    registry = document["packages"]
    assert [entry["name"] for entry in registry] == ["a--big"]
    assert registry[0]["category"] == "library"
    assert report["funnel"][-1] == {"stage": "classify", "remaining": 1, "rejected": {}}
    assert (
        (output / "summary.md").read_text(encoding="utf-8").startswith("# Repository")
    )
    lines = (
        (output / "prompts" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert json.loads(lines[0])["messages"][0]["role"] == "system"


def test_is_current():
    """Verdicts expire with a new fingerprint or with age."""
    prompt = Prompt("a/b", "stable", "volatile", "f1")
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    fresh = ("f1", {"classified_at": "2026-12-10T00:00:00+00:00"})
    stale = ("f1", {"classified_at": "2026-10-01T00:00:00+00:00"})
    assert is_current(fresh, prompt, SETTINGS, now)
    assert not is_current(stale, prompt, SETTINGS, now)
    assert not is_current(("f2", fresh[1]), prompt, SETTINGS, now)
    assert not is_current(None, prompt, SETTINGS, now)


def test_run_sources_parses_only_new_commits(store, tmp_path, monkeypatch):
    """Candidates parsed at their commit by this summary version are skipped."""
    seen = []

    def fake_inspect(clone_url, revision, directory, settings, keep):
        seen.append(revision)
        return _sources(revision, 40)

    monkeypatch.setattr(
        "lean_explore.extract.discovery.stages.inspect_repository", fake_inspect
    )
    _, candidates = evaluate(store, SETTINGS, through="probe")
    assert run_sources(store, candidates, SETTINGS, tmp_path, jobs=2) == 1
    assert seen == ["c4"]
    assert store.stage("sources")["a/unparsed"][0] == "c4"
    older = {**_sources("c1", 250), "summary_version": SUMMARY_VERSION - 1}
    store.save_stage("sources", "a/big", "c1", older)
    assert run_sources(store, candidates, SETTINGS, tmp_path, jobs=2) == 1
    assert seen == ["c4", "c1"]


def test_failed_fetches_are_reported_and_retried(store, tmp_path, monkeypatch):
    """A failed fetch counts as its error in the funnel and is tried again."""
    failed = {"revision": "c4", "summary_version": SUMMARY_VERSION}
    store.save_stage("sources", "a/unparsed", "c4", {**failed, "error": "fetch-failed"})
    funnel, _ = evaluate(store, SETTINGS)
    assert funnel.steps[3].rejected["fetch-failed"] == 1
    seen = []

    def fake_inspect(clone_url, revision, directory, settings, keep):
        seen.append(revision)
        return _sources(revision, 40)

    monkeypatch.setattr(
        "lean_explore.extract.discovery.stages.inspect_repository", fake_inspect
    )
    _, candidates = evaluate(store, SETTINGS, through="probe")
    assert run_sources(store, candidates, SETTINGS, tmp_path, jobs=2) == 1
    assert seen == ["c4"]
