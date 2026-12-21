"""Tests for the funnel, the selection and the written report."""

import json
from dataclasses import replace
from datetime import date, datetime, timezone

import pytest

from lean_explore.extract.discovery.classify import (
    CLASSIFICATIONS,
    build_prompts,
    classify_prompts,
)
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.report import (
    RegistryOutcome,
    read_registry,
    write_registry,
    write_report,
)
from lean_explore.extract.discovery.selection import (
    DeclarationVolume,
    FunnelRow,
    declaration_volume,
    evaluate,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SOURCES
from lean_explore.extract.discovery.storage import (
    DiscoveryStore,
    Failure,
)
from tests.extract.discovery.helpers import (
    FakeChat,
    add_repository,
    commit_id,
    probe_record,
    repository_record,
    sources_record,
)

SETTINGS = DiscoverySettings(
    min_declarations=10, declaration_cap=100, model="model-under-test"
)
TODAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
PUSHED = "2026-12-01T00:00:00Z"
NEWER = "2026-12-14T00:00:00Z"
C1, C2, C3, C4 = (commit_id(label) for label in ("c1", "c2", "c3", "c4"))


@pytest.fixture
def complete(tmp_path) -> DiscoveryStore:
    """A cache whose one repository, ``a/Big``, has passed every cheap filter."""
    store = DiscoveryStore(tmp_path / "complete.sqlite")
    add_repository(store, "a/Big", C1, 250)
    return store


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """A cache with one repository stopped at each stage."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    names = ["a/Big", "a/Small", "a/Unlicensed", "a/Old", "a/Unprobed", "a/Unparsed"]
    records = [repository_record(name) for name in names]
    records[2] = replace(records[2], licence=None)
    store.save_repositories(records, "run")
    for name, commit in [("a/big", C1), ("a/small", C2), ("a/unparsed", C4)]:
        store.save_result(PROBES, name, PUSHED, probe_record(commit))
    old = probe_record(C3, toolchain="leanprover/lean4:v4.2.0")
    store.save_result(PROBES, "a/old", PUSHED, old)
    store.save_result(SOURCES, "a/big", C1, sources_record(C1, 250))
    store.save_result(SOURCES, "a/small", C2, sources_record(C2, 3))
    return store


async def _classify(store: DiscoveryStore, settings=SETTINGS, chat=None) -> None:
    _, candidates = evaluate(store, settings)
    prompts = build_prompts(candidates, settings, TODAY)
    await classify_prompts(store, prompts, settings, chat or FakeChat(), now=NOW)


def _registry(directory, name="registry.json") -> list[dict]:
    return json.loads((directory / name).read_text(encoding="utf-8"))["packages"]


def test_funnel(store):
    """Each stage counts what it removed, including unfinished and failed work."""
    failure = Failure(PUSHED, 1, "2026-12-16T00:00:00+00:00", "probe-failed", "")
    funnel, candidates = evaluate(store, SETTINGS)
    rows = {step.stage: (step.remaining, dict(step.rejected)) for step in funnel.steps}
    assert rows["listed"] == (6, {})
    assert rows["metadata"] == (5, {"licence-missing": 1})
    assert rows["probe"] == (3, {"not-probed": 1, "toolchain-old": 1})
    assert rows["sources"] == (1, {"not-parsed": 1, "few-declarations": 1})
    assert [candidate.repository.key for candidate in candidates] == ["a/big"]
    assert "licence-missing 1" in funnel.render()
    assert funnel.rows()[1] == FunnelRow("metadata", 5, {"licence-missing": 1})
    store.save_failure("probes", "a/unprobed", failure)
    funnel, _ = evaluate(store, SETTINGS)
    assert funnel.steps[2].rejected == {"probe-failed": 1, "toolchain-old": 1}


def test_declaration_volume(store):
    """Volumes are summed with and without the cap."""
    _, candidates = evaluate(store, SETTINGS)
    assert declaration_volume(candidates, 100) == DeclarationVolume(
        repositories=1,
        authored=255,
        declarations=250,
        declarations_capped=100,
        cap=100,
        over_cap=1,
    )


async def test_classify_then_report(complete, tmp_path):
    """Verdicts move candidates into the registry; the report files are written."""
    output = tmp_path / "report"
    before = write_report(complete, SETTINGS, output, TODAY, prompt_sample=5)
    assert before.funnel[-1].rejected == {"not-classified": 1}
    assert _registry(output) == []
    await _classify(complete)
    report = write_report(complete, SETTINGS, output, TODAY, prompt_sample=5)
    registry = _registry(output)
    assert [entry["name"] for entry in registry] == ["a--big"]
    assert registry[0]["category"] == "library"
    assert registry[0]["ref"] == C1
    assert registry[0]["max_declarations"] == 100
    assert report.funnel[-1] == FunnelRow("classify", 1, {})
    assert report.registry == RegistryOutcome(True, [], 1, {}, 0)
    stored = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert stored["funnel"][-1] == {
        "stage": "classify",
        "remaining": 1,
        "rejected": {},
    }
    assert stored["registry"] == {
        "written": True,
        "problems": [],
        "selected": 1,
        "carried_over": {},
        "held": 0,
    }
    assert _registry(output, "held.json") == []
    assert [entry["name"] for entry in _registry(output, "candidates.json")] == [
        "a--big"
    ]
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# Repository discovery")
    assert "Selected packages: 1" in summary
    lines = (
        (output / "prompts" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    )
    messages = json.loads(lines[0])["messages"]
    assert messages[0]["role"] == "system"
    assert "BEGIN REPOSITORY DATA" in messages[1]["content"]
    assert not list(output.rglob("*.tmp"))


async def test_verdict_is_not_applied_to_a_new_commit(complete, tmp_path):
    """A push after the verdict leaves the repository unclassified, not selected."""
    output = tmp_path / "report"
    await _classify(complete)
    write_report(complete, SETTINGS, output, TODAY)
    assert [entry["ref"] for entry in _registry(output)] == [C1]
    _push(complete, "a/Big", C2)
    complete.save_result(SOURCES, "a/big", C2, sources_record(C2, 900_000))
    report = write_report(complete, SETTINGS, output, TODAY)
    assert report.funnel[-1] == FunnelRow("classify", 0, {"not-classified": 1})
    assert report.registry.written is True
    assert [entry["ref"] for entry in _registry(output)] == [C1], (
        "the registry still names the commit that was judged"
    )
    candidate = _registry(output, "candidates.json")[0]
    assert candidate["classified"] is False and candidate["score"] is None
    assert candidate["ref"] == C2
    await _classify(complete)
    write_report(complete, SETTINGS, output, TODAY)
    entry = _registry(output)[0]
    assert (entry["ref"], entry["declarations"]) == (C2, 900_000)
    assert entry["max_declarations"] == 100
    assert complete.results(CLASSIFICATIONS)["a/big"].record.revision == C2


async def test_identical_prompt_at_another_commit_is_another_verdict(
    complete, tmp_path
):
    """The commit is part of the fingerprint even when nothing else changed."""
    await _classify(complete)
    complete.save_result(PROBES, "a/big", PUSHED, probe_record(C2))
    complete.save_result(SOURCES, "a/big", C2, sources_record(C2, 250))
    report = write_report(complete, SETTINGS, tmp_path / "report", TODAY)
    assert report.funnel[-1].rejected == {"not-classified": 1}


async def test_declined_and_failed_classifications_are_counted(complete, tmp_path):
    """The classify step names declined categories and failed requests."""
    add_repository(complete, "b/Toy", C2, 50)
    add_repository(complete, "b/Broken", C3, 50)
    chat = FakeChat(
        {
            "b/Toy": json.dumps(
                {
                    "category": "toy",
                    "area": "other",
                    "quality": 2,
                    "index": False,
                    "reason": "Practice.",
                }
            ),
            "b/Broken": "never json",
        }
    )
    await _classify(complete, chat=chat)
    report = write_report(complete, SETTINGS, tmp_path / "report", TODAY)
    assert report.funnel[-1].rejected == {
        "declined-toy": 1,
        "answer-invalid": 1,
    }
    assert [entry["name"] for entry in _registry(tmp_path / "report")] == ["a--big"]


async def test_large_new_packages_are_held_for_review(complete, tmp_path):
    """A newly selected package over the threshold goes to held.json instead."""
    add_repository(complete, "b/Huge", C2, 60_000)
    await _classify(complete)
    output = tmp_path / "report"
    settings = DiscoverySettings(
        min_declarations=10, model="model-under-test", review_declarations=25_000
    )
    await _classify(complete, settings)
    report = write_report(complete, settings, output, TODAY)
    assert [entry["name"] for entry in _registry(output)] == ["a--big"]
    assert [entry["name"] for entry in _registry(output, "held.json")] == ["b--huge"]
    assert report.funnel[-1].rejected == {"held-for-review": 1}
    assert report.registry.held == 1
    approved = DiscoverySettings(
        min_declarations=10,
        model="model-under-test",
        review_declarations=25_000,
        approved_repositories=("B/Huge",),
    )
    write_report(complete, approved, output, TODAY)
    assert [entry["name"] for entry in _registry(output)] == ["a--big", "b--huge"]
    assert _registry(output, "held.json") == []
    assert all(entry["max_declarations"] == 10000 for entry in _registry(output))


async def test_budget_limits_what_one_report_adds(complete, tmp_path):
    """New packages enter by stars until the budget is used; the rest wait."""
    for index, stars in enumerate([9, 7, 5, 3]):
        add_repository(
            complete, f"b/New{index}", commit_id(f"n{index}"), 400, stars=stars
        )
    settings = DiscoverySettings(
        min_declarations=10,
        model="model-under-test",
        declaration_cap=300,
        new_declaration_budget=700,
    )
    await _classify(complete, settings)
    output = tmp_path / "report"
    report = write_report(complete, settings, output, TODAY)
    assert [entry["name"] for entry in _registry(output)] == ["b--new0", "b--new1"]
    assert report.funnel[-1].rejected == {"deferred-budget": 3}
    write_report(complete, settings, output, TODAY)
    assert [entry["name"] for entry in _registry(output)] == [
        "b--new0",
        "b--new1",
        "b--new2",
        "b--new3",
    ], "packages already in the registry do not use the budget again"
    final = write_report(complete, settings, output, TODAY)
    assert len(_registry(output)) == 5 and final.funnel[-1].rejected == {}


def _push(store: DiscoveryStore, name: str, commit: str | None) -> None:
    """Push to a repository; probe the new commit unless there is none."""
    record = repository_record(name, pushed_at=NEWER)
    store.save_repositories([record], "run-2")
    if commit:
        store.save_result(PROBES, name.lower(), NEWER, probe_record(commit))


async def test_degraded_run_keeps_the_previous_registry(complete, tmp_path):
    """Too many unparsed repositories leave registry.json alone."""
    for index in range(8):
        add_repository(complete, f"b/Lib{index}", commit_id(f"l{index}"), 50)
    await _classify(complete)
    output = tmp_path / "report"
    strict = replace(SETTINGS, max_not_parsed_share=0.5)
    assert write_report(complete, strict, output, TODAY).registry.written
    good = (output / "registry.json").read_text(encoding="utf-8")
    assert len(_registry(output)) == 9
    for index in range(8):
        _push(complete, f"b/Lib{index}", commit_id(f"m{index}"))
    report = write_report(complete, strict, output, TODAY)
    assert report.registry.written is False
    assert "not parsed" in " ".join(report.registry.problems)
    assert (output / "registry.json").read_text(encoding="utf-8") == good
    assert "NOT replaced" in (output / "summary.md").read_text(encoding="utf-8")
    assert (
        json.loads((output / "report.json").read_text())["registry"]["written"] is False
    )
    forced = write_report(complete, strict, output, TODAY, allow_degraded=True)
    assert forced.registry.written
    assert (output / "registry.json").read_text(encoding="utf-8") == good, (
        "a package without a current result stays even then"
    )


async def test_large_drop_keeps_the_previous_registry(complete, tmp_path):
    """When too many packages are rejected at once, a person has to look."""
    for index in range(3):
        add_repository(complete, f"b/Lib{index}", commit_id(f"l{index}"), 50)
    await _classify(complete)
    output = tmp_path / "report"
    write_report(complete, SETTINGS, output, TODAY)
    stricter = replace(SETTINGS, min_declarations=100)
    report = write_report(complete, stricter, output, TODAY)
    assert report.registry.written is False
    assert (
        "75.0% of the previous registry's packages would be dropped"
        in (report.registry.problems[0])
    )
    forced = write_report(complete, stricter, output, TODAY, allow_degraded=True)
    assert forced.registry.written and len(_registry(output)) == 1


@pytest.mark.parametrize(
    ("stage", "reason", "expected"),
    [
        ("probes", "probe-failed", "not probed"),
        ("sources", "fetch-failed", "failed to fetch or parse"),
        ("sources", "parse-crashed", "failed to fetch or parse"),
    ],
)
def test_failed_shares_block_the_registry(tmp_path, stage, reason, expected):
    """A run where many probes or fetches failed does not publish."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    for index in range(10):
        add_repository(store, f"b/Lib{index}", commit_id(f"l{index}"), 50)
    for index in range(3):
        parsing = stage == "sources"
        _push(store, f"b/Lib{index}", C1 if parsing else None)
        input_key = C1 if parsing else NEWER
        failure = Failure(input_key, 9, "2026-12-16T00:00:00+00:00", reason, "boom")
        store.save_failure(stage, f"b/lib{index}", failure)
    report = write_report(store, SETTINGS, tmp_path / "report", TODAY)
    assert report.registry.written is False
    assert expected in report.registry.problems[0]
    assert not (tmp_path / "report" / "registry.json").exists()


def test_carried_entry_keeps_what_discovery_does_not_know(store, tmp_path):
    """An entry written by another version is passed on as it is."""
    entry = {"note": {"by": "a person"}, "name": "a--unparsed", "licence": 7}
    output = tmp_path / "report"
    write_registry([entry], output / "registry.json")
    settings = replace(SETTINGS, max_not_probed_share=1.0, max_not_parsed_share=1.0)
    write_report(store, settings, output, TODAY)
    (carried,) = _registry(output)
    assert list(carried.items()) == [*entry.items(), ("max_declarations", 100)]


def test_unreadable_previous_registry_stops_the_report(store, tmp_path):
    """A registry file that cannot be read is never silently replaced."""
    output = tmp_path / "report"
    output.mkdir()
    (output / "registry.json").write_text("{ truncated")
    with pytest.raises(ValueError, match="not a registry document"):
        write_report(store, SETTINGS, output, TODAY)
    assert (output / "registry.json").read_text() == "{ truncated"
    assert read_registry(tmp_path / "missing.json") is None
