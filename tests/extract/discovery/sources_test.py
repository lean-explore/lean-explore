"""Tests for summarising a file listing and inspecting whole repositories."""

import os

import pytest

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import (
    SourceFailure,
    inspect_repository,
    summarise_tree,
)
from tests.extract.discovery.helpers import (
    LOCAL_RUNNER,
    fake_worker,
    git,
    script_worker,
    serve,
    serve_tree,
)


def test_summarise_tree():
    """Lean files are counted outside vendored directories, with their layout."""
    paths = [
        "Project.lean",
        "lakefile.lean",
        "Project/Basic.lean",
        "Project/Problem_0012.lean",
        "Mathlib/Data/Nat.lean",
        "Mathlib/Mathlib/Extra.lean",
        "a/b/c/d/Deep.lean",
        ".lake/packages/batteries/Batteries.lean",
        "sub/lean-toolchain",
        "README.md",
    ]
    summary = summarise_tree(paths)
    assert summary["lean_files"] == 6
    assert summary["top_level_sources"] == {
        "Project": 2,
        "Mathlib": 2,
        "Project.lean": 1,
        "a": 1,
    }
    assert summary["directory_files"] == {
        "Project": 2,
        "Mathlib": 2,
        "Mathlib/Data": 1,
        "Mathlib/Mathlib": 1,
        "a": 1,
        "a/b": 1,
        "a/b/c": 1,
    }
    assert summary["shallow_files"] == [
        "Project.lean",
        "Project/Basic.lean",
        "Project/Problem_0012.lean",
        "Mathlib/Data/Nat.lean",
        "Mathlib/Mathlib/Extra.lean",
    ]
    assert summary["numbered_file_share"] == round(1 / 6, 3)
    assert summary["nested_toolchains"] == ["sub/lean-toolchain"]
    assert summary["vendored_directories"] == [".lake"]


def test_summarise_tree_without_lean_files():
    """An empty listing has no shares."""
    summary = summarise_tree(["README.md"])
    assert summary["lean_files"] == 0
    assert summary["numbered_file_share"] == 0.0
    assert summary["directory_files"] == {}


@pytest.fixture
def project(tmp_path):
    """A committed Lean project with a vendored dependency and hostile entries."""
    secret = tmp_path / "secret-outside.txt"
    secret.write_text("theorem leaked_token : True := trivial\n")
    origin = tmp_path / "origin"
    (origin / "Project").mkdir(parents=True)
    (origin / ".lake" / "packages" / "dep").mkdir(parents=True)
    (origin / "x.lean").mkdir()
    (origin / "Project.lean").write_text("import Project.Basic\n")
    (origin / "lakefile.lean").write_text("def build : Nat := 0\n")
    (origin / "Project" / "Basic.lean").write_text(
        "theorem one : 1 = 1 := rfl\n\ndef two : Nat := 2\n"
        "theorem todo : 2 = 2 := by sorry\n"
    )
    (origin / ".lake" / "packages" / "dep" / "Dep.lean").write_text(
        "theorem vendored : True := trivial\n"
    )
    (origin / "x.lean" / "payload.bin").write_bytes(os.urandom(20_000))
    os.symlink(str(secret), origin / "Evil.lean")
    (origin / "README.md").write_text("Project\n")
    address, commit = serve(origin)
    return address, commit


def _inspect(project, tmp_path, settings=None, keep=False, worker=None):
    address, commit = project
    return inspect_repository(
        address,
        commit,
        tmp_path / "work" / "clone",
        settings or DiscoverySettings(),
        keep=keep,
        runner=LOCAL_RUNNER,
        worker_command=worker or fake_worker(tmp_path),
    )


def test_inspect_repository(project, tmp_path):
    """A repository is fetched, parsed in a child and deleted; links are not read."""
    summary = _inspect(project, tmp_path)
    assert summary["revision"] == project[1]
    assert summary["lean_files"] == 2
    assert summary["top_level_sources"] == {"Project.lean": 1, "Project": 1}
    assert summary["vendored_directories"] == [".lake"]
    assert summary["skipped_links"] == 1
    assert summary["declarations"] == 3
    assert summary["sorries"] == 1
    assert summary["unreadable_files"] == 0
    assert not any("leaked_token" in sample for sample in summary["samples"])
    assert not any("vendored" in sample for sample in summary["samples"])
    assert summary["source_bytes"] > 0 and summary["fetched_bytes"] > 0
    assert summary["fetch_seconds"] >= 0 and summary["parse_seconds"] >= 0
    assert "refused" not in summary
    assert not (tmp_path / "work" / "clone").exists()


def test_kept_clone_holds_only_the_lean_files(project, tmp_path):
    """Nothing but the listed Lean files is written; git checks nothing out."""
    _inspect(project, tmp_path, keep=True)
    clone = tmp_path / "work" / "clone"
    sources = clone / "sources"
    files = sorted(
        path.relative_to(sources).as_posix()
        for path in sources.rglob("*")
        if path.is_file()
    )
    assert files == ["Project.lean", "Project/Basic.lean"]
    assert not any(path.is_symlink() for path in clone.rglob("*"))
    assert sorted(path.name for path in (clone / "repository").iterdir()) == [".git"]


def test_real_parser_reads_a_fetched_repository(project, tmp_path):
    """With the parser installed, the default worker parses the fetched files."""
    pytest.importorskip("lean_source_parser")
    address, commit = project
    summary = inspect_repository(
        address, commit, tmp_path / "clone", DiscoverySettings(), runner=LOCAL_RUNNER
    )
    assert summary["declarations"] == 3
    assert summary["indexed_declarations"] == 3


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_tree_paths": 3}, "tree-too-large"),
        ({"max_listing_bytes": 50}, "tree-too-large"),
        ({"max_lean_files": 1}, "too-many-files"),
        ({"max_file_bytes": 30}, "file-too-large"),
        ({"max_source_bytes": 90}, "sources-too-large"),
    ],
)
def test_limits_refuse_the_commit_without_parsing(project, tmp_path, limits, reason):
    """A repository over a limit gets a refused summary and is never parsed."""
    worker = script_worker(tmp_path, "never.py", "raise SystemExit(9)\n")
    summary = _inspect(
        project, tmp_path, DiscoverySettings(**limits), keep=True, worker=worker
    )
    assert summary["refused"] == reason
    assert summary["declarations"] == 0
    assert summary["summary_version"]
    assert not (tmp_path / "work" / "clone" / "sources").exists()


def test_one_blob_at_many_paths_is_refused(tmp_path):
    """A small download that would expand on disk is refused before writing."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "--quiet")
    blob = git(origin, "hash-object", "-w", "--stdin", stdin="-- padding\n" * 20_000)
    entries = [("100644", "blob", blob, f"F{index}.lean") for index in range(200)]
    project = serve_tree(origin, entries)
    settings = DiscoverySettings(max_source_bytes=5_000_000)
    summary = _inspect(project, tmp_path, settings, keep=True)
    assert summary["refused"] == "sources-too-large"
    assert summary["lean_files"] == 200
    assert not (tmp_path / "work" / "clone" / "sources").exists()


def test_fetch_failure_is_raised_not_summarised(tmp_path):
    """A repository that cannot be fetched raises; there is no summary to store."""
    missing = (tmp_path / "missing").as_uri()
    with pytest.raises(SourceFailure) as raised:
        inspect_repository(
            missing,
            "0" * 40,
            tmp_path / "clone",
            DiscoverySettings(),
            runner=LOCAL_RUNNER,
        )
    assert raised.value.reason == "fetch-failed"
    assert not (tmp_path / "clone").exists()


def test_shipped_runner_refuses_local_repositories(project, tmp_path):
    """Without the test runner, a ``file`` address never reaches git."""
    address, commit = project
    with pytest.raises(SourceFailure, match="not a GitHub HTTPS address"):
        inspect_repository(address, commit, tmp_path / "clone", DiscoverySettings())


def test_parser_crash_is_a_failure_of_one_repository(project, tmp_path):
    """A worker that aborts raises a failure and leaves the caller alive."""
    worker = script_worker(
        tmp_path,
        "abort.py",
        "import os, signal\nos.kill(os.getpid(), signal.SIGABRT)\n",
    )
    with pytest.raises(SourceFailure) as raised:
        _inspect(project, tmp_path, worker=worker)
    assert raised.value.reason == "parse-crashed"
    assert not (tmp_path / "work" / "clone").exists()
