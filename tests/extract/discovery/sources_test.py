"""Tests for fetching, listing and parsing repository sources."""

import subprocess
from pathlib import Path

import pytest

from lean_explore.extract.discovery import sources
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import (
    DeclarationSummary,
    inspect_repository,
    is_vendored,
    parse_lean_files,
    sample_statements,
    summarise_declarations,
    summarise_tree,
)


def test_is_vendored():
    """Dependency and build directories are vendored at any depth."""
    assert is_vendored(".lake/packages/mathlib/Mathlib/Basic.lean")
    assert is_vendored("sub/lake-packages/x/X.lean")
    assert not is_vendored("Project/Lake.lean")


def test_summarise_tree():
    """Lean files are counted outside vendored directories."""
    paths = [
        "Project.lean",
        "lakefile.lean",
        "Project/Basic.lean",
        "Project/Problem_0012.lean",
        "Mathlib/Data/Nat.lean",
        "Mathlib/Mathlib/Extra.lean",
        ".lake/packages/batteries/Batteries.lean",
        "sub/lean-toolchain",
        "README.md",
    ]
    summary = summarise_tree(paths)
    assert summary["lean_files"] == 5
    assert summary["top_level_sources"] == {
        "Project": 2,
        "Mathlib": 2,
        "Project.lean": 1,
    }
    assert summary["registered_shares"] == {"mathlib": 0.4}
    assert summary["numbered_file_share"] == 0.2
    assert summary["nested_toolchains"] == ["sub/lean-toolchain"]
    assert summary["vendored_directories"] == [".lake"]


def test_summarise_tree_without_lean_files():
    """An empty listing has no shares."""
    summary = summarise_tree(["README.md"])
    assert summary["lean_files"] == 0
    assert summary["numbered_file_share"] == 0.0


def _declaration(name, kind="theorem", text="theorem x : True := trivial", **extra):
    return {
        "name": name,
        "kind": kind,
        "file": extra.pop("file", "A.lean"),
        "generated": extra.pop("generated", False),
        "parent": extra.pop("parent", None),
        "signature_text": extra.pop("signature_text", f"{kind} {name} : True"),
        "text": text,
        "doc_text": extra.pop("doc_text", None),
        "modifiers": extra.pop("modifiers", []),
        "approximate": False,
    }


def test_summarise_declarations():
    """Authored declarations, sorries, documents and numbered names are counted."""
    declarations = [
        _declaration("A.one", doc_text="/-- doc -/"),
        _declaration("A.problem_12", text="theorem problem_12 : True := by sorry"),
        _declaration("A.two", kind="def", text="def two : Nat := 2"),
        _declaration("A.mk", kind="constructor", generated=True),
        _declaration("A.field", kind="field", parent=0, file="B.lean"),
        _declaration("A.hidden", modifiers=["private"], file="B.lean"),
        _declaration("A.notation", kind="notation"),
    ]
    summary = summarise_declarations(declarations, samples=2, sample_characters=50)
    assert summary["declarations"] == 6
    assert summary["indexed_declarations"] == 4
    assert summary["generated_declarations"] == 1
    assert summary["theorems"] == 3
    assert summary["sorries"] == 1
    assert summary["documented"] == 1
    assert summary["numbered_name_share"] == round(1 / 6, 3)
    assert summary["max_file_declarations"] == 4
    assert summary["samples"] == ["theorem A.one : True", "def A.two : True"]


def test_sample_statements_truncates_and_skips_children():
    """Statements are one line, truncated, and never nested declarations."""
    declarations = [
        _declaration("A.long", signature_text="theorem long :\n  " + "a ∧ " * 40 + "b"),
        _declaration("A.child", parent=0),
    ]
    sample = sample_statements(declarations, count=5, limit=30)
    assert len(sample) == 1
    assert len(sample[0]) == 30 and sample[0].endswith("...")
    assert "\n" not in sample[0]
    assert sample_statements([], 3, 30) == []


class FakeParser:
    """A parser that rejects any batch containing ``Bad.lean``."""

    def parse_files(self, paths, root, text):
        """Return one theorem per file."""
        if any(path.name == "Bad.lean" for path in paths):
            raise ValueError("cannot read")
        return [[_declaration(f"{path.stem}.x", file=path.name)] for path in paths]


def test_parse_lean_files_skips_unreadable_files(tmp_path, monkeypatch):
    """A rejected file is counted, the rest of its chunk is parsed one by one."""
    for name in ("A.lean", "Bad.lean", "C.lean", "lakefile.lean"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(sources, "_load_parser", FakeParser)
    summary = DeclarationSummary(samples=5, sample_characters=50)
    assert parse_lean_files(tmp_path, summary, max_files=2) == 1
    assert summary.result()["declarations"] == 2
    assert summary.result()["samples"] == ["theorem A.x : True", "theorem C.x : True"]


def test_chunks_bound_files_and_bytes(tmp_path):
    """Chunks respect both limits, and an oversized file stands alone."""
    sizes = {"A.lean": 3, "B.lean": 3, "C.lean": 3, "D.lean": 20, "E.lean": 1}
    paths = []
    for name, size in sizes.items():
        path = tmp_path / name
        path.write_text("x" * size)
        paths.append(path)
    chunks = list(sources._chunks(paths, max_files=2, max_bytes=8))
    assert [[path.name for path in chunk] for chunk in chunks] == [
        ["A.lean", "B.lean"],
        ["C.lean"],
        ["D.lean"],
        ["E.lean"],
    ]


def _git(directory: Path, *arguments: str) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments]
    return subprocess.run(
        command, cwd=directory, capture_output=True, text=True, check=True
    ).stdout.strip()


def _serve(repository: Path, object_format: str = "sha1") -> str:
    """Commit everything in a directory and let local fetches ask for the commit."""
    _git(repository, "init", "--quiet", f"--object-format={object_format}")
    _git(repository, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repository, "config", "uploadpack.allowFilter", "true")
    _git(repository, "add", "--force", ".")
    _git(repository, "commit", "--quiet", "-m", "initial")
    return _git(repository, "rev-parse", "HEAD")


def test_fetch_tree_reads_sha256_repositories(tmp_path, monkeypatch):
    """A 64-digit commit is fetched into a SHA-256 clone."""
    monkeypatch.setattr(sources, "_GIT_SAFETY", ["-c", "core.hooksPath=/dev/null"])
    repository = tmp_path / "origin"
    repository.mkdir()
    (repository / "A.lean").write_text("theorem a : True := trivial\n")
    revision = _serve(repository, "sha256")
    assert len(revision) == 64
    paths = sources.fetch_tree(str(repository), revision, tmp_path / "clone")
    assert paths == ["A.lean"]


@pytest.fixture
def local_repository(tmp_path, monkeypatch) -> tuple[Path, str]:
    """Create a committed Lean repository that local fetches may read."""
    monkeypatch.setattr(sources, "_GIT_SAFETY", ["-c", "core.hooksPath=/dev/null"])
    repository = tmp_path / "origin"
    (repository / "Project").mkdir(parents=True)
    (repository / ".lake" / "packages" / "dep").mkdir(parents=True)
    (repository / "Project.lean").write_text("import Project.Basic\n")
    (repository / "lakefile.lean").write_text("def build : Nat := 0\n")
    (repository / "Project" / "Basic.lean").write_text(
        "/-- One. -/\ntheorem one : 1 = 1 := rfl\n\ndef two : Nat := 2\n"
        "theorem todo : 2 = 2 := by\n  sorry\n"
    )
    (repository / ".lake" / "packages" / "dep" / "Dep.lean").write_text(
        "theorem vendored : True := trivial\n"
    )
    (repository / "README.md").write_text("Project\n")
    return repository, _serve(repository)


def test_inspect_repository(local_repository, tmp_path):
    """A local repository is fetched, parsed and deleted."""
    pytest.importorskip("lean_source_parser")
    repository, revision = local_repository
    work = tmp_path / "work" / "clone"
    summary = inspect_repository(str(repository), revision, work, DiscoverySettings())
    assert summary["revision"] == revision
    assert summary["lean_files"] == 2
    assert summary["vendored_directories"] == [".lake"]
    assert summary["declarations"] == 3
    assert summary["indexed_declarations"] == 3
    assert summary["sorries"] == 1
    assert summary["documented"] == 1
    assert summary["unreadable_files"] == 0
    assert summary["checkout_bytes"] > 0 and summary["fetched_bytes"] > 0
    assert summary["fetch_seconds"] >= 0 and summary["parse_seconds"] >= 0
    assert not work.exists()


def test_inspect_repository_skips_parsing_large_repositories(
    local_repository, tmp_path
):
    """Repositories over the file limit are listed but not parsed."""
    repository, revision = local_repository
    work = tmp_path / "clone"
    settings = DiscoverySettings(max_lean_files=1)
    summary = inspect_repository(str(repository), revision, work, settings, keep=True)
    assert summary["lean_files"] == 2
    assert summary["declarations"] == 0
    assert work.exists()


def test_inspect_repository_reports_fetch_failure(tmp_path):
    """A repository that cannot be fetched is recorded with an error."""
    summary = inspect_repository(
        str(tmp_path / "missing"), "0" * 40, tmp_path / "clone", DiscoverySettings()
    )
    assert summary["error"] == "fetch-failed"
    assert "fetch" in summary["detail"]


def test_inspect_repository_reports_read_failure(
    local_repository, tmp_path, monkeypatch
):
    """A checkout that cannot be read is recorded with an error."""

    def unreadable(directory, summary):
        raise PermissionError("denied")

    monkeypatch.setattr(sources, "parse_lean_files", unreadable)
    repository, revision = local_repository
    summary = inspect_repository(
        str(repository), revision, tmp_path / "clone", DiscoverySettings()
    )
    assert summary["error"] == "read-failed"
