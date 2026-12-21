"""Tests for what an in-place update is made from."""

import dataclasses
import hashlib
import json

import pytest

from lean_explore.extract import versions
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.source.fetch import fetch_package_sources
from lean_explore.extract.versions import (
    PROMPT_KEY,
    current_versions,
    incomplete_checkouts,
)
from tests.extract.source.fixtures import commit_files, git, make_repository


def test_current_versions_reads_fetched_source_packages(tmp_path, monkeypatch):
    """Only packages with a checkout have a commit; the prompt always does."""
    (tmp_path / "mathlib" / "source" / ".git").mkdir(parents=True)
    monkeypatch.setattr(versions, "read_commit", lambda directory: "abc123")

    found = current_versions(tmp_path)

    assert set(found) == {"mathlib", PROMPT_KEY}
    assert found["mathlib"].startswith("abc123 ")
    assert found[PROMPT_KEY] == versions.prompt.PROMPT_VERSION


def test_changed_settings_change_the_version(tmp_path, monkeypatch):
    """A package read from another address is another version at one commit."""
    (tmp_path / "mathlib" / "source" / ".git").mkdir(parents=True)
    monkeypatch.setattr(versions, "read_commit", lambda directory: "abc123")
    before = current_versions(tmp_path)["mathlib"]
    monkeypatch.setattr(
        PACKAGE_REGISTRY["mathlib"], "git_url", "https://mirror.example/mathlib4"
    )

    assert current_versions(tmp_path)["mathlib"] != before


def _checkout(lean_root, name):
    return make_repository(
        lean_root / name / "source",
        {"Pkg/A.lean": "def a := 1\n", "Pkg/B.lean": "def b := 2\n"},
    )


def test_whole_checkout_is_complete(tmp_path):
    """A checkout with every tracked file, and extra files, is complete."""
    repository = _checkout(tmp_path, "flt")
    (repository / "notes.txt").write_text("untracked")

    assert incomplete_checkouts(tmp_path, ["flt"]) == {}


def test_checkout_with_a_missing_or_modified_file_is_incomplete(tmp_path):
    """Reading it would take a missing file for a deleted one."""
    (_checkout(tmp_path, "flt") / "Pkg" / "B.lean").unlink()
    (_checkout(tmp_path, "cslib") / "Pkg" / "A.lean").write_text("def a := 9\n")
    _checkout(tmp_path, "batteries")

    incomplete = incomplete_checkouts(tmp_path, ["flt", "cslib", "batteries"])
    assert sorted(incomplete) == ["cslib", "flt"]


def test_sparse_checkout_is_incomplete(tmp_path):
    """A sparse checkout leaves files out without showing them as missing."""
    repository = _checkout(tmp_path, "flt")
    git(repository, "sparse-checkout", "set", "--no-cone", "Pkg/A.lean")

    assert not (repository / "Pkg" / "B.lean").exists()
    assert "flt" in incomplete_checkouts(tmp_path, ["flt"])


def test_default_package_keeps_its_recorded_digest():
    """A package without globs or a pinned ref is read as it always was."""
    configuration = PACKAGE_REGISTRY["mathlib"]
    settings = [configuration.git_url, ["Mathlib"], ""]
    digest = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:12]

    assert versions._read_as(configuration) == digest


@pytest.mark.parametrize(
    "change", [{"git_ref": "v4.1.0"}, {"include": ["Mathlib/Data/**"]}]
)
def test_pinned_ref_and_globs_change_the_version(change):
    """A package read at another ref or from other files is read again."""
    configuration = PACKAGE_REGISTRY["mathlib"]

    changed = dataclasses.replace(configuration, **change)

    assert versions._read_as(changed) != versions._read_as(configuration)
    assert versions._read_as(changed) == versions._read_as(
        dataclasses.replace(configuration, **change)
    )


def test_every_built_in_package_keeps_the_digest_recorded_before(registry):
    """An extraction made earlier is not read again because of new settings."""
    for configuration in PACKAGE_REGISTRY.values():
        settings = [
            configuration.git_url,
            configuration.module_prefixes,
            configuration.source_subdirectory,
        ]
        digest = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:12]
        assert versions._read_as(configuration) == digest


def test_other_dependencies_change_the_version():
    """A package given other context files is read again."""
    configuration = PACKAGE_REGISTRY["flt"]
    changed = dataclasses.replace(configuration, depends_on=["mathlib", "batteries"])
    found = dataclasses.replace(configuration, name="found", curated=False)
    alone = dataclasses.replace(found, depends_on=[])

    assert versions._read_as(changed) != versions._read_as(configuration)
    assert versions._read_as(found) != versions._read_as(alone)


def test_clone_without_a_commit_is_not_fetched(tmp_path):
    """What a failed fetch left behind has no version."""
    (tmp_path / "mathlib" / "source").mkdir(parents=True)
    git(tmp_path / "mathlib" / "source", "init", "-q")
    fetched = make_repository(tmp_path / "flt" / "source", {"A.lean": "def a := 1\n"})

    found = current_versions(tmp_path)

    assert set(found) == {"flt", PROMPT_KEY}
    assert found["flt"].startswith(git(fetched, "rev-parse", "HEAD") + " ")


def test_clone_that_git_cannot_read_is_incomplete(tmp_path):
    """A broken clone is not taken for a whole checkout."""
    (tmp_path / "flt" / "source").mkdir(parents=True)
    assert "flt" in incomplete_checkouts(tmp_path, ["flt"])


def test_links_checked_out_as_files_are_not_modifications(tmp_path, registry):
    """A checkout is compared under the policy it was made with."""
    origin = make_repository(tmp_path / "origin", {"A.lean": "def a := 1\n"})
    (origin / "Linked").symlink_to("/etc")
    commit_files(origin, {}, "Add a link")
    for name, curated in (("found", False), ("named", True)):
        registry[name] = PackageConfig(
            name, origin.as_uri(), [], git_ref="main", curated=curated
        )
        fetch_package_sources(registry[name], tmp_path / "lean")

    assert incomplete_checkouts(tmp_path / "lean", ["found", "named"]) == {}
    registry["found"].curated = True
    assert set(incomplete_checkouts(tmp_path / "lean", ["found"])) == {"found"}
