"""Tests for moving clones, recovering them, and never losing what is in them."""

import os
import random
import subprocess

import pytest

from lean_explore.extract.source import checkout
from lean_explore.extract.source.checkout import (
    TreeLimits,
    checkout_problem,
    checkout_sources,
)
from lean_explore.extract.source.commit import read_commit
from lean_explore.extract.source.git import (
    TRUSTED,
    GitError,
    GitLimitError,
    GitPolicy,
    directory_size,
)
from tests.extract.source.fixtures import commit_files, git, make_repository

FOUND = GitPolicy(allow_file_urls=True)
"""The policy of a found package, with leave to read the test's repositories."""

LIMITS = TreeLimits(max_bytes=5_000_000, max_files=100, max_lean_file_bytes=1_000_000)


@pytest.fixture
def origin(tmp_path):
    """A local repository standing in for a package's remote."""
    return make_repository(tmp_path / "origin", {"A.lean": "def a := 1\n"})


@pytest.fixture
def clone(origin, tmp_path):
    """A clone of ``origin`` in the place the pipeline keeps one."""
    directory = tmp_path / "lean" / "pkg" / "source"
    checkout_sources(origin.as_uri(), "main", directory)
    return directory


def _random_text(seed: int, size: int) -> str:
    """Return text that does not compress, the same for the same seed."""
    return random.Random(seed).randbytes(size // 2).hex()


def test_leftovers_of_a_killed_git_do_not_block_the_next_run(origin, clone):
    """Lock files are removed, and so are packs that were not finished."""
    git_directory = clone / ".git"
    leftovers = [
        git_directory / "index.lock",
        git_directory / "shallow.lock",
        git_directory / "config.lock",
        git_directory / "gc.pid",
        git_directory / "objects" / "pack" / "tmp_pack_abc",
        git_directory / "objects" / "tmp_obj_abc",
    ]
    for leftover in leftovers:
        leftover.write_text("")
    (clone / "notes.txt").write_text("my work")
    head = commit_files(origin, {"B.lean": "def b := 2\n"}, "Add B")

    checkout_sources(origin.as_uri(), "main", clone)

    assert read_commit(clone) == head
    assert not any(leftover.exists() for leftover in leftovers)
    assert (clone / "notes.txt").exists(), "the clone was replaced"


def test_fetch_that_is_stopped_part_way_leaves_a_usable_clone(origin, clone, tmp_path):
    """Git is ended in the middle of a download; the next fetch succeeds."""
    before = read_commit(clone)
    head = commit_files(origin, {"B.lean": _random_text(1, 400_000)}, "Add B")
    stalls = tmp_path / "stalls"
    stalls.write_text(
        '#!/bin/sh\n{ git-upload-pack "$@"; } | { head -c 100000; sleep 60; }\n'
    )
    stalls.chmod(0o755)
    git(clone, "config", "remote.origin.uploadpack", str(stalls))

    with pytest.raises(GitLimitError, match="stopped after"):
        checkout_sources(origin.as_uri(), "main", clone, GitPolicy(False, True, 1.5))

    assert read_commit(clone) == before and checkout_problem(clone) is None
    assert not list((clone / ".git").rglob("*.lock"))
    assert not list((clone / ".git" / "objects").rglob("tmp_*"))
    git(clone, "config", "--unset", "remote.origin.uploadpack")
    checkout_sources(origin.as_uri(), "main", clone)
    assert read_commit(clone) == head


def test_clone_holds_one_commit_however_often_it_moves(origin, clone):
    """What only earlier commits had is dropped, so the clone stays small."""
    for night in range(6):
        commit_files(origin, {"B.lean": _random_text(night, 300_000)}, "Night")
        checkout_sources(origin.as_uri(), "main", clone, FOUND, LIMITS)

    assert len(list((clone / ".git" / "objects" / "pack").glob("*.pack"))) == 1
    assert directory_size(clone / ".git") < 600_000


def test_commits_that_are_refused_do_not_add_up(origin, clone):
    """Of a package that is over a limit every night nothing is kept."""
    before = read_commit(clone)
    limits = TreeLimits(max_bytes=200_000, max_files=100, max_lean_file_bytes=200_000)
    for night in range(4):
        commit_files(origin, {"B.lean": _random_text(night, 300_000)}, "Night")
        with pytest.raises(GitLimitError):
            checkout_sources(origin.as_uri(), "main", clone, FOUND, limits)

    assert read_commit(clone) == before and checkout_problem(clone) is None
    assert directory_size(clone / ".git") < 400_000


@pytest.mark.parametrize("limits", [LIMITS, None])
def test_download_limit_is_given_to_git(origin, tmp_path, monkeypatch, limits):
    """A new clone and an existing one are both fetched under the limit."""
    asked = []
    run_git = checkout.run_git

    def record(arguments, cwd=None, policy=TRUSTED, size_limit=None):
        if arguments[0] == "fetch":
            asked.append((policy, size_limit and size_limit.max_bytes))
            assert size_limit is None or size_limit.directory == cwd
        return run_git(arguments, cwd, policy, size_limit)

    monkeypatch.setattr(checkout, "run_git", record)
    directory = tmp_path / "source"
    for _ in range(2):
        checkout_sources(origin.as_uri(), "main", directory, FOUND, limits)

    assert asked == [(FOUND, limits and limits.max_bytes)] * 2


def test_worktree_in_a_clones_place_is_moved_and_kept(origin, tmp_path):
    """Neither it, its untracked files nor its repository is deleted."""
    mine = make_repository(tmp_path / "mine", {"A.lean": "def mine := 1\n"})
    git(mine, "remote", "add", "origin", origin.as_uri())
    directory = tmp_path / "lean" / "pkg" / "source"
    directory.parent.mkdir(parents=True)
    git(mine, "worktree", "add", "-q", "-b", "work", str(directory))
    (directory / "notes.txt").write_text("my work")

    checkout_sources(origin.as_uri(), "main", directory)

    assert read_commit(directory) == git(origin, "rev-parse", "HEAD")
    assert (directory / "notes.txt").read_text() == "my work"
    assert (directory / ".git").is_file()
    with pytest.raises(GitError):
        checkout_sources((tmp_path / "gone").as_uri(), "main", directory)
    assert (directory / "notes.txt").exists()
    assert git(mine, "log", "--format=%s", "work") == "Initial commit"


@pytest.mark.parametrize("branch", ["fix#1", "entwicklung-ü"])
def test_repository_on_any_branch_keeps_its_untracked_files(origin, clone, branch):
    """The branch a clone is on does not make it something to replace."""
    git(clone, "checkout", "-q", "-b", branch)
    (clone / "notes.txt").write_text("my work")

    assert read_commit(clone) == git(origin, "rev-parse", "HEAD")
    checkout_sources(origin.as_uri(), "main", clone)

    assert (clone / "notes.txt").read_text() == "my work"


def test_repository_without_a_commit_is_fetched_into(origin, tmp_path):
    """Git recognises it, so what lies in it stays."""
    directory = tmp_path / "source"
    directory.mkdir()
    git(directory, "init", "-q")
    (directory / "notes.txt").write_text("my work")

    checkout_sources(origin.as_uri(), "main", directory)

    assert read_commit(directory) == git(origin, "rev-parse", "HEAD")
    assert (directory / "notes.txt").exists()


def _break(clone) -> None:
    """Damage a clone so that git still recognises it and cannot move it."""
    (clone / ".git" / "config").write_text("[core\n")


def test_named_package_keeps_what_a_new_clone_replaces(origin, clone, monkeypatch):
    """It is moved beside the clone, and never replaced by another."""
    kept = clone.with_name("source.replaced")
    (clone / "notes.txt").write_text("my work")
    _break(clone)

    checkout_sources(origin.as_uri(), "main", clone)

    assert checkout_problem(clone) is None and not (clone / "notes.txt").exists()
    assert (kept / "notes.txt").read_text() == "my work"

    _break(clone)
    downloads = []
    monkeypatch.setattr(checkout, "_fetch_and_check_out", downloads.append)
    with pytest.raises(RuntimeError, match="still holds"):
        checkout._clone(origin.as_uri(), "main", clone, TRUSTED, None)
    assert not downloads
    assert (kept / "notes.txt").read_text() == "my work" and clone.exists()


def test_directory_that_is_no_repository_makes_room(origin, tmp_path):
    """A found package's is deleted; a named one's is kept beside the clone."""
    for policy, kept in ((FOUND, False), (TRUSTED, True)):
        directory = tmp_path / str(kept) / "source"
        directory.mkdir(parents=True)
        (directory / "notes.txt").write_text("text")

        checkout_sources(origin.as_uri(), "main", directory, policy)

        assert checkout_problem(directory, policy) is None
        assert directory.with_name("source.replaced").exists() is kept


def test_clone_that_cannot_be_made_anew_is_left_as_it_was(origin, clone, tmp_path):
    """Nothing is moved before its replacement is complete."""
    before = read_commit(clone)
    with pytest.raises(GitError):
        checkout_sources((tmp_path / "gone").as_uri(), "main", clone)

    assert read_commit(clone) == before
    assert [path.name for path in clone.parent.iterdir()] == ["source"]


def test_problem_names_what_git_said(clone):
    """A checkout that git cannot read is not reported as a modified one."""
    _break(clone)
    assert "bad config" in (checkout_problem(clone) or "")


def test_checkout_of_another_user_is_read(clone, tmp_path, monkeypatch):
    """A clone on a mounted volume works as it does for its owner."""
    real = subprocess.run(
        ["which", "git"], capture_output=True, text=True, check=True
    ).stdout.strip()
    program = tmp_path / "bin" / "git"
    program.parent.mkdir()
    program.write_text(
        f'#!/bin/sh\nGIT_TEST_ASSUME_DIFFERENT_OWNER=1 exec {real} "$@"\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}{os.pathsep}{os.environ['PATH']}")

    assert checkout_problem(clone, TRUSTED) is None
    assert checkout_problem(clone, FOUND) is None
