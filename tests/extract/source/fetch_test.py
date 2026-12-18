"""Tests for fetching the sources of build-free packages."""

import pytest

from lean_explore.extract.packages.config import PackageConfig, VersionStrategy
from lean_explore.extract.source import fetch
from lean_explore.extract.source.fetch import (
    checkout_sources,
    default_branch,
    fetch_package_sources,
    package_ref,
    read_commit,
    source_directory,
)
from tests.extract.source.fixtures import commit_files, git, make_repository


@pytest.fixture
def origin(tmp_path):
    """A local repository standing in for a package's GitHub remote."""
    repository = make_repository(tmp_path / "origin", {"Pkg/A.lean": "def a := 1\n"})
    git(repository, "tag", "v1")
    return repository


def test_source_directory(tmp_path):
    """Sources live next to the package's Lake workspace files."""
    assert source_directory(tmp_path, "flt") == tmp_path / "flt" / "source"


def test_clone_then_update_branch(origin, tmp_path):
    """A first call clones the branch; a later call moves to its new head."""
    clone = tmp_path / "lean" / "pkg" / "source"
    checkout_sources(origin.as_uri(), "main", clone)
    assert (clone / "Pkg" / "A.lean").read_text() == "def a := 1\n"

    head = commit_files(origin, {"Pkg/B.lean": "def b := 2\n"}, "Add B")
    checkout_sources(origin.as_uri(), "main", clone)

    assert read_commit(clone) == head
    assert (clone / "Pkg" / "B.lean").exists()


def test_existing_clone_follows_a_package_to_its_new_repository(origin, tmp_path):
    """A clone made from the old address is updated from the new one."""
    clone = tmp_path / "lean" / "pkg" / "source"
    checkout_sources(origin.as_uri(), "main", clone)
    moved = make_repository(tmp_path / "moved", {"Pkg/New.lean": "def n := 3\n"})

    checkout_sources(moved.as_uri(), "main", clone)

    assert read_commit(clone) == git(moved, "rev-parse", "HEAD")
    assert (clone / "Pkg" / "New.lean").exists()
    assert git(clone, "remote", "get-url", "origin") == moved.as_uri()


def test_clone_tag(origin, tmp_path):
    """A tag checks out the tagged commit, not the branch head."""
    tagged = git(origin, "rev-parse", "v1")
    commit_files(origin, {"Pkg/B.lean": "def b := 2\n"}, "Add B")
    clone = tmp_path / "clone"

    checkout_sources(origin.as_uri(), "v1", clone)

    assert read_commit(clone) == tagged
    assert not (clone / "Pkg" / "B.lean").exists()


def test_git_failure_raises(tmp_path):
    """A failed git command raises with git's message."""
    missing = (tmp_path / "missing").as_uri()
    with pytest.raises(RuntimeError, match="git clone"):
        checkout_sources(missing, "main", tmp_path / "clone")


def test_default_branch(origin, tmp_path):
    """The default branch is the one the remote's HEAD points to."""
    assert default_branch(origin.as_uri()) == "main"
    git(origin, "checkout", "-q", "--detach")
    with pytest.raises(RuntimeError, match="default branch"):
        default_branch(origin.as_uri())


def test_package_ref_follows_the_version_strategy(origin, monkeypatch):
    """LATEST uses the default branch and TAGGED the newest tag."""
    monkeypatch.setattr(fetch, "fetch_latest_tag", lambda git_url: "v9")
    latest = PackageConfig(
        name="pkg",
        git_url=origin.as_uri(),
        module_prefixes=["Pkg"],
        version_strategy=VersionStrategy.LATEST,
    )
    tagged = PackageConfig(name="pkg", git_url=origin.as_uri(), module_prefixes=["Pkg"])
    assert package_ref(latest) == "main"
    assert package_ref(tagged) == "v9"


def test_fetch_uses_version_strategy_ref(origin, tmp_path, monkeypatch):
    """The ref comes from the package's version strategy."""
    monkeypatch.setattr(fetch, "package_ref", lambda config: "v1")
    config = PackageConfig(name="pkg", git_url=origin.as_uri(), module_prefixes=["Pkg"])

    directory = fetch_package_sources(config, tmp_path / "lean")

    assert directory == tmp_path / "lean" / "pkg" / "source"
    assert read_commit(directory) == git(origin, "rev-parse", "v1")


def _pinned(origin, git_ref):
    return PackageConfig(
        name="pkg", git_url=origin.as_uri(), module_prefixes=["Pkg"], git_ref=git_ref
    )


def test_pinned_ref_takes_the_place_of_the_version_strategy(origin, monkeypatch):
    """A package that pins a ref is not asked for its branch or newest tag."""
    monkeypatch.setattr(fetch, "fetch_latest_tag", lambda git_url: "v9")
    assert package_ref(_pinned(origin, "v1")) == "v1"


def test_fetch_at_a_pinned_commit(origin, tmp_path):
    """A commit is checked out in a new clone and in one that has moved on."""
    first = git(origin, "rev-parse", "HEAD")
    second = commit_files(origin, {"Pkg/B.lean": "def b := 2\n"}, "Add B")
    lean_root = tmp_path / "lean"

    directory = fetch_package_sources(_pinned(origin, first), lean_root)
    assert read_commit(directory) == first
    assert not (directory / "Pkg" / "B.lean").exists()

    fetch_package_sources(_pinned(origin, second), lean_root)
    assert read_commit(directory) == second
    fetch_package_sources(_pinned(origin, first), lean_root)
    assert read_commit(directory) == first


def test_fetch_at_a_pinned_branch_and_tag(origin, tmp_path):
    """A pinned branch follows the branch; a pinned tag stays at the tag."""
    tagged = git(origin, "rev-parse", "v1")
    git(origin, "branch", "stable")
    head = commit_files(origin, {"Pkg/B.lean": "def b := 2\n"}, "Add B")

    branch = fetch_package_sources(_pinned(origin, "main"), tmp_path / "a")
    tag = fetch_package_sources(_pinned(origin, "v1"), tmp_path / "b")
    stable = fetch_package_sources(_pinned(origin, "stable"), tmp_path / "c")

    assert read_commit(branch) == head
    assert read_commit(tag) == read_commit(stable) == tagged


@pytest.mark.parametrize(
    ("address", "git_ref"),
    [("{origin}", "--upload-pack=touch x"), ("--upload-pack=x", "main")],
)
def test_option_like_ref_or_address_never_reaches_git(
    origin, tmp_path, address, git_ref
):
    """Neither can be read by git as one of its options."""
    with pytest.raises(ValueError, match="Refusing"):
        checkout_sources(
            address.format(origin=origin.as_uri()), git_ref, tmp_path / "clone"
        )
    assert not (tmp_path / "clone").exists()
