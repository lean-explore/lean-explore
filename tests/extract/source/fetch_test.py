"""Tests for fetching the sources of build-free packages."""

import dataclasses
import json
import os

import pytest

from lean_explore.extract.packages.config import PackageConfig, VersionStrategy
from lean_explore.extract.source import fetch
from lean_explore.extract.source.commit import checked_out_commit
from lean_explore.extract.source.fetch import (
    FETCH_REPORT_FILENAME,
    FETCH_SETTINGS,
    FetchSettings,
    checkout_sources,
    default_branch,
    fetch_package_sources,
    fetch_sources,
    newest_tag,
    package_ref,
    read_commit,
    source_directory,
)
from lean_explore.extract.source.git import GitError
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
    with pytest.raises(RuntimeError, match="git fetch"):
        checkout_sources(missing, "main", tmp_path / "clone")


def test_default_branch(origin, tmp_path):
    """The default branch is the one the remote's HEAD points to."""
    assert default_branch(origin.as_uri()) == "main"
    git(origin, "checkout", "-q", "--detach")
    with pytest.raises(RuntimeError, match="default branch"):
        default_branch(origin.as_uri())


def test_package_ref_follows_the_version_strategy(origin, monkeypatch):
    """LATEST uses the default branch and TAGGED the newest tag."""
    monkeypatch.setattr(fetch, "newest_tag", lambda git_url, policy: "v9")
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
    monkeypatch.setattr(fetch, "newest_tag", lambda git_url, policy: "v9")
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


@pytest.fixture
def settings():
    """Give a test the fetch settings to change, and restore them."""
    saved = dataclasses.replace(FETCH_SETTINGS)
    yield FETCH_SETTINGS
    for name, value in dataclasses.asdict(saved).items():
        setattr(FETCH_SETTINGS, name, value)


def _found(origin, name="found", **fields) -> PackageConfig:
    """Configure a package that a discovery tool found."""
    return PackageConfig(
        name=name,
        git_url=origin.as_uri(),
        module_prefixes=[],
        version_strategy=VersionStrategy.LATEST,
        include=["**/*.lean"],
        curated=False,
        **fields,
    )


def test_defaults_leave_room_for_the_largest_repositories():
    """Lean is about 12,600 files and 600 MiB checked out, Mathlib smaller."""
    defaults = FetchSettings()
    assert defaults.max_repository_megabytes >= 2048
    assert defaults.max_files >= 50_000
    assert defaults.max_lean_file_megabytes >= 4


def test_failed_first_fetch_leaves_no_clone(origin, tmp_path):
    """A commit that the remote does not have leaves nothing half made."""
    lean_root = tmp_path / "lean"
    with pytest.raises(GitError):
        fetch_package_sources(_pinned(origin, "0" * 40), lean_root)

    assert not (lean_root / "pkg" / "source").exists()
    assert not (lean_root / "pkg" / "source.partial").exists()
    assert checked_out_commit(lean_root / "pkg" / "source") is None


def test_failed_fetch_keeps_the_commit_a_clone_was_at(origin, tmp_path):
    """A clone that cannot move stays whole at its commit."""
    lean_root = tmp_path / "lean"
    first = git(origin, "rev-parse", "HEAD")
    directory = fetch_package_sources(_pinned(origin, first), lean_root)

    with pytest.raises(GitError):
        fetch_package_sources(_pinned(origin, "0" * 40), lean_root)

    assert read_commit(directory) == first
    assert git(directory, "status", "--porcelain") == ""


def test_clone_without_a_commit_counts_as_none_and_is_replaced(origin, tmp_path):
    """What an interrupted fetch left behind is not taken for a checkout."""
    directory = tmp_path / "lean" / "pkg" / "source"
    directory.mkdir(parents=True)
    git(directory, "init", "-q")
    assert checked_out_commit(directory) is None
    with pytest.raises(RuntimeError, match="no commit"):
        read_commit(directory)

    checkout_sources(origin.as_uri(), "main", directory)

    assert read_commit(directory) == git(origin, "rev-parse", "HEAD")


def test_commit_is_read_without_git_from_a_branch_and_packed_refs(origin, tmp_path):
    """The commit comes from the clone's files, loose or packed."""
    clone = tmp_path / "clone"
    checkout_sources(origin.as_uri(), "main", clone)
    head = git(origin, "rev-parse", "HEAD")
    assert checked_out_commit(clone) == head

    git(clone, "pack-refs", "--all")
    assert checked_out_commit(clone) == head
    assert checked_out_commit(tmp_path / "nothing") is None


def test_commit_hash_in_upper_case_is_fetched(origin, tmp_path):
    """A commit is the same commit however its hash is cased."""
    head = git(origin, "rev-parse", "HEAD")
    directory = fetch_package_sources(_pinned(origin, head.upper()), tmp_path / "lean")
    assert read_commit(directory) == head


def test_short_hash_is_an_unknown_ref_and_fails_alone(origin, tmp_path):
    """Only a full hash names a commit; anything else is a branch or a tag."""
    short = git(origin, "rev-parse", "--short", "HEAD")
    with pytest.raises(GitError):
        fetch_package_sources(_pinned(origin, short), tmp_path / "lean")
    assert not (tmp_path / "lean" / "pkg" / "source").exists()


def test_latest_tag_is_asked_of_the_remote(origin):
    """The newest version tag is found with git, on any host."""
    for tag in ("v1.2.0", "v1.10.0", "nightly"):
        git(origin, "tag", tag)
    git(origin, "tag", "-a", "v1.9.0", "-m", "annotated")

    assert newest_tag(origin.as_uri()) == "v1.10.0"

    tagged = PackageConfig(name="pkg", git_url=origin.as_uri(), module_prefixes=["Pkg"])
    assert package_ref(tagged) == "v1.10.0"


def test_tags_that_are_no_versions_are_ordered_by_their_numbers(tmp_path):
    """A remote lists its tags by name; the newest of them is the last."""
    origin = make_repository(tmp_path / "nightly", {"A.lean": "def a := 1\n"})
    for tag in ("nightly-2025-9-30", "nightly-2025-10-2", "nightly-2024-12-31"):
        git(origin, "tag", tag)

    assert newest_tag(origin.as_uri()) == "nightly-2025-10-2"


def test_repository_without_tags_has_no_latest_tag(tmp_path):
    """There is nothing to extract at."""
    bare = make_repository(tmp_path / "bare", {"A.lean": "def a := 1\n"})
    with pytest.raises(RuntimeError, match="No tags"):
        newest_tag(bare.as_uri())


def test_one_failure_does_not_stop_the_other_packages(origin, tmp_path):
    """Each package is fetched on its own, and the report says how it went."""
    lean_root = tmp_path / "lean"
    other = make_repository(tmp_path / "other", {"B.lean": "def b := 1\n"})
    gone = (tmp_path / "gone").as_uri()
    configs = [
        PackageConfig(name="gone", git_url=gone, module_prefixes=[], git_ref="main"),
        _pinned(origin, "0" * 40),
        PackageConfig(
            name="other", git_url=other.as_uri(), module_prefixes=[], git_ref="main"
        ),
    ]

    configs = [dataclasses.replace(config, curated=False) for config in configs]

    report = fetch_sources(configs, lean_root)

    assert report.fetched == ("other",)
    assert set(report.failed) == {"gone", "pkg"}
    assert (lean_root / "other" / "source" / "B.lean").exists()
    written = json.loads((lean_root / FETCH_REPORT_FILENAME).read_text())
    assert written["fetched"] == ["other"]
    assert "GitError" in written["failed"]["pkg"]


def test_no_package_fetched_is_an_error(tmp_path):
    """With nothing fetched there is nothing to go on with."""
    gone = (tmp_path / "gone").as_uri()
    config = PackageConfig(name="gone", git_url=gone, module_prefixes=[], git_ref="x")
    with pytest.raises(RuntimeError, match="No package could be fetched"):
        fetch_sources([config], tmp_path / "lean")
    assert fetch_sources([], tmp_path / "lean").fetched == ()


def test_uncurated_package_reaches_this_machine_only_by_its_own_address(origin):
    """One whose entry names a host cannot be sent to a local repository."""
    local = _found(origin)
    remote = dataclasses.replace(local, git_url="https://github.com/owner/found")

    assert fetch.git_policy(local).allow_file_urls
    assert not fetch.git_policy(remote).allow_file_urls
    assert fetch.git_policy(local).isolated and fetch.git_policy(remote).isolated
    assert not fetch.git_policy(dataclasses.replace(remote, curated=True)).isolated


def test_links_of_an_uncurated_package_are_checked_out_as_files(
    origin, tmp_path, settings
):
    """Nothing in such a checkout leads out of it, and it still counts as whole."""
    os.symlink("/etc", origin / "Linked")
    os.symlink("/etc/hosts", origin / "Hosts.lean")
    commit_files(origin, {}, "Add links")

    directory = fetch_package_sources(_found(origin), tmp_path / "lean")

    assert not (directory / "Linked").is_symlink()
    assert (directory / "Linked").read_text() == "/etc"
    assert (directory / "Hosts.lean").read_text() == "/etc/hosts"
    assert (
        fetch.run_git(
            ["status", "--porcelain", "--untracked-files=no"],
            directory,
            fetch.git_policy(_found(origin)),
        )
        == ""
    )


@pytest.mark.parametrize(
    ("limit", "value", "message"),
    [
        ("max_files", 2, "more than 2 files"),
        ("max_lean_file_megabytes", 0, "is larger than"),
        ("max_repository_megabytes", 0, "more than 0 bytes"),
    ],
)
def test_uncurated_package_past_a_limit_is_refused_before_checkout(
    origin, tmp_path, settings, limit, value, message
):
    """Such a commit is listed and refused; none of its files is written."""
    commit_files(origin, {"B.lean": "def b := 1\n", "C.lean": "def c := 1\n"}, "More")
    setattr(settings, limit, value)

    with pytest.raises(GitError, match=message):
        fetch_package_sources(_found(origin), tmp_path / "lean")

    assert not (tmp_path / "lean" / "found").joinpath("source").exists()


def test_limit_passed_by_a_new_commit_keeps_the_old_checkout(
    origin, tmp_path, settings
):
    """A clone that would outgrow a limit stays at the commit it was at."""
    directory = fetch_package_sources(_found(origin), tmp_path / "lean")
    before = read_commit(directory)
    commit_files(origin, {"B.lean": "def b := 1\n", "C.lean": "def c := 1\n"}, "More")
    settings.max_files = 2

    with pytest.raises(GitError, match="more than 2 files"):
        fetch_package_sources(_found(origin), tmp_path / "lean")

    assert read_commit(directory) == before
    assert not (directory / "B.lean").exists()


def test_curated_package_is_not_held_to_the_limits(origin, tmp_path, settings):
    """A package somebody chose may be as large as Mathlib."""
    settings.max_files = 0
    directory = fetch_package_sources(_pinned(origin, "main"), tmp_path / "lean")
    assert (directory / "Pkg" / "A.lean").exists()
