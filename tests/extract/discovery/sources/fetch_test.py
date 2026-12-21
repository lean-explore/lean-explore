"""Tests for fetching Lean files from hostile local repositories.

Every repository here is fetched with the shipped safety configuration; the
runner only adds the ``file`` transport.
"""

import os

import pytest

from lean_explore.extract.discovery.sources import (
    FetchError,
    GitRunner,
    LimitExceeded,
    TreeEntry,
    blob_sizes,
    check_sizes,
    fetch_blobs,
    fetch_commit,
    is_safe_path,
    is_source,
    is_vendored,
    lean_blobs,
    list_tree,
    write_blobs,
)
from lean_explore.extract.discovery.sources.fetch import _write_new_file
from tests.extract.discovery.helpers import LOCAL_RUNNER, git, serve, serve_tree

LIMIT = 10_000_000


def test_is_vendored_and_is_source():
    """Dependency and build directories are vendored at any depth."""
    assert is_vendored(".lake/packages/mathlib/Mathlib/Basic.lean")
    assert is_vendored("sub/lake-packages/x/X.lean")
    assert not is_vendored("Project/Lake.lean")
    assert is_source("Project/Basic.lean")
    assert not is_source("lakefile.lean")
    assert not is_source("data.lean/blob.bin")


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/etc/passwd.lean",
        "../Outside.lean",
        "A/../../Outside.lean",
        "A/./B.lean",
        "A//B.lean",
        ".git/hooks/pre-commit.lean",
        "A/.GIT/B.lean",
        "A\\B.lean",
        "A\nB.lean",
        "x" * 300 + ".lean",
        "A/" * 600 + "B.lean",
    ],
)
def test_unsafe_paths_are_refused(path):
    """Paths that could leave the target directory, or cannot be written, are unsafe."""
    assert not is_safe_path(path)


def test_lean_blobs_keeps_only_regular_lean_files():
    """Links, submodules, vendored files and unsafe paths are never kept."""
    entries = [
        TreeEntry("100644", "blob", "a" * 40, "Project/Basic.lean"),
        TreeEntry("100755", "blob", "b" * 40, "Run.lean"),
        TreeEntry("120000", "blob", "c" * 40, "Link.lean"),
        TreeEntry("160000", "commit", "d" * 40, "Submodule.lean"),
        TreeEntry("100644", "blob", "e" * 40, "data.lean/blob.bin"),
        TreeEntry("100644", "blob", "f" * 40, ".lake/packages/x/X.lean"),
        TreeEntry("100644", "blob", "0" * 40, "../Escape.lean"),
        TreeEntry("100644", "blob", "1" * 40, "lakefile.lean"),
    ]
    assert [entry.path for entry in lean_blobs(entries)] == [
        "Project/Basic.lean",
        "Run.lean",
    ]


def test_addresses_and_revisions_are_validated(tmp_path):
    """Only GitHub HTTPS addresses and full commit identifiers reach git."""
    commit = "0" * 40
    for address in (
        "--upload-pack=touch /tmp/owned",
        "ext::sh -c touch% /tmp/owned",
        "ssh://git@github.com/a/b.git",
        "https://example.org/a/b.git",
        "https://github.com/a/b.git --upload-pack=x",
        f"file://{tmp_path}",
    ):
        with pytest.raises(FetchError, match="not a GitHub HTTPS address"):
            fetch_commit(GitRunner(), address, commit, tmp_path / "clone", LIMIT)
    for revision in ("main", "--upload-pack=x", "0" * 39, "G" * 40):
        with pytest.raises(FetchError, match="not a commit identifier"):
            fetch_commit(
                GitRunner(),
                "https://github.com/a/b.git",
                revision,
                tmp_path / "c",
                LIMIT,
            )
    assert not (tmp_path / "clone").exists()


@pytest.fixture
def hostile(tmp_path):
    """A repository with Lean files, ``.lean`` links and a ``.lean`` directory."""
    secret = tmp_path / "secret-outside.txt"
    secret.write_text("theorem leaked_token : True := trivial\n")
    origin = tmp_path / "origin"
    (origin / "data.lean").mkdir(parents=True)
    (origin / "Project").mkdir()
    (origin / "A.lean").write_text("theorem a : True := trivial\n")
    (origin / "Project" / "B.lean").write_text("def b : Nat := 2\n")
    os.symlink(str(secret), origin / "Evil.lean")
    os.symlink("/etc", origin / "Etc.lean")
    os.symlink("../../secret-outside.txt", origin / "Project" / "Relative.lean")
    (origin / "data.lean" / "blob.bin").write_bytes(os.urandom(50_000))
    (origin / "big.bin").write_bytes(os.urandom(50_000))
    (origin / ".gitattributes").write_text("*.lean filter=evil\n")
    address, commit = serve(origin)
    return address, commit, tmp_path / "clone"


def _fetch_all(address, commit, clone, max_paths=1000):
    fetch_commit(LOCAL_RUNNER, address, commit, clone, LIMIT)
    entries = list_tree(LOCAL_RUNNER, clone, commit, max_paths, LIMIT)
    blobs = lean_blobs(entries)
    fetch_blobs(LOCAL_RUNNER, clone, [blob.object_id for blob in blobs], LIMIT)
    sizes = blob_sizes(LOCAL_RUNNER, clone, [blob.object_id for blob in blobs])
    return entries, blobs, sizes


def test_links_and_lean_named_directories_are_not_fetched(hostile, tmp_path):
    """Only regular Lean files are downloaded and written; nothing points outside."""
    address, commit, clone = hostile
    entries, blobs, sizes = _fetch_all(address, commit, clone)
    modes = {entry.path: entry.mode for entry in entries}
    assert modes["Evil.lean"] == modes["Project/Relative.lean"] == "120000"
    assert "data.lean/blob.bin" in modes
    assert sorted(blob.path for blob in blobs) == ["A.lean", "Project/B.lean"]
    target = tmp_path / "sources"
    written = write_blobs(LOCAL_RUNNER, clone, target, blobs, sizes)
    assert written == ["A.lean", "Project/B.lean"]
    on_disk = sorted(path.relative_to(target).as_posix() for path in target.rglob("*"))
    assert on_disk == ["A.lean", "Project", "Project/B.lean"]
    assert not any(path.is_symlink() for path in target.rglob("*"))
    assert (target / "A.lean").read_text() == "theorem a : True := trivial\n"
    # Neither the binary files nor the link targets were downloaded: asking the
    # object store for them fails, since git may not fetch on its own.
    unfetched = [entry.object_id for entry in entries if entry.path == "big.bin"]
    with pytest.raises(FetchError):
        blob_sizes(LOCAL_RUNNER, clone, unfetched)
    assert not (clone / "A.lean").exists()


def test_listing_stops_at_the_path_limit(tmp_path):
    """A tree with more paths than the limit is refused while it is read."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "--quiet")
    blob = git(origin, "hash-object", "-w", "--stdin", stdin="theorem a : True\n")
    files = [("100644", "blob", blob, f"F{index}.lean") for index in range(10)]
    tree = git(
        origin,
        "mktree",
        stdin="".join(f"{m} {k} {o}\t{n}\n" for m, k, o, n in files),
    )
    for _ in range(4):
        level = [("040000", "tree", tree, f"D{index}") for index in range(10)]
        tree = git(
            origin,
            "mktree",
            stdin="".join(f"{m} {k} {o}\t{n}\n" for m, k, o, n in level),
        )
    address, commit = serve_tree(origin, [("040000", "tree", tree, "bomb")])
    clone = tmp_path / "clone"
    fetch_commit(LOCAL_RUNNER, address, commit, clone, LIMIT)
    with pytest.raises(LimitExceeded, match="more than 500 paths") as raised:
        list_tree(LOCAL_RUNNER, clone, commit, 500, LIMIT)
    assert raised.value.reason == "tree-too-large"
    with pytest.raises(LimitExceeded, match="exceeds 2000 bytes"):
        list_tree(LOCAL_RUNNER, clone, commit, 10**9, 2000)


def test_sizes_are_checked_before_anything_is_written(tmp_path):
    """An oversized blob, or one blob at many paths, is refused from its header."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "--quiet")
    big = git(origin, "hash-object", "-w", "--stdin", stdin="-- padding\n" * 5000)
    small = git(origin, "hash-object", "-w", "--stdin", stdin="theorem a : True\n")
    entries = [("100644", "blob", big, f"F{index}.lean") for index in range(30)]
    entries.append(("100644", "blob", small, "Small.lean"))
    address, commit = serve_tree(origin, entries)
    clone = tmp_path / "clone"
    _, blobs, sizes = _fetch_all(address, commit, clone)
    assert sizes == {big: 55000, small: 17}
    with pytest.raises(LimitExceeded) as too_large:
        check_sizes(blobs, sizes, max_file=50_000, max_total=LIMIT)
    assert too_large.value.reason == "file-too-large"
    with pytest.raises(LimitExceeded) as too_much:
        check_sizes(blobs, sizes, max_file=100_000, max_total=1_000_000)
    assert too_much.value.reason == "sources-too-large"
    assert check_sizes(blobs, sizes, 100_000, LIMIT) == 30 * 55000 + 17


def test_download_is_stopped_at_the_byte_limit(tmp_path):
    """Git is killed when the object store grows past the limit."""
    origin = tmp_path / "origin"
    origin.mkdir()
    for index in range(40):
        (origin / f"F{index}.lean").write_bytes(os.urandom(200_000))
    address, commit = serve(origin)
    clone = tmp_path / "clone"
    fetch_commit(LOCAL_RUNNER, address, commit, clone, LIMIT)
    blobs = lean_blobs(list_tree(LOCAL_RUNNER, clone, commit, 1000, LIMIT))
    with pytest.raises(LimitExceeded) as raised:
        fetch_blobs(LOCAL_RUNNER, clone, [blob.object_id for blob in blobs], 500_000)
    assert raised.value.reason == "sources-too-large"


def test_sha256_repositories_are_fetched(tmp_path):
    """A 64-digit commit is fetched into a SHA-256 object store."""
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "A.lean").write_text("theorem a : True := trivial\n")
    address, commit = serve(origin, "sha256")
    assert len(commit) == 64
    entries, blobs, sizes = _fetch_all(address, commit, tmp_path / "clone")
    assert [entry.path for entry in entries] == ["A.lean"]
    written = write_blobs(
        LOCAL_RUNNER, tmp_path / "clone", tmp_path / "sources", blobs, sizes
    )
    assert written == ["A.lean"]


def test_existing_paths_and_links_are_never_written_through(tmp_path):
    """A path that already exists, as a file or a link, is left alone."""
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched")
    target = tmp_path / "sources"
    target.mkdir()
    (target / "Taken.lean").write_text("first")
    os.symlink(outside, target / "Link.lean")
    assert not _write_new_file(target / "Taken.lean", b"second")
    assert not _write_new_file(target / "Link.lean", b"second")
    assert not _write_new_file(target / "Taken.lean" / "Below.lean", b"second")
    assert _write_new_file(target / "New" / "File.lean", b"content")
    assert (target / "Taken.lean").read_text() == "first"
    assert outside.read_text() == "untouched"
    assert (target / "New" / "File.lean").read_bytes() == b"content"
