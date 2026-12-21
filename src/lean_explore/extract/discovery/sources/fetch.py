"""Fetch the Lean files of one commit without checking anything out.

Git is used only as a transport and an object store. The steps are:

1. fetch the commit and its trees, without file contents;
2. read the file listing as a stream that stops at a path and a byte limit;
3. keep the entries that are regular files with a ``.lean`` name outside
   vendored directories (symbolic links, submodules and unsafe paths are left
   out);
4. fetch exactly those blobs, with a limit on what git may download;
5. read their sizes from the object store and refuse the repository when one
   file or all of them together are too large;
6. write each blob to a new regular file below a directory of our own.

Git never writes a working tree, so nothing in the repository (attributes,
filters, links, case collisions) decides what lands on disk or where.
"""

import contextlib
import errno
import os
import shutil
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO

from lean_explore.extract.discovery.sanitise import clean_clone_url, clean_commit
from lean_explore.extract.discovery.sources.git_runner import (
    FetchError,
    GitRunner,
    SizeLimit,
    SizeLimitExceeded,
    directory_bytes,
)

VENDORED_DIRECTORIES = (".lake", "lake-packages", "_target", ".git")
"""Directories that hold dependencies or build output, never indexed."""

SHA256_LENGTH = 64
"""Length of a commit identifier in git's SHA-256 object format."""

REGULAR_FILE_MODES = frozenset({"100644", "100755"})
REPOSITORY_DIRECTORY = "repository"
SOURCES_DIRECTORY = "sources"
_MAX_PATH_CHARACTERS = 1000
_MAX_NAME_BYTES = 255
_READ_BYTES = 1 << 16
_PATH_ERRORS = frozenset(
    {errno.EEXIST, errno.ENOTDIR, errno.EISDIR, errno.ENAMETOOLONG, errno.EILSEQ}
)
"""Errors that a listed path causes by itself, on any machine in good order."""


class LimitExceeded(RuntimeError):
    """A repository that is larger than a limit allows.

    Attributes:
        reason: Short identifier counted in the funnel.
    """

    def __init__(self, reason: str, message: str):
        """Store the reason with the message."""
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class TreeEntry:
    """One entry of a commit's recursive file listing."""

    mode: str
    kind: str
    object_id: str
    path: str


def is_vendored(path: str) -> bool:
    """Tell whether a path lies in a dependency or build directory."""
    return any(part in VENDORED_DIRECTORIES for part in PurePosixPath(path).parts)


def is_source(path: str) -> bool:
    """Tell whether a path is a Lean module: not vendored, not the lakefile."""
    return path.endswith(".lean") and path != "lakefile.lean" and not is_vendored(path)


def is_safe_path(path: str) -> bool:
    """Tell whether a listed path can be written below a directory of ours.

    A tree object can name anything, so the path is checked as text: relative,
    no empty, ``.`` or ``..`` part, no backslash or control character, nothing
    named ``.git``, and short enough for a file system.
    """
    if not path or len(path) > _MAX_PATH_CHARACTERS or path.startswith("/"):
        return False
    if "\\" in path or any(ord(character) < 32 for character in path):
        return False
    return all(
        part not in ("", ".", "..")
        and part.lower() != ".git"
        and len(part.encode("utf-8")) <= _MAX_NAME_BYTES
        for part in path.split("/")
    )


def _growth_limit(directory: Path, max_bytes: int) -> SizeLimit:
    """Return the size a directory may reach when a command adds ``max_bytes``."""
    return SizeLimit(directory, directory_bytes(directory) + max_bytes)


def fetch_commit(
    runner: GitRunner, clone_url: str, revision: str, directory: Path, max_bytes: int
) -> None:
    """Fetch one commit and its trees, without file contents.

    Args:
        runner: Hardened git runner.
        clone_url: HTTPS address of the repository on GitHub.
        revision: Full commit identifier. A 64-digit identifier means a
            repository in git's SHA-256 object format.
        directory: Empty or missing directory for the object store.
        max_bytes: Most bytes the fetch may add to the directory.

    Raises:
        LimitExceeded: If the trees are larger than ``max_bytes``.
        FetchError: If the address or the revision is not of the expected
            form, or git fails.
    """
    is_local = runner.allow_file_protocol and clone_url.startswith("file:///")
    if not (clean_clone_url(clone_url) or is_local):
        raise FetchError(f"not a GitHub HTTPS address: {clone_url[:100]!r}")
    if not clean_commit(revision):
        raise FetchError(f"not a commit identifier: {revision[:100]!r}")
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    object_format = "sha256" if len(revision) == SHA256_LENGTH else "sha1"
    runner.run(
        ["init", "--quiet", "--template=", f"--object-format={object_format}"],
        directory,
    )
    runner.run(["remote", "add", "--", "origin", clone_url], directory)
    fetch = ["fetch", "--quiet", "--no-tags", "--depth", "1", "--filter=blob:none"]
    try:
        runner.run(
            [*fetch, "--", "origin", revision],
            directory,
            size_limit=_growth_limit(directory, max_bytes),
        )
    except SizeLimitExceeded as error:
        raise LimitExceeded("tree-too-large", str(error)) from error


def _records(stream: IO[bytes], max_bytes: int) -> Iterator[bytes]:
    """Split a NUL-separated stream into records, up to a byte limit.

    Raises:
        LimitExceeded: If the stream holds more than ``max_bytes`` bytes.
    """
    buffer = b""
    total = 0
    while chunk := stream.read(_READ_BYTES):
        total += len(chunk)
        if total > max_bytes:
            raise LimitExceeded(
                "tree-too-large", f"the file listing exceeds {max_bytes} bytes"
            )
        *records, buffer = (buffer + chunk).split(b"\0")
        yield from records
    if buffer:
        yield buffer


def _parse_entry(record: bytes) -> TreeEntry | None:
    """Read one ``ls-tree`` record; None when it is not valid UTF-8."""
    header, _, path = record.partition(b"\t")
    fields = header.split(b" ")
    if len(fields) != 3:
        return None
    try:
        mode, kind, object_id = (field.decode("ascii") for field in fields)
        return TreeEntry(mode, kind, object_id, path.decode("utf-8"))
    except UnicodeDecodeError:
        return None


def list_tree(
    runner: GitRunner, directory: Path, revision: str, max_paths: int, max_bytes: int
) -> list[TreeEntry]:
    """List every entry of a fetched commit, stopping at the limits.

    The listing is read as a stream and git is killed as soon as a limit is
    passed, so a tree that expands to millions of paths costs neither memory
    nor time.

    Raises:
        LimitExceeded: If the commit has more than ``max_paths`` entries or
            its listing more than ``max_bytes`` bytes.
        FetchError: If git fails.
    """
    entries: list[TreeEntry] = []
    command = ["ls-tree", "-r", "-z", "--full-tree", revision]
    with runner.stream(command, directory) as process:
        assert process.stdout is not None
        for record in _records(process.stdout, max_bytes):
            if len(entries) >= max_paths:
                raise LimitExceeded(
                    "tree-too-large", f"the commit has more than {max_paths} paths"
                )
            entry = _parse_entry(record)
            if entry is not None:
                entries.append(entry)
        if process.wait() != 0:
            raise FetchError("git ls-tree failed")
    return entries


def lean_blobs(entries: Iterable[TreeEntry]) -> list[TreeEntry]:
    """Keep the entries that are regular Lean source files with safe paths.

    Symbolic links and submodules are never kept, whatever their names. A file
    is kept for its own name only, so ``data.lean/blob.bin`` is not a source.
    """
    return [
        entry
        for entry in entries
        if entry.kind == "blob"
        and entry.mode in REGULAR_FILE_MODES
        and is_source(entry.path)
        and is_safe_path(entry.path)
    ]


def fetch_blobs(
    runner: GitRunner, directory: Path, object_ids: Iterable[str], max_bytes: int
) -> None:
    """Fetch the named blobs into the object store.

    Raises:
        LimitExceeded: If the fetch adds more than ``max_bytes`` bytes.
        FetchError: If git fails.
    """
    wanted = "".join(f"{object_id}\n" for object_id in sorted(set(object_ids)))
    command = [
        "fetch",
        "--quiet",
        "--no-tags",
        "--no-write-fetch-head",
        "--recurse-submodules=no",
        "--filter=blob:none",
        "--stdin",
        "--",
        "origin",
    ]
    try:
        runner.run(
            command,
            directory,
            stdin=wanted.encode("ascii"),
            size_limit=_growth_limit(directory, max_bytes),
        )
    except SizeLimitExceeded as error:
        raise LimitExceeded("sources-too-large", str(error)) from error


def blob_sizes(
    runner: GitRunner, directory: Path, object_ids: Iterable[str]
) -> dict[str, int]:
    """Read the sizes of fetched blobs from the object store.

    Raises:
        FetchError: If git fails or an object is missing or not a blob.
    """
    wanted = "".join(f"{object_id}\n" for object_id in sorted(set(object_ids)))
    output = runner.run(
        ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
        directory,
        stdin=wanted.encode("ascii"),
    )
    sizes = {}
    for line in output.decode("ascii", "replace").splitlines():
        fields = line.split(" ")
        if len(fields) != 3 or fields[1] != "blob":
            raise FetchError(f"unexpected object: {line[:100]}")
        sizes[fields[0]] = int(fields[2])
    return sizes


def check_sizes(
    blobs: list[TreeEntry], sizes: dict[str, int], max_file: int, max_total: int
) -> None:
    """Check the listed files against the size limits before any is written.

    A blob listed under several paths counts once per path, since each path
    becomes a file.

    Raises:
        LimitExceeded: If one file exceeds ``max_file`` bytes or all together
            exceed ``max_total`` bytes.
    """
    total = 0
    for blob in blobs:
        size = sizes[blob.object_id]
        if size > max_file:
            raise LimitExceeded(
                "file-too-large", f"{blob.path[:100]!r} has {size} bytes"
            )
        total += size
        if total > max_total:
            raise LimitExceeded(
                "sources-too-large", f"the Lean files exceed {max_total} bytes"
            )


def _read_blob(stream: IO[bytes], sizes: dict[str, int]) -> tuple[str, bytes]:
    """Read one object from ``cat-file --batch`` output.

    Raises:
        FetchError: If the object is not the blob of the size read before.
    """
    fields = stream.readline(200).decode("ascii", "replace").split()
    if (
        len(fields) != 3
        or fields[1] != "blob"
        or sizes.get(fields[0]) != int(fields[2])
    ):
        raise FetchError(f"unexpected object: {' '.join(fields)[:100]}")
    size = int(fields[2])
    content = stream.read(size)
    if len(content) != size or stream.read(1) != b"\n":
        raise FetchError(f"truncated object {fields[0]}")
    return fields[0], content


def _write_new_file(path: Path, content: bytes) -> bool:
    """Write a regular file that must not exist yet, following no link.

    Returns:
        False when the path cannot be created, for example because one that
        differs only in case is already there.

    Raises:
        OSError: If the file cannot be written for another reason, such as a
            full disk.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        if error.errno in _PATH_ERRORS:
            return False
        raise
    with os.fdopen(descriptor, "wb") as output:
        output.write(content)
    return True


def write_blobs(
    runner: GitRunner,
    directory: Path,
    target: Path,
    blobs: list[TreeEntry],
    sizes: dict[str, int],
) -> list[str]:
    """Write fetched blobs as regular files below ``target``.

    Args:
        runner: Hardened git runner.
        directory: Object store the blobs were fetched into.
        target: Missing directory to create the files in.
        blobs: Entries from ``lean_blobs``, already checked by ``check_sizes``.
        sizes: Size of each blob from ``blob_sizes``.

    Returns:
        The relative paths written, sorted.

    Raises:
        FetchError: If git fails or returns something else than was listed.
        OSError: If a file cannot be written for a reason other than its path.
    """
    paths_by_object: dict[str, list[str]] = {}
    for blob in blobs:
        paths_by_object.setdefault(blob.object_id, []).append(blob.path)
    target.mkdir(parents=True)
    wanted = directory / "wanted-objects"
    wanted.write_text("".join(f"{name}\n" for name in paths_by_object), "ascii")
    written = []
    with runner.stream(["cat-file", "--batch"], directory, stdin=wanted) as process:
        assert process.stdout is not None
        for _ in paths_by_object:
            object_id, content = _read_blob(process.stdout, sizes)
            for path in paths_by_object[object_id]:
                if _write_new_file(target / path, content):
                    written.append(path)
    with contextlib.suppress(OSError):
        wanted.unlink()
    return sorted(written)
