"""Fetch a repository's Lean files at one commit and summarise them.

The fetch is shallow and blobless: git first downloads only the trees, the file
listing decides whether the repository is worth parsing, and only the listed
Lean files are then downloaded and written out (see ``fetch``). Nothing from
the repository is ever run: no Lake, no build, no hooks, no submodules, no
filters. The files are read by the build-free parser in a child process and
everything is deleted afterwards.

A repository that is larger than a limit allows gets a summary with
``refused`` set, which stands for that commit. A fetch, a read or a parse that
fails raises ``SourceFailure`` instead: a failure says nothing about the
repository and is never stored as a summary.
"""

import logging
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources.declarations import (
    SUMMARY_VERSION,
    DeclarationSummary,
    is_numbered,
    refusal_limits,
)
from lean_explore.extract.discovery.sources.fetch import (
    REPOSITORY_DIRECTORY,
    SOURCES_DIRECTORY,
    VENDORED_DIRECTORIES,
    LimitExceeded,
    TreeEntry,
    blob_sizes,
    check_sizes,
    fetch_blobs,
    fetch_commit,
    is_source,
    lean_blobs,
    list_tree,
    write_blobs,
)
from lean_explore.extract.discovery.sources.git_runner import (
    FetchError,
    GitRunner,
)
from lean_explore.extract.discovery.sources.parse_worker import (
    ParseFailure,
    parse_in_child,
)

logger = logging.getLogger(__name__)

LAYOUT_DEPTH = 3
"""Deepest directory and file whose position the summary records."""

MAX_LAYOUT_ENTRIES = 2000
"""Most directories, and most shallow files, a summary records."""


class SourceFailure(RuntimeError):
    """A fetch, a read or a parse that failed and may work another time.

    Attributes:
        reason: Short identifier counted in the funnel.
        external: Whether the cause is known to be the connection, the service
            or this machine, and not the repository.
    """

    def __init__(self, reason: str, message: str, external: bool = False):
        """Store the reason with the message."""
        super().__init__(message)
        self.reason = reason
        self.external = external


def _layout(lean_paths: list[str]) -> tuple[dict[str, int], list[str]]:
    """Count Lean files per shallow directory and list the shallow files.

    Returns:
        The number of Lean files below every directory at most
        ``LAYOUT_DEPTH`` levels deep, and the Lean files at most that deep.
        Both are raw counts and names, so the copy filter can be recomputed
        for any set of registered packages without reading the tree again.
        Each is cut to ``MAX_LAYOUT_ENTRIES`` entries, largest directories and
        shallowest files first.
    """
    directories: Counter[str] = Counter()
    shallow = []
    for path in lean_paths:
        parts = PurePosixPath(path).parts
        for depth in range(1, min(len(parts) - 1, LAYOUT_DEPTH) + 1):
            directories["/".join(parts[:depth])] += 1
        if len(parts) <= LAYOUT_DEPTH:
            shallow.append(path)
    shallow.sort(key=lambda path: (path.count("/"), path))
    return (
        dict(directories.most_common(MAX_LAYOUT_ENTRIES)),
        shallow[:MAX_LAYOUT_ENTRIES],
    )


def summarise_tree(paths: list[str]) -> dict[str, Any]:
    """Describe the Lean files of a file listing.

    Returns:
        Counts of Lean files, the top-level entries that hold them, vendored
        directories, the layout of the shallow directories and files, and the
        share of numbered file names.
    """
    lean = [path for path in paths if is_source(path)]
    top_level = Counter(PurePosixPath(path).parts[0] for path in lean)
    numbered = sum(1 for path in lean if is_numbered(PurePosixPath(path).stem))
    vendored = sorted(
        {part for path in paths for part in PurePosixPath(path).parts[:-1]}
        & set(VENDORED_DIRECTORIES)
    )
    directory_files, shallow_files = _layout(lean)
    return {
        "lean_files": len(lean),
        "top_level_sources": dict(top_level.most_common(MAX_LAYOUT_ENTRIES)),
        "vendored_directories": vendored,
        "directory_files": directory_files,
        "shallow_files": shallow_files,
        "numbered_file_share": round(numbered / len(lean), 3) if lean else 0.0,
    }


def _refuse(
    record: dict[str, Any], reason: str, detail: str, settings: DiscoverySettings
) -> None:
    """Mark a summary as refused for its commit, with empty declarations.

    The limits in force are stored with it, since a higher one may admit the
    commit.
    """
    if "lean_files" not in record:
        record.update(summarise_tree([]))
    record.update(DeclarationSummary(0, 0).result())
    record["refused"] = reason
    record["detail"] = detail[:300]
    record["limits"] = refusal_limits(settings)


def _fetch_sources(
    runner: GitRunner,
    directory: Path,
    blobs: list[TreeEntry],
    settings: DiscoverySettings,
) -> list[str]:
    """Fetch the listed Lean blobs, check their sizes and write them out.

    Returns:
        The relative paths written below the sources directory.
    """
    repository = directory / REPOSITORY_DIRECTORY
    object_ids = [blob.object_id for blob in blobs]
    fetch_blobs(runner, repository, object_ids, settings.max_source_bytes)
    sizes = blob_sizes(runner, repository, object_ids)
    check_sizes(blobs, sizes, settings.max_file_bytes, settings.max_source_bytes)
    return write_blobs(runner, repository, directory / SOURCES_DIRECTORY, blobs, sizes)


def _summarise_entries(
    entries: list[TreeEntry], blobs: list[TreeEntry]
) -> dict[str, Any]:
    """Summarise a listing, counting as Lean files only the blobs that are read.

    An entry with a ``.lean`` name that is not read, such as a symbolic link,
    is left out of every count.
    """
    read = {blob.path for blob in blobs}
    return summarise_tree(
        [
            entry.path
            for entry in entries
            if not is_source(entry.path) or entry.path in read
        ]
    )


def _inspect(
    clone_url: str,
    revision: str,
    directory: Path,
    settings: DiscoverySettings,
    runner: GitRunner,
    worker_command: list[str] | None,
    record: dict[str, Any],
) -> None:
    """Fill a summary record: list the tree, then fetch and parse the files."""
    repository = directory / REPOSITORY_DIRECTORY
    fetch_commit(runner, clone_url, revision, repository, settings.max_listing_bytes)
    entries = list_tree(
        runner,
        repository,
        revision,
        settings.max_tree_paths,
        settings.max_listing_bytes,
    )
    blobs = lean_blobs(entries)
    record.update(_summarise_entries(entries, blobs))
    if not blobs:
        record.update(DeclarationSummary(0, 0).result())
        return
    if len(blobs) > settings.max_lean_files:
        raise LimitExceeded("too-many-files", f"{len(blobs)} Lean files")
    written = _fetch_sources(runner, directory, blobs, settings)
    summary, unreadable = parse_in_child(
        directory / SOURCES_DIRECTORY,
        written,
        settings.statement_samples,
        settings.statement_characters,
        settings.parse_timeout_seconds,
        worker_command,
    )
    record.update(summary)
    record["unreadable_files"] = unreadable + len(blobs) - len(written)


def inspect_repository(
    clone_url: str,
    revision: str,
    directory: Path,
    settings: DiscoverySettings,
    keep: bool = False,
    runner: GitRunner | None = None,
    worker_command: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch, list and parse one repository at one commit.

    Args:
        clone_url: HTTPS address of the repository.
        revision: Commit to inspect.
        directory: Scratch directory for the object store and the files.
        settings: Discovery settings (limits and prompt sample sizes).
        keep: Keep the scratch directory instead of deleting it.
        runner: Hardened git runner; defaults to one with the time limit of
            the settings.
        worker_command: Command that starts the parse worker.

    Returns:
        The tree summary merged with the declaration summary. ``refused`` is
        set when the commit is larger than a limit allows; such a summary has
        no declarations.

    Raises:
        SourceFailure: If the fetch, the reading or the parsing fails.
    """
    record: dict[str, Any] = {"revision": revision, "summary_version": SUMMARY_VERSION}
    runner = runner or GitRunner(timeout_seconds=settings.git_timeout_seconds)
    try:
        _inspect(
            clone_url, revision, directory, settings, runner, worker_command, record
        )
    except LimitExceeded as error:
        _refuse(record, error.reason, str(error), settings)
    except FetchError as error:
        raise SourceFailure("fetch-failed", str(error), error.external) from error
    except ParseFailure as error:
        raise SourceFailure(error.reason, str(error), error.external) from error
    # The paths and sizes were checked, so what is left is this machine.
    except OSError as error:
        raise SourceFailure("local-error", str(error), external=True) from error
    finally:
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)
    return record
