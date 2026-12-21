"""Keep two runs from changing the same things at the same time.

Four things are locked, each on a file in its directory, and each lock is
advisory:

- An extraction directory, for the whole run. A run that updates the
  declarations in place or builds the search indices takes it for itself:
  the indices must be built from one state of the database. The other steps
  share it with each other.
- The package sources, while they are fetched or read. A run that parses
  must not have another run check out a different commit under it.
- The embeddings of an extraction, while they are generated. Two runs, each
  with its own model, would otherwise store embeddings of two sizes.
- The state directory of repository discovery, for the whole of each command.
  Two runs would pay for the same requests and delete each other's clones.

A scheduled run, such as a daily index build, also holds the directory it
works in from start to end, so that a run started while the last one is
still going does nothing.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lean_explore.extract.source.child_processes import children_end_with_the_run

logger = logging.getLogger(__name__)

LOCK_FILENAME = ".lock"
"""Name of the lock file in a locked directory."""

EMBEDDINGS_LOCK_FILENAME = ".embeddings.lock"
"""Name of the file locked while an extraction's embeddings are generated."""

RUN_LOCK_FILENAME = ".run.lock"
"""Name of the file a scheduled run locks in the directory it works in."""


class ExtractionBusyError(RuntimeError):
    """Another run holds what this run needs."""


@contextmanager
def _directory_lock(
    directory: Path, exclusive: bool, busy: str, filename: str = LOCK_FILENAME
) -> Iterator[int | None]:
    """Hold a lock on a file in a directory; fail at once if it is taken.

    Yields:
        The descriptor of the locked file, if there are file locks.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not a POSIX system
        logger.warning("File locks are unavailable; running without one")
        yield None
        return
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    with open(directory / filename, "a") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ExtractionBusyError(busy) from error
        yield handle.fileno()


@contextmanager
def extraction_lock(extraction_path: Path, *, exclusive: bool) -> Iterator[None]:
    """Hold an extraction directory for the duration of a run.

    Args:
        extraction_path: Directory of the extraction.
        exclusive: Take the extraction alone, as an in-place update and an
            index build must; otherwise share it with other runs that also
            share it.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another run holds the extraction alone, or
            holds it at all when this run needs it alone.
    """
    busy = (
        f"Another run is using the extraction at {extraction_path}; "
        "wait for it to finish or stop it first"
    )
    with _directory_lock(extraction_path, exclusive, busy):
        yield


@contextmanager
def embeddings_lock(extraction_path: Path) -> Iterator[None]:
    """Hold an extraction's embeddings while they are generated.

    Args:
        extraction_path: Directory of the extraction.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another run is generating its embeddings.
    """
    busy = (
        f"Another run is generating the embeddings of {extraction_path}; "
        "wait for it to finish or stop it first"
    )
    with _directory_lock(extraction_path, True, busy, EMBEDDINGS_LOCK_FILENAME):
        yield


@contextmanager
def sources_lock(lean_root: Path) -> Iterator[None]:
    """Hold the package sources while they are fetched or parsed.

    The programs that work on them end with the block, also when a signal
    ends the run, and keep the lock for as long as they last.

    Args:
        lean_root: Root directory containing the package workspaces; it is
            created if it does not exist.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another run is fetching or parsing them.
    """
    lean_root.mkdir(parents=True, exist_ok=True)
    busy = (
        f"Another run is fetching or parsing the sources under {lean_root}; "
        "wait for it to finish or stop it first"
    )
    with (
        _directory_lock(lean_root, True, busy) as descriptor,
        children_end_with_the_run(descriptor),
    ):
        yield


@contextmanager
def discovery_lock(state_directory: Path) -> Iterator[None]:
    """Hold the state directory of repository discovery for one command.

    Args:
        state_directory: Directory of the discovery cache; it is created if it
            does not exist.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another command is using the directory.
    """
    state_directory.mkdir(parents=True, exist_ok=True)
    busy = (
        f"Another discovery command is using {state_directory}; "
        "wait for it to finish or stop it first"
    )
    with _directory_lock(state_directory, True, busy):
        yield


@contextmanager
def run_lock(directory: Path, run: str) -> Iterator[None]:
    """Hold a directory for one scheduled run, so that two never overlap.

    The kernel drops the lock with the process, so a run that crashes
    leaves nothing behind that would stop the next one.

    Args:
        directory: Directory the run works in; it is created if it does not
            exist.
        run: What the run is, for the message, such as ``index build``.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another such run holds the directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    busy = f"Another {run} is running in {directory}; this one does nothing"
    with _directory_lock(directory, True, busy, RUN_LOCK_FILENAME):
        yield
