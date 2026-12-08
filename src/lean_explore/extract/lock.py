"""Keep two runs from changing one extraction at the same time.

A run that updates the declarations in place takes the extraction for
itself; the other steps share it with each other. The lock is advisory and
is held on a file in the extraction directory until the run ends.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

LOCK_FILENAME = ".lock"
"""Name of the lock file in an extraction directory."""


class ExtractionBusyError(RuntimeError):
    """Another run holds the extraction in a way that excludes this one."""


@contextmanager
def extraction_lock(extraction_path: Path, *, exclusive: bool) -> Iterator[None]:
    """Hold an extraction directory for the duration of a run.

    Args:
        extraction_path: Directory of the extraction.
        exclusive: Take the extraction alone, as an in-place update must;
            otherwise share it with other runs that also share it.

    Yields:
        Nothing; the lock is held inside the ``with`` block.

    Raises:
        ExtractionBusyError: If another run holds the extraction alone, or
            holds it at all when this run needs it alone.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not a POSIX system
        logger.warning("File locks are unavailable; running without one")
        yield
        return
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    with open(extraction_path / LOCK_FILENAME, "a") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ExtractionBusyError(
                f"Another run is using the extraction at {extraction_path}; "
                "wait for it to finish or stop it first"
            ) from error
        yield
