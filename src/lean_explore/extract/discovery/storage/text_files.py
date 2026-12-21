"""Write output files so that a reader never sees half of one."""

import contextlib
import os
import tempfile
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    """Write a text file by replacing it in one step.

    The text goes to a temporary file in the same directory, is flushed to
    disk and then renamed over ``path``. A process that stops midway leaves
    the previous file in place.

    Args:
        path: File to write; its directory is created if needed.
        text: Content, written as UTF-8.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
