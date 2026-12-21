"""Write output files so that a reader never sees half of one."""

import contextlib
import os
import secrets
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    """Write a text file by replacing it in one step.

    The text goes to a new file in the same directory, is flushed to disk and
    then renamed over ``path``. A process that stops midway leaves the previous
    file in place. The file gets the permissions any new file of this user
    gets, so other users can read it when the umask allows that.

    Args:
        path: File to write; its directory is created if needed.
        text: Content, written as UTF-8.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise
