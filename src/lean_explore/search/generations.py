"""Publishing an index directory atomically.

An index that a running engine may be reading is never rewritten in place: a
half-written file could be read together with files of the old index, and a
memory-mapped file that is truncated kills the reader. A builder writes each
build into a new subdirectory (a generation) and then replaces the one-line
``CURRENT`` file that names the published generation; that replacement is
atomic. Readers resolve ``CURRENT`` once and read only that generation. Old
generations are removed after the switch: files a reader still has open or
mapped stay readable until it lets go of them.

A directory without ``CURRENT`` holds its files directly, as indices written
before generations did, and is read as it is.

One builder at a time: publishing removes every other generation.
"""

import os
import secrets
import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

CURRENT = "CURRENT"
"""File naming the published generation's subdirectory."""

_PREFIX = "generation-"


def current(directory: Path) -> Path:
    """The directory holding the published files.

    Args:
        directory: The index directory.

    Raises:
        ValueError: If ``CURRENT`` does not name a generation.
    """
    try:
        name = (directory / CURRENT).read_text().strip()
    except FileNotFoundError:
        return directory
    if not name.startswith(_PREFIX) or "/" in name or "\\" in name:
        raise ValueError(f"{directory / CURRENT} does not name a generation")
    return directory / name


def new_generation(directory: Path) -> Path:
    """Create and return an empty generation to build into."""
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{_PREFIX}{time.time_ns():x}-{os.getpid()}-{secrets.token_hex(4)}"
    path = directory / name
    path.mkdir()
    return path


def publish(directory: Path, generation: Path, legacy: Iterable[str] = ()) -> None:
    """Make a finished generation the published one, then remove the others.

    Args:
        directory: The index directory.
        generation: A generation made by new_generation, completely written.
        legacy: Names of the files an index without generations kept directly
            in the directory; they are removed too.
    """
    temporary = directory / f".{CURRENT}.{generation.name}"
    with open(temporary, "w") as file:
        file.write(generation.name + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, directory / CURRENT)
    for entry in directory.iterdir():
        if entry.name.startswith(_PREFIX) and entry.name != generation.name:
            shutil.rmtree(entry, ignore_errors=True)
    for name in legacy:
        (directory / name).unlink(missing_ok=True)


def load(directory: Path, loader: Callable[[Path], T]) -> T:
    """Load the published generation, again if it is replaced meanwhile.

    Args:
        directory: The index directory.
        loader: Reads every file it needs from the directory it is given.

    Raises:
        FileNotFoundError: If a file is missing from the published generation.
    """
    for _ in range(3):
        files = current(directory)
        try:
            return loader(files)
        except FileNotFoundError:
            if current(directory) == files:
                raise  # Not replaced: the file is really missing.
    return loader(current(directory))
