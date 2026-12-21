"""List the Lean files of a directory without leaving it.

A checkout can hold a link to any path of the machine that reads it: a
directory link, a file link, or a link in place of the directory that the
walk starts from. Every walk over a checkout goes through ``lean_files``,
which follows no directory link and, given the checkout the files must be
part of, leaves out whatever resolves to a place outside it.
"""

import logging
import os
from pathlib import Path

from lean_explore.extract.packages.globs import IGNORED_DIRECTORIES

logger = logging.getLogger(__name__)


def is_inside(path: Path, directory: Path) -> bool:
    """Whether a path, with its links followed, is inside a directory.

    Args:
        path: The path to look at.
        directory: A directory, already resolved.
    """
    return path.resolve().is_relative_to(directory)


def lean_files(root: Path, confined_to: Path | None = None) -> list[Path]:
    """List the ``.lean`` files below a directory, sorted by path.

    Directory links are not followed, and the directories that hold no
    sources (``IGNORED_DIRECTORIES``) are not entered.

    Args:
        root: Directory to walk.
        confined_to: The checkout that everything read must be part of. The
            walk does not start if ``root`` resolves to a place outside it,
            and a file that does is left out. None reads every file.

    Returns:
        The files, as paths below ``root``. Empty if ``root`` is not a
        directory.
    """
    confined_to = confined_to.resolve() if confined_to is not None else None
    if confined_to is not None and not is_inside(root, confined_to):
        logger.warning("Not reading %s: it leads outside %s", root, confined_to)
        return []
    found: list[Path] = []
    outside = 0
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        subdirectories[:] = [
            name for name in subdirectories if name not in IGNORED_DIRECTORIES
        ]
        for name in names:
            path = Path(directory, name)
            if not name.endswith(".lean") or not path.is_file():
                continue
            if confined_to is not None and not is_inside(path, confined_to):
                outside += 1
                continue
            found.append(path)
    if outside:
        logger.warning("Left out %d files that link outside %s", outside, confined_to)
    return sorted(found)
