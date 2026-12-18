"""Match repository paths against the path globs of a package registry entry.

A glob is relative to the repository root and uses ``/`` as separator. ``*``
and ``?`` match within one path component, ``**`` matches any number of whole
components, and ``[...]`` is a character class, so ``Mathlib/**`` selects
every file below ``Mathlib`` and ``src/Init.lean`` selects one file.
"""

import re
from collections.abc import Sequence
from functools import cache


@cache
def glob_pattern(glob: str) -> re.Pattern[str]:
    """Compile a path glob to an anchored regular expression.

    Args:
        glob: Path glob relative to the repository root.

    Returns:
        A pattern that matches a whole ``/``-separated path.
    """
    pieces: list[str] = []
    index = 0
    while index < len(glob):
        if glob.startswith("**/", index):
            pieces.append("(?:[^/]+/)*")
            index += 3
        elif glob.startswith("**", index):
            pieces.append(".*")
            index += 2
        elif glob[index] == "*":
            pieces.append("[^/]*")
            index += 1
        elif glob[index] == "?":
            pieces.append("[^/]")
            index += 1
        elif glob[index] == "[" and "]" in glob[index + 1 :]:
            end = glob.index("]", index + 1)
            pieces.append(glob[index : end + 1])
            index = end + 1
        else:
            pieces.append(re.escape(glob[index]))
            index += 1
    return re.compile("".join(pieces) + r"\Z")


def matches_any(path: str, globs: Sequence[str]) -> bool:
    """Tell whether a repository path matches one of the globs.

    Args:
        path: Path relative to the repository root, with ``/`` separators.
        globs: Path globs relative to the repository root.

    Returns:
        True if some glob matches the whole path.
    """
    return any(glob_pattern(glob).match(path) for glob in globs)
