"""Count how much an index version holds, for the website to show.

Counting reads every declaration, and every Lean file of the packages, which
only the build server has. It is therefore done once, by the build, and kept in
a file of the version, which the website reads for its Index page.
"""

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import TypedDict

from lean_explore.extract.daily.versions.files import write_json_atomically
from lean_explore.extract.daily.versions.snapshot import read_only_uri
from lean_explore.library.source_text import declaration_keyword

SIZE_NAME = "index_size.json"
"""File name of the counts inside a version directory."""

_KIND_GROUPS = {
    "theorem": "theorems",
    "lemma": "theorems",
    "def": "definitions",
    "abbrev": "definitions",
    "structure": "definitions",
    "class": "definitions",
    "inductive": "definitions",
    "opaque": "definitions",
    "instance": "instances",
}
"""The group each kind of declaration is shown in; any other is ``other``."""


class IndexSize(TypedDict):
    """What takes a while to count in an index.

    Attributes:
        lines: Lines of the Lean files that the packages were read from.
        kinds: Declarations in each group of kinds.
    """

    lines: int
    kinds: dict[str, int]


def count_lines(files: Iterable[Path]) -> int:
    """Count the lines of files, with their comments and blank lines, as ``wc`` does.

    A last line that does not end in a newline counts too.
    """
    lines = 0
    for path in files:
        text = path.read_bytes()
        lines += text.count(b"\n") + (not text.endswith(b"\n") and text != b"")
    return lines


def count_kinds(database: Path) -> dict[str, int]:
    """Count the declarations of a database in each group of kinds.

    Args:
        database: The database file, which is only read.
    """
    kinds = dict.fromkeys([*_KIND_GROUPS.values(), "other"], 0)
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        for (source,) in connection.execute("SELECT source_text FROM declarations"):
            kinds[_KIND_GROUPS.get(declaration_keyword(source) or "", "other")] += 1
    return kinds


def write_size(directory: Path, database: Path, files: Iterable[Path]) -> None:
    """Count what a version was made from, and keep the counts beside it.

    Args:
        directory: The version directory.
        database: The version's database.
        files: The Lean files that the version's packages were read from.
    """
    size: IndexSize = {"lines": count_lines(files), "kinds": count_kinds(database)}
    write_json_atomically(directory / SIZE_NAME, size)
