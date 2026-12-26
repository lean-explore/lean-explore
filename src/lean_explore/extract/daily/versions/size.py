"""Count how much an index version holds, for the website to show.

Counting reads every declaration, which takes a while on a large index. It is
therefore done once, by the build, and kept in a file of the version. The
website reads ``index_size.json`` on its Index page, and counts for itself in a
version without one.
"""

import sqlite3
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

_LINES = """
WITH links AS (
    SELECT substr(source_link, 1, instr(source_link, '#L') - 1) AS file,
           substr(source_link, instr(source_link, '#L') + 2) AS span
    FROM declarations
    WHERE source_link GLOB '*#L[0-9]*'
),
spans AS (
    SELECT file,
           CAST(span AS INTEGER) AS first,
           CASE WHEN instr(span, '-L') > 0
                THEN CAST(substr(span, instr(span, '-L') + 2) AS INTEGER)
                ELSE CAST(span AS INTEGER)
           END AS last
    FROM links
),
reached AS (
    SELECT first, last,
           max(last) OVER (
               PARTITION BY file ORDER BY first, last
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS before
    FROM spans
)
SELECT coalesce(sum(max(0, last - max(first - 1, coalesce(before, 0)))), 0)
FROM reached
"""
"""Declarations can share lines, as a theorem and the additive one made from it
do. Each line of a file is counted once, by adding only what a declaration has
past the furthest line reached before it."""


class IndexSize(TypedDict):
    """What takes a while to count in an index.

    Attributes:
        lines: Lines of source that the declarations take up.
        kinds: Declarations in each group of kinds.
    """

    lines: int
    kinds: dict[str, int]


def count_size(database: Path) -> IndexSize:
    """Count the lines and kinds of a database's declarations.

    Args:
        database: The database file, which is only read.
    """
    kinds = dict.fromkeys([*_KIND_GROUPS.values(), "other"], 0)
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        (lines,) = connection.execute(_LINES).fetchone()
        for (source,) in connection.execute("SELECT source_text FROM declarations"):
            kinds[_KIND_GROUPS.get(declaration_keyword(source) or "", "other")] += 1
    return {"lines": lines, "kinds": kinds}


def write_size(directory: Path, database: Path) -> None:
    """Count a version's database and keep the counts beside it.

    Args:
        directory: The version directory.
        database: The version's database.
    """
    write_json_atomically(directory / SIZE_NAME, count_size(database))
