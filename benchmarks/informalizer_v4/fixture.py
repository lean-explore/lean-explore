"""Offline fixture: small databases from a few Mathlib files, without Lean.

The parse stage of the current code reads the chosen files and the
production writer stores them, so the fixture's rows, statement contexts
and notes are what a parse-only V4 database holds. Three databases follow:

- ``parser.db``: the parse stage's output, every context with route
  ``source``, as a build without ``--statement-export`` writes it;
- ``exact.db``: the same rows with route ``environment``, a deterministic
  tenth of the contexts changed (standing in for contexts Lean prints
  differently) and a twentieth left on route ``source`` (standing in for
  declarations the exact route could not match to the export);
- ``main.db``: the same rows without statement contexts.

``reference.jsonl`` is a stand-in for the exact export, written from the
parsed rows and marked ``"fixture": true``; graders shown it see parser
text, not Lean's, so fixture grades exercise the flow and measure nothing.
``input-status.jsonl`` stands in for the ground-truth comparison: the
changed tenth is labelled ``mismatch`` and a further twenty-fifth
``lean-additions``.
"""

import asyncio
import json
import shutil
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from benchmarks.informalizer_v4.common import sha256_text
from benchmarks.informalizer_v4.population import read_rows, written_kind
from benchmarks.informalizer_v4.reference import SCHEMA
from lean_explore.extract.docgen.writer import insert_declarations_batch
from lean_explore.extract.source.reader import parse_package_sources
from lean_explore.extract.types import Declaration
from lean_explore.models.search_db import create_schema

DEFAULT_MODULES = (
    "Mathlib.Algebra.Group.Basic",
    "Mathlib.Algebra.Group.Prod",
    "Mathlib.CategoryTheory.Iso",
    "Mathlib.Data.Nat.Factorial.Basic",
    "Mathlib.Order.Basic",
)
"""Files with written theorems and definitions, instances, structures, and
``to_additive``, ``simps`` and ``reassoc`` declarations."""

EXPORT_KINDS = {
    "theorem": "theorem",
    "definition": "def",
    "instance": "instance",
    "structure": "structure",
    "alias": "theorem",
}
INFOS = {"theorem": "theorem", "structure": "inductive"}
"""Exporter ``info`` of a stand-in kind; every other kind is a definition."""


def parse(mathlib: Path, modules: Sequence[str]) -> list[Declaration]:
    """Parse the chosen modules of a Mathlib checkout."""
    chosen = set(modules)
    return parse_package_sources(
        mathlib, "https://example.invalid/mathlib4/", lambda module: module in chosen
    )


async def write_database(path: Path, declarations: list[Declaration]) -> None:
    """Store declarations with the production schema and writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(create_schema)
        async with AsyncSession(engine) as session:
            await insert_declarations_batch(session, declarations)
    finally:
        await engine.dispose()


def _bucket(name: str, start: int, modulus: int) -> bool:
    """A deterministic pseudo-random share of names, one in ``modulus``."""
    return int(sha256_text(name)[start : start + 8], 16) % modulus == 0


def changed(name: str) -> bool:
    """Whether the exact route's context of ``name`` differs, for a tenth of names."""
    return _bucket(name, 0, 10)


def fallback(name: str) -> bool:
    """Whether the exact route kept the parser's context, for a twentieth."""
    return not changed(name) and _bucket(name, 8, 20)


def additions(name: str) -> bool:
    """Whether the stand-in comparison reports Lean additions, for a 25th."""
    return not changed(name) and _bucket(name, 16, 25)


def add_route(path: Path, exact: bool) -> None:
    """Record the route of every context; on the exact route, change some."""
    connection = sqlite3.connect(path)
    try:
        columns = connection.execute("PRAGMA table_info(statement_contexts)")
        if "route" not in {column[1] for column in columns}:
            connection.execute("ALTER TABLE statement_contexts ADD COLUMN route TEXT")
        route = "environment" if exact else "source"
        connection.execute("UPDATE statement_contexts SET route = ?", (route,))
        if exact:
            query = "SELECT name FROM statement_contexts"
            names = [row[0] for row in connection.execute(query)]
            connection.executemany(
                "UPDATE statement_contexts SET context = context || ? WHERE name = ?",
                (("\n-- as elaborated", name) for name in names if changed(name)),
            )
            connection.executemany(
                "UPDATE statement_contexts SET route = 'source' WHERE name = ?",
                ((name,) for name in names if fallback(name)),
            )
        connection.commit()
    finally:
        connection.close()


def write_labels(database: Path, path: Path) -> None:
    """Write stand-in comparison findings in the ground-truth line format."""
    lines = []
    for row in read_rows(database):
        if changed(row.name):
            status, category = "mismatch", "name-missing"
        elif additions(row.name):
            status, category = "lean-additions", "lean-additions"
        else:
            continue
        lines.append(
            {
                "name": row.name,
                "module": row.module,
                "status": status,
                "category": category,
                "causes": ["fixture"],
            }
        )
    path.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
        encoding="utf-8",
    )


def drop_contexts(path: Path) -> None:
    """Remove statement contexts, as in a database built before they existed."""
    connection = sqlite3.connect(path)
    try:
        connection.execute("DROP TABLE IF EXISTS statement_contexts")
        connection.commit()
    finally:
        connection.close()


def _statement(text: str) -> str:
    """A declaration's statement: its text before ``:=``, whitespace collapsed."""
    return " ".join(text.split(":=", 1)[0].split())[:4000]


def export_record(row: Any, names: set[str], dependencies: list[str]) -> dict[str, Any]:
    """One stand-in export line for a parsed row."""
    kind = EXPORT_KINDS.get(written_kind(row.source_text), "def")
    record: dict[str, Any] = {
        "name": row.name,
        "module": row.module,
        "kind": kind,
        "info": INFOS.get(kind, "definition"),
        "flags": [],
        "signature": _statement(row.context or row.source_text),
        "type_constants": [d for d in dependencies if d in names and d != row.name],
    }
    if kind in ("def", "instance") and ":=" in row.source_text:
        record["value"] = " ".join(row.source_text.split(":=", 1)[1].split())[:1500]
    return record


def write_reference(database: Path, path: Path, modules: Sequence[str]) -> None:
    """Write the stand-in export from the parser database."""
    rows = read_rows(database)
    names = {row.name for row in rows}
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        dependencies = dict(
            connection.execute("SELECT name, dependencies FROM declarations")
        )
    finally:
        connection.close()
    header = {
        "schema": SCHEMA,
        "version": 1,
        "lean_version": "fixture",
        "modules": list(modules),
        "fixture": True,
    }
    lines = [header] + [
        export_record(row, names, json.loads(dependencies.get(row.name) or "[]"))
        for row in rows
    ]
    path.write_text(
        "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
        encoding="utf-8",
    )


def build_fixture(
    mathlib: Path, out: Path, modules: Sequence[str] = DEFAULT_MODULES
) -> dict[str, Path]:
    """Build the three fixture databases and the stand-in reference.

    Returns:
        Paths by role: ``parser``, ``exact``, ``main``, ``reference`` and
        ``input_status``.
    """
    declarations = parse(mathlib, modules)
    if not declarations:
        raise ValueError(f"no declarations parsed from {modules} under {mathlib}")
    paths = {key: out / f"{key}.db" for key in ("parser", "exact", "main")}
    asyncio.run(write_database(paths["parser"], declarations))
    for key in ("exact", "main"):
        shutil.copyfile(paths["parser"], paths[key])
    add_route(paths["parser"], exact=False)
    add_route(paths["exact"], exact=True)
    drop_contexts(paths["main"])
    reference = out / "reference.jsonl"
    write_reference(paths["parser"], reference, modules)
    labels = out / "input-status.jsonl"
    write_labels(paths["parser"], labels)
    return {**paths, "reference": reference, "input_status": labels}
