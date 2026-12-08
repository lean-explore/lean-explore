"""Builders shared by the tests of updating an extraction in place."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.types import Declaration
from lean_explore.extract.versions import PROMPT_KEY
from lean_explore.models import ExtractionState
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    make_declaration,
)

VERSIONS = {"lean": "l", "batteries": "b", "mathlib": "aaa", PROMPT_KEY: "3"}


def parsed(name: str, module: str = "Mathlib.A", **fields) -> Declaration:
    """Build a declaration as extraction returns it."""
    values = {
        "docstring": None,
        "source_text": f"def {name} := 0",
        "source_link": f"https://example.com/aaa/{name}",
        "dependencies": None,
    }
    return Declaration(name=name, module=module, **(values | fields))


def stored(name: str, module: str = "Mathlib.A", **fields):
    """Build a stored row that matches ``parsed`` of the same name."""
    fields.setdefault("source_text", f"def {name} := 0")
    row = make_declaration(name, module=module, **fields)
    row.source_link = f"https://example.com/aaa/{name}"
    return row


async def described_database(tmp_path, rows, previous_runs):
    """Create a database whose described rows were described by the fake."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", rows)
    await informalize_declarations(engine, generator=FakeTextGenerator())
    return engine


async def stored_state(engine) -> dict[str, str]:
    """Load what the last update recorded."""
    async with AsyncSession(engine) as session:
        rows = (await session.execute(select(ExtractionState))).scalars()
        return {row.key: row.value for row in rows}


async def stored_names(engine, model) -> set[str]:
    """Load the names that have a row in a table keyed by name."""
    async with AsyncSession(engine) as session:
        return set((await session.execute(select(model.name))).scalars())
