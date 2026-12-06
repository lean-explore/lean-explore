"""Tests for inserting extracted declarations into the database."""

import json

from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from lean_explore.extract.docgen.writer import insert_declarations_batch
from lean_explore.extract.types import Declaration
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import StatementContext


def _declaration(index: int, dependencies: list[str] | None = None) -> Declaration:
    """Build a distinct extracted declaration."""
    return Declaration(
        name=f"Test.Declaration{index}",
        module="Test.Module",
        docstring=f"Test declaration {index}",
        source_text=f"def test{index} := {index}",
        source_link=f"https://example.com/test{index}.lean#L1-L1",
        dependencies=dependencies,
    )


async def _stored(session) -> list[DBDeclaration]:
    """Return all stored declarations ordered by id."""
    result = await session.execute(select(DBDeclaration).order_by(DBDeclaration.id))
    return list(result.scalars().all())


async def test_database_made_before_statement_contexts(tmp_path):
    """A declarations-only database gets the context table on first use."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(DBDeclaration.__table__.create)
    row = _declaration(0).model_copy(update={"statement_context": "variable (a : Nat)"})

    async with AsyncSession(engine) as session:
        assert await insert_declarations_batch(session, [row, _declaration(1)]) == 2
    async with AsyncSession(engine) as session:
        result = await session.execute(select(StatementContext.name))
        assert result.scalars().all() == ["Test.Declaration0"]
    await engine.dispose()


async def test_context_table_made_before_the_added_columns(tmp_path):
    """A context table without the newer columns gets them on first use."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(DBDeclaration.__table__.create)
        await connection.execute(
            text(
                "CREATE TABLE statement_contexts "
                "(name TEXT PRIMARY KEY, context TEXT NOT NULL, note TEXT)"
            )
        )
    row = _declaration(0).model_copy(
        update={
            "statement_context": "theorem t : True",
            "statement_confidence": "approximated",
            "name_confidence": "approximate",
            "statement_route": "source",
        }
    )

    async with AsyncSession(engine) as session:
        assert await insert_declarations_batch(session, [row]) == 1
    async with engine.connect() as connection:
        columns = await connection.run_sync(
            lambda sync: inspect(sync).get_columns("statement_contexts")
        )
    async with AsyncSession(engine) as session:
        [stored] = (await session.execute(select(StatementContext))).scalars().all()
    await engine.dispose()
    assert [column["name"] for column in columns][-3:] == [
        "confidence",
        "name_confidence",
        "route",
    ]
    assert (stored.confidence, stored.name_confidence, stored.route) == (
        "approximated",
        "approximate",
        "source",
    )


class TestInsertDeclarationsBatch:
    """Tests for database insertion."""

    async def test_stores_all_fields(self, async_db_session):
        """Test inserting a declaration stores every field."""
        inserted = await insert_declarations_batch(
            async_db_session, [_declaration(0, ["Nat", "Bool"])], batch_size=100
        )

        [stored] = await _stored(async_db_session)
        assert inserted == 1
        assert (stored.name, stored.module, stored.docstring) == (
            "Test.Declaration0",
            "Test.Module",
            "Test declaration 0",
        )
        assert stored.source_text == "def test0 := 0"
        assert stored.source_link == "https://example.com/test0.lean#L1-L1"
        assert json.loads(stored.dependencies) == ["Nat", "Bool"]
        assert stored.informalization is None

    async def test_statement_context_is_stored_beside_the_declaration(
        self, async_db_session
    ):
        """A context and its note are written; declarations without one have none."""
        with_context = _declaration(0).model_copy(
            update={"statement_context": "variable (a : Nat)", "statement_note": "N."}
        )
        duplicate = with_context.model_copy(update={"statement_context": "changed"})

        await insert_declarations_batch(
            async_db_session, [with_context, duplicate, _declaration(1)]
        )

        result = await async_db_session.execute(select(StatementContext))
        assert [(c.name, c.context, c.note) for c in result.scalars()] == [
            ("Test.Declaration0", "variable (a : Nat)", "N.")
        ]

    async def test_confidences_are_stored_with_the_context(self, async_db_session):
        """The statement's and the name's confidence are written beside the context."""
        row = _declaration(0).model_copy(
            update={
                "statement_context": "theorem t : True",
                "statement_confidence": "exact",
                "name_confidence": "exact",
            }
        )

        await insert_declarations_batch(async_db_session, [row, _declaration(1)])

        result = await async_db_session.execute(select(StatementContext))
        assert [
            (c.name, c.confidence, c.name_confidence) for c in result.scalars()
        ] == [("Test.Declaration0", "exact", "exact")]

    async def test_route_is_stored_with_the_context(self, async_db_session):
        """The route that wrote a statement is kept beside it."""
        rows = [
            _declaration(0).model_copy(
                update={"statement_context": "s", "statement_route": "source"}
            ),
            _declaration(1).model_copy(
                update={"statement_context": "e", "statement_route": "environment"}
            ),
        ]

        await insert_declarations_batch(async_db_session, rows)

        result = await async_db_session.execute(
            select(StatementContext.name, StatementContext.route)
        )
        assert sorted(result.all()) == [
            ("Test.Declaration0", "source"),
            ("Test.Declaration1", "environment"),
        ]

    async def test_skipped_duplicate_does_not_bring_its_context(self, async_db_session):
        """A row that is not inserted cannot attach its statement to the stored one."""
        stored_first = _declaration(0)
        same_name = stored_first.model_copy(
            update={"source_text": "other", "statement_context": "other statement"}
        )

        await insert_declarations_batch(async_db_session, [stored_first, same_name])

        result = await async_db_session.execute(select(StatementContext))
        assert result.scalars().all() == []

    async def test_empty_dependencies_stored_as_null(self, async_db_session):
        """Test that None and empty dependency lists are stored as NULL."""
        await insert_declarations_batch(
            async_db_session, [_declaration(0, None), _declaration(1, [])]
        )

        assert [d.dependencies for d in await _stored(async_db_session)] == [
            None,
            None,
        ]

    async def test_skips_duplicates(self, async_db_session):
        """Test that duplicate names are skipped and keep the first version."""
        first = _declaration(0)
        duplicate = first.model_copy(update={"docstring": "changed"})

        inserted = await insert_declarations_batch(
            async_db_session, [first, duplicate], batch_size=100
        )

        stored = await _stored(async_db_session)
        assert inserted == 1
        assert [d.docstring for d in stored] == ["Test declaration 0"]

    async def test_multiple_batches(self, async_db_session):
        """Test inserting more declarations than one batch holds."""
        declarations = [_declaration(i) for i in range(10)]

        inserted = await insert_declarations_batch(
            async_db_session, declarations, batch_size=3
        )

        stored = await _stored(async_db_session)
        assert inserted == 10
        assert [d.name for d in stored] == [d.name for d in declarations]

    async def test_empty_input(self, async_db_session):
        """Test inserting nothing returns zero."""
        assert await insert_declarations_batch(async_db_session, []) == 0
