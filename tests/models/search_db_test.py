"""Tests for the search database models.

These tests verify the SQLAlchemy ORM models and custom types,
particularly the BinaryEmbedding type for storing embeddings.
"""

import struct

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import create_async_engine

from lean_explore.models import Declaration, create_schema
from lean_explore.models.search_db import BinaryEmbedding


class TestBinaryEmbedding:
    """Tests for BinaryEmbedding custom type."""

    def test_process_bind_param_converts_to_binary(self):
        """Test that list[float] is converted to binary."""
        embedding_type = BinaryEmbedding()
        values = [0.1, 0.2, 0.3, 0.4]

        result = embedding_type.process_bind_param(values, None)

        assert isinstance(result, bytes)
        # Should be 4 bytes per float
        assert len(result) == len(values) * 4

    def test_process_bind_param_none(self):
        """Test that None is preserved."""
        embedding_type = BinaryEmbedding()

        result = embedding_type.process_bind_param(None, None)

        assert result is None

    def test_process_result_value_converts_to_list(self):
        """Test that binary is converted back to list[float]."""
        embedding_type = BinaryEmbedding()
        original = [0.1, 0.2, 0.3, 0.4]
        binary = struct.pack(f"{len(original)}f", *original)

        result = embedding_type.process_result_value(binary, None)

        assert isinstance(result, list)
        assert len(result) == len(original)
        for i, val in enumerate(original):
            assert abs(result[i] - val) < 1e-6

    def test_process_result_value_none(self):
        """Test that None is preserved."""
        embedding_type = BinaryEmbedding()

        result = embedding_type.process_result_value(None, None)

        assert result is None

    def test_roundtrip(self):
        """Test that data survives a round-trip conversion."""
        embedding_type = BinaryEmbedding()
        original = [0.1, 0.2, 0.3, 0.4, 0.5]

        binary = embedding_type.process_bind_param(original, None)
        recovered = embedding_type.process_result_value(binary, None)

        assert len(recovered) == len(original)
        for i, val in enumerate(original):
            assert abs(recovered[i] - val) < 1e-6


class TestDeclarationModel:
    """Tests for Declaration ORM model."""

    async def test_create_declaration(self, async_db_session):
        """Test creating a basic declaration."""
        declaration = Declaration(
            name="Test.Declaration",
            module="Test.Module",
            source_text="def test := 1",
            source_link="https://example.com/test",
        )
        async_db_session.add(declaration)
        await async_db_session.commit()

        result = await async_db_session.execute(
            select(Declaration).where(Declaration.name == "Test.Declaration")
        )
        loaded = result.scalar_one()

        assert loaded.name == "Test.Declaration"
        assert loaded.module == "Test.Module"
        assert loaded.id is not None

    async def test_declaration_with_embedding(self, async_db_session):
        """Test declaration with embedding storage."""
        embedding = [0.1] * 1024  # 1024-dimensional embedding
        declaration = Declaration(
            name="Test.WithEmbedding",
            module="Test",
            source_text="def test := 1",
            source_link="https://example.com",
            informalization="A test declaration",
            informalization_embedding=embedding,
        )
        async_db_session.add(declaration)
        await async_db_session.commit()

        result = await async_db_session.execute(
            select(Declaration).where(Declaration.name == "Test.WithEmbedding")
        )
        loaded = result.scalar_one()

        assert loaded.informalization_embedding is not None
        assert len(loaded.informalization_embedding) == 1024
        assert abs(loaded.informalization_embedding[0] - 0.1) < 1e-6

    async def test_declaration_unique_name(self, async_db_engine):
        """Test that declaration names must be unique."""
        from sqlalchemy.exc import IntegrityError
        from sqlalchemy.ext.asyncio import AsyncSession

        async with AsyncSession(async_db_engine) as session:
            decl1 = Declaration(
                name="Unique.Name",
                module="Test",
                source_text="def test := 1",
                source_link="https://example.com",
            )
            session.add(decl1)
            await session.commit()

            decl2 = Declaration(
                name="Unique.Name",  # Same name
                module="Test2",
                source_text="def test := 2",
                source_link="https://example.com/2",
            )
            session.add(decl2)

            with pytest.raises(IntegrityError):
                await session.commit()

            await session.rollback()

    async def test_declaration_optional_fields(self, async_db_session):
        """Test declaration with optional fields as None."""
        declaration = Declaration(
            name="Minimal.Declaration",
            module="Test",
            source_text="def minimal := 1",
            source_link="https://example.com",
            docstring=None,
            dependencies=None,
            informalization=None,
            informalization_embedding=None,
        )
        async_db_session.add(declaration)
        await async_db_session.commit()

        result = await async_db_session.execute(
            select(Declaration).where(Declaration.name == "Minimal.Declaration")
        )
        loaded = result.scalar_one()

        assert loaded.docstring is None
        assert loaded.dependencies is None
        assert loaded.informalization is None
        assert loaded.informalization_embedding is None


async def test_create_schema_twice_and_on_an_older_database(tmp_path):
    """Every statement is idempotent, so preparing a database again is safe."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Declaration.__table__.create)

    for _ in range(2):
        async with engine.begin() as connection:
            await connection.run_sync(create_schema)

    async with engine.begin() as connection:
        tables = await connection.run_sync(
            lambda sync: set(inspect(sync).get_table_names())
        )
    await engine.dispose()
    assert {"declarations", "statement_contexts", "informalization_inputs"} <= tables


def test_column_added_to_a_table_made_before_it(tmp_path):
    """An older fingerprint table gains the column, and keeps its rows."""
    from sqlalchemy import create_engine, text

    from lean_explore.models import InformalizationInput, add_column_if_missing

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE informalization_inputs "
                "(name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL)"
            )
        )
        connection.execute(
            text("INSERT INTO informalization_inputs VALUES ('A', 'abc')")
        )
        add_column_if_missing(connection, InformalizationInput, "terms")
        add_column_if_missing(connection, InformalizationInput, "terms")
        rows = connection.execute(
            text("SELECT name, fingerprint, terms FROM informalization_inputs")
        ).all()
    engine.dispose()

    assert rows == [("A", "abc", None)]
