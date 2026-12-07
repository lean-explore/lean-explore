"""SQLAlchemy ORM models for Lean declaration database.

Simple schema for a Lean declaration search engine.
Uses SQLAlchemy 2.0 syntax with SQLite for storage and FAISS for vector search.
"""

import struct

from sqlalchemy import Connection, Integer, LargeBinary, Text, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable
from sqlalchemy.types import TypeDecorator


class BinaryEmbedding(TypeDecorator):
    """Custom type for storing embeddings as binary blobs.

    Converts between Python list[float] and compact binary representation.
    Uses float32 (4 bytes per dimension) for ~5x space savings over JSON.
    """

    impl = LargeBinary
    cache_ok = True

    def process_bind_param(self, value: list[float] | None, dialect) -> bytes | None:
        """Convert list[float] to binary for storage."""
        if value is None:
            return None
        return struct.pack(f"{len(value)}f", *value)

    def process_result_value(self, value: bytes | None, dialect) -> list[float] | None:
        """Convert binary back to list[float] on retrieval."""
        if value is None:
            return None
        num_floats = len(value) // 4
        return list(struct.unpack(f"{num_floats}f", value))


class Base(DeclarativeBase):
    """Base class for SQLAlchemy declarative models."""

    pass


def create_table_if_missing(connection: Connection, model: type[Base]) -> None:
    """Create a model's table in a database made before the table existed.

    The statement is a single ``CREATE TABLE IF NOT EXISTS``, so two
    processes preparing one database cannot fail on each other.

    Args:
        connection: Connection to the database.
        model: The ORM model whose table is needed.
    """
    table = Base.metadata.tables[model.__tablename__]
    connection.execute(CreateTable(table, if_not_exists=True))


def add_column_if_missing(
    connection: Connection, model: type[Base], column: str
) -> None:
    """Add a nullable column to a table made before the column existed.

    Args:
        connection: Connection to the database.
        model: The ORM model whose table may lack the column.
        column: Name of the column, which the model declares as nullable.
    """
    table = Base.metadata.tables[model.__tablename__]
    present = {info["name"] for info in inspect(connection).get_columns(table.name)}
    if column not in present:
        column_type = table.c[column].type.compile(connection.dialect)
        connection.execute(
            text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column}" {column_type}')
        )


def create_schema(connection: Connection) -> None:
    """Create every table and index that the database does not have yet.

    Each statement is ``CREATE … IF NOT EXISTS``, so two processes preparing
    one database cannot fail on each other.

    Args:
        connection: Connection to the database.
    """
    for table in Base.metadata.sorted_tables:
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in sorted(table.indexes, key=lambda index: index.name or ""):
            connection.execute(CreateIndex(index, if_not_exists=True))


class StatementContext(Base):
    """What a declaration states, with the section scope it relies on.

    Informalization shows this to the model in place of the declaration's own
    source, which leaves out section variables and included hypotheses. It is
    working data of the extraction pipeline: search never reads it, and a
    database without the table, or without a row for a declaration, is
    informalized from the declaration's source.
    """

    __tablename__ = "statement_contexts"

    name: Mapped[str] = mapped_column(Text, primary_key=True)
    """Fully qualified Lean name of the declaration."""

    context: Mapped[str] = mapped_column(Text, nullable=False)
    """Namespace, opened namespaces, used section variables and statement."""

    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    """How the declaration differs from ``context``, when that is the
    statement of the declaration it is an alias of or is generated from."""

    confidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    """How the section variables of ``context`` were chosen: ``exact`` when
    Lean's rule decides each on the text, ``approximated`` when a heuristic
    decides some. A statement from a build's export is ``exact``, or
    ``ambiguous`` when two of its parts still print alike. Null in databases
    made before the column existed."""

    name_confidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    """How far the declaration's name can be trusted: ``exact`` when the
    source settles it, ``approximate`` when a naming rule guessed it, ``low``
    when that guess is often wrong. Null in databases made before the column
    existed."""

    route: Mapped[str | None] = mapped_column(Text, nullable=True)
    """What wrote ``context``: ``source`` when it is reconstructed from the
    source, ``environment`` when it is the statement a built Lean environment
    exported, and ``fallback`` when it is reconstructed in a module that the
    package's export does not cover or match. Null in databases made before
    the column existed."""


class InformalizationInput(Base):
    """A fingerprint of what the model was shown when it described a declaration.

    An informalization is reused in a later extraction only when the
    fingerprint of what the model would be shown now is the same. A
    description without a row here was made before fingerprints were recorded
    and is not reused.
    """

    __tablename__ = "informalization_inputs"

    name: Mapped[str] = mapped_column(Text, primary_key=True)
    """Fully qualified Lean name of the declaration."""

    fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    """Hash of the prompt version, the statement shown and its term definitions."""


class Declaration(Base):
    """Represents a Lean declaration for search."""

    __tablename__ = "declarations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    """Primary key identifier."""

    name: Mapped[str] = mapped_column(Text, unique=True, index=True, nullable=False)
    """Fully qualified Lean name (e.g., 'Nat.add')."""

    module: Mapped[str] = mapped_column(Text, index=True, nullable=False)
    """Module name (e.g., 'Mathlib.Data.List.Basic')."""

    docstring: Mapped[str | None] = mapped_column(Text, nullable=True)
    """Documentation string from the source code, if available."""

    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    """The actual Lean source code for this declaration."""

    source_link: Mapped[str] = mapped_column(Text, nullable=False)
    """GitHub URL to the declaration source code."""

    dependencies: Mapped[str | None] = mapped_column(Text, nullable=True)
    """JSON array of declaration names this declaration depends on."""

    informalization: Mapped[str | None] = mapped_column(Text, nullable=True)
    """Natural language description of the declaration."""

    informalization_embedding: Mapped[list[float] | None] = mapped_column(
        BinaryEmbedding, nullable=True
    )
    """1024-dimensional embedding of the informalization text (binary float32)."""
