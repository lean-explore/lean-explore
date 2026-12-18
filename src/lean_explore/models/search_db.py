"""SQLAlchemy ORM models for Lean declaration database.

Simple schema for a Lean declaration search engine.
Uses SQLAlchemy 2.0 syntax with SQLite for storage and FAISS for vector search.
"""

import struct

from sqlalchemy import Connection, Integer, LargeBinary, Text, inspect, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import CreateColumn, CreateIndex, CreateTable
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


def _has_column(connection: Connection, table: str, column: str) -> bool:
    """Whether a table of the database has a column."""
    return column in {found["name"] for found in inspect(connection).get_columns(table)}


def add_column_if_missing(
    connection: Connection, model: type[Base], column_name: str
) -> None:
    """Add a model's column to a table made before the column existed.

    The table must exist. Two processes preparing one database cannot fail
    on each other: the one that finds the column already added carries on.

    Args:
        connection: Connection to the database.
        model: The ORM model whose table needs the column.
        column_name: Name of the column to add.
    """
    table = Base.metadata.tables[model.__tablename__]
    if _has_column(connection, table.name, column_name):
        return
    definition = CreateColumn(table.c[column_name]).compile(dialect=connection.dialect)
    try:
        connection.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {definition}"))
    except OperationalError:
        if not _has_column(connection, table.name, column_name):
            raise


def create_schema(connection: Connection) -> None:
    """Create every table and index that the database does not have yet.

    Each statement is ``CREATE … IF NOT EXISTS``, so two processes preparing
    one database cannot fail on each other. A column added to a table since
    the database was made is added to it.

    Args:
        connection: Connection to the database.
    """
    for table in Base.metadata.sorted_tables:
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in sorted(table.indexes, key=lambda index: index.name or ""):
            connection.execute(CreateIndex(index, if_not_exists=True))
    add_column_if_missing(connection, InformalizationInput, "terms")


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

    terms: Mapped[str | None] = mapped_column(Text, nullable=True)
    """JSON array of the names of the definitions that were quoted, in the
    order shown. None for a description stored before they were recorded.

    Which definitions a prompt quotes depends on how often each name is used
    in the whole database, so it shifts as declarations come and go. With
    the names recorded, an update can tell whether what the model was
    actually shown still holds, whatever a prompt would quote today.
    """


class ExtractionState(Base):
    """What an in-place update of the database has to remember between runs.

    It is working data of the extraction pipeline: search never reads it.
    The keys are the registry name of each package, whose value is the
    commit its declarations were last extracted at, and the keys that
    ``lean_explore.extract.update`` names: the prompt version the
    descriptions were checked against and the next unused declaration id.
    """

    __tablename__ = "extraction_state"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    """What is remembered."""

    value: Mapped[str] = mapped_column(Text, nullable=False)
    """Its value at the end of the last update."""


class DeclarationPackage(Base):
    """The package each declaration was read from.

    A module name does not say which package a declaration belongs to once
    a package indexes every file of its repository: two of them can each
    have a module ``Main``. An in-place update therefore records the
    package with the name, and reads it back to decide which rows a
    package that was parsed again speaks for. It is working data of the
    extraction pipeline: search never reads it, and a declaration without
    a row here was stored before packages were recorded.
    """

    __tablename__ = "declaration_packages"

    name: Mapped[str] = mapped_column(Text, primary_key=True)
    """Fully qualified Lean name of the declaration."""

    package: Mapped[str] = mapped_column(Text, nullable=False)
    """Registry name of the package the declaration was read from."""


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
