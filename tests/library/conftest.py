"""A small index database to browse."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from lean_explore.library import LibraryReader
from lean_explore.models import Base, Declaration

# (name, module, line, source text, informalization)
ROWS = [
    ("IsOpen", "Mathlib.Topology.Basic", 20, "def IsOpen := 0", "**Open set.** A."),
    ("isOpen_univ", "Mathlib.Topology.Basic", 30, "@[simp] theorem isOpen_univ", None),
    ("Topo", "Mathlib.Topology.Basic", 10, "/-- a def -/\nclass Topo", "No title."),
    ("Comp", "Mathlib.Topology.Order.Compact", 1, "lemma Comp", "**Compact.** B."),
    ("Group", "Mathlib.Algebra.Group", 1, "class Group", "**Group.** C."),
    ("Group.one", "Mathlib.Algebra.Group.Basic", 1, "theorem one", None),
    ("Nat", "Init.Prelude", 1, "inductive Nat", "**Natural numbers.** D."),
    ("HashMap", "Std.HashMap", 1, "structure HashMap", None),
    ("Oracle", "VCVio.Oracle", 1, "def Oracle", None),
    ("Sig", "HashSig.Basic", 1, "def Sig", None),
    ("rh", "Main", 1, "theorem rh", "**The Riemann hypothesis.** E."),
    ("Lib.a", "Lib.A", 1, "theorem a", None),
    ("New.thing", "Unlisted.Deep.File", 1, "def thing", None),
]


@pytest.fixture
def database_url(tmp_path: Path) -> str:
    """The address of a database that holds ROWS, for an asynchronous driver."""
    path = tmp_path / "index.db"
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        for number, (name, module, line, source, informal) in enumerate(ROWS, 1):
            session.add(
                Declaration(
                    id=number,
                    name=name,
                    module=module,
                    source_text=source,
                    source_link=f"https://example.com/File.lean#L{line}-L{line + 1}",
                    informalization=informal,
                )
            )
        session.commit()
    engine.dispose()
    return f"sqlite+aiosqlite:///{path}"


@pytest.fixture
def reader(database_url: str):
    """A reader of that database."""
    reader = LibraryReader(database_url)
    yield reader
    reader.close()
