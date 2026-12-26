"""Builders and fake clients shared by the extraction pipeline tests.

The tests use real SQLite database files (the pipeline opens extra sync and
async connections to them) plus small in-process fakes for the LLM and the
embedding model.
"""

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import Session

from lean_explore.models import (
    Base,
    Declaration,
    InformalizationInput,
    StatementContext,
)


def make_declaration(
    name: str,
    *,
    dependencies: list[str] | str | None = None,
    informalization: str | None = None,
    embedding: list[float] | None = None,
    source_text: str | None = None,
    docstring: str | None = None,
    module: str = "Test",
) -> Declaration:
    """Create a Declaration with sensible defaults for the required columns."""
    if isinstance(dependencies, list):
        dependencies = "[" + ", ".join(f'"{d}"' for d in dependencies) + "]"
    return Declaration(
        name=name,
        module=module,
        docstring=docstring,
        source_text=source_text or f"def {name} := 0",
        source_link=f"https://example.com/{name}",
        dependencies=dependencies,
        informalization=informalization,
        informalization_embedding=embedding,
    )


def make_context(name: str, context: str, note: str | None = None) -> StatementContext:
    """Create the statement context row of a declaration."""
    return StatementContext(name=name, context=context, note=note)


def make_input(name: str, fingerprint: str) -> InformalizationInput:
    """Create the input fingerprint row of a described declaration."""
    return InformalizationInput(name=name, fingerprint=fingerprint)


def sqlite_url(path: Path, *, async_driver: bool = True) -> str:
    """Return the SQLAlchemy URL of a SQLite database file."""
    driver = "sqlite+aiosqlite" if async_driver else "sqlite"
    return f"{driver}:///{path}"


def write_database(path: Path, declarations: list[Declaration]) -> Path:
    """Create a SQLite database file containing the given declarations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(sqlite_url(path, async_driver=False))
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(declarations)
        session.commit()
    engine.dispose()
    return path


async def create_database(
    path: Path, declarations: list[Declaration] = ()
) -> AsyncEngine:
    """Create a SQLite database file and return an async engine for it."""
    write_database(path, list(declarations))
    return create_async_engine(sqlite_url(path))


async def load_by_name(engine: AsyncEngine) -> dict[str, Declaration]:
    """Load all declarations keyed by name."""
    async with AsyncSession(engine) as session:
        result = await session.execute(select(Declaration))
        return {d.name: d for d in result.scalars().all()}


def llm_response(content: str | None) -> SimpleNamespace:
    """Build an OpenAI-style chat completion response."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeTextGenerator:
    """Fake model describing each requested declaration by its name.

    The requested names are read from the "Declaration name:" lines of the
    prompt. One name gets a plain paragraph; several get a JSON object from
    name to paragraph, as the grouped output format asks.
    """

    NAME_PATTERN = re.compile(r"^(?:### )?Declaration name: (\S+)$", re.MULTILINE)

    def __init__(
        self,
        *,
        empty_for: set[str] = frozenset(),
        omit_from_groups: set[str] = frozenset(),
        delay: float = 0.0,
    ):
        """Initialize the fake.

        Args:
            empty_for: Declaration names that never get a description.
            omit_from_groups: Names left out of grouped answers only.
            delay: Seconds to sleep per call, to observe concurrency.
        """
        self.empty_for = empty_for
        self.omit_from_groups = omit_from_groups
        self.delay = delay
        self.prompts: dict[str, str] = {}
        self.requests: list[tuple[str, ...]] = []
        self.active = 0
        self.max_active = 0

    @property
    def order(self) -> list[str]:
        """Every requested name, in request order."""
        return [name for request in self.requests for name in request]

    async def generate(self, prompt: str) -> str | None:
        """Describe the declarations a prompt asks for."""
        names = tuple(self.NAME_PATTERN.findall(prompt))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(self.delay)
        self.active -= 1
        self.requests.append(names)
        for name in names:
            self.prompts[name] = prompt
        if len(names) == 1:
            return None if names[0] in self.empty_for else describe(names[0], pad=True)
        skipped = self.empty_for | self.omit_from_groups
        return json.dumps(
            {name: describe(name, pad=True) for name in names if name not in skipped}
        )


def describe(name: str, *, pad: bool = False) -> str:
    """Return the description FakeTextGenerator generates for a name."""
    text = f"Description of {name}."
    return f"  {text}  " if pad else text


def fake_vector(text: str) -> list[float]:
    """Deterministic 4-dimensional embedding, different for different texts."""
    return [float(len(text)), float(sum(map(ord, text))), 2.0, 3.0]


class FakeEmbeddingClient:
    """Fake embedding client recording each batch it is asked to embed."""

    model_name = "fake-embedding-model"

    def __init__(self, delay: float = 0):
        """Initialize with no recorded batches; each request takes ``delay``."""
        self.batches: list[list[str]] = []
        self.init_kwargs: dict = {}
        self.delay = delay
        self.finished = 0
        self.closed = False

    def close(self) -> None:
        """Record that the model was given back."""
        self.closed = True

    async def embed(self, texts: list[str]) -> SimpleNamespace:
        """Return fake_vector() for each text."""
        self.batches.append(list(texts))
        return SimpleNamespace(embeddings=[fake_vector(t) for t in texts])

    async def embedding_dimension(self) -> int:
        """Return the size of fake_vector()."""
        return 4

    async def embed_array(self, texts: list[str]) -> np.ndarray:
        """Return fake_vector() for each text as a float32 array.

        Yields to the event loop first, as a real client does while the model
        runs, so that several clients take turns.
        """
        self.batches.append(list(texts))
        await asyncio.sleep(self.delay)
        self.finished += 1
        return np.array([fake_vector(t) for t in texts], dtype=np.float32)


async def embed_new_database(tmp_path, declarations, **kwargs) -> dict:
    """Run generate_embeddings on a fresh database; return stored rows."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", declarations)
    from lean_explore.extract.embeddings import generate_embeddings

    await generate_embeddings(engine, model_name="test-model", **kwargs)
    stored = await load_by_name(engine)
    await engine.dispose()
    return stored


def informalized(*names: str) -> list:
    """Declarations named ``names``, each with an informalization."""
    return [make_declaration(n, informalization=f"About {n}.") for n in names]
