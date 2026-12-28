"""Tests for reusing the vectors of an earlier embedding view."""

import json
from collections.abc import Iterator

import numpy as np
import pytest

from lean_explore import util
from lean_explore.extract.view_index import build_embedding_view
from lean_explore.models import Declaration
from lean_explore.search.embedding_view import EmbeddingView
from tests.extract.builders import create_database

MODEL = "some/model"


def _declaration(number: int, name: str, text: str) -> Declaration:
    return Declaration(
        id=number,
        name=name,
        module="M",
        source_text=f"def {name} := 0",
        source_link="link",
        informalization=text,
    )


@pytest.fixture
def embedded(monkeypatch) -> Iterator[list[str]]:
    """Replace the embedding model; record the names it embeds."""
    names: list[str] = []
    closed: list[object] = []

    class Client:
        def __init__(self, **options):
            pass

        def close(self):
            closed.append(self)

        def _encode(self, texts, is_query):
            names.extend(text.split("\n")[0] for text in texts)
            return np.array([[len(text), sum(map(ord, text)), 1.0] for text in texts])

    monkeypatch.setattr(util, "EmbeddingClient", Client)
    yield names
    assert closed or not names, "the model was not given back"


async def _build(directory, declarations, earlier=None, **options):
    """Build the view of a version made of these declarations."""
    directory.mkdir()
    engine = await create_database(directory / "lean_explore.db", declarations)
    options = {"model_name": MODEL, **options}
    assert await build_embedding_view(engine, directory, earlier=earlier, **options)
    await engine.dispose()
    return np.array(EmbeddingView(directory / "embedding_view").vectors)


BEFORE = [("a", "A."), ("b", "B."), ("c", "C.")]
AFTER = [("new", "New."), ("c", "C."), ("b", "Changed."), ("a", "A.")]


def _rows(texts) -> list[Declaration]:
    return [_declaration(i, *pair) for i, pair in enumerate(texts, 1)]


async def test_only_changed_texts_are_embedded(tmp_path, embedded):
    """A text keeps its vector when its declaration moves to another row."""
    await _build(tmp_path / "old", _rows(BEFORE))
    embedded.clear()

    vectors = await _build(tmp_path / "new", _rows(AFTER), tmp_path / "old")

    assert sorted(embedded) == ["b", "new"]
    np.testing.assert_array_equal(vectors, await _build(tmp_path / "x", _rows(AFTER)))


async def test_nothing_changed(tmp_path, embedded):
    """Every vector is copied, and the model embeds nothing."""
    old = await _build(tmp_path / "old", _rows(BEFORE))
    embedded.clear()

    new = await _build(tmp_path / "new", _rows(BEFORE), tmp_path / "old")

    assert embedded == []
    np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize(
    ("version", "view", "again"),
    [(3, "combined", ["b"]), (3, "formal", []), (4, "combined", [])],
)
async def test_lists_of_the_earlier_text_are_embedded_again(
    tmp_path, embedded, version, view, again
):
    """Version 3 differs only for descriptions with lists."""
    texts = [("a", "A."), ("b", "B.\n\n**Hypotheses**\n\n- C.")]
    old = await _build(tmp_path / "old", _rows(texts), view=view)
    (meta,) = (tmp_path / "old" / "embedding_view").rglob("meta.json")
    meta.write_text(
        json.dumps(json.loads(meta.read_text()) | {"text_version": version})
    )
    embedded.clear()

    new = await _build(tmp_path / "new", _rows(texts), tmp_path / "old", view=view)

    assert embedded == again
    np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize(
    "problem", ["missing", "model", "view", "text", "length", "database"]
)
async def test_unusable_view_is_not_reused(tmp_path, embedded, problem):
    """A view made otherwise, or not from the database beside it, is ignored."""
    await _build(tmp_path / "old", _rows(BEFORE))
    (meta,) = (tmp_path / "old" / "embedding_view").rglob("meta.json")
    changes = {
        "model": {"model": "another/model"},
        "view": {"view": "formal"},
        "text": {"text_version": None},
        "length": {"max_length": 64},
        "database": {"declarations_fingerprint": "of another database"},
    }
    if problem == "missing":
        meta.unlink()
    else:
        meta.write_text(json.dumps(json.loads(meta.read_text()) | changes[problem]))
    embedded.clear()

    await _build(tmp_path / "new", _rows(BEFORE), tmp_path / "old")

    assert sorted(embedded) == ["a", "b", "c"]
