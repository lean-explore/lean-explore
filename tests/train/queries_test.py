"""Reading judged queries and making synthetic ones."""

import json
import traceback

import pytest

from lean_explore.search.text_base import DeclarationText
from lean_explore.train.queries import JudgedQuery, read_queries, write_queries
from lean_explore.train.synthetic import synthetic_queries


def _row(number: int, name: str, **columns) -> DeclarationText:
    values = {
        "module": "Mathlib.A",
        "docstring": None,
        "source_text": f"theorem {name} : True",
        "informalization": None,
        "dependencies": None,
    }
    return DeclarationText(id=number, name=name, **(values | columns))


def _definition(number: int, name: str, title: str, **columns) -> DeclarationText:
    return _row(
        number,
        name,
        source_text=f"@[simp] def {name} := 1",
        informalization=f"**{title}.** Text.",
        **columns,
    )


def test_queries_round_trip(tmp_path):
    """Queries come back as written; blank lines are skipped."""
    queries = [
        JudgedQuery(id="a", query="∀ x", judgments={"A.b": 3}, packages=["Mathlib"]),
        JudgedQuery(id="b", query="c", judgments={}, split="test", query_type="name"),
    ]
    path = tmp_path / "queries.jsonl"
    write_queries(queries, path)
    path.write_text(path.read_text() + "\n")
    assert read_queries(path) == queries


@pytest.mark.parametrize(
    "line",
    [
        "secret",
        '{"id": "a", "query": "secret"}',
        '{"id": "a", "query": "secret", "judgments": {"b": 4}}',
        '{"id": "a", "query": "secret", "judgments": {"b": -1}}',
        '{"id": "a", "query": "", "judgments": {}}',
        '{"id": "a", "query": "secret", "judgments": {}, "query_type": "all"}',
    ],
)
def test_a_bad_line_is_named_without_its_text(tmp_path, line):
    """The error gives the line's number and does not repeat the query."""
    path = tmp_path / "queries.jsonl"
    path.write_text(line)
    with pytest.raises(ValueError, match="queries.jsonl:1") as caught:
        read_queries(path)
    assert "secret" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None


def test_repeated_ids_are_refused(tmp_path):
    """Two queries may not share an id."""
    path = tmp_path / "queries.jsonl"
    path.write_text('{"id": "a", "query": "b", "judgments": {}}\n' * 2)
    with pytest.raises(ValueError, match="queries.jsonl:2 repeats"):
        read_queries(path)


def test_titles_are_answered_by_the_most_used_definition():
    """The most used definition with a title answers it; unused ones do not."""
    uses = json.dumps(["Ring", "Ring", "Other"])
    rows = [
        _definition(1, "Ring", "Noetherian ring"),
        _definition(2, "Other", "Noetherian Ring"),
        _definition(3, "Unused", "Unused thing"),
        _row(4, "a", dependencies=uses),
        _row(5, "b", dependencies=json.dumps(["Ring"])),
        _row(6, "c", dependencies="not json"),
        _row(7, "d", dependencies="null"),
    ]
    queries = synthetic_queries(rows, 10)
    assert [(q.query, q.judgments) for q in queries] == [
        ("noetherian ring", {"Ring": 3})
    ]
    assert queries[0].split == "train"
    assert synthetic_queries(rows, 10, exclude=["Ring"]) == []


def test_docstrings_give_their_first_sentence():
    """Unique prose becomes a query, without its markup; the rest does not."""
    sentence = "The sum of [two](x) `even` numbers is even."
    shared = "Two declarations have this very docstring."
    rows = [
        _row(1, "Even.add", docstring=f"{sentence} More.\n\nNext."),
        _row(2, "x", docstring=shared),
        _row(3, "y", docstring=shared),
        _row(4, "short", docstring="Too short."),
        _row(5, "symbols", docstring="a + b = c * d - e / f + 1 = 2"),
        _row(6, "foo.match_1", docstring="A generated declaration is never used."),
        _row(7, "Foo.mk", docstring="A constructor is hidden from the results."),
    ]
    queries = synthetic_queries(rows, 10)
    assert [(q.query, q.judgments) for q in queries] == [
        ("The sum of two even numbers is even.", {"Even.add": 3})
    ]


def test_count_and_seed():
    """The count is kept to, and a seed gives the same queries again."""
    rows = [
        _row(i, f"t{i}", docstring=f"This is the statement about case {'x' * i}.")
        for i in range(1, 30)
    ]
    chosen = synthetic_queries(rows, 8, seed=1)
    assert len(chosen) == 8 and len({q.id for q in chosen}) == 8
    assert synthetic_queries(rows, 8, seed=1) == chosen
    assert synthetic_queries(rows, 8, seed=2) != chosen
