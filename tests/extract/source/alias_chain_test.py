"""Tests for alias chains that cross files."""

import pytest

from lean_explore.extract.source.statement_context import statement_contexts


def test_each_step_of_a_chain_is_resolved_in_its_own_file(tmp_path):
    """A private declaration is found from its own file only."""
    parser = pytest.importorskip("lean_source_parser")
    first = tmp_path / "A.lean"
    first.write_text(
        "private theorem helper : True := trivial\nalias middle := helper\n",
        encoding="utf-8",
    )
    second = tmp_path / "B.lean"
    second.write_text(
        "import A\nprivate theorem helper : 0 = 0 := rfl\nalias outer := middle\n",
        encoding="utf-8",
    )
    paths = [first, second]
    parsed = parser.parse_files(
        [str(path) for path in paths],
        root=str(tmp_path),
        text=True,
        references=True,
        statements=True,
    )

    contexts = statement_contexts(parsed)
    outer = next(d for d in parsed[1] if d["name"] == "outer")

    assert contexts[1][outer["index"]].statement == "theorem helper : True"
