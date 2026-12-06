"""Tests for writing the scopes file that the exporter reads."""

import json

import pytest

from lean_explore.extract.environment.scopes import _command, main, write_scopes

SOURCE = """namespace A.B

open Nat

theorem t : True := trivial

open scoped List in
theorem u : True := trivial

end A.B

theorem v : True := trivial
"""


@pytest.mark.parametrize(
    ("line", "command"),
    [
        ("open Nat", "open Nat"),
        ("open scoped List in", "open scoped List"),
        ("open Nat\n  List", "open Nat List"),
    ],
)
def test_command(line, command):
    """An open command is kept as written, without a closing ``in``."""
    assert _command(line) == command


def test_write_scopes(tmp_path):
    """Each named declaration gets its namespace and the opens in effect."""
    pytest.importorskip("lean_source_parser")
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "B.lean").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "Other.lean").write_text("theorem w : True := trivial\n")
    out = tmp_path / "scopes.jsonl"

    count = write_scopes(tmp_path, ["A"], out)

    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert count == 3
    opens_at_u = ["open Nat", "open scoped List"]
    assert records == [
        {"name": "A.B.t", "namespace": "A.B", "opens": ["open Nat"]},
        {"name": "A.B.u", "namespace": "A.B", "opens": opens_at_u},
        {"name": "v", "namespace": "", "opens": []},
    ]


def test_main_needs_a_prefix(capsys):
    """Without a module prefix the command prints its usage."""
    assert main(["src", "out.jsonl"]) == 2
    assert "usage" in capsys.readouterr().err
