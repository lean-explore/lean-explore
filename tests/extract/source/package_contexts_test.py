"""Tests for the statement contexts of a whole package."""

import pytest

from lean_explore.extract.source.statement_context import (
    StatementContext,
    statement_contexts,
)


class FakeParser:
    """Stands in for the bindings with a fixed command list per file."""

    def __init__(self, commands: dict[str, list[dict]]):
        """Remember the commands of each source text."""
        self._commands = commands

    def commands(self, source: str) -> list[dict]:
        """Return the commands of a source text."""
        return self._commands[source]


def _declaration(index, name, kind, text, start, **fields):
    return {
        "index": index,
        "name": name,
        "kind": kind,
        "text": text,
        "signature_text": text.split(" :=")[0],
        "doc_text": None,
        "range": [start, 0, 0, start + len(text), 0, 0],
        "generated": False,
        "origin": None,
        "parent": None,
        "modifiers": [],
        **fields,
    }


def _file(tmp_path, name, declarations, *, namespace="Ns", scope_commands=()):
    """Write a file and build its command list: scope commands, then declarations."""
    source = f"-- {name}\n" + "\n".join(d["text"] for d in declarations)
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    commands = [
        {
            "kind": kind,
            "range": [0, 0, 0, 0, 0, 0],
            "namespace": namespace,
            "text": text,
        }
        for kind, text in scope_commands
    ]
    commands += [
        {"kind": "declaration", "range": d["range"], "namespace": namespace}
        for d in declarations
        if not d["generated"]
    ]
    return path, source, commands


class ScopedFakeParser(FakeParser):
    """A fake whose scope commands carry their text instead of a source range."""


def _contexts(tmp_path, files, monkeypatch):
    """Statement contexts of several files, each (name, declarations, options)."""
    from lean_explore.extract.source import statement_context

    paths, commands, parsed = [], {}, []
    texts = {}
    for name, declarations, options in files:
        path, source, file_commands = _file(tmp_path, name, declarations, **options)
        paths.append(path)
        commands[source] = file_commands
        parsed.append(declarations)
        texts.update({id(c): c.pop("text") for c in file_commands if "text" in c})

    original = statement_context.scopes_at_declarations

    def scopes(file_commands, source):
        # Scope commands are given as text; splice it in for the replay.
        patched, extra = [], b""
        for command in file_commands:
            if id(command) in texts:
                start = len(source) + len(extra)
                extra += texts[id(command)].encode("utf-8") + b"\n"
                command = {
                    **command,
                    "range": [
                        start,
                        0,
                        0,
                        start + len(texts[id(command)].encode("utf-8")),
                        0,
                        0,
                    ],
                }
            patched.append(command)
        return original(patched, source + extra)

    monkeypatch.setattr(statement_context, "scopes_at_declarations", scopes)
    return statement_contexts(FakeParser(commands), paths, parsed)


class TestStatementContexts:
    """Tests for the contexts of a whole package, with a fake parser."""

    def test_plain_declaration(self, tmp_path, monkeypatch):
        """A written declaration gets its statement and no note."""
        declaration = _declaration(0, "Ns.t", "theorem", "theorem t : a = a := rfl", 10)

        [contexts] = _contexts(
            tmp_path,
            [
                (
                    "A.lean",
                    [declaration],
                    {"scope_commands": [("variable", "variable (a : Nat)")]},
                )
            ],
            monkeypatch,
        )

        assert contexts == {
            0: StatementContext("namespace Ns\nvariable (a : Nat)\ntheorem t : a = a")
        }

    def test_generated_declaration_shows_its_parent(self, tmp_path, monkeypatch):
        """A generated constant gets the parent's statement and a note."""
        parent = _declaration(
            0, "Ns.mul", "theorem", "theorem mul : True := trivial", 10
        )
        additive = _declaration(
            1,
            "Ns.add",
            "theorem",
            "x",
            12,
            generated=True,
            origin="to_additive",
            parent=0,
        )
        orphan = _declaration(
            2, "Ns.lost", "theorem", "x", 12, generated=True, parent=9
        )

        [contexts] = _contexts(
            tmp_path, [("A.lean", [parent, additive, orphan], {})], monkeypatch
        )

        assert contexts[1].statement == contexts[0].statement
        assert "generated from `Ns.mul`, the declaration shown" in contexts[1].note
        assert 2 not in contexts

    def test_generated_from_an_unnamed_instance(self, tmp_path, monkeypatch):
        """A named constant generated from an anonymous instance has a context."""
        instance = _declaration(
            0, None, "instance", "instance : Mul Nat := ⟨Nat.mul⟩", 10
        )
        additive = _declaration(
            1,
            "Ns.addInst",
            "instance",
            "x",
            12,
            generated=True,
            origin="to_additive",
            parent=0,
        )

        [contexts] = _contexts(
            tmp_path, [("A.lean", [instance, additive], {})], monkeypatch
        )

        assert set(contexts) == {1}
        assert contexts[1].statement == "namespace Ns\ninstance : Mul Nat := ⟨Nat.mul⟩"
        assert "generated from the declaration shown, by" in contexts[1].note

    def test_alias_shows_its_target(self, tmp_path, monkeypatch):
        """An alias gets the statement of what it stands for."""
        target = _declaration(0, "Ns.t", "theorem", "theorem t : True := trivial", 10)
        alias = _declaration(1, "Ns.u", "alias", "alias u := t", 40)
        chained = _declaration(2, "Ns.w", "alias", "alias w := u", 60)
        dangling = _declaration(3, "Ns.v", "alias", "alias v := missing", 80)
        itself = _declaration(4, "Ns.s", "alias", "alias s := s", 100)

        [contexts] = _contexts(
            tmp_path,
            [("A.lean", [target, alias, chained, dangling, itself], {})],
            monkeypatch,
        )

        assert contexts[1] == StatementContext(
            contexts[0].statement,
            "`Ns.u` is another name for `Ns.t`, the declaration shown.",
        )
        assert contexts[2] == StatementContext(
            contexts[0].statement,
            "`Ns.w` is another name for `Ns.t`, the declaration shown.",
        )
        assert contexts[3] == StatementContext("namespace Ns\nalias v := missing")
        assert contexts[4].note is None

    def test_paired_alias_states_its_direction(self, tmp_path, monkeypatch):
        """Each name of `alias ⟨a, b⟩` is told which implication it is."""
        target = _declaration(0, "Ns.t", "theorem", "theorem t : p ↔ q := h", 10)
        forward = _declaration(1, "Ns.fwd", "alias", "alias ⟨fwd, rev⟩ := t", 40)
        reverse = _declaration(2, "Ns.rev", "alias", "alias ⟨fwd, rev⟩ := t", 40)
        only_reverse = _declaration(3, "Ns.back", "alias", "alias ⟨_, back⟩ := t", 70)

        [contexts] = _contexts(
            tmp_path,
            [("A.lean", [target, forward, reverse, only_reverse], {})],
            monkeypatch,
        )

        assert "the forward implication, from its left-hand side" in contexts[1].note
        assert "the reverse implication, from its right-hand side" in contexts[2].note
        assert "the reverse implication" in contexts[3].note

    def test_alias_target_through_open_root_and_other_files(
        self, tmp_path, monkeypatch
    ):
        """A target is found through `open`, `_root_.` and in another file."""
        target = _declaration(0, "A.t", "theorem", "theorem t : True := trivial", 10)
        opened = _declaration(0, "B.u", "alias", "alias u := t", 10)
        rooted = _declaration(1, "B.r", "alias", "alias r := _root_.A.t", 30)
        unknown = _declaration(2, "B.x", "alias", "alias x := _root_.A.none", 60)
        selective = {
            "namespace": "B",
            "scope_commands": [("open", "open A"), ("open", "open C (d)")],
        }

        _, contexts = _contexts(
            tmp_path,
            [
                ("A.lean", [target], {"namespace": "A"}),
                ("B.lean", [opened, rooted, unknown], selective),
            ],
            monkeypatch,
        )

        assert "another name for `A.t`" in contexts[0].note
        assert "another name for `A.t`" in contexts[1].note
        assert contexts[2].note is None

    def test_two_declarations_of_one_name_keep_their_own_statements(
        self, tmp_path, monkeypatch
    ):
        """A private declaration does not lend its statement to a public one."""
        private = _declaration(
            0,
            "N.dup",
            "theorem",
            "theorem dup : True := trivial",
            10,
            modifiers=["private"],
        )
        public = _declaration(
            0, "N.dup", "theorem", "theorem dup : False → False := id", 10
        )
        alias = _declaration(1, "N.same", "alias", "alias same := dup", 60)

        first, second = _contexts(
            tmp_path,
            [
                ("A.lean", [private], {"namespace": "N"}),
                ("B.lean", [public, alias], {"namespace": "N"}),
            ],
            monkeypatch,
        )

        assert first[0].statement == "namespace N\ntheorem dup : True"
        assert second[0].statement == "namespace N\ntheorem dup : False → False"
        assert second[1].statement == second[0].statement

    def test_declaration_before_any_command_has_an_empty_scope(self, tmp_path):
        """A declaration the command list does not cover still gets a statement."""
        declaration = _declaration(0, "t", "def", "def t := 1", 0)
        path = tmp_path / "A.lean"
        path.write_text("def t := 1", encoding="utf-8")
        parser = FakeParser({"def t := 1": []})

        assert statement_contexts(parser, [path], [[declaration]]) == [
            {0: StatementContext("def t := 1")}
        ]


SOURCE = """namespace Demo

variable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]

/-- Multiplication commutes here. -/
@[to_additive]
theorem mul_comm' : a * b = b * a := sorry

include h in
set_option maxHeartbeats 100 in
theorem uses_h : b = a := h.symm

omit [Mul α] i in
theorem bare : (a : α) = a := rfl

alias other := uses_h

@[to_additive addInst]
instance : Inhabited Nat := ⟨0⟩

end Demo
"""


def test_real_parser_resolves_scope(tmp_path):
    """With the bindings: variables, include, omit, generated names, aliases."""
    parser = pytest.importorskip("lean_source_parser")
    path = tmp_path / "Demo.lean"
    path.write_text(SOURCE, encoding="utf-8")
    parsed = parser.parse_files([str(path)], root=str(tmp_path), text=True)

    [contexts] = statement_contexts(parser, [path], parsed)
    by_name = {
        d["name"]: contexts[d["index"]] for d in parsed[0] if d["index"] in contexts
    }

    assert by_name["Demo.mul_comm'"].statement == (
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α) [i : Inhabited α]\n"
        "/-- Multiplication commutes here. -/\n"
        "theorem mul_comm' : a * b = b * a"
    )
    assert by_name["Demo.uses_h"].statement == (
        "namespace Demo\n"
        "variable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]\n"
        "theorem uses_h : b = a"
    )
    assert by_name["Demo.bare"].statement == (
        "namespace Demo\nvariable {α : Type*} (a : α)\ntheorem bare : (a : α) = a"
    )
    assert by_name["Demo.other"].statement == by_name["Demo.uses_h"].statement
    assert "another name for `Demo.uses_h`" in by_name["Demo.other"].note
    assert by_name["Demo.addInst"].statement == (
        "namespace Demo\n@[to_additive addInst]\ninstance : Inhabited Nat := ⟨0⟩"
    )
    assert "generated from the declaration shown" in by_name["Demo.addInst"].note
