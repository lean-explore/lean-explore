"""Tests for replaying a file's scope commands."""

import pytest

from lean_explore.extract.source.lean_text import type_key
from lean_explore.extract.source.scope import (
    Binder,
    ScopeTracker,
    binder_groups,
    mask_strings,
    merge_binders,
    normalize,
    parse_binders,
    scopes_at_declarations,
    split_binder,
)


def _commands(source: str, kinds: list[tuple[str, str]]) -> list[dict]:
    """Build parser-style commands for the lines of a source text."""
    commands = []
    offset = 0
    for (kind, namespace), line in zip(kinds, source.split("\n"), strict=True):
        end = offset + len(line.encode("utf-8"))
        commands.append(
            {"kind": kind, "range": [offset, 0, 0, end, 0, 0], "namespace": namespace}
        )
        offset = end + 1
    return commands


def _rendered(binders: list[Binder]) -> str:
    return " ".join(binder.render() for binder in binders)


class TestBinders:
    """Tests for reading binder groups."""

    def test_groups_are_the_top_level_brackets(self):
        """Nested brackets stay inside their group."""
        text = "{α : Type*} [Group α] (f : (a : α) → β a) ⦃x y : α⦄ stray)"

        assert binder_groups(text) == [
            ("{", "α : Type*"),
            ("[", "Group α"),
            ("(", "f : (a : α) → β a"),
            ("⦃", "x y : α"),
        ]

    def test_split_at_the_top_level_colon(self):
        """A colon inside brackets, or of a `:=`, does not split."""
        assert split_binder("a b : α") == (["a", "b"], "α")
        assert split_binder("f : (a : α) → β") == (["f"], "(a : α) → β")
        assert split_binder("Fact (p := 2)") == ([], "Fact (p := 2)")
        assert split_binder("n := 0") == ([], "n := 0")

    def test_parse_and_render(self):
        """Typed, typeless and instance binders round-trip."""
        text = "{α : Type*} [Group α] [inst : Fintype α] (R) {a b}"
        binders = parse_binders(text)

        assert [(b.names, b.type, b.is_instance) for b in binders] == [
            (["α"], "Type*", False),
            ([], "Group α", True),
            (["inst"], "Fintype α", True),
            (["R"], "", False),
            (["a", "b"], "", False),
        ]
        assert _rendered(binders) == text


class TestMergeBinders:
    """Tests for resolving redeclared variables."""

    def test_typed_redeclaration_replaces_the_earlier_one(self):
        """A name declared again takes its new type; neighbours stay."""
        merged = merge_binders(parse_binders("{α β : Type*} (α : Type u)"))

        assert _rendered(merged) == "{β : Type*} (α : Type u)"

    def test_redeclaring_every_name_drops_the_old_binder(self):
        """A binder left without names disappears."""
        merged = merge_binders(parse_binders("{α : Type*} [Group α] (α : Type u)"))

        assert _rendered(merged) == "[Group α] (α : Type u)"

    def test_typeless_binder_changes_the_bracket_in_place(self):
        """`variable (R)` makes R explicit and keeps its type and position."""
        merged = merge_binders(parse_binders("{R S : Type*} [Ring R] (R)"))

        assert _rendered(merged) == "{S : Type*} (R : Type*) [Ring R]"

    def test_typeless_binder_skips_unrelated_groups(self):
        """Groups that do not hold the listed name are left as they are."""
        merged = merge_binders(parse_binders("{a : α} {b : β} (b)"))

        assert _rendered(merged) == "{a : α} (b : β)"

    def test_typeless_binder_for_the_whole_group(self):
        """When every name of a group is listed the group changes bracket."""
        merged = merge_binders(parse_binders("{a b : α} (a b)"))

        assert _rendered(merged) == "(a b : α)"

    def test_typeless_binder_of_a_new_name_declares_it(self):
        """`variable {M} [Monoid M]` introduces M without a type."""
        merged = merge_binders(parse_binders("{M} [Monoid M]"))

        assert _rendered(merged) == "{M} [Monoid M]"
        assert merged[0].type == ""


class TestScopeTracker:
    """Tests for applying scope commands."""

    def test_frames_are_merged_and_popped(self):
        """An inner section adds to the outer scope until it ends."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable {α : Type*}")
        tracker.apply("open", "open  Set   Function")
        tracker.push()
        tracker.apply("variable", "variable [Group α]")
        tracker.apply("include", "include h x")
        tracker.apply("omit", "omit [Fintype α] y")

        inner = tracker.snapshot("Foo")
        assert inner.namespace == "Foo"
        assert inner.opens == ["open Set Function"]
        assert _rendered(inner.binders) == "{α : Type*} [Group α]"
        assert inner.included == {"h", "x"}
        assert inner.omitted == {"y"}
        assert inner.omitted_positions == frozenset()

        tracker.pop()
        outer = tracker.snapshot("")
        assert _rendered(outer.binders) == "{α : Type*}"
        assert outer.included == frozenset()

    def test_latest_include_or_omit_decides(self):
        """`include h`, `omit h`, `include h` leaves `h` included."""
        tracker = ScopeTracker()
        for command in ("include h k", "omit h", "include h", "omit k"):
            tracker.apply(command.split()[0], command)

        snapshot = tracker.snapshot("")

        assert snapshot.included == {"h"}
        assert snapshot.omitted == {"k"}

    def test_omit_selects_among_the_instances_declared_so_far(self):
        """One of two instances of a type, and none declared afterwards."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable [i : C] [j : C]")
        tracker.apply("omit", "omit [i : C]")
        assert tracker.snapshot("").omitted_positions == {0}

        tracker = ScopeTracker()
        tracker.apply("variable", "variable [i : C]")
        tracker.apply("omit", "omit [C]")
        tracker.apply("variable", "variable [j : C]")
        assert tracker.snapshot("").omitted_positions == {0}

    def test_omit_by_type_ignores_grouping(self):
        """`omit [P fun x ↦ q x]` selects `[P (fun x ↦ q x)]`."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable [DecidablePred (fun x ↦ x ∈ I)]")
        tracker.apply("omit", "omit [DecidablePred fun x ↦ x ∈ I]")

        assert tracker.snapshot("").omitted_positions == {0}

    def test_omit_keeps_grouping_that_matters(self):
        """Only parentheses that group nothing are ignored."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable [Tag (1 + (2 * 3))] [Tag ((1 + 2) * 3)]")
        tracker.apply("omit", "omit [Tag (1 + (2 * 3))]")
        assert tracker.snapshot("").omitted_positions == {0}

        tracker = ScopeTracker()
        tracker.apply(
            "variable", "variable [base : Inhabited α] [extra : Inhabited (α)]"
        )
        tracker.apply("omit", "omit [Inhabited α]")
        assert tracker.snapshot("").omitted_positions == {0, 1}

    def test_type_with_a_stray_parenthesis_is_left_as_written(self):
        """An unbalanced type is compared as it stands."""
        assert type_key("Tag  x)") == "Tag x)"
        assert type_key("P (fun x ↦ (q) x)") == "P fun x ↦ q x"

    def test_which_parentheses_group_nothing(self):
        """Around the whole type or one name; not an expression or a string."""
        assert type_key("(Inhabited α)") == type_key("Inhabited α")
        assert type_key('TokenParser "(ident)"') != type_key('TokenParser "ident"')
        assert type_key("NodeCount (1+(2*3))") != type_key("NodeCount ((1+2)*3)")
        assert type_key("Foo (a) (b.c)") == "Foo a b.c"

    def test_omit_by_type_undoes_include_by_name(self):
        """`include i` then `omit [C]` leaves `i` neither included nor kept."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable [i : C]")
        tracker.apply("include", "include i")
        tracker.apply("omit", "omit [C]")

        snapshot = tracker.snapshot("")

        assert snapshot.included == frozenset()
        assert snapshot.omitted_positions == {0}

    def test_instances_are_omitted_by_type_or_by_name(self):
        """`omit [T]` selects by type, `omit [i : T]` and `omit i` by name."""
        tracker = ScopeTracker()
        tracker.apply(
            "variable", "variable [i : Inhabited α] [Fintype  α] [j : Nonempty α]"
        )
        tracker.apply("omit", "omit [Fintype α] [j : Nonempty α]")

        snapshot = tracker.snapshot("")

        assert snapshot.omitted_positions == {1, 2}
        assert snapshot.omitted == {"j"}

    def test_include_restores_an_instance_omitted_by_type(self):
        """`omit [Nonempty Nat]` then `include i` leaves `i` in."""
        tracker = ScopeTracker()
        tracker.apply("variable", "variable [i : Nonempty Nat]")
        tracker.apply("omit", "omit [Nonempty Nat]")
        tracker.apply("include", "include i")

        snapshot = tracker.snapshot("")

        assert snapshot.omitted_positions == frozenset()
        assert snapshot.included == {"i"}

    def test_pop_at_the_top_level_is_ignored(self):
        """An unmatched `end` does not remove the file's own frame."""
        tracker = ScopeTracker()
        tracker.pop()
        tracker.apply("variable", "variable")
        tracker.apply("include", "include")

        assert tracker.snapshot("").binders == []


def _scopes_by_name(lines: list[tuple[str, str]]) -> dict[str, object]:
    """Scopes of a file given as (kind, text) lines, by declaration name."""
    text = "\n".join(line for _, line in lines)
    source = text.encode("utf-8")
    scopes = scopes_at_declarations(
        _commands(text, [(k, "") for k, _ in lines]), source
    )
    return {
        source[offset:].decode("utf-8").split()[1]: scope
        for offset, scope in scopes.items()
    }


class TestWrappers:
    """Tests for commands that wrap what follows."""

    def test_other_wrappers_do_not_end_a_temporary_scope(self):
        """`open A in` reaches the theorem through `set_option … in`."""
        scopes = _scopes_by_name(
            [
                ("open", "open A in"),
                ("set_option", "set_option maxHeartbeats 100 in"),
                ("declaration", "theorem t : True"),
                ("declaration", "theorem u : True"),
            ]
        )

        assert scopes["t"].opens == ["open A"]
        assert scopes["u"].opens == []
        assert list(scopes) == ["t", "u"]

    def test_scope_command_wrapped_by_an_option_changes_nothing(self):
        """`set_option … in open Nat` opens nothing for what follows."""
        scopes = _scopes_by_name(
            [
                ("set_option", "set_option maxHeartbeats 100 in"),
                ("open", "open Nat"),
                ("declaration", "theorem after : True := trivial"),
            ]
        )

        assert scopes["after"].opens == []

    def test_comment_in_a_namespace_command(self):
        """`namespace /- note -/ A.B` opens two scopes, as `end A.B` closes."""
        scopes = _scopes_by_name(
            [
                ("variable", "variable (m : Nat)"),
                ("section", "section"),
                ("variable", "variable (k : Nat)"),
                ("namespace", "namespace /- note -/ A.B"),
                ("end", "end A.B"),
                ("declaration", "theorem inside : True := trivial"),
            ]
        )

        assert _rendered(scopes["inside"].binders) == "(m : Nat) (k : Nat)"

    def test_wrapped_scope_command_ends_with_its_wrapper(self):
        """`include n in open Nat` leaves neither `n` included nor Nat open."""
        scopes = _scopes_by_name(
            [
                ("variable", "variable (n : Nat)"),
                ("other", "include n in"),
                ("open", "open Nat"),
                ("declaration", "theorem t : True"),
                ("other", "include n in"),
                ("section", "section"),
                ("declaration", "theorem u : True"),
            ]
        )

        assert scopes["t"].included == frozenset()
        assert scopes["t"].opens == []
        assert scopes["u"].included == frozenset()

    def test_dotted_namespace_opens_and_closes_two_scopes(self):
        """`namespace A.B … end A.B` leaves nothing of either in force."""
        scopes = _scopes_by_name(
            [
                ("namespace", "namespace A.B"),
                ("variable", "variable (a : Nat)"),
                ("declaration", "theorem t : True"),
                ("end", "end A.B"),
                ("declaration", "theorem u : True"),
                ("namespace", "namespace C.D"),
                ("variable", "variable (c : Nat)"),
                ("end", "end D"),
                ("declaration", "theorem v : True"),
            ]
        )

        assert _rendered(scopes["t"].binders) == "(a : Nat)"
        assert scopes["u"].binders == []
        assert scopes["v"].binders == []

    def test_wrapper_before_mutual_covers_the_block_and_end_closes_it(self):
        """`include h in mutual … end` applies to both members only."""
        scopes = _scopes_by_name(
            [
                ("section", "section"),
                ("variable", "variable (h : True) (k : True)"),
                ("other", "include h in"),
                ("mutual", "mutual"),
                ("declaration", "theorem a : True"),
                ("declaration", "theorem b : True"),
                ("end", "end"),
                ("declaration", "theorem c : True"),
                ("end", "end"),
                ("declaration", "theorem d : True"),
            ]
        )

        assert scopes["a"].included == scopes["b"].included == {"h"}
        assert scopes["c"].included == frozenset()
        assert _rendered(scopes["c"].binders) == "(h : True) (k : True)"
        assert scopes["d"].binders == []


def test_raw_strings_are_strings():
    """A raw string may hold quotes; its contents are kept and masked whole."""
    assert normalize('M  r#"a  "b"#   x') == 'M r#"a  "b"# x'
    assert mask_strings('f r#"( " ["# (x)') == 'f "        " (x)'


def test_normalize_keeps_whitespace_inside_strings():
    """Two types that differ only inside a string literal stay different."""
    assert normalize('  Mark   "a  b"\n  x ') == 'Mark "a  b" x'
    assert normalize('Mark "a  b"') != normalize('Mark "a b"')


def test_brackets_inside_strings_are_not_brackets():
    """A string literal cannot end a binder or split it."""
    assert mask_strings('f "a)b" "\\"" x') == 'f "   " "  " x'
    binders = parse_binders('(h : text ")" = ": x") (n : Nat)')

    assert [(b.names, b.type) for b in binders] == [
        (["h"], 'text ")" = ": x"'),
        (["n"], "Nat"),
    ]


class TestScopesAtDeclarations:
    """Tests for the scope at each declaration of a file."""

    SOURCE = "\n".join(
        [
            "namespace Foo",
            "variable {α : Type*} (h : α)",
            "theorem first : True",
            "include h",
            "section",
            "variable [Group α]",
            "theorem second : True",
            "end",
            "omit h in",
            "variable (β : Type*) in",
            "open Set in",
            "theorem third : True",
            "theorem fourth : True",
            "end Foo",
            "theorem fifth : True",
        ]
    )
    KINDS = [
        ("namespace", ""),
        ("variable", "Foo"),
        ("declaration", "Foo"),
        ("other", "Foo"),
        ("section", "Foo"),
        ("variable", "Foo"),
        ("declaration", "Foo"),
        ("end", "Foo"),
        ("other", "Foo"),
        ("variable", "Foo"),
        ("open", "Foo"),
        ("declaration", "Foo"),
        ("declaration", "Foo"),
        ("end", "Foo"),
        ("declaration", ""),
    ]

    @pytest.fixture
    def scopes(self) -> dict[str, object]:
        """Scopes by the name of the declaration they belong to."""
        source = self.SOURCE.encode("utf-8")
        scopes = scopes_at_declarations(_commands(self.SOURCE, self.KINDS), source)
        return {
            source[offset:].decode("utf-8").split()[1]: scope
            for offset, scope in scopes.items()
        }

    def test_one_scope_per_declaration(self, scopes):
        """Scope commands themselves get no entry."""
        assert list(scopes) == ["first", "second", "third", "fourth", "fifth"]

    def test_variables_and_namespace(self, scopes):
        """A declaration sees the variables declared before it."""
        assert scopes["first"].namespace == "Foo"
        assert _rendered(scopes["first"].binders) == "{α : Type*} (h : α)"
        assert scopes["first"].included == frozenset()

    def test_include_and_section(self, scopes):
        """`include` lasts; a section's variables end with it."""
        assert scopes["second"].included == {"h"}
        assert _rendered(scopes["second"].binders) == "{α : Type*} (h : α) [Group α]"
        assert _rendered(scopes["fourth"].binders) == "{α : Type*} (h : α)"

    def test_commands_ending_in_apply_to_one_declaration(self, scopes):
        """`omit … in`, `variable … in` and `open … in` do not persist."""
        assert scopes["third"].omitted == {"h"}
        assert scopes["third"].opens == ["open Set"]
        assert _rendered(scopes["third"].binders).endswith("(β : Type*)")
        assert scopes["fourth"].omitted == frozenset()
        assert scopes["fourth"].opens == []
        assert scopes["fourth"].included == {"h"}

    def test_namespace_end_clears_its_scope(self, scopes):
        """After `end Foo` nothing of the namespace is in force."""
        assert scopes["fifth"].namespace == ""
        assert scopes["fifth"].binders == []
        assert scopes["fifth"].included == frozenset()
