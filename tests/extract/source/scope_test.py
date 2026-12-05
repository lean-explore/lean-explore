"""Tests for replaying a file's scope commands."""

import pytest

from lean_explore.extract.source.scope import (
    Binder,
    ScopeTracker,
    binder_groups,
    merge_binders,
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
        assert inner.omitted == {"Fintype", "α", "y"}

        tracker.pop()
        outer = tracker.snapshot("")
        assert _rendered(outer.binders) == "{α : Type*}"
        assert outer.included == frozenset()

    def test_pop_at_the_top_level_is_ignored(self):
        """An unmatched `end` does not remove the file's own frame."""
        tracker = ScopeTracker()
        tracker.pop()
        tracker.apply("variable", "variable")
        tracker.apply("include", "include")

        assert tracker.snapshot("").binders == []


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
