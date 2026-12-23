"""Tests for pointing out what a statement relies on without naming it."""

import pytest

from lean_explore.extract.informalize.substance import code_of, substance_digest
from lean_explore.extract.informalize.terms import TermIndex
from lean_explore.extract.source.scope import (
    ScopeSnapshot,
    parse_binders,
    scopes_at_declarations,
)
from lean_explore.extract.source.scope_hints import (
    ALSO_IN_SCOPE,
    MAX_HINTED_BINDERS,
    SHORTHAND,
    scope_hints,
    used_notations,
    without_hints,
)
from lean_explore.extract.source.statement_context import (
    resolved_statement,
    used_binders,
)


def _hints(variables: str, statement: str, *, notations=(), **scope) -> list[str]:
    snapshot = ScopeSnapshot(
        namespace="",
        opens=[],
        binders=parse_binders(variables),
        included=frozenset(),
        omitted=frozenset(scope.get("omitted", ())),
        omitted_positions=frozenset(scope.get("omitted_positions", ())),
        notations=list(notations),
    )
    selected = used_binders(snapshot, statement, "", True)
    return scope_hints(snapshot, selected, statement)


class TestAttachedAssumptions:
    """Assumptions that involve a variable the statement does not name."""

    def test_codomain_of_a_function_like_type(self):
        """`f : F` preserves joins and maps to a `β` that is never named."""
        hints = _hints(
            "{F α β : Type*} [SemilatticeSup α] [SemilatticeSup β] "
            "[FunLike F α β] [SupHomClass F α β] (s t u : Set α)",
            "lemma image_sups (f : F) (s t : Set α) : f '' (s ⊻ t) = f '' s ⊻ f '' t",
        )

        assert hints == [
            f"{ALSO_IN_SCOPE} {{β : Type*}} [SemilatticeSup β] [FunLike F α β] "
            "[SupHomClass F α β]"
        ]

    def test_space_that_points_live_in(self):
        """An angle between points of `P` needs the vector space of `P`."""
        hints = _hints(
            "{V : Type*} {P : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] "
            "[MetricSpace P] [NormedAddTorsor V P] {W : Type*} [AddCommGroup W]",
            "theorem angle_comm (a b c : P) : ∠ a b c = ∠ c b a",
        )

        assert hints == [
            f"{ALSO_IN_SCOPE} {{V : Type*}} [NormedAddCommGroup V] "
            "[InnerProductSpace ℝ V] [NormedAddTorsor V P]"
        ]

    def test_model_of_a_manifold(self):
        """Only the model of the manifold in the statement is listed."""
        (hint,) = _hints(
            "{𝕜 : Type*} [NontriviallyNormedField 𝕜] "
            "{E : Type*} [NormedAddCommGroup E] [NormedSpace 𝕜 E] "
            "{H : Type*} [TopologicalSpace H] {I : ModelWithCorners 𝕜 E H} "
            "{M : Type*} [TopologicalSpace M] [ChartedSpace H M] "
            "{E' : Type*} [NormedAddCommGroup E'] [NormedSpace 𝕜 E'] "
            "{H' : Type*} [TopologicalSpace H'] {I' : ModelWithCorners 𝕜 E' H'}",
            "theorem foo {f : M → 𝕜} {x : M} (h : MDiffAt f x) : P f",
        )

        assert "{I : ModelWithCorners 𝕜 E H}" in hint
        assert "[ChartedSpace H M]" in hint and "[NormedSpace 𝕜 E]" in hint
        assert "E'" not in hint and "H'" not in hint

    def test_nothing_to_point_out(self):
        """Unrelated variables and complete statements get no hint."""
        assert not _hints(
            "{G H : Type*} [Group G] [Group H]", "theorem t (a : G) : a = a"
        )
        assert not _hints(
            "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M]",
            "theorem t (r : R) (m : M) : r • m = r • m",
        )

    def test_omitted_instance_is_not_listed(self):
        """`omit [Module R M]` says the declaration does without it."""
        variables = "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M]"
        statement = "theorem t (m : M) : m = m"

        assert "[Module R M]" in _hints(variables, statement)[0]
        assert not _hints(variables, statement, omitted_positions={3})

    def test_assumptions_of_a_redeclared_variable_are_listed_once(self):
        """`variable {V}` declared twice does not repeat its structure."""
        twice = "{V : Type*} [AddCommGroup V] [AddTorsor V P] " * 2
        (hint,) = _hints("{P : Type*} " + twice, "theorem t (p : P) : p = p")

        assert hint.count("[AddTorsor V P]") == 1

    def test_assumptions_on_a_shadowed_variable_are_not_listed(self):
        """`[NormedSpace 𝕜 E]` is about the first `E`, not the second."""
        assert not _hints(
            "{𝕜 E : Type*} [NormedField 𝕜] [AddCommGroup E] [NormedSpace 𝕜 E] "
            "{E : Type*} [SeminormedAddCommGroup E]",
            "theorem t (x : E) : x = x",
        )

    def test_number_of_binders_is_limited(self):
        """A section with very many structures cannot flood the prompt."""
        many = " ".join(
            f"{{R{i} : Type*}} [Ring R{i}] [Module R{i} M]" for i in range(30)
        )
        (hint,) = _hints("{M : Type*} " + many, "theorem t (m : M) : m = m")

        assert hint.count("[") + hint.count("{") <= MAX_HINTED_BINDERS


class TestLocalNotation:
    """Notation that only the file explains."""

    NOTATIONS = [
        'local notation3 "m" => (card α / 2 : ℕ)',
        'local notation3 "a" => (card α - m : ℕ)',
        'local notation "⟪" x ", " y "⟫" => inner 𝕜 x y',
    ]

    def test_shorthand_and_what_it_stands_for(self):
        """`a` is explained, and so is the `m` that it is made of."""
        assert (
            used_notations(self.NOTATIONS, "theorem t : a + 1 ≤ 4")
            == (self.NOTATIONS[:2])
        )

    def test_a_letter_inside_a_name_is_not_the_notation(self):
        """`max`, `a'` and `x.m` do not use the notations `m` and `a`."""
        assert not used_notations(self.NOTATIONS, "theorem t : max a' x.m = 0")

    def test_comments_do_not_use_notation(self):
        """The word `a` in a docstring is not the notation `a`."""
        text = "/-- This is a lemma. -/\ntheorem t : 1 = 1 -- m"

        assert not used_notations(self.NOTATIONS, text)

    def test_parameters_of_a_notation_are_not_variables(self):
        """The `x` of `"⟪" x ", " y "⟫"` is not the section variable `x`."""
        hints = _hints(
            "{𝕜 E G : Type*} [AddCommGroup E] [Group G] {x : G}",
            "theorem t (v w : E) : ⟪v, w⟫ = 0",
            notations=self.NOTATIONS,
        )

        assert hints[-1] == f"{ALSO_IN_SCOPE} {{𝕜 : Type*}}"

    @pytest.mark.parametrize("prefix", ["/-- The size. -/ ", "@[inherit_doc] "])
    def test_documented_notation_is_recorded(self, prefix):
        """A doc comment or an attribute can stand before `local`."""
        source = f'{prefix}local notation "m" => 1\n'
        theorem = "theorem b : m = m := rfl"
        size, end = len(source.encode()), len((source + theorem).encode())
        ranges = [(0, 0, 0, size - 1), (size, 0, 0, end)]
        commands = [
            {"kind": "declaration", "range": place, "namespace": ""} for place in ranges
        ]
        scopes = scopes_at_declarations(commands, (source + theorem).encode())

        assert used_notations(scopes[size].notations, theorem)

    def test_variables_of_the_notation_are_listed(self):
        """`⟪x, y⟫` hides the field and the inner product space."""
        shorthand, also = _hints(
            "{𝕜 E : Type*} [RCLike 𝕜] [SeminormedAddCommGroup E] "
            "[InnerProductSpace 𝕜 E]",
            "theorem t (x y : E) : ⟪x, y⟫ = ⟪x, y⟫",
            notations=self.NOTATIONS,
        )

        assert shorthand == f"{SHORTHAND} {self.NOTATIONS[2]}"
        assert also.endswith("{𝕜 : Type*} [RCLike 𝕜] [InnerProductSpace 𝕜 E]")

    def test_notation_ends_with_its_section(self):
        """A local notation holds after its command, in its section only."""
        source = (
            'section\ntheorem a : 1 = 1 := rfl\nlocal notation "m" => 1\n'
            "theorem b : m = m := rfl\nend\ntheorem c : 1 = 1 := rfl\n"
        )
        commands, offset = [], 0
        for line in source.splitlines(keepends=True):
            word = line.split()[0]
            kind = word if word in ("section", "end") else "declaration"
            end = offset + len(line.encode()) - 1
            commands.append(
                {"kind": kind, "range": (offset, 0, 0, end), "namespace": ""}
            )
            offset = end + 1
        scopes = scopes_at_declarations(commands, source.encode())

        assert [scope.notations for scope in scopes.values()] == [
            [],
            [],
            ['local notation "m" => 1'],
            [],
        ]


class TestHintsAreComments:
    """Hints inform the model and change nothing else."""

    SCOPE = ScopeSnapshot(
        "Set",
        ["open Function"],
        parse_binders("{F α β : Type*} [FunLike F α β]"),
        frozenset(),
        frozenset(),
        notations=['local notation "m" => 1'],
    )
    DECLARATION = {
        "kind": "theorem",
        "text": "theorem t (f : F) (a : α) : f a = f a ∧ m = m := by simp",
        "signature_text": "theorem t (f : F) (a : α) : f a = f a ∧ m = m",
    }

    def test_existing_descriptions_stay_valid(self):
        """The code that a description depends on is the same without hints."""
        statement = resolved_statement(self.DECLARATION, self.SCOPE)

        assert ALSO_IN_SCOPE in statement and SHORTHAND in statement
        assert statement.endswith(self.DECLARATION["signature_text"])
        assert code_of(statement) == code_of(without_hints(statement))
        assert without_hints(statement).count("\n") == statement.count("\n") - 2

    @pytest.mark.parametrize(
        "variables",
        [
            "{F α β : Type*} [FunLike F α β] (c : Char) (h : c = '\"')",
            '{F α β : Type*} [Tag β "x\ny" F]',
        ],
    )
    def test_strings_do_not_let_a_hint_out_of_its_comment(self, variables):
        """A quote character or a line break in a string is no exception."""
        scope = ScopeSnapshot(
            "", [], parse_binders(variables), frozenset({"h"}), frozenset()
        )
        statement = resolved_statement(self.DECLARATION, scope)
        plain = without_hints(statement)

        def digest(text: str) -> bytes:
            return substance_digest((1, "t", "M", "", None, None), {"t": (text, None)})

        assert plain.count("\n") == statement.count("\n") - 1
        assert digest(statement) == digest(plain)

    def test_quoted_definitions_have_no_hints(self):
        """A definition quoted for another declaration keeps its space."""
        statement = resolved_statement(self.DECLARATION, self.SCOPE)
        index = TermIndex({"Set.t": ""}, {}, {"Set.t": (statement, None)})

        (term,) = index.define(["Set.t"])
        assert term.definition == without_hints(statement)
