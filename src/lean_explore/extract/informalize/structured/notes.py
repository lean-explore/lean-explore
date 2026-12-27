"""Notes on Lean notation that a model misreads, by where they apply."""

import re

ALWAYS = (
    "The `variable` lines above the OTHER definitions list all that is in scope "
    "there, also what the definition does not use; they are no assumptions of this "
    "entry. What this entry assumes: EVERY binder shown with the entry itself, in its"
    " own `variable` line or its signature, also one that its statement does not seem"
    " to use, and the fields of the classes and structures among them.",
    "A definition or lemma may be stated for a more special case (`[Group G]`) "
    "elsewhere; if the entry has `[Monoid G]`, the entry is about monoids.",
    "If a binder name occurs twice in the binders of the entry, the later one hides "
    "the earlier one, and what was said about the earlier one does not concern the "
    "later.",
)
"""What holds for every entry."""

_NOTES = (
    (
        r"Cₛ\^",
        "`Cₛ^n⟮I; F, V⟯` is the space of ALL C^n sections of the bundle V (the s "
        'stands for "section"); nothing about compact support.',
    ),
    (
        r"C\^[^ ]{1,12}⟮",
        "`C^n⟮I, M; J, N⟯` is the type of all C^n maps from M to N.",
    ),
    (
        r"C₀\(",
        "`C₀(X, E)` is the space of continuous functions vanishing at infinity.",
    ),
    (
        r"C_c\(",
        "`C_c(X, E)` is the space of continuous functions with compact support.",
    ),
    (
        r"ModelWithCorners",
        "`I : ModelWithCorners 𝕜 E H` is a map from the model space H into the normed"
        " space E.",
    ),
    (
        r"ContMDiff|ContDiff",
        "In a smoothness exponent, `∞` means infinitely differentiable and `ω` means "
        "analytic.",
    ),
    (
        r"[bB]all",
        "A `ball` in a product type `X × Y` or `ι → X` uses the maximum of the "
        "coordinate distances, so it is a box, not a round ball; `EuclideanSpace` has"
        " the round one.",
    ),
    (
        r"FractionRing|K\(\w+, ?\w+\)",
        "`FractionRing R` inverts all non-zero-divisors; it is a field only if R is a"
        " domain.",
    ),
    (
        r"TransCmp|OrientedCmp|TransOrd|OrientedOrd|LawfulOrd",
        "`TransCmp cmp` (`TransOrd`) has two parts, both to be said: swapping the "
        'arguments swaps "less" and "greater" (`OrientedCmp`), and the order is '
        "transitive.",
    ),
    (
        r"\bIdeal\b",
        "In a ring that need not be commutative, `Ideal R` and `Ideal.span` mean LEFT"
        " ideals (two-sided ones are `TwoSidedIdeal` or carry `IsTwoSided`).",
    ),
    (
        r"IsManifold|ContMDiffVectorBundle|IsContMDiffRiemannianBundle",
        "In `IsManifold I n M` (and `ContMDiffVectorBundle n ...`) the number n is "
        "the smoothness class C^n, not the dimension; 1 means C^1, 0 continuous.",
    ),
    (
        r"ℝ≥0∞|ENNReal|∫⁻",
        "In `ℝ≥0∞`, `a / 0 = ∞` for a ≠ 0, `0 / 0 = 0`, `0 * ∞ = 0`; in ℝ and other "
        "fields `a / 0 = 0`.",
    ),
    (
        r"Nat\.card|Fintype\.card|finrank",
        "`Nat.card` of an infinite type is 0, `Module.finrank` of an "
        "infinite-dimensional space is 0.",
    ),
    (
        r"Real\.log|\blog\b",
        "`Real.log 0 = 0` and `Real.log x = log |x|`.",
    ),
    (
        r"CharP",
        '`CharP R p` with p > 1 excludes the zero ring; "p = 0 in R" is weaker.',
    ),
    (
        r"TopologicalSpace",
        "`[TopologicalSpace X]` beside an algebraic structure says nothing about "
        "continuity of the operations; only `IsTopologicalRing`, "
        "`IsTopologicalGroup`, `ContinuousMul`, `ContinuousAdd`, `ContinuousSMul` and"
        ' the like do. Do not write "topological group/ring/module" for less.',
    ),
    (
        r"LinearOrder|PartialOrder",
        "`[Field K] [LinearOrder K]` alone are unrelated structures; only "
        "`IsStrictOrderedRing`/`IsOrderedRing` ties the order to the operations.",
    ),
    (
        r"StarOrderedRing",
        "`StarOrderedRing`: x ≤ y exactly when y - x is a sum of elements star(s)*s.",
    ),
    (
        r"[Cc]onnected",
        "`ConnectedSpace`, `IsConnected`, `PathConnectedSpace` include nonempty; the "
        "`Pre...` versions do not.",
    ),
    (
        r"AEStronglyMeasurable|AEMeasurable",
        "`AEMeasurable`/`AEStronglyMeasurable` mean equal almost everywhere to a "
        "(strongly) measurable function, which is weaker than measurable.",
    ),
    (
        r"[∑∏]",
        "`∑ x, f x * g x - c` and `∑ x, f x + c` mean `(∑ x, ...) - c` and `(∑ x, "
        "...) + c`: a sum or product sign reaches over * and / but not over + and - "
        "(the same for `∑ᶠ`, `∏`, `∏ᶠ`).",
    ),
    (
        r"∃[¹⁰]|∀[¹⁰]",
        "`∃¹ φ`, `∃⁰ φ`, `∀¹ φ`, `∀⁰ φ` are the ordinary quantifiers of an object "
        'language, not "there is a unique".',
    ),
    (
        r"≫",
        "`f ≫ g` is first f, then g.",
    ),
    (
        r"-∗",
        "In a hypothesis or conclusion, an Iris proposition standing as a type (such "
        "as `P -∗ Q`) asserts that it holds in the empty context.",
    ),
)
"""A pattern for the code, and what a reader has to know where it matches."""


def reading_notes(code: str) -> list[str]:
    """Return the notes that apply to the code shown in a prompt."""
    return [*ALWAYS, *(note for pattern, note in _NOTES if re.search(pattern, code))]
