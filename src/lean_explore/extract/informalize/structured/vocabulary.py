"""Words that a description of an assumption or of an old sentence contains."""

CLASS_WORDS = (
    (
        r"Comm(Semi)?Ring|EuclideanDomain",
        r"commutative|field|domain|\bint|number|Dedekind|valuation ring",
        "commutative ring",
    ),
    (
        r"Comm(Group|Monoid)|CancelCommMonoid",
        r"commutative|abelian",
        "commutative",
    ),
    (
        r"(\w*\.)?Finite|Fintype",
        r"finite|\\mathrm\{Fin\}|\\\{[01],|Fin\b|matri|n-tuple",
        "finite",
    ),
    (
        r"FiniteDimensional|Module\.Finite",
        r"finite",
        "finite-dimensional / finitely generated",
    ),
    (
        r"CompleteSpace",
        r"complete|Banach|Hilbert|finite-dimensional",
        "complete",
    ),
    (
        r"CompactSpace",
        r"compact",
        "compact",
    ),
    (
        r"T2Space",
        r"Hausdorff|metric|normed|Banach|Hilbert",
        "Hausdorff",
    ),
    (
        r"IsAlgClosed",
        r"algebraically closed|complex",
        "algebraically closed",
    ),
    (
        r"IsNoetherianRing|IsNoetherian",
        r"[Nn]oetherian|field|principal|Dedekind",
        "Noetherian",
    ),
    (
        r"IsProbabilityMeasure",
        r"probability",
        "probability measure",
    ),
    (
        r"IsFiniteMeasure",
        r"finite",
        "finite measure",
    ),
    (
        r"SigmaFinite|SFinite",
        r"finite",
        "sigma-finite / s-finite",
    ),
    (
        r"SigmaCompactSpace",
        r"compact|second.countable",
        "sigma-compact",
    ),
    (
        r"SecondCountableTopology",
        r"second.countable|separable|finite-dimensional",
        "second countable",
    ),
    (
        r"ConnectedSpace|PreconnectedSpace",
        r"connected",
        "connected",
    ),
    (
        r"LocallyCompactSpace",
        r"locally compact|finite-dimensional",
        "locally compact",
    ),
    (
        r"BoundarylessManifold",
        r"boundary",
        "without boundary",
    ),
    (
        r"Nonempty",
        r"non-?empty|has an? element|inhabited|at least one",
        "nonempty",
    ),
    (
        r"(\w*\.)?IsAddHaarMeasure|IsHaarMeasure",
        r"Haar|Lebesgue",
        "Haar measure",
    ),
    (
        r"IsScalarTower",
        r"compatib|tower|scalar|intermediate|extension|algebra",
        "compatible scalar actions",
    ),
    (
        r"IsGalois",
        r"Galois",
        "Galois",
    ),
    (
        r"(\w*\.)?IsSeparable",
        r"separable|characteristic zero|Galois",
        "separable",
    ),
    (
        r"CharZero|CharP",
        r"characteristic|number field|real|rational|complex",
        "characteristic",
    ),
    (
        r"IsLocalRing",
        r"local|field|valuation ring",
        "local ring",
    ),
    (
        r"RCLike",
        r"real or complex|\\mathbb\s*\{?R|mathbb R|either",
        "real or complex field",
    ),
    (
        r"NeZero",
        r"nonzero|non-zero|positive|ne\s*0|neq\s*0|ge\s*1|>\s*0|geq\s*1",
        "nonzero",
    ),
    (
        r"IsReduced",
        r"reduced",
        "reduced",
    ),
    (
        r"IsDomain",
        r"domain|field|integral",
        "integral domain",
    ),
    (
        r"(Division)?Field|NontriviallyNormedField|DivisionRing",
        r"field|division|mathbb|skew",
        "field",
    ),
    (
        r"IsDedekindDomain",
        r"Dedekind|integers",
        "Dedekind domain",
    ),
    (
        r"NumberField",
        r"number field",
        "number field",
    ),
    (
        r"IsSimpleRing|IsSimpleModule|IsSimpleGroup",
        r"simple",
        "simple",
    ),
    (
        r"ChartedSpace",
        r"manifold|chart|corners|modell?ed|Lie group",
        "charted space / modelled on",
    ),
    (
        r"IsManifold",
        r"manifold",
        "manifold of the stated smoothness",
    ),
    (
        r"IsOpenImmersion",
        r"open immersion",
        "open immersion",
    ),
    (
        r"IsProper",
        r"proper",
        "proper",
    ),
    (
        r"Nontrivial",
        r"nontrivial|non-trivial|nonzero|field|two|positive.dimension|domain",
        "nontrivial",
    ),
)
"""Lean classes, a pattern for what a description says of them, and their name."""

QUALIFIERS = tuple(
    (
        "left right two-sided one-sided strict strictly weak weakly unique uniquely "
        "nonzero non-zero nonempty nonnegative non-negative positive negative bounded "
        "closed open compact connected finite infinite countable injective surjective "
        "bijective invertible commutative abelian noncommutative continuous smooth "
        "differentiable measurable integrable complete separable normal irreducible "
        "reduced prime maximal minimal monic homogeneous graded symmetric "
        "antisymmetric skew-symmetric alternating self-adjoint unitary orthogonal "
        "nondegenerate semisimple simple projective flat faithful free torsion-free "
        "primitive cyclic nilpotent solvable proper convex concave monotone "
        "increasing decreasing nondecreasing nonincreasing uniformly pointwise "
        "locally globally eventually almost exactly even odd distinct disjoint "
        "coprime relatively opposite dual oriented reversed truncated unital "
        "nonunital algebraically integrally universally essentially honest "
        "noncomputable partial total lower upper first last principal two-variable "
        "formal discrete dense absolutely conditionally independent holomorphic "
        "analytic meromorphic harmonic Hermitian symplectic isometric contravariant "
        "covariant "
    ).split()
)
"""Words that carry a condition, so that losing one can change the meaning."""

OTHER_WORDS = {
    "nonnegative": r"ge\s*0|geq\s*0|natural number|non-?negative|le\s*[a-zA-Z\\]",
    "positive": r">\s*0|<|positive|ge\s*1|geq\s*1|mathbb N",
    "nonzero": r"ne\s*0|neq\s*0|non-?zero|unit|invertible|>\s*0|zero",
    "nonempty": r"non-?empty|neq?\s*\\(varnothing|emptyset)",
    "commutative": r"commutative|abelian|field|commut",
    "abelian": r"abelian|commutative|additive",
    "surjective": r"surject|onto|bijecti|isomorph",
    "injective": r"injecti|one-to-one|embedding|bijecti|isomorph|distinct",
    "bijective": r"biject|isomorph|equivalence|one-to-one",
    "continuous": r"continu|differentiab|smooth|C\^|homeo",
    "differentiable": r"differentiab|smooth|C\^|derivative",
    "smooth": r"smooth|C\^|\\infty",
    "finite": r"finite",
    "distinct": r"distinct|ne |neq|different|injecti|pairwise",
    "disjoint": r"disjoint|varnothing|emptyset|cap",
    "negative": r"negative|<",
    "open": r"\bopen",
    "closed": r"closed|\[0,1\]|closure",
    "even": r"\beven|parity|2",
    "odd": r"\bodd|parity|2",
    "first": r"first|1",
    "last": r"last|final|n-1",
    "unique": r"unique",
    "strict": r"strict|<|>",
    "strictly": r"strict|<|>",
    "bounded": r"bound|le ",
    "truncated": r"truncat|max|natural",
    "unital": r"unital|identity|ring|algebra",
    "total": r"total|sum",
    "locally": r"local",
    "left": r"\bleft\b(?!\s*[\(\[\\.|/<{])",
    "right": r"\bright\b(?!\s*[\)\]\\.|/>}])",
    "dual": r"dual|\*|\^\\vee",
    "exactly": r"exact|only|=|precisely|if and only|no other",
    "opposite": r"opposite|op|reverse|-",
    "complete": r"complet|Banach|Hilbert",
    "increasing": r"increas|monoton|<|le",
    "decreasing": r"decreas|antiton|>|ge",
}
"""How else a qualifier can be said; by default its first letters are looked for."""
