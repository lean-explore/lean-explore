"""Say how a generated constant differs from the declaration it comes from.

An attribute such as ``to_additive`` creates a constant that the source never
states. A model that describes it is shown the declaration the attribute is
written on, with a note saying what the attribute does to it.
"""

_ORIGIN_NOTES = {
    "to_additive": (
        "its additive version: the same statement with every multiplicative "
        "notion replaced by the additive one (product by sum, 1 by 0, inverse "
        "by negation, power by scalar multiple, group by additive group)"
    ),
    "to_dual": (
        "its order dual: the same statement with the order reversed (≤ by ≥, "
        "supremum by infimum, top by bottom, upper by lower, max by min)"
    ),
    "reassoc": (
        "its reassociated form: for an equation f ≫ g = h between morphisms, "
        "the statement that f ≫ (g ≫ k) = h ≫ k for every further morphism k "
        "out of the common target"
    ),
    "elementwise": (
        "its elementwise form: the equation between morphisms applied to an "
        "arbitrary element"
    ),
    "simps": (
        "a simp lemma stating what one projection or component of the defined "
        "object equals, obtained by unfolding the definition"
    ),
    "ext": (
        "an extensionality lemma for the structure: two of its elements are "
        "equal when their fields or values agree; the `_iff` form states the "
        "equivalence"
    ),
    "mk_iff": (
        "the lemma stating that the structure or inductive proposition holds "
        "if and only if its fields or constructor conditions hold"
    ),
    "to_fun": (
        "the same statement written with functions applied to arguments "
        "instead of as an equation of functions"
    ),
}
"""What each generating attribute does to the statement it is written on."""


def generated_note(name: str, origin: str | None, parent: str | None) -> str:
    """Explain a constant that an attribute generates from another.

    Args:
        name: Name of the generated constant.
        origin: The attribute that generated it, if the parser knows it.
        parent: Name of the declaration it is generated from, if it has one.

    Returns:
        A sentence for the model about the requested declaration.
    """
    source = f"`{parent}`, the declaration shown" if parent else "the declaration shown"
    note = f"`{name}` is not written in the source. It is generated from {source}"
    detail = _ORIGIN_NOTES.get((origin or "").rstrip("!"))
    if not origin:
        return f"{note}."
    if detail is None:
        return f"{note}, by the attribute `{origin}`."
    return f"{note}, by the attribute `{origin}`: {detail}."
