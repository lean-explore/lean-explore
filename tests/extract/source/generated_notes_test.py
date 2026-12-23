"""Tests for the note on a generated constant."""

from lean_explore.extract.source.generated_notes import generated_note


def test_generated_notes():
    """The note names the parent and the attribute, and explains known ones."""
    assert generated_note("Add.x", "to_additive", "Mul.x").startswith(
        "`Add.x` is not written in the source. It is generated from `Mul.x`, "
        "the declaration shown, by the attribute `to_additive`: its additive"
    )
    assert "`simps!`: a simp lemma" in generated_note("x", "simps!", "y")
    assert generated_note("x", "odd", "y").endswith("by the attribute `odd`.")
    assert generated_note("x", None, "y").endswith("`y`, the declaration shown.")
    assert generated_note("x", "to_additive", None).startswith(
        "`x` is not written in the source. It is generated from the declaration "
        "shown, by"
    )
