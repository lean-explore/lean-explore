"""Tests for reading a structured description and storing it."""

import pytest

from lean_explore.extract.informalize.structured.entry import (
    is_structured,
    read_entry,
    word_count,
)
from tests.extract.informalize.structured.helpers import (
    DESCRIPTION,
    DRAFT,
    REWRITTEN,
)


def test_an_answer_is_stored_as_markdown():
    """Dollar signs that a label lacks are added, and each row is one line."""
    entry = read_entry(DRAFT, DESCRIPTION)
    assert entry.as_markdown() == REWRITTEN
    assert entry.sheet == "R1 :: $X$ is a compact metric space"
    assert entry.hypotheses[0].rows == "R2"
    assert is_structured(REWRITTEN) and not is_structured(DESCRIPTION)


def test_an_entry_reads_back_from_its_own_answer():
    """What a repair is shown says the same as the draft."""
    entry = read_entry(DRAFT, DESCRIPTION)
    again = read_entry(f"<entry 1>{entry.as_answer()}</entry>", DESCRIPTION)
    assert again.as_markdown() == REWRITTEN


@pytest.mark.parametrize(
    ("label", "stored"),
    [
        ("$X$", "$X$"),
        ("X_0", "$X_0$"),
        ("countably $k$-rectifiable", "countably $k$-rectifiable"),
        ("countably $k$", "countably $k$"),
    ],
)
def test_labels_keep_their_formulas(label, stored):
    """A label is one formula, or words with formulas in them."""
    answer = DRAFT.replace("$X$ ::", f"{label} ::")
    assert read_entry(answer, DESCRIPTION).notation[0].label == stored


def test_a_kept_description_has_no_new_text():
    """The model may find the present description good."""
    entry = read_entry("<entry 1><keep/></entry>", DESCRIPTION)
    assert entry.kept and entry.title == "Dense orbits"


@pytest.mark.parametrize(
    "answer",
    ["", "<same/>", DRAFT.replace("homeomorphism", "x").replace("orbit", "sheaf")],
)
def test_other_answers_are_no_entry(answer):
    """An empty answer, and one about something else, are left out."""
    about_rings = "**Rings.** A commutative noetherian ring has finite ideals."
    assert read_entry(answer, about_rings) is None


def test_a_formula_counts_as_one_word():
    """The length of a description is that of its prose."""
    assert word_count("If $a + b = c$ then $$x = y + z.$$") == 4
