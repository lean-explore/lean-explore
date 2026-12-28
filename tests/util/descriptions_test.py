"""Tests for what is embedded of a stored description."""

import pytest

from lean_explore.util.descriptions import embedded_text, is_structured

STATEMENT = "**Maximum.** $f$ attains\n\n$$\\sup f.$$"
NOTATION = """

**Notation**

- $X$: compact space
- $f : X \\to Y$: continuous: real
- countably $k$-rectifiable: covered"""
HYPOTHESES = "\n\n**Hypotheses**\n\n- $X$ is not empty.\n- One\n  more."
AS_NOTATION = (
    " Here $X$ is compact space; $f : X \\to Y$ is continuous: real; "
    "countably $k$-rectifiable is covered."
)
AS_HYPOTHESES = " $X$ is not empty. One more."


@pytest.mark.parametrize(
    ("lists", "sentences"),
    [
        (NOTATION, AS_NOTATION),
        (HYPOTHESES, AS_HYPOTHESES),
        (NOTATION + HYPOTHESES, AS_NOTATION + AS_HYPOTHESES),
    ],
)
def test_lists_become_sentences(lists, sentences):
    """Each list follows the statement, without headings and bullets."""
    assert is_structured(STATEMENT + lists)
    assert embedded_text(STATEMENT + lists) == STATEMENT + sentences


@pytest.mark.parametrize(
    "paragraph",
    [
        "",
        STATEMENT,
        "**Notation** for sums.",
        "One.\n\n**Notation**\n\nTwo.",
        "- a\n- b",
    ],
)
def test_paragraph_is_embedded_as_it_is(paragraph):
    """A description without lists keeps its text, so its embedding is reused."""
    assert not is_structured(paragraph)
    assert embedded_text(paragraph) == paragraph
