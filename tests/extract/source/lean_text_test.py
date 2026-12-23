"""Tests for reading pieces of Lean source as text."""

from lean_explore.extract.source.lean_text import mask_strings


def test_strings_are_masked_whole():
    """A raw string may hold quotes; every offset is kept."""
    assert mask_strings('f r#"( " ["# (x)') == 'f "        " (x)'
    assert mask_strings('f "a)b" "\\"" x') == 'f "   " "  " x'
