"""Tests for matching repository paths against registry path globs."""

import pytest

from lean_explore.extract.packages.globs import glob_pattern, matches_any


@pytest.mark.parametrize(
    ("glob", "path", "expected"),
    [
        ("Mathlib/**", "Mathlib/Data/List/Basic.lean", True),
        ("Mathlib/**", "MathlibExtra/Basic.lean", False),
        ("**/*.lean", "Basic.lean", True),
        ("**/*.lean", "A/B/C.lean", True),
        ("**/*.lean", "A/B/C.olean", False),
        ("src/*.lean", "src/Init.lean", True),
        ("src/*.lean", "src/Init/Core.lean", False),
        ("Demo/Test?.lean", "Demo/Test1.lean", True),
        ("Demo/Test?.lean", "Demo/Test12.lean", False),
        ("Demo/[AB]*.lean", "Demo/Basic.lean", True),
        ("Demo/[AB]*.lean", "Demo/Core.lean", False),
        ("a+b/(x).lean", "a+b/(x).lean", True),
    ],
)
def test_glob_matches_whole_paths(glob, path, expected):
    """A glob matches a whole repository path."""
    assert bool(glob_pattern(glob).match(path)) is expected


def test_any_glob_may_match():
    """A path matches when any glob does."""
    globs = ["Demo.lean", "Demo/**"]
    assert matches_any("Demo.lean", globs)
    assert matches_any("Demo/Basic.lean", globs)
    assert not matches_any("Other.lean", globs)
    assert not matches_any("Demo.lean", [])
