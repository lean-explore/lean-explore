"""Tests for matching repository paths against registry path globs."""

import time

import pytest

from lean_explore.extract.packages.globs import (
    MAX_GLOB_LENGTH,
    MAX_GLOB_WILDCARDS,
    GlobError,
    matches_any,
    parse_glob,
)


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
        ("Demo/**/Core.lean", "Demo/Core.lean", True),
        ("Demo/**/Core.lean", "Demo/A/B/Core.lean", True),
        ("Demo/**/**/Core.lean", "Demo/A/Core.lean", True),
        ("**", "A/B.lean", True),
        ("*.lean", "A/B.lean", False),
        ("[!a].lean", "b.lean", True),
        ("[!a].lean", "a.lean", False),
        ("[!a].lean", "!.lean", True),
        ("[^a-c].lean", "b.lean", False),
        ("[^a-c].lean", "d.lean", True),
        ("a[/]b.lean", "a/b.lean", False),
        ("[^x]x.lean", "/x.lean", False),
        ("*[/]*.lean", "a/b.lean", False),
        ("Demo/[.lean", "Demo/[.lean", True),
    ],
)
def test_glob_matches_whole_paths(glob, path, expected):
    """A glob matches a whole repository path."""
    assert matches_any(path, [glob]) is expected


def test_any_glob_may_match():
    """A path matches when any glob does."""
    globs = ["Demo.lean", "Demo/**"]
    assert matches_any("Demo.lean", globs)
    assert matches_any("Demo/Basic.lean", globs)
    assert not matches_any("Other.lean", globs)
    assert not matches_any("Demo.lean", [])


@pytest.mark.parametrize(
    "path", [".git/hooks/Run.lean", "A/.lake/packages/B/C.lean", "lake-packages/x.lean"]
)
def test_no_glob_matches_below_a_directory_without_sources(path):
    """Git's and Lake's own directories hold no sources of the package."""
    assert not matches_any(path, ["**", "**/*.lean"])


@pytest.mark.parametrize(
    ("glob", "path"),
    [
        ("*a" * 15 + "*b", "a" * 200 + ".lean"),
        ("**/" * 8 + "x", "/".join(["d"] * 60) + "/F.lean"),
        ("*" * 200 + "b", "a" * 250),
    ],
)
def test_matching_takes_no_longer_for_a_glob_made_to_be_slow(glob, path):
    """A glob with many wildcards is matched without trying every split."""
    started = time.monotonic()
    assert not matches_any(path, [glob])
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize(
    "glob",
    [
        "",
        "a" * (MAX_GLOB_LENGTH + 1),
        "*a" * (MAX_GLOB_WILDCARDS + 1),
        "[z-a].lean",
        "[!].lean",
    ],
)
def test_malformed_or_oversized_glob_is_refused(glob):
    """A glob past the limits, or with a broken class, is an error."""
    with pytest.raises(GlobError):
        parse_glob(glob)
