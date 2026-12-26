"""Tests for the array lookups that replaced Python loops over candidates."""

import numpy as np
import pytest

from lean_explore.search import name_matcher
from lean_explore.search.id_positions import IdPositions
from lean_explore.search.name_matcher import NameMatcher

NAMES = ["Nat.add", "Nat.Add", "add", "List.map", "«a b».c", "İx.ß", "", "Nat."]
TITLES = ["addition", "addition", "", "mapping a list", "a b", "x", "add", "nat"]
TEXTS = ["nat.add", "add", "", "a b", "map", " ", "b».c", "i̇x.ß", "addition", "nat."]
POSITIONS = np.array([7, 0, 1, 2, 3, 4, 5, 6, 0])


def _expected(text: str) -> dict[str, list[bool]]:
    """What comparing the strings one by one says."""
    names = [NAMES[position].lower() for position in POSITIONS]
    return {
        "named": [name == text for name in names],
        "last_part_named": [name.rsplit(".", 1)[-1] == text for name in names],
        "containing": [text in name for name in names],
        "titled": [TITLES[position] == text for position in POSITIONS],
    }


@pytest.mark.parametrize("text", TEXTS)
def test_every_answer_is_that_of_comparing_strings(text: str):
    """Case, spaces, empty texts and letters that change length included."""
    matcher = NameMatcher(NAMES, TITLES)

    for question, expected in _expected(text).items():
        assert getattr(matcher, question)(POSITIONS, text).tolist() == expected


def test_equal_hashes_of_different_strings_do_not_match(monkeypatch):
    """The strings themselves have the last word."""
    monkeypatch.setattr(
        name_matcher, "_hashes", lambda texts, count: np.zeros(count, dtype=np.int64)
    )
    monkeypatch.setattr(name_matcher, "hash", lambda text: 0, raising=False)
    matcher = NameMatcher(NAMES, TITLES)

    for question, expected in _expected("nat.add").items():
        assert getattr(matcher, question)(POSITIONS, "nat.add").tolist() == expected


def test_no_candidates():
    """An empty candidate list has an empty answer."""
    matcher, none = NameMatcher(NAMES, TITLES), np.zeros(0, dtype=np.int64)

    assert matcher.containing(none, "add").tolist() == []
    assert matcher.named(none, "add").tolist() == []


def test_id_positions():
    """Ids are found wherever they are; unknown ones and repeats are handled."""
    positions = IdPositions([30, 10, 20, 10])

    assert positions.find([10, 20, 30]).tolist() == [1, 2, 0]
    assert positions.find(np.array([0, 31, -1, 10])).tolist() == [-1, -1, -1, 1]
    assert positions.find([]).tolist() == []
    assert IdPositions([-1, 2**62, 1]).find([1, 2**62, -1, 0]).tolist() == [2, 1, 0, -1]
    assert IdPositions([]).find([0, 5]).tolist() == [-1, -1]
