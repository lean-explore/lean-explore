"""Comparing a query with the names and titles of thousands of declarations.

A search does this for every candidate. Python would compare one string after
the other, holding up every other search meanwhile, so hashes and lengths are
kept in arrays and only strings that can match are looked at.
"""

from collections.abc import Iterable, Sequence

import numpy as np


def _hashes(texts: Iterable[str], count: int) -> np.ndarray:
    """The hash of each text."""
    return np.fromiter(map(hash, texts), dtype=np.int64, count=count)


class NameMatcher:
    """The lower-case names, their last parts, and the titles of declarations."""

    def __init__(self, names: Sequence[str], titles: Sequence[str]):
        """Prepare the arrays.

        Args:
            names: Declaration names.
            titles: Declaration titles, already in lower case.
        """
        count = len(names)
        lowered = [name.lower() for name in names]
        self._names = names
        self._titles = titles
        self._name_hashes = _hashes(lowered, count)
        self._last_hashes = _hashes((n.rsplit(".", 1)[-1] for n in lowered), count)
        self._title_hashes = _hashes(titles, len(titles))
        self._lengths = np.fromiter(map(len, lowered), dtype=np.int32, count=count)
        self._spaced = np.fromiter((" " in n for n in names), dtype=bool, count=count)

    def _lowered(self, position: int) -> str:
        """The lower-case name at a position."""
        return self._names[position].lower()

    def named(self, positions: np.ndarray, text: str) -> np.ndarray:
        """Which names are the text."""
        found = self._name_hashes[positions] == hash(text)
        for row in np.flatnonzero(found):
            found[row] = self._lowered(positions[row]) == text
        return found

    def last_part_named(self, positions: np.ndarray, text: str) -> np.ndarray:
        """Which names have the text as their part after the last dot."""
        found = self._last_hashes[positions] == hash(text)
        for row in np.flatnonzero(found):
            found[row] = self._lowered(positions[row]).rsplit(".", 1)[-1] == text
        return found

    def containing(self, positions: np.ndarray, text: str) -> np.ndarray:
        """Which names contain the text."""
        found = self._lengths[positions] >= len(text)
        if " " in text:  # As sentences do, and hardly any name.
            found &= self._spaced[positions]
        for row in np.flatnonzero(found):
            found[row] = text in self._lowered(positions[row])
        return found

    def titled(self, positions: np.ndarray, text: str) -> np.ndarray:
        """Which titles are the text."""
        found = self._title_hashes[positions] == hash(text)
        for row in np.flatnonzero(found):
            found[row] = self._titles[positions[row]] == text
        return found
