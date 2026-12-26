"""Finding the positions of declarations in an array, by id."""

from collections.abc import Sequence

import numpy as np


class IdPositions:
    """Where each declaration id stands in a list of ids.

    A dict would answer one id at a time; this answers thousands at once,
    without keeping other threads from running Python.
    """

    def __init__(self, ids: Sequence[int] | np.ndarray):
        """Index the ids.

        Args:
            ids: Declaration ids; of a repeated id the first position counts.
        """
        array = np.asarray(ids, dtype=np.int64)
        self._order = np.argsort(array, kind="stable")
        self._sorted = array[self._order]

    def find(self, ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """The position of each id, or -1 for an id that is not there."""
        wanted = np.asarray(ids, dtype=np.int64)
        positions = np.full(len(wanted), -1, dtype=np.int64)
        if len(self._sorted) == 0:
            return positions
        places = np.searchsorted(self._sorted, wanted)
        places[places == len(self._sorted)] = 0
        known = self._sorted[places] == wanted
        positions[known] = self._order[places[known]]
        return positions
