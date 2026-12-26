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
            ids: Declaration ids (not negative); of a repeated id the first
                position counts.
        """
        array = np.asarray(ids, dtype=np.int64)
        self._position = np.full(int(array.max(initial=-1)) + 1, -1, dtype=np.int64)
        # Backwards, so that an id's first position is what stays.
        self._position[array[::-1]] = np.arange(len(array) - 1, -1, -1)

    def find(self, ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """The position of each id, or -1 for an id that is not there."""
        wanted = np.asarray(ids, dtype=np.int64)
        positions = np.full(len(wanted), -1, dtype=np.int64)
        in_range = (wanted >= 0) & (wanted < len(self._position))
        positions[in_range] = self._position[wanted[in_range]]
        return positions
