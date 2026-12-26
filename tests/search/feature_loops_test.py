"""The array code of the tree features against the plain loops it replaced.

A tree model splits on exact feature values, so the values must be the same to
the last bit, not merely close.
"""

import numpy as np
import pytest
from scipy import sparse

from lean_explore.search.text_index import TextIndex
from lean_explore.search.tree_ranker import FEATURES, Channels, _channel_features


def _overlap_by_loop(matrix, positions, columns, weights=None) -> np.ndarray:
    """TextIndex.overlap, one token at a time."""
    result = np.zeros(len(positions), dtype=np.float64)
    wanted = set(columns.tolist())
    for row, position in enumerate(positions):
        for token in matrix.indices[
            matrix.indptr[position] : matrix.indptr[position + 1]
        ]:
            if token in wanted:
                result[row] += 1.0 if weights is None else weights[token]
    return result


def _channel_features_by_loop(x, channels, positions, similarities) -> None:
    """tree_ranker._channel_features, one candidate at a time."""
    depth = channels.depth
    dense_rank = {p: r for r, p in enumerate(channels.dense_positions.tolist())}
    text_rank = {p: r for r, p in enumerate(channels.text_positions.tolist())}
    text_score = dict(
        zip(channels.text_positions.tolist(), channels.text_scores.tolist())
    )
    names = channels.name_scores
    name_rank = {p: r for r, p in enumerate(sorted(names, key=lambda p: -names[p]))}
    for row, p in enumerate(positions.tolist()):
        dr, br = dense_rank.get(p, depth), text_rank.get(p, depth)
        name_place = name_rank[p] + 1 if p in name_rank else len(names) + 1
        dense_place = dr + 1 if p in dense_rank else depth + 1
        x[row, 0] = similarities[row]
        x[row, 1:3] = dr, p in dense_rank
        x[row, 3:6] = text_score.get(p, 0.0), br, p in text_score
        x[row, 6] = 1 / (60 + dr) + 1 / (60 + br)
        x[row, 36:39] = names.get(p, 0.0), name_rank.get(p, depth), p in name_rank
        x[row, 39] = 1 / name_place + 1 / dense_place


@pytest.mark.parametrize("seed", range(5))
def test_overlap_is_the_loops(seed: int):
    """Counts and weighted sums, with empty rows and absent columns."""
    generator = np.random.default_rng(seed)
    matrix = sparse.random(200, 50, density=0.1, format="csr", random_state=generator)
    matrix.sort_indices()
    index = TextIndex.__new__(TextIndex)
    index.token_sets = {"name": matrix}
    weights = generator.random(50)
    positions = np.sort(generator.choice(200, 80, replace=False))
    columns = np.sort(generator.choice(50, 6, replace=False))

    for chosen in (weights, None):
        found = index.overlap("name", positions, columns, chosen)
        expected = _overlap_by_loop(matrix, positions, columns, chosen)
        assert found.dtype == np.float64 and np.array_equal(found, expected)


def test_overlap_of_nothing():
    """No candidate, no query word, or no token gives zeros."""
    index = TextIndex.__new__(TextIndex)
    index.token_sets = {"name": sparse.csr_matrix((4, 3))}
    some, none = np.array([0, 2]), np.array([], dtype=np.int64)

    assert index.overlap("name", some, some).tolist() == [0.0, 0.0]
    assert index.overlap("name", some, none).tolist() == [0.0, 0.0]
    assert index.overlap("name", none, some).tolist() == []


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_channel_features_are_the_loops(seed: int, filtered: bool):
    """Ranks and scores, equal name scores and a package filter included."""
    generator = np.random.default_rng(seed)

    def some(count: int) -> np.ndarray:
        return generator.choice(400, count, replace=False).astype(np.int64)

    names = {int(p): float(generator.integers(1, 6)) for p in some(70)}
    channels = Channels(
        dense_positions=some(60),
        dense_scores=np.sort(generator.random(60, dtype=np.float32))[::-1],
        name_scores=names,
        text_positions=some(50),
        text_scores=np.sort(generator.random(50))[::-1],
        depth=100,
    )
    positions = np.unique(
        np.concatenate([channels.dense_positions, channels.text_positions, [*names]])
    )
    if filtered:  # As a package filter does: channel results are left out.
        positions = positions[positions % 3 == 0]
    similarities = generator.random(len(positions), dtype=np.float32)
    found = np.zeros((len(positions), len(FEATURES)), dtype=np.float32)
    expected = np.zeros_like(found)

    _channel_features(found, channels, positions, similarities)
    _channel_features_by_loop(expected, channels, positions, similarities)

    assert np.array_equal(found, expected)


def test_channel_features_of_empty_channels():
    """A query no channel but one answers."""
    none = np.zeros(0, dtype=np.int64)
    channels = Channels(np.array([3]), np.ones(1), {}, none, np.zeros(0))
    x = np.zeros((1, len(FEATURES)), dtype=np.float32)

    _channel_features(x, channels, np.array([3]), np.ones(1, dtype=np.float32))

    assert x[0, 1] == 0 and x[0, 2] == 1  # First in the dense channel,
    assert x[0, 5] == 0 and x[0, 38] == 0  # and in no other.
