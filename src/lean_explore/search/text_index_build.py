"""Building the text index.

Part of lean_explore.search.text_index, which re-exports ``build_text_index``.
"""

import json
import logging
import math
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from scipy import sparse

from lean_explore.search import generations
from lean_explore.search.text_base import (
    FORMAT_VERSION,
    K1,
    NAME_WEIGHT,
    SOURCE_CHARS,
    STATIC_COLUMNS,
    TEXT_INDEX_FILES,
    TOKEN_SETS,
    B,
    DeclarationText,
    declarations_fingerprint,
    kind_of,
    statement,
    title,
    tokens,
)

logger = logging.getLogger("lean_explore.search.text_index")


def _bm25_weights(
    bags: Sequence[Counter], vocabulary: dict[str, int]
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """BM25 term weights (terms x documents) and the idf of every term."""
    rows, cols, counts = [], [], []
    for document, bag in enumerate(bags):
        for token, count in bag.items():
            rows.append(vocabulary.setdefault(token, len(vocabulary)))
            cols.append(document)
            counts.append(count)
    frequencies = sparse.csr_matrix(
        (counts, (rows, cols)), shape=(len(vocabulary), len(bags)), dtype=np.float32
    )
    lengths = np.asarray(frequencies.sum(axis=0)).ravel()
    present = np.diff(frequencies.indptr)
    idf = np.log(1 + (len(bags) - present + 0.5) / (present + 0.5))
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    weights = frequencies.tocoo()
    weights.data = (
        idf[weights.row] * weights.data * (K1 + 1) / (weights.data + norm[weights.col])
    )
    return weights.tocsr(), idf


def _set_matrix(
    sets: Sequence[Iterable[str]], vocabulary: dict[str, int]
) -> sparse.csr_matrix:
    """Binary documents x vocabulary matrix of token sets (extends vocabulary)."""
    indptr, indices = [0], []
    for token_set in sets:
        columns = sorted({vocabulary.setdefault(t, len(vocabulary)) for t in token_set})
        indices.extend(columns)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.uint8)
    return sparse.csr_matrix(
        (data, np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(len(sets), len(vocabulary)),
    )


def _token_sets(rows: Sequence[DeclarationText]):
    """Each declaration's BM25 bag and token sets, its title, and dependents.

    Returns:
        The bags, the token sets in TOKEN_SETS order, the titles, and how
        often each name is a dependency.
    """
    bags, name_sets, statement_sets, informal_sets, doc_sets, title_sets = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    dependents: Counter = Counter()
    titles = []
    for row in rows:
        parts = tokens(row.name)
        bag: Counter = Counter()
        for token in [*parts, row.name.lower()]:
            bag[token] += NAME_WEIGHT
        bag.update(tokens(row.docstring or ""))
        bag.update(tokens((row.source_text or "")[:SOURCE_CHARS]))
        bags.append(bag)
        name_sets.append(set(parts))
        statement_sets.append(set(tokens(statement(row.source_text)[:SOURCE_CHARS])))
        informal_sets.append(set(tokens(row.informalization or "")))
        doc_sets.append(set(tokens(row.docstring or "")))
        row_title = title(row.informalization)
        titles.append(row_title)
        title_sets.append(set(tokens(row_title)))
        if row.dependencies:
            try:
                for dependency in json.loads(row.dependencies):
                    dependents[dependency] += 1
            except (ValueError, TypeError):
                pass

    sets = (name_sets, statement_sets, informal_sets, doc_sets, title_sets)
    return bags, sets, titles, dependents


def _static_columns(rows: Sequence[DeclarationText], dependents: Counter) -> np.ndarray:
    """The STATIC_COLUMNS of every declaration."""
    static = np.zeros((len(rows), len(STATIC_COLUMNS)), dtype=np.float32)
    for i, row in enumerate(rows):
        static[i] = (
            row.name.count("."),
            len(statement(row.source_text)),
            len(row.informalization or ""),
            bool(row.docstring),
            kind_of(row.source_text),
            math.log1p(dependents.get(row.name, 0)),
        )
    return static


def _write_arrays(
    files: Path,
    rows: Sequence[DeclarationText],
    weights: sparse.csr_matrix,
    idf: np.ndarray,
    matrices: dict[str, sparse.csr_matrix],
    static: np.ndarray,
    vocabulary: dict[str, int],
    titles: list[str],
) -> list[str]:
    """Write every file but the metadata; return the packages in code order."""
    packages = [(row.module or "").split(".")[0] for row in rows]
    package_list = sorted(set(packages))
    package_code = {package: i for i, package in enumerate(package_list)}

    tokens_by_column = [""] * len(vocabulary)
    for token, column in vocabulary.items():
        tokens_by_column[column] = token
    np.save(files / "declaration_ids.npy", np.array([r.id for r in rows], np.int64))
    sparse.save_npz(files / "bm25_weights.npz", weights, compressed=False)
    np.save(files / "bm25_idf.npy", idf.astype(np.float64))
    for key, matrix in matrices.items():
        sparse.save_npz(files / f"tokens_{key}.npz", matrix, compressed=False)
    np.save(files / "static.npy", static)
    np.save(
        files / "package_codes.npy",
        np.array([package_code[p] for p in packages], dtype=np.int32),
    )
    (files / "vocabulary.json").write_text(json.dumps(tokens_by_column))
    (files / "strings.json").write_text(
        json.dumps({"names": [r.name for r in rows], "titles": titles})
    )
    return package_list


def _meta(
    rows: Sequence[DeclarationText],
    bm25_terms: int,
    vocabulary_size: int,
    package_list: list[str],
) -> dict:
    """The metadata of an index, with the fingerprint of its declarations."""
    return {
        "format": FORMAT_VERSION,
        "declarations": len(rows),
        "bm25_terms": bm25_terms,
        "vocabulary": vocabulary_size,
        "packages": package_list,
        "token_sets": list(TOKEN_SETS),
        "static_columns": list(STATIC_COLUMNS),
        "k1": K1,
        "b": B,
        "name_weight": NAME_WEIGHT,
        "source_chars": SOURCE_CHARS,
        "declarations_fingerprint": declarations_fingerprint(
            (
                r.id,
                r.name,
                r.module,
                r.docstring,
                r.source_text,
                r.informalization,
                r.dependencies,
            )
            for r in rows
        ),
    }


def build_text_index(rows: Sequence[DeclarationText], output: Path) -> None:
    """Build the text index for these declarations and publish it at ``output``.

    An index already there stays complete and readable until the new one is
    published in its place (see generations).

    Args:
        rows: Every declaration in the database, in ascending id order.
        output: Directory of the index; created if needed.
    """
    started = time.time()
    rows = sorted(rows, key=lambda row: row.id)
    bags, sets, titles, dependents = _token_sets(rows)
    bm25_vocabulary: dict[str, int] = {}
    weights, idf = _bm25_weights(bags, bm25_vocabulary)
    del bags
    vocabulary = dict(bm25_vocabulary)
    matrices = {
        key: _set_matrix(token_sets, vocabulary)
        for key, token_sets in zip(TOKEN_SETS, sets)
    }
    static = _static_columns(rows, dependents)
    files = generations.new_generation(output)
    package_list = _write_arrays(
        files, rows, weights, idf, matrices, static, vocabulary, titles
    )
    meta = _meta(rows, len(bm25_vocabulary), len(vocabulary), package_list)
    (files / "meta.json").write_text(json.dumps(meta))
    generations.publish(output, files, legacy=TEXT_INDEX_FILES)
    logger.info(
        "Built the text index for %d declarations in %.0f s",
        len(rows),
        time.time() - started,
    )
