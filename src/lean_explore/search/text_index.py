"""The text index: BM25 over declaration text, and what the tree ranker reads.

One directory beside the FAISS and BM25 name indices holds, for every
declaration in the database:

- a BM25 index over the name (weighted three times), the docstring and the
  first 1,500 characters of the source, used as the third retrieval channel;
- the token sets of the name, statement, description, docstring and
  description title, as sparse matrices over one vocabulary, so the ranker's
  word-overlap features need no per-declaration Python objects;
- per-declaration attributes: name depth, statement and description length,
  whether there is a docstring, the kind of declaration, the number of
  dependents, and the package.

The tokenization and the BM25 constants are those the tree ranker was trained
with; changing them needs a retrained ranker.
"""

import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from lean_explore.search import generations

logger = logging.getLogger(__name__)

TEXT_INDEX_DIRNAME = "text_index"
"""Directory of the text index inside a data directory."""

FORMAT_VERSION = 3
K1, B, NAME_WEIGHT, SOURCE_CHARS = 1.2, 0.75, 3, 1500

_WORD = re.compile(r"[A-Za-z][a-z]*|[A-Z]+(?![a-z])|\d+|[^\sA-Za-z\d_.()\[\]{},:]")
_TITLE = re.compile(r"^\s*\*\*(.+?)\*\*")
_DOC = re.compile(r"^\s*/--.*?-/\s*", re.S)
_ATTR = re.compile(r"^\s*@\[[^\]]*\]\s*", re.S)
_MODIFIERS = frozenset(
    {"private", "protected", "noncomputable", "partial", "unsafe", "nonrec", "scoped"}
    | {"local"}
)
_KINDS = {
    "theorem": 0,
    "lemma": 0,
    "def": 1,
    "abbrev": 1,
    "instance": 2,
    "structure": 3,
    "class": 3,
    "inductive": 3,
}
OTHER_KIND = 4

TOKEN_SETS = ("name", "statement", "informal", "docstring", "title")
"""Token sets stored per declaration, in matrix order."""

STATIC_COLUMNS = (
    "name_depth",
    "statement_chars",
    "informal_chars",
    "has_docstring",
    "kind",
    "log_dependents",
)


def declarations_fingerprint(rows: Iterable[Sequence[object]]) -> str:
    """A digest of everything the text index is built from.

    It covers each declaration's id, name, module, docstring, source,
    description and dependencies, in full, so any change to what the index
    read gives another fingerprint. SearchEngine recomputes it from the
    database to tell whether an index still fits (a few seconds for 400,000
    declarations, once, off the event loop).

    Args:
        rows: ``(id, name, module, docstring, source, description,
            dependencies)`` per declaration, in ascending id order.

    Returns:
        A hex digest.
    """
    digest = hashlib.blake2b(digest_size=32)
    for row in rows:
        for value in row:
            if value is None:
                digest.update(b"\x00")
            else:
                data = str(value).encode("utf-8", "surrogatepass")
                digest.update(b"\x01%d:" % len(data))
                digest.update(data)
        digest.update(b"\n")
    return digest.hexdigest()


def tokens(text: str) -> list[str]:
    """Lowercase word, number and symbol tokens, splitting camelCase."""
    return [match.group().lower() for match in _WORD.finditer(text)]


def strip_header(source: str | None) -> str:
    """Source without a leading doc comment, attributes and modifiers."""
    text = source or ""
    while True:
        stripped = _ATTR.sub("", _DOC.sub("", text, count=1), count=1)
        if stripped == text:
            break
        text = stripped
    return text.lstrip()


def statement(source: str | None) -> str:
    """The declaration's header up to ``:=``, without doc comment or attributes."""
    text = strip_header(source)
    cut = text.find(":=")
    return (text if cut < 0 else text[:cut]).strip()


def kind_of(source: str | None) -> int:
    """0 theorem, 1 definition, 2 instance, 3 type, 4 anything else."""
    for word in strip_header(source).split()[:6]:
        if word in _KINDS:
            return _KINDS[word]
        if word not in _MODIFIERS:
            break
    return OTHER_KIND


def title(informalization: str | None) -> str:
    """The bold title that starts a description, lowercased, or ""."""
    match = _TITLE.match(informalization or "")
    return match.group(1).strip(" .:").lower() if match else ""


@dataclass
class DeclarationText:
    """The columns of one declaration that the text index reads."""

    id: int
    name: str
    module: str | None
    docstring: str | None
    source_text: str | None
    informalization: str | None
    dependencies: str | None


TEXT_INDEX_FILES = (
    "meta.json",
    "declaration_ids.npy",
    "bm25_weights.npz",
    "bm25_idf.npy",
    "static.npy",
    "package_codes.npy",
    "vocabulary.json",
    "strings.json",
    *(f"tokens_{key}.npz" for key in TOKEN_SETS),
)
"""The files of a text index."""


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

    bm25_vocabulary: dict[str, int] = {}
    weights, idf = _bm25_weights(bags, bm25_vocabulary)
    del bags
    vocabulary = dict(bm25_vocabulary)
    matrices = {
        key: _set_matrix(sets, vocabulary)
        for key, sets in zip(
            TOKEN_SETS,
            (name_sets, statement_sets, informal_sets, doc_sets, title_sets),
        )
    }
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
    packages = [(row.module or "").split(".")[0] for row in rows]
    package_list = sorted(set(packages))
    package_code = {package: i for i, package in enumerate(package_list)}

    files = generations.new_generation(output)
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
    (files / "meta.json").write_text(
        json.dumps(
            {
                "format": FORMAT_VERSION,
                "declarations": len(rows),
                "bm25_terms": len(bm25_vocabulary),
                "vocabulary": len(vocabulary),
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
        )
    )
    generations.publish(output, files, legacy=TEXT_INDEX_FILES)
    logger.info(
        "Built the text index for %d declarations in %.0f s",
        len(rows),
        time.time() - started,
    )


class TextIndex:
    """The text index loaded from its directory."""

    def __init__(self, directory: Path):
        """Load every file of the text index.

        Args:
            directory: The directory written by build_text_index.

        Raises:
            FileNotFoundError: If the directory or a file is missing.
            ValueError: If the index has an unknown format.
        """
        self.directory = directory
        generations.load(directory, self._load)

    def _load(self, directory: Path) -> None:
        """Read every file of one generation."""
        started = time.time()
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"Text index at {self.directory} has format {meta.get('format')}; "
                f"this version of lean-explore reads format {FORMAT_VERSION}."
            )
        self.fingerprint: str | None = meta.get("declarations_fingerprint")
        self.declaration_ids = np.load(directory / "declaration_ids.npy")
        self.position_of_id = {
            int(declaration_id): position
            for position, declaration_id in enumerate(self.declaration_ids)
        }
        self.bm25_weights = sparse.load_npz(directory / "bm25_weights.npz").tocsr()
        self.bm25_terms = int(meta["bm25_terms"])
        idf = np.load(directory / "bm25_idf.npy")
        tokens_by_column = json.loads((directory / "vocabulary.json").read_text())
        self.vocabulary = {
            token: column for column, token in enumerate(tokens_by_column)
        }
        # idf of every vocabulary token; tokens outside the BM25 vocabulary have 0.
        self.idf = np.zeros(len(tokens_by_column), dtype=np.float64)
        self.idf[: len(idf)] = idf
        self.token_sets = {
            key: sparse.load_npz(directory / f"tokens_{key}.npz").tocsr()
            for key in TOKEN_SETS
        }
        self.set_sizes = {
            key: np.diff(matrix.indptr) for key, matrix in self.token_sets.items()
        }
        self.static = np.load(directory / "static.npy")
        self.package_codes = np.load(directory / "package_codes.npy")
        self.packages: list[str] = meta["packages"]
        strings = json.loads((directory / "strings.json").read_text())
        self.names: list[str] = strings["names"]
        self.titles: list[str] = strings["titles"]
        logger.info(
            "Loaded the text index (%d declarations) in %.1f s",
            len(self.names),
            time.time() - started,
        )

    def __len__(self) -> int:
        """Number of declarations."""
        return len(self.names)

    def columns(self, words: Iterable[str]) -> np.ndarray:
        """Vocabulary columns of the words that are in the vocabulary, sorted."""
        return np.array(
            sorted({self.vocabulary[w] for w in words if w in self.vocabulary}),
            dtype=np.int64,
        )

    def idf_of(self, word: str) -> float:
        """BM25 idf of a word, or 0 when no declaration text contains it."""
        column = self.vocabulary.get(word)
        return float(self.idf[column]) if column is not None else 0.0

    def bm25(self, words: Iterable[str], depth: int) -> tuple[np.ndarray, np.ndarray]:
        """The best ``depth`` declarations by BM25 of these query words.

        Args:
            words: The query's words (a set; repeats do not count twice).
            depth: Number of declarations to return at most.

        Returns:
            (positions, scores), best first, only positive scores.
        """
        # The BM25 terms are the vocabulary's first columns.
        rows = sorted(
            {
                column
                for column in (self.vocabulary.get(w) for w in words)
                if column is not None and column < self.bm25_terms
            }
        )
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        scores = np.asarray(self.bm25_weights[rows].sum(axis=0)).ravel()
        if depth < len(scores):
            best = np.argpartition(-scores, depth)[:depth]
        else:
            best = np.arange(len(scores))
        best = best[np.argsort(-scores[best], kind="stable")]
        best = best[scores[best] > 0]
        return best.astype(np.int64), scores[best]

    def overlap(
        self, key: str, positions: np.ndarray, columns: np.ndarray, weights=None
    ) -> np.ndarray:
        """For each declaration, how many of the columns its token set holds.

        Args:
            key: One of TOKEN_SETS.
            positions: Declaration positions.
            columns: Sorted vocabulary columns of the query words.
            weights: Optional weight per vocabulary column; sums the weights of
                the shared words instead of counting them.

        Returns:
            One float64 value per position.
        """
        result = np.zeros(len(positions), dtype=np.float64)
        if len(positions) == 0 or len(columns) == 0:
            return result
        matrix = self.token_sets[key]
        starts = matrix.indptr[positions]
        ends = matrix.indptr[positions + 1]
        lengths = ends - starts
        if lengths.sum() == 0:
            return result
        gathered = np.concatenate([matrix.indices[s:e] for s, e in zip(starts, ends)])
        hit = np.isin(gathered, columns)
        values = (
            hit.astype(np.float64)
            if weights is None
            else np.where(hit, weights[gathered], 0.0)
        )
        owner = np.repeat(np.arange(len(positions)), lengths)
        np.add.at(result, owner, values)
        return result
