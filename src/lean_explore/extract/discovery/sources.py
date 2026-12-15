"""Fetch a repository's Lean files at one commit and summarise them.

The fetch is shallow and blobless: git first downloads only the trees, the file
listing decides whether the repository is worth parsing, and a sparse checkout
then downloads the ``.lean`` files alone. Nothing from the repository is ever
run: no Lake, no build, no hooks, no submodules, no LFS filters. The files are
read by the build-free parser and the clone is deleted afterwards.
"""

import importlib
import logging
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from lean_explore.extract.discovery.filters import REGISTERED_PREFIXES
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.source.reader import is_stored

logger = logging.getLogger(__name__)

VENDORED_DIRECTORIES = (".lake", "lake-packages", "_target", ".git")
"""Directories that hold dependencies or build output, never indexed."""

SHA256_LENGTH = 64
"""Length of a commit identifier in git's SHA-256 object format."""

SUMMARY_VERSION = 2
"""Version of the source summary; summaries of other versions are recomputed."""

STATEMENT_KINDS = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "opaque",
        "axiom",
        "instance",
        "structure",
        "class",
        "class_inductive",
        "class_abbrev",
        "inductive",
        "coinductive",
        "irreducible_def",
    }
)
"""Parser kinds whose signature states something, sampled for prompts."""

_GIT_SAFETY = [
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "submodule.recurse=false",
    "-c",
    "protocol.file.allow=never",
    "-c",
    "advice.detachedHead=false",
]
_GIT_ENVIRONMENT = {"GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
_GIT_TIMEOUT_SECONDS = 600
_NUMBERED = re.compile(r"\d{2,}")
_SORRY_BODY = re.compile(r"(:=|\bby)\s*sorry\s*$")


class FetchError(RuntimeError):
    """A clone or checkout that failed."""


def _git(arguments: list[str], directory: Path) -> str:
    """Run git with hooks, submodules and LFS filters disabled."""
    try:
        result = subprocess.run(
            ["git", *_GIT_SAFETY, *arguments],
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, **_GIT_ENVIRONMENT},
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise FetchError(f"git {arguments[0]} timed out") from error
    if result.returncode != 0:
        raise FetchError(f"git {arguments[0]} failed: {result.stderr.strip()[:300]}")
    return result.stdout


def fetch_tree(clone_url: str, revision: str, directory: Path) -> list[str]:
    """Fetch the trees of one commit, without file contents.

    Args:
        clone_url: HTTPS URL of the repository.
        revision: Commit to fetch. A 64-digit identifier means a repository in
            git's SHA-256 object format.
        directory: Empty or missing directory for the clone.

    Returns:
        The path of every file in the commit.

    Raises:
        FetchError: If git fails.
    """
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    object_format = "sha256" if len(revision) == SHA256_LENGTH else "sha1"
    _git(["init", "--quiet", f"--object-format={object_format}"], directory)
    _git(["remote", "add", "origin", clone_url], directory)
    _git(
        ["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", revision],
        directory,
    )
    listing = _git(["ls-tree", "-r", "--name-only", "-z", "FETCH_HEAD"], directory)
    return [path for path in listing.split("\0") if path]


def checkout_lean_files(directory: Path) -> None:
    """Check out the ``.lean`` files of the fetched commit, outside vendored paths."""
    patterns = ["*.lean", *(f"!{name}/" for name in VENDORED_DIRECTORIES)]
    _git(["sparse-checkout", "set", "--no-cone", *patterns], directory)
    _git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], directory)


def is_vendored(path: str) -> bool:
    """Tell whether a path lies in a dependency or build directory."""
    return any(part in VENDORED_DIRECTORIES for part in PurePosixPath(path).parts)


def is_source(path: str) -> bool:
    """Tell whether a path is a Lean module: not vendored, not the lakefile."""
    return path.endswith(".lean") and path != "lakefile.lean" and not is_vendored(path)


def summarise_tree(paths: list[str]) -> dict[str, Any]:
    """Describe the Lean files of a file listing.

    Returns:
        Counts of Lean files, the top-level entries that hold them, nested
        toolchains, vendored directories, the share of files under each
        registered package's module directory and the share of numbered file
        names.
    """
    lean = [path for path in paths if is_source(path)]
    top_level = Counter(PurePosixPath(path).parts[0] for path in lean)
    registered = Counter(
        package
        for path in lean
        for package in {
            REGISTERED_PREFIXES[part]
            for part in PurePosixPath(path).parts[:-1]
            if part in REGISTERED_PREFIXES
        }
    )
    numbered = sum(1 for path in lean if _NUMBERED.search(PurePosixPath(path).stem))
    vendored = sorted(
        {part for path in paths for part in PurePosixPath(path).parts[:-1]}
        & set(VENDORED_DIRECTORIES)
    )
    return {
        "lean_files": len(lean),
        "top_level_sources": dict(top_level.most_common()),
        "nested_toolchains": [
            path for path in paths if path.endswith("/lean-toolchain")
        ][:10],
        "vendored_directories": vendored,
        "registered_shares": {
            package: round(count / len(lean), 3)
            for package, count in registered.items()
        },
        "numbered_file_share": round(numbered / len(lean), 3) if lean else 0.0,
    }


def _statement(declaration: dict[str, Any], limit: int) -> str:
    """Return a declaration's statement on one line, truncated."""
    text = " ".join((declaration.get("signature_text") or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_statement(declaration: dict[str, Any]) -> bool:
    """Tell whether a declaration is a named, top-level statement."""
    return bool(
        declaration.get("name")
        and declaration.get("parent") is None
        and declaration.get("kind") in STATEMENT_KINDS
    )


def _spread(items: list[str], count: int) -> list[str]:
    """Pick up to ``count`` items spread evenly over a list."""
    if not items:
        return []
    step = max(len(items) / count, 1.0)
    return [items[int(index * step)] for index in range(min(count, len(items)))]


def sample_statements(
    declarations: list[dict[str, Any]], count: int, limit: int
) -> list[str]:
    """Pick statements spread evenly over a repository's named declarations.

    Theorems, definitions, structures, classes, inductives and instances are
    sampled; notation, macros and elaborators are not statements.
    """
    statements = [
        _statement(item, limit) for item in declarations if _is_statement(item)
    ]
    return _spread(statements, count)


class DeclarationSummary:
    """Statistics of a repository's declarations, accumulated one at a time.

    Only counters and truncated statements are kept, so memory stays small on
    repositories with a million declarations.
    """

    def __init__(self, samples: int, sample_characters: int) -> None:
        """Start an empty summary.

        Args:
            samples: Number of statements to sample.
            sample_characters: Length limit of each sampled statement.
        """
        self.samples = samples
        self.sample_characters = sample_characters
        self.total = 0
        self.indexed = 0
        self.kinds: Counter[str] = Counter()
        self.per_file: Counter[str] = Counter()
        self.names = 0
        self.numbered = 0
        self.sorries = 0
        self.documented = 0
        self.statements: list[str] = []

    def add(self, declaration: dict[str, Any]) -> None:
        """Count one declaration as ``lean_source_parser`` reports it."""
        self.total += 1
        self.indexed += is_stored(declaration, False)
        if declaration.get("generated"):
            return
        self.kinds[declaration["kind"]] += 1
        self.per_file[declaration["file"]] += 1
        self.documented += bool(declaration.get("doc_text"))
        self.sorries += bool(_SORRY_BODY.search(declaration.get("text") or ""))
        name = declaration.get("name")
        if name:
            self.names += 1
            self.numbered += bool(_NUMBERED.search(name.rsplit(".", 1)[-1]))
        if _is_statement(declaration):
            self.statements.append(_statement(declaration, self.sample_characters))

    def result(self) -> dict[str, Any]:
        """Return the summary stored for the repository.

        Returns:
            Counts of authored and generated declarations, of the declarations
            that source extraction stores (``indexed_declarations``), of kinds,
            theorems proved by ``sorry`` and documented declarations, the share
            of numbered names and the statement sample.
        """
        authored = sum(self.kinds.values())
        return {
            "summary_version": SUMMARY_VERSION,
            "declarations": authored,
            "indexed_declarations": self.indexed,
            "generated_declarations": self.total - authored,
            "kinds": dict(self.kinds.most_common(8)),
            "theorems": self.kinds["theorem"] + self.kinds["lemma"],
            "sorries": self.sorries,
            "documented": self.documented,
            "numbered_name_share": (
                round(self.numbered / self.names, 3) if self.names else 0.0
            ),
            "max_file_declarations": max(self.per_file.values(), default=0),
            "samples": _spread(self.statements, self.samples),
        }


def summarise_declarations(
    declarations: list[dict[str, Any]], samples: int, sample_characters: int
) -> dict[str, Any]:
    """Summarise declarations as ``lean_source_parser`` reports them (``text=True``)."""
    summary = DeclarationSummary(samples, sample_characters)
    for declaration in declarations:
        summary.add(declaration)
    return summary.result()


def _load_parser() -> ModuleType:
    """Import ``lean_source_parser``, which is built separately with maturin.

    Raises:
        RuntimeError: If the module is not installed.
    """
    try:
        return importlib.import_module("lean_source_parser")
    except ImportError as error:
        raise RuntimeError(
            "Discovery needs the lean_source_parser module; build it with maturin "
            "from src/lean_explore/parser/crates/lean-source-py."
        ) from error


def _parse_chunk(
    parser: ModuleType, paths: list[Path], root: Path, summary: DeclarationSummary
) -> int:
    """Parse files together, or one by one when one of them cannot be read.

    Returns:
        The number of files that could not be read.
    """
    try:
        per_file = parser.parse_files(paths, root=root, text=True)
    except ValueError:
        per_file = []
        failures = 0
        for path in paths:
            try:
                per_file.append(parser.parse_files([path], root=root, text=True)[0])
            except ValueError:
                failures += 1
    else:
        failures = 0
    for items in per_file:
        for item in items:
            summary.add(item)
    return failures


def _chunks(paths: list[Path], max_files: int, max_bytes: int) -> Iterator[list[Path]]:
    """Group files into chunks of at most ``max_files`` files and ``max_bytes`` bytes.

    A file larger than ``max_bytes`` forms a chunk of its own.
    """
    chunk: list[Path] = []
    size = 0
    for path in paths:
        file_size = path.stat().st_size
        if chunk and (len(chunk) >= max_files or size + file_size > max_bytes):
            yield chunk
            chunk, size = [], 0
        chunk.append(path)
        size += file_size
    if chunk:
        yield chunk


def parse_lean_files(
    directory: Path,
    summary: DeclarationSummary,
    max_files: int = 100,
    max_bytes: int = 4_000_000,
) -> int:
    """Parse every checked-out ``.lean`` file into a summary, a chunk at a time.

    Parsed declarations carry their full text, so chunks are bounded in bytes as
    well as in files to keep memory small on repositories with huge files.

    Returns:
        The number of files that could not be read.
    """
    parser = _load_parser()
    paths = sorted(
        path
        for path in directory.rglob("*.lean")
        if path.is_file() and is_source(path.relative_to(directory).as_posix())
    )
    return sum(
        _parse_chunk(parser, chunk, directory, summary)
        for chunk in _chunks(paths, max_files, max_bytes)
    )


def _directory_bytes(directory: Path) -> int:
    """Return the total size of the files below a directory."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def _parse_checkout(
    directory: Path, settings: DiscoverySettings, record: dict[str, Any]
) -> None:
    """Check out and parse the Lean files, recording sizes and times."""
    started = time.monotonic()
    checkout_lean_files(directory)
    elapsed = time.monotonic() - started
    record["fetch_seconds"] = round(record["fetch_seconds"] + elapsed, 2)
    record["fetched_bytes"] = _directory_bytes(directory / ".git")
    record["checkout_bytes"] = _directory_bytes(directory) - record["fetched_bytes"]
    started = time.monotonic()
    summary = DeclarationSummary(
        settings.statement_samples, settings.statement_characters
    )
    failures = parse_lean_files(directory, summary)
    record["parse_seconds"] = round(time.monotonic() - started, 2)
    record.update(summary.result())
    record["unreadable_files"] = failures


def inspect_repository(
    clone_url: str,
    revision: str,
    directory: Path,
    settings: DiscoverySettings,
    keep: bool = False,
) -> dict[str, Any]:
    """Fetch, list and parse one repository at one commit.

    Args:
        clone_url: HTTPS URL of the repository.
        revision: Commit to inspect.
        directory: Scratch directory for the clone.
        settings: Discovery settings (file limit and prompt sample sizes).
        keep: Keep the clone instead of deleting it.

    Returns:
        The tree summary merged with the declaration summary, the bytes
        fetched and checked out and the seconds spent, or a record with
        ``error`` set when the fetch or the reading fails.
    """
    record: dict[str, Any] = {"revision": revision, "summary_version": SUMMARY_VERSION}
    started = time.monotonic()
    try:
        summary = summarise_tree(fetch_tree(clone_url, revision, directory))
        record.update(summary, fetch_seconds=round(time.monotonic() - started, 2))
        if 0 < summary["lean_files"] <= settings.max_lean_files:
            _parse_checkout(directory, settings, record)
        else:
            record.update(summarise_declarations([], 0, 0))
    except FetchError as error:
        logger.debug("Fetch failed for %s: %s", clone_url, error)
        record["error"] = "fetch-failed"
        record["detail"] = str(error)[:300]
    except (OSError, UnicodeError) as error:
        logger.warning("Could not read %s: %s", clone_url, error)
        record["error"] = "read-failed"
        record["detail"] = str(error)[:300]
    finally:
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)
    return record
