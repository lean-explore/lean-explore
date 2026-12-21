"""Write selected repositories as registry entries and as a summary table.

The registry is the document the index build reads, ``{"version": 1,
"packages": [...]}``. ``name``, ``repo``, ``ref`` and ``licence`` are always
set. ``ref`` is the commit that was parsed; for an entry with a verdict it is
the commit the verdict was given for, because a verdict is only used while its
fingerprint, which covers the commit, matches the candidate. Discovered
packages are never ``trusted``, and every entry carries ``max_declarations``,
the most declarations the index build may take from it. Fields the index build
does not read, such as ``exclude`` and the verdict, are kept for review.

Every text that comes from the repository is validated here, whatever an
earlier stage stored.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypedDict, cast

from typing_extensions import NotRequired

from lean_explore.extract.discovery import json_values
from lean_explore.extract.discovery.candidates import Candidate, package_name
from lean_explore.extract.discovery.classify import Classification
from lean_explore.extract.discovery.records import TreeSummary
from lean_explore.extract.discovery.sanitise import (
    clean_clone_url,
    clean_commit,
    clean_licence,
    clean_line,
    clean_revision,
    clean_source_entry,
    clean_toolchain,
)
from lean_explore.extract.discovery.selection import licence_family
from lean_explore.extract.discovery.sources import VENDORED_DIRECTORIES
from lean_explore.extract.discovery.storage import write_text_atomic

REGISTRY_FORMAT_VERSION = 1
MAX_INCLUDE_GLOBS = 64
"""Most include globs the index build accepts for one package."""

EVERY_LEAN_FILE = "**/*.lean"


class RegistryEntry(TypedDict):
    """One package of the registry, with the fields in the order written."""

    name: str
    repo: str | None
    ref: str | None
    branch: str | None
    licence: str | None
    licence_family: str
    toolchain: str | None
    mathlib: str | None
    stars: int
    archived: bool
    trusted: bool
    include: list[str]
    exclude: list[str]
    declarations: int
    authored_declarations: int
    max_declarations: int
    classified: bool
    category: str | None
    area: str | None
    score: int | None
    reason: str | None


class PublishedEntry(TypedDict):
    """One package of a registry that was read back.

    Only the fields that discovery uses are declared and checked. An entry
    that is carried over keeps all it holds, whichever version wrote it.
    """

    name: str
    max_declarations: NotRequired[int]


def source_globs(tree: TreeSummary) -> tuple[list[str], list[str]]:
    """Derive include and exclude globs from the top-level source entries.

    Every top-level file and directory that holds Lean sources is included
    and the vendored directories are excluded. A directory is never excluded
    for sharing its name with a registered package: a repository is either a
    copy of that package, and rejected as a whole, or the directory is its own.
    An entry whose name holds anything but letters, digits, ``_``, ``.``, ``+``
    and ``-``, or begins with ``-``, is left out, since the name would be read
    as part of a glob or refused. A repository with more entries than a
    package may list globs, or with none that can be named, is included as a
    whole.

    Returns:
        The include globs and the exclude globs.
    """
    include = []
    for name in tree.top_level_sources:
        entry = clean_source_entry(name)
        if entry is None:
            continue
        if entry.endswith(".lean"):
            include.append(entry)
        else:
            include.append(f"{entry}/**/*.lean")
    exclude = [
        f"{directory}/**"
        for directory in tree.vendored_directories
        if directory in VENDORED_DIRECTORIES
    ]
    if not 0 < len(include) <= MAX_INCLUDE_GLOBS:
        include = [EVERY_LEAN_FILE]
    return sorted(include), sorted(exclude)


def registry_entry(
    candidate: Candidate, verdict: Classification | None, declaration_cap: int
) -> RegistryEntry:
    """Build the registry entry of one repository.

    Args:
        candidate: The repository with the records of every stage.
        verdict: Stored classification of this commit, or None when there is
            no current one.
        declaration_cap: Most declarations the index build may take.

    Returns:
        The entry; classification fields are None when there is no verdict.
    """
    repository, probe = candidate.repository, candidate.probe
    declarations = candidate.sources.declarations
    include, exclude = source_globs(candidate.sources.tree)
    licence = clean_licence(repository.licence)
    return {
        "name": package_name(repository.full_name),
        "repo": clean_clone_url(repository.clone_url),
        "ref": clean_commit(candidate.sources.revision),
        "branch": clean_revision(probe.branch),
        "licence": licence,
        "licence_family": licence_family(licence),
        "toolchain": clean_toolchain(probe.toolchain),
        "mathlib": probe.mathlib.revision if probe.mathlib else None,
        "stars": repository.stars,
        "archived": repository.archived,
        "trusted": False,
        "include": include,
        "exclude": exclude,
        "declarations": declarations.indexed,
        "authored_declarations": declarations.authored,
        "max_declarations": declaration_cap,
        "classified": verdict is not None,
        "category": verdict.category if verdict else None,
        "area": verdict.area if verdict else None,
        "score": verdict.quality if verdict else None,
        "reason": (clean_line(verdict.reason, 300) or None) if verdict else None,
    }


def registry_document(entries: Iterable[RegistryEntry | PublishedEntry]) -> str:
    """Render registry entries as a registry document, sorted by name."""
    document = {
        "version": REGISTRY_FORMAT_VERSION,
        "packages": sorted(entries, key=lambda entry: entry["name"]),
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def write_registry(
    entries: Iterable[RegistryEntry | PublishedEntry], path: Path
) -> None:
    """Write registry entries as a registry document, replacing it in one step."""
    write_text_atomic(path, registry_document(entries))


def _published_entry(value: object) -> PublishedEntry:
    """Check the fields that discovery reads of an entry, and keep the others."""
    fields = json_values.fields(value)
    json_values.text(fields.get("name"))
    if not isinstance(fields.get("max_declarations", 0), int):
        raise ValueError("max_declarations is not an integer")
    return cast(PublishedEntry, fields)


def read_registry(path: Path) -> dict[str, PublishedEntry] | None:
    """Return the entries of a registry document by name, or None without one.

    Raises:
        ValueError: If the file exists but is not a registry document.
    """
    if not path.exists():
        return None
    try:
        document = json_values.fields(json.loads(path.read_text(encoding="utf-8")))
        packages = document.get("packages")
        if not isinstance(packages, list):
            raise ValueError("it has no list of packages")
        return {entry["name"]: entry for entry in map(_published_entry, packages)}
    except ValueError as error:
        raise ValueError(f"{path} is not a registry document: {error}") from error


def _cell(value: object) -> str:
    """Format a table cell, escaping pipes."""
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def summary_table(entries: Sequence[RegistryEntry], limit: int | None = None) -> str:
    """Render entries as a Markdown table, largest declaration count first."""
    columns = (
        "name",
        "stars",
        "declarations",
        "licence",
        "toolchain",
        "category",
        "area",
        "score",
        "reason",
    )
    ordered = sorted(entries, key=lambda entry: -entry["declarations"])[:limit]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for entry in ordered:
        toolchain = (entry["toolchain"] or "").rpartition(":")[2]
        row: dict[str, object] = {**entry, "toolchain": toolchain}
        lines.append("| " + " | ".join(_cell(row[column]) for column in columns) + " |")
    return "\n".join(lines) + "\n"
