"""Write selected repositories as registry entries and as a summary table.

The registry is the document the index build reads, ``{"version": 1,
"packages": [...]}``. ``name``, ``repo``, ``ref`` and ``licence`` are always
set. ``ref`` is the commit that was parsed; for an entry with a verdict it is
the commit the verdict was given for, because a verdict is only used while its
fingerprint, which covers the commit, matches the candidate. Discovered
packages are never ``trusted``, and every entry carries ``max_declarations``,
the most declarations the index build may take from it. Fields the index build
does not read, such as ``exclude`` and the verdict, are kept for review.

Every value that comes from the repository is validated again here, whatever
an earlier stage stored.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from lean_explore.extract.discovery.fetch import VENDORED_DIRECTORIES
from lean_explore.extract.discovery.filters import licence_family
from lean_explore.extract.discovery.sanitise import (
    clean_clone_url,
    clean_commit,
    clean_count,
    clean_licence,
    clean_line,
    clean_revision,
    clean_source_entry,
    clean_toolchain,
)
from lean_explore.extract.discovery.text_files import write_text_atomic

REGISTRY_FORMAT_VERSION = 1
MAX_NAME_CHARACTERS = 100
_UNSAFE_NAME_CHARACTER = re.compile(r"[^a-z0-9._-]|^\.")


def package_name(full_name: str) -> str:
    """Name a package after its repository, as ``owner--repository``.

    GitHub owners cannot contain two hyphens in a row, so the first ``--``
    separates the owner from the repository. Any character GitHub does not
    allow in a name is replaced, so the name is always a safe directory name.
    A name longer than 100 characters is cut and ends with a hash.
    """
    owner, _, repository = full_name.lower().partition("/")
    name = _UNSAFE_NAME_CHARACTER.sub("-", f"{owner}--{repository}")
    if len(name) <= MAX_NAME_CHARACTERS:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{name[: MAX_NAME_CHARACTERS - 9]}-{digest}"


def source_globs(sources: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Derive include and exclude globs from the top-level source entries.

    Every top-level file and directory that holds Lean sources is included
    and the vendored directories are excluded. A directory is never excluded
    for sharing its name with a registered package: a repository is either a
    copy of that package, and rejected as a whole, or the directory is its own.
    An entry whose name holds anything but letters, digits, ``_``, ``.``, ``+``
    and ``-`` is left out, since the name would be read as part of a glob.

    Returns:
        The include globs and the exclude globs.
    """
    include, exclude = [], []
    for name in sources.get("top_level_sources") or {}:
        entry = clean_source_entry(name)
        if entry is None:
            continue
        if entry.endswith(".lean"):
            include.append(entry)
        else:
            include.append(f"{entry}/**/*.lean")
    exclude += [
        f"{directory}/**"
        for directory in sources.get("vendored_directories") or []
        if directory in VENDORED_DIRECTORIES
    ]
    return sorted(include), sorted(exclude)


def registry_entry(
    record: dict[str, Any],
    probe: dict[str, Any],
    sources: dict[str, Any],
    verdict: dict[str, Any] | None,
    declaration_cap: int,
) -> dict[str, Any]:
    """Build the registry entry of one repository.

    Args:
        record: Listed repository.
        probe: Probe of its Lake files.
        sources: Summary of its parsed sources.
        verdict: Stored classification of this commit, or None when there is
            no current one.
        declaration_cap: Most declarations the index build may take.

    Returns:
        The entry; classification fields are None when there is no verdict.
    """
    include, exclude = source_globs(sources)
    pinned = probe.get("mathlib")
    mathlib: dict[str, Any] = pinned if isinstance(pinned, dict) else {}
    verdict = verdict or {}
    return {
        "name": package_name(record["full_name"]),
        "repo": clean_clone_url(record.get("clone_url")),
        "ref": clean_commit(sources.get("revision")),
        "branch": clean_revision(probe.get("branch")),
        "licence": clean_licence(record.get("licence")),
        "licence_family": licence_family(clean_licence(record.get("licence"))),
        "toolchain": clean_toolchain(probe.get("toolchain")),
        "mathlib": clean_revision(mathlib.get("input_rev"))
        or clean_revision(mathlib.get("rev")),
        "stars": clean_count(record.get("stars")),
        "archived": bool(record.get("archived", False)),
        "trusted": False,
        "include": include,
        "exclude": exclude,
        "declarations": clean_count(sources.get("indexed_declarations")),
        "authored_declarations": clean_count(sources.get("declarations")),
        "max_declarations": declaration_cap,
        "classified": bool(verdict),
        "category": verdict.get("category"),
        "area": verdict.get("area"),
        "score": verdict.get("quality"),
        "reason": clean_line(verdict.get("reason"), 300) or None,
    }


def registry_document(entries: list[dict[str, Any]]) -> str:
    """Render registry entries as a registry document, sorted by name."""
    document = {
        "version": REGISTRY_FORMAT_VERSION,
        "packages": sorted(entries, key=lambda entry: entry["name"]),
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def write_registry(entries: list[dict[str, Any]], path: Path) -> None:
    """Write registry entries as a registry document, replacing it in one step."""
    write_text_atomic(path, registry_document(entries))


def read_registry_names(path: Path) -> set[str] | None:
    """Return the package names of a registry document, or None without one.

    Raises:
        ValueError: If the file exists but is not a registry document.
    """
    if not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return {entry["name"] for entry in document["packages"]}
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a registry document: {error}") from error


def _cell(value: Any) -> str:
    """Format a table cell, escaping pipes."""
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def summary_table(entries: list[dict[str, Any]], limit: int | None = None) -> str:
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
        row = dict(entry, toolchain=(entry.get("toolchain") or "").rpartition(":")[2])
        lines.append("| " + " | ".join(_cell(row[column]) for column in columns) + " |")
    return "\n".join(lines) + "\n"
