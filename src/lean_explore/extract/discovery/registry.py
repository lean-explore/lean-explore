"""Write selected repositories as registry entries and as a summary table.

The registry is the document the index build reads, ``{"version": 1,
"packages": [...]}``. ``name``, ``repo``, ``ref`` and ``licence`` are always
set; ``ref`` is the commit that was parsed and classified, so the indexer reads
exactly what was judged. Discovered packages are never ``trusted``. Fields the
index build does not read, such as ``exclude`` and the verdict, are kept for
review.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from lean_explore.extract.discovery.filters import REGISTERED_PREFIXES, licence_family
from lean_explore.extract.discovery.sources import VENDORED_DIRECTORIES

REGISTRY_FORMAT_VERSION = 1
MAX_NAME_CHARACTERS = 100


def package_name(full_name: str) -> str:
    """Name a package after its repository, as ``owner--repository``.

    GitHub owners cannot contain two hyphens in a row, so the first ``--``
    separates the owner from the repository and the name is a safe directory
    name. A name longer than 100 characters is cut and ends with a hash.
    """
    owner, _, repository = full_name.lower().partition("/")
    name = f"{owner}--{repository}"
    if len(name) <= MAX_NAME_CHARACTERS:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{name[: MAX_NAME_CHARACTERS - 9]}-{digest}"


def source_globs(sources: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Derive include and exclude globs from the top-level source entries.

    Top-level directories named after a registered package's root module
    (``Mathlib``, for example) are excluded, as are vendored directories.

    Returns:
        The include globs and the exclude globs.
    """
    include, exclude = [], []
    for entry in sources.get("top_level_sources") or {}:
        if entry in REGISTERED_PREFIXES:
            exclude.append(f"{entry}/**")
        elif entry.endswith(".lean"):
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
) -> dict[str, Any]:
    """Build the registry entry of one repository.

    Args:
        record: Listed repository.
        probe: Probe of its Lake files.
        sources: Summary of its parsed sources.
        verdict: Stored classification, or None before classification.

    Returns:
        The entry; classification fields are None when there is no verdict.
    """
    include, exclude = source_globs(sources)
    mathlib = probe.get("mathlib") or {}
    return {
        "name": package_name(record["full_name"]),
        "repo": record["clone_url"],
        "ref": sources.get("revision") or probe.get("commit"),
        "branch": probe.get("branch") or record.get("default_branch"),
        "licence": record.get("licence"),
        "licence_family": licence_family(record.get("licence")),
        "toolchain": probe.get("toolchain"),
        "mathlib": mathlib.get("input_rev") or mathlib.get("rev") or None,
        "stars": record.get("stars", 0),
        "archived": record.get("archived", False),
        "trusted": False,
        "include": include,
        "exclude": exclude,
        "decls": sources.get("indexed_declarations", 0),
        "authored_decls": sources.get("declarations", 0),
        "classified": verdict is not None,
        "category": (verdict or {}).get("category"),
        "area": (verdict or {}).get("area"),
        "score": (verdict or {}).get("quality"),
        "reason": (verdict or {}).get("reason"),
    }


def write_registry(entries: list[dict[str, Any]], path: Path) -> None:
    """Write registry entries as a registry document, sorted by name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": REGISTRY_FORMAT_VERSION,
        "packages": sorted(entries, key=lambda entry: entry["name"]),
    }
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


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
        "decls",
        "licence",
        "toolchain",
        "category",
        "area",
        "score",
        "reason",
    )
    ordered = sorted(entries, key=lambda entry: -entry["decls"])[:limit]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for entry in ordered:
        row = dict(entry, toolchain=(entry.get("toolchain") or "").rpartition(":")[2])
        lines.append("| " + " | ".join(_cell(row[column]) for column in columns) + " |")
    return "\n".join(lines) + "\n"
