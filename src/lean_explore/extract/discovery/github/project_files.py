"""Read the Lake files and the README that a probe returned.

The files are written by the repository's authors. Each is cut, or ignored,
past a length before it is searched, and no pattern takes more than linear
time, since a slow one would hold up every thread of the stage.
"""

import json
import re
from collections.abc import Iterable, Mapping

from lean_explore.extract.discovery import json_values
from lean_explore.extract.discovery.records import MathlibDependency, Probe
from lean_explore.extract.discovery.sanitise import (
    clean_commit,
    clean_revision,
    clean_toolchain,
)

README_STORED_CHARACTERS = 4000
MAX_README_CHARACTERS = 50_000
MAX_LAKEFILE_CHARACTERS = 100_000
MAX_MANIFEST_CHARACTERS = 1_000_000
"""Longest manifest that is read; a cut one would not be JSON any more."""

_README_NAMES = ("readme.md", "readme", "readme.rst", "readme.org", "readme.txt")
_LAKEFILE_LEAN_GIT = re.compile(
    r'require\s+"?mathlib"?\s+from\s+git\s+"[^"]+"(?:\s*@\s*"([^"]+)")?'
)
_LAKEFILE_LEAN_RESERVOIR = re.compile(
    r'require\s+"leanprover-community"\s*/\s*"mathlib"'
    r'(?:\s*@\s*(?:git\s+)?"([^"]+)")?'
)
_TOML_FIELD = re.compile(r'\s*(\w+)\s*=\s*"([^"]*)"')
# No pattern may run past another opening bracket: a text that repeats one
# would otherwise be scanned to its end from every occurrence.
_MARKDOWN_IMAGE = re.compile(r"!\[[^\[\]]*\]\([^()]*\)")
_EMPTY_LINK = re.compile(r"\[\s*\]\([^()]*\)")
_HTML_TAG = re.compile(r"<[^<>]+>")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def _text(node: Mapping[str, object], field: str) -> str | None:
    """Return the text of a blob field, or None when the file is missing."""
    blob = node.get(field)
    if not isinstance(blob, dict):
        return None
    return json_values.optional_text(blob.get("text"))


def mathlib_from_manifest(manifest_text: str | None) -> MathlibDependency | None:
    """Find the Mathlib dependency in a ``lake-manifest.json``.

    Both manifest layouts are read: entries with the fields at the top level
    and older entries that nest them under ``git``.

    Returns:
        The dependency, or None if there is none or the manifest has another
        form or is too long.
    """
    if not manifest_text or len(manifest_text) > MAX_MANIFEST_CHARACTERS:
        return None
    try:
        manifest = json.loads(manifest_text)
    # Besides malformed text: a number with too many digits, or deep nesting.
    except (ValueError, RecursionError):
        return None
    packages = manifest.get("packages") if isinstance(manifest, dict) else None
    for entry in packages if isinstance(packages, list) else []:
        package = entry.get("git", entry) if isinstance(entry, dict) else None
        if not isinstance(package, dict):
            continue
        name = package.get("name")
        if isinstance(name, str) and name.lower() == "mathlib":
            return MathlibDependency(
                rev=clean_revision(package.get("rev")) or "",
                input_rev=clean_revision(package.get("inputRev")) or "",
            )
    return None


def _toml_requirements(text: str) -> list[dict[str, str]]:
    """Return the quoted fields of every ``[[require]]`` table of a lakefile."""
    tables: list[dict[str, str]] = []
    inside = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("["):
            inside = stripped.startswith("[[require]]")
            if inside:
                tables.append({})
        elif inside and (field := _TOML_FIELD.match(line)):
            tables[-1][field.group(1)] = field.group(2)
    return tables


def mathlib_from_lakefile(lean_text: str | None, toml_text: str | None) -> str | None:
    """Return the Mathlib revision a lakefile requires, or "" if it names none.

    Returns:
        The written revision, an empty string when Mathlib is required without
        one, or None when the lakefiles do not require Mathlib.
    """
    lean_text = (lean_text or "")[:MAX_LAKEFILE_CHARACTERS]
    for pattern in (_LAKEFILE_LEAN_GIT, _LAKEFILE_LEAN_RESERVOIR):
        match = pattern.search(lean_text)
        if match:
            return clean_revision(match.group(1)) or ""
    for values in _toml_requirements((toml_text or "")[:MAX_LAKEFILE_CHARACTERS]):
        if values.get("name", "").lower() == "mathlib":
            return clean_revision(values.get("rev")) or ""
    return None


def clean_readme(text: str | None, limit: int = README_STORED_CHARACTERS) -> str:
    """Strip images, badges and HTML from a README and truncate it."""
    if not text:
        return ""
    # Half of a surrogate pair, which JSON can hold, cannot be stored.
    text = text[:MAX_README_CHARACTERS].encode("utf-8", "ignore").decode("utf-8")
    text = _MARKDOWN_IMAGE.sub("", text)
    text = _EMPTY_LINK.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text[:limit]


def normalise_probe(node: Mapping[str, object]) -> Probe:
    """Turn one GraphQL repository node into a probe.

    The toolchain, the commit, the branch and the Mathlib revisions are kept
    only when they have the expected form; the raw toolchain text is never
    stored.

    Raises:
        ValueError: If a field of the node has another type than it was asked
            for.
    """
    branch = json_values.fields(node.get("defaultBranchRef"))
    root = json_values.fields(node.get("root"))
    entries = [
        json_values.text(json_values.fields(entry).get("name"))
        for entry in json_values.items(root.get("entries"))
    ]
    mathlib = mathlib_from_manifest(_text(node, "manifest"))
    lakefile_mathlib = mathlib_from_lakefile(
        _text(node, "lakefileLean"), _text(node, "lakefileToml")
    )
    if mathlib is None and lakefile_mathlib is not None:
        mathlib = MathlibDependency(input_rev=lakefile_mathlib)
    readme = _text(node, "readme")
    toolchain = (_text(node, "toolchain") or "").strip()
    return Probe(
        commit=clean_commit(json_values.fields(branch.get("target")).get("oid")),
        branch=clean_revision(branch.get("name")),
        toolchain=clean_toolchain(toolchain),
        has_toolchain_file=bool(toolchain),
        has_lakefile=bool({"lakefile.lean", "lakefile.toml"} & set(entries)),
        has_leanpkg="leanpkg.toml" in entries,
        mathlib=mathlib,
        readme_name="README.md" if readme is not None else _readme_name(entries),
        readme=clean_readme(readme),
    )


def _readme_name(entries: Iterable[str]) -> str | None:
    """Pick the README file of a root listing, if there is one."""
    by_lower = {entry.lower(): entry for entry in entries}
    for candidate in _README_NAMES:
        if candidate in by_lower:
            return by_lower[candidate]
    return None
