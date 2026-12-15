"""Read each repository's Lake files and README through batched GraphQL queries.

One query reads, for up to ``BATCH_SIZE`` repositories, the root directory
listing, ``lean-toolchain``, ``lake-manifest.json``, both lakefiles and
``README.md`` at the head of the default branch. A README with another name is
read in a second query. A probe is current while the repository's push date is
unchanged, so a rerun only probes repositories pushed since.
"""

import json
import logging
import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from lean_explore.extract.discovery.github_client import GithubClient, GithubError
from lean_explore.extract.discovery.store import DiscoveryStore

logger = logging.getLogger(__name__)

BATCH_SIZE = 25
README_STORED_CHARACTERS = 4000
_README_NAMES = ("readme.md", "readme", "readme.rst", "readme.org", "readme.txt")

PROBE_QUERY = """
query($ids: [ID!]!) {
  nodes(ids: $ids) {
    ... on Repository {
      nameWithOwner
      defaultBranchRef { name target { oid } }
      root: object(expression: "HEAD:") { ... on Tree { entries { name type } } }
      toolchain: object(expression: "HEAD:lean-toolchain") { ... on Blob { text } }
      manifest: object(expression: "HEAD:lake-manifest.json") { ... on Blob { text } }
      lakefileToml: object(expression: "HEAD:lakefile.toml") { ... on Blob { text } }
      lakefileLean: object(expression: "HEAD:lakefile.lean") { ... on Blob { text } }
      readme: object(expression: "HEAD:README.md") { ... on Blob { text } }
    }
  }
}
"""

_LAKEFILE_LEAN_GIT = re.compile(
    r'require\s+"?mathlib"?\s+from\s+git\s+"[^"]+"(?:\s*@\s*"([^"]+)")?'
)
_LAKEFILE_LEAN_RESERVOIR = re.compile(
    r'require\s+"leanprover-community"\s*/\s*"mathlib"'
    r'(?:\s*@\s*(?:git\s+)?"([^"]+)")?'
)
_TOML_REQUIRE = re.compile(r"\[\[require\]\](.*?)(?=\n\s*\[|\Z)", re.DOTALL)
_TOML_FIELD = re.compile(r'^\s*(\w+)\s*=\s*"([^"]*)"', re.MULTILINE)
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_EMPTY_LINK = re.compile(r"\[\s*\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]+>")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def _text(node: dict[str, Any], field: str) -> str | None:
    """Return the text of a blob field, or None when the file is missing."""
    value = node.get(field)
    return value.get("text") if isinstance(value, dict) else None


def mathlib_from_manifest(manifest_text: str | None) -> dict[str, str] | None:
    """Find the Mathlib dependency in a ``lake-manifest.json``.

    Both manifest layouts are read: entries with the fields at the top level
    and older entries that nest them under ``git``.

    Returns:
        ``rev`` and ``input_rev`` of Mathlib, or None if it is not a dependency.
    """
    try:
        manifest = json.loads(manifest_text or "")
    except json.JSONDecodeError:
        return None
    packages = manifest.get("packages") if isinstance(manifest, dict) else None
    for entry in packages or []:
        package = entry.get("git", entry) if isinstance(entry, dict) else {}
        if str(package.get("name", "")).lower() == "mathlib":
            return {
                "rev": str(package.get("rev") or ""),
                "input_rev": str(package.get("inputRev") or ""),
            }
    return None


def mathlib_from_lakefile(lean_text: str | None, toml_text: str | None) -> str | None:
    """Return the Mathlib revision a lakefile requires, or "" if it names none.

    Returns:
        The written revision, an empty string when Mathlib is required without
        one, or None when the lakefiles do not require Mathlib.
    """
    for pattern in (_LAKEFILE_LEAN_GIT, _LAKEFILE_LEAN_RESERVOIR):
        match = pattern.search(lean_text or "")
        if match:
            return match.group(1) or ""
    for block in _TOML_REQUIRE.findall(toml_text or ""):
        values = dict(_TOML_FIELD.findall(block))
        if values.get("name", "").lower() == "mathlib":
            return values.get("rev", "")
    return None


def clean_readme(text: str | None, limit: int = README_STORED_CHARACTERS) -> str:
    """Strip images, badges and HTML from a README and truncate it."""
    if not text:
        return ""
    text = _MARKDOWN_IMAGE.sub("", text)
    text = _EMPTY_LINK.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text[:limit]


def normalise_probe(node: dict[str, Any], pushed_at: str | None) -> dict[str, Any]:
    """Turn one GraphQL repository node into a probe record."""
    branch = node.get("defaultBranchRef") or {}
    root = node.get("root") or {}
    entries = [entry["name"] for entry in root.get("entries") or []]
    manifest_text = _text(node, "manifest")
    mathlib = mathlib_from_manifest(manifest_text)
    lakefile_mathlib = mathlib_from_lakefile(
        _text(node, "lakefileLean"), _text(node, "lakefileToml")
    )
    if mathlib is None and lakefile_mathlib is not None:
        mathlib = {"rev": "", "input_rev": lakefile_mathlib}
    readme = _text(node, "readme")
    return {
        "pushed_at": pushed_at,
        "commit": (branch.get("target") or {}).get("oid"),
        "branch": branch.get("name"),
        "root_entries": entries,
        "toolchain": (_text(node, "toolchain") or "").strip() or None,
        "has_manifest": manifest_text is not None,
        "has_lakefile": bool({"lakefile.lean", "lakefile.toml"} & set(entries)),
        "has_leanpkg": "leanpkg.toml" in entries,
        "mathlib": mathlib,
        "readme_name": "README.md" if readme is not None else _readme_name(entries),
        "readme": clean_readme(readme),
        "probed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _readme_name(entries: Iterable[str]) -> str | None:
    """Pick the README file of a root listing, if there is one."""
    by_lower = {entry.lower(): entry for entry in entries}
    for candidate in _README_NAMES:
        if candidate in by_lower:
            return by_lower[candidate]
    return None


def _readme_query(names: list[str]) -> str:
    """Build a query that reads one named README per repository node."""
    fields = [
        f"r{index}: node(id: $id{index}) {{ ... on Repository {{ "
        f"object(expression: {json.dumps('HEAD:' + name)}) "
        "{ ... on Blob { text } } } }"
        for index, name in enumerate(names)
    ]
    parameters = ", ".join(f"$id{index}: ID!" for index in range(len(names)))
    return f"query({parameters}) {{ {' '.join(fields)} }}"


def _fetch_batch(
    client: GithubClient, records: list[dict[str, Any]]
) -> list[dict[str, Any] | None]:
    """Probe a batch, halving it when GitHub times out on its size."""
    try:
        data = client.graphql(
            PROBE_QUERY, {"ids": [record["node_id"] for record in records]}
        )
        return list(data.get("nodes") or [None] * len(records))
    except GithubError as error:
        if len(records) == 1 or error.status not in (0, 502, 504):
            logger.warning("Probe failed for %d repositories: %s", len(records), error)
            return [None] * len(records)
        middle = len(records) // 2
        return _fetch_batch(client, records[:middle]) + _fetch_batch(
            client, records[middle:]
        )


def _fetch_other_readmes(
    client: GithubClient, probes: list[dict[str, Any]], records: list[dict[str, Any]]
) -> None:
    """Fill in READMEs not named ``README.md``, in place."""
    pending = [
        (probe, record)
        for probe, record in zip(probes, records)
        if probe.get("readme_name") not in (None, "README.md")
    ]
    if not pending:
        return
    names = [probe["readme_name"] for probe, _ in pending]
    variables = {
        f"id{index}": record["node_id"] for index, (_, record) in enumerate(pending)
    }
    try:
        data = client.graphql(_readme_query(names), variables)
    except GithubError as error:
        logger.warning("README query failed: %s", error)
        return
    for index, (probe, _) in enumerate(pending):
        node = data.get(f"r{index}") or {}
        probe["readme"] = clean_readme((node.get("object") or {}).get("text"))


def _probe_batch(
    client: GithubClient, batch: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Probe one batch; a repository GitHub no longer serves is marked missing."""
    nodes = _fetch_batch(client, batch)
    probes = [
        normalise_probe(node, record["pushed_at"])
        if node
        else {"pushed_at": record["pushed_at"], "missing": True}
        for node, record in zip(nodes, batch)
    ]
    _fetch_other_readmes(client, probes, batch)
    return probes


def probe_repositories(
    client: GithubClient,
    store: DiscoveryStore,
    records: list[dict[str, Any]],
    jobs: int = 4,
) -> int:
    """Probe repositories whose cached probe is missing or older than their push.

    Args:
        client: GitHub client.
        store: Discovery cache; probes are saved as each batch completes.
        records: Listed repositories to probe if needed.
        jobs: Number of queries in flight at once.

    Returns:
        The number of repositories probed.
    """
    cached = store.stage("probes")
    stale = [
        record
        for record in records
        if record["key"] not in cached
        or cached[record["key"]][0] != record["pushed_at"]
    ]
    logger.info("Probing %d of %d repositories", len(stale), len(records))
    batches = [stale[i : i + BATCH_SIZE] for i in range(0, len(stale), BATCH_SIZE)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_probe_batch, client, batch): batch for batch in batches}
        for done, future in enumerate(as_completed(futures), start=1):
            batch = futures.pop(future)
            for probe, record in zip(future.result(), batch):
                store.save_stage("probes", record["key"], record["pushed_at"], probe)
            if done % 40 == 0:
                logger.info("Probed %d of %d batches", done, len(batches))
    return len(stale)
