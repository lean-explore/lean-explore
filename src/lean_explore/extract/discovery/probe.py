"""Read each repository's Lake files and README through batched GraphQL queries.

One query reads, for up to ``BATCH_SIZE`` repositories, the root directory
listing, ``lean-toolchain``, ``lake-manifest.json``, both lakefiles and
``README.md`` at the head of the default branch. A README with another name is
read in a second query. A probe is current while the repository's push date is
unchanged, so a rerun only probes repositories pushed since.

A repository is recorded as missing only when GitHub says, for that node, that
it was not found. A query that fails, or a node that comes back empty for any
other reason, is a failed attempt: nothing is stored for the repository and it
is probed again later.
"""

import json
import logging
import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

from lean_explore.extract.discovery.github_client import (
    NO_RESPONSE,
    GithubClient,
    GithubError,
)
from lean_explore.extract.discovery.retries import (
    SYSTEMIC_FAILURE_STREAK,
    FailureLog,
    StageOutcome,
)
from lean_explore.extract.discovery.sanitise import (
    clean_commit,
    clean_revision,
    clean_toolchain,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.store import DiscoveryStore

logger = logging.getLogger(__name__)

BATCH_SIZE = 25
README_STORED_CHARACTERS = 4000
_SPLIT_STATUSES = (502, 504)
"""Statuses GitHub answers when a query is too large; the batch is halved."""

_NOT_FOUND = "NOT_FOUND"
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
                "rev": clean_revision(package.get("rev")) or "",
                "input_rev": clean_revision(package.get("inputRev")) or "",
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
            return clean_revision(match.group(1)) or ""
    for block in _TOML_REQUIRE.findall(toml_text or ""):
        values = dict(_TOML_FIELD.findall(block))
        if values.get("name", "").lower() == "mathlib":
            return clean_revision(values.get("rev")) or ""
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
    """Turn one GraphQL repository node into a probe record.

    The toolchain, the commit, the branch and the Mathlib revisions are kept
    only when they have the expected form; the raw toolchain text is never
    stored.
    """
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
    toolchain_text = (_text(node, "toolchain") or "").strip()
    return {
        "pushed_at": pushed_at,
        "commit": clean_commit((branch.get("target") or {}).get("oid")),
        "branch": clean_revision(branch.get("name")),
        "root_entries": entries,
        "toolchain": clean_toolchain(toolchain_text),
        "has_toolchain_file": bool(toolchain_text),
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


def _missing_positions(errors: list[dict[str, Any]]) -> set[int]:
    """Return the positions in ``nodes`` that GitHub reports as not found."""
    positions = set()
    for error in errors:
        path = error.get("path") or []
        if error.get("type") == _NOT_FOUND and len(path) == 2 and path[0] == "nodes":
            positions.add(path[1])
    return positions


def _fetch_batch(
    client: GithubClient, records: list[dict[str, Any]]
) -> list[dict[str, Any] | GithubError]:
    """Probe a batch, halving it when GitHub times out on its size.

    Returns:
        For each record, in order: the repository node, ``{"missing": True}``
        when GitHub reports the node as not found, or the error that kept the
        repository from being read.
    """
    try:
        data, errors = client.graphql_with_errors(
            PROBE_QUERY, {"ids": [record["node_id"] for record in records]}
        )
    except GithubError as error:
        if len(records) == 1 or error.status not in _SPLIT_STATUSES:
            logger.warning("Probe failed for %d repositories: %s", len(records), error)
            return [error] * len(records)
        middle = len(records) // 2
        return _fetch_batch(client, records[:middle]) + _fetch_batch(
            client, records[middle:]
        )
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(records):
        return [GithubError(200, "the answer does not match the query")] * len(records)
    missing = _missing_positions(errors)
    return [
        node
        if isinstance(node, dict) and node
        else {"missing": True}
        if position in missing
        else GithubError(200, "empty node without a not-found error")
        for position, node in enumerate(nodes)
    ]


def _fetch_other_readmes(
    client: GithubClient,
    results: list[dict[str, Any] | GithubError],
    records: list[dict[str, Any]],
) -> None:
    """Fill in READMEs not named ``README.md``, in place.

    The result of a repository whose README could not be read is replaced by
    the error, so that a probe without its README is never stored.
    """
    pending = [
        (position, result, record)
        for position, (result, record) in enumerate(zip(results, records))
        if isinstance(result, dict)
        and result.get("readme_name") not in (None, "README.md")
    ]
    if not pending:
        return
    names = [probe["readme_name"] for _, probe, _ in pending]
    variables = {
        f"id{index}": record["node_id"] for index, (_, _, record) in enumerate(pending)
    }
    try:
        data = client.graphql(_readme_query(names), variables)
    except GithubError as error:
        logger.warning("README query failed: %s", error)
        for position, _, _ in pending:
            results[position] = error
        return
    for index, (position, probe, _) in enumerate(pending):
        node = data.get(f"r{index}")
        if not isinstance(node, dict):
            results[position] = GithubError(200, "the README query left out the node")
            continue
        probe["readme"] = clean_readme((node.get("object") or {}).get("text"))


def _probe_batch(
    client: GithubClient, batch: list[dict[str, Any]], log: FailureLog
) -> list[dict[str, Any] | GithubError]:
    """Probe one batch; each result is a probe record or an error."""
    if log.aborted:
        return []
    results: list[dict[str, Any] | GithubError] = []
    for node, record in zip(_fetch_batch(client, batch), batch):
        if isinstance(node, GithubError):
            results.append(node)
        elif node.get("missing"):
            results.append({"pushed_at": record["pushed_at"], "missing": True})
        else:
            results.append(normalise_probe(node, record["pushed_at"]))
    _fetch_other_readmes(client, results, batch)
    return results


def _save_batch(
    store: DiscoveryStore,
    log: FailureLog,
    batch: list[dict[str, Any]],
    results: list[dict[str, Any] | GithubError],
) -> None:
    """Store the probes of a batch and count the repositories that failed."""
    failed = []
    for result, record in zip(results, batch):
        if isinstance(result, GithubError):
            failed.append(((record["key"], record["pushed_at"]), result))
        else:
            store.save_stage("probes", record["key"], record["pushed_at"], result)
            log.succeeded()
    if failed:
        log.failed(
            [repository for repository, _ in failed],
            "probe-failed",
            str(failed[0][1]),
        )


def probe_repositories(
    client: GithubClient,
    store: DiscoveryStore,
    records: list[dict[str, Any]],
    settings: DiscoverySettings,
    jobs: int = 4,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Probe repositories whose cached probe is missing or older than their push.

    Args:
        client: GitHub client.
        store: Discovery cache; probes are saved as each batch completes.
        records: Listed repositories to probe if needed.
        settings: Discovery settings (attempts and backoff).
        jobs: Number of queries in flight at once.
        abort_after: Failed batches in a row that stop the stage.
        now: Time of the run; defaults to the current time.

    Returns:
        How many repositories were probed and how many of them failed.
    """
    cached = store.stage("probes")
    now = now or datetime.now(timezone.utc)
    log = FailureLog(store, "probes", settings, now, abort_after)
    stale = [
        record
        for record in records
        if (
            record["key"] not in cached
            or cached[record["key"]][0] != record["pushed_at"]
        )
        and log.may_attempt(record["key"], record["pushed_at"])
    ]
    logger.info("Probing %d of %d repositories", len(stale), len(records))
    batches = [
        stale[start : start + BATCH_SIZE] for start in range(0, len(stale), BATCH_SIZE)
    ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_probe_batch, client, batch, log): batch for batch in batches
        }
        for done, future in enumerate(as_completed(futures), start=1):
            batch = futures.pop(future)
            try:
                results = future.result()
            except Exception as error:  # noqa: BLE001 - one batch must not end the stage
                logger.warning("Probe of %d repositories raised %r", len(batch), error)
                results = [GithubError(NO_RESPONSE, repr(error))] * len(batch)
            _save_batch(store, log, batch, results)
            if done % 40 == 0:
                logger.info("Probed %d of %d batches", done, len(batches))
    return log.close()
