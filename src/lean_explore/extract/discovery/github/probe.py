"""Read each repository's Lake files and README through batched GraphQL queries.

One query reads, for up to ``BATCH_SIZE`` repositories, the root directory
listing, ``lean-toolchain``, ``lake-manifest.json``, both lakefiles and
``README.md`` at the head of the default branch. A README with another name is
read in a second query. A probe is current while the repository's push date is
unchanged, so a rerun only probes repositories pushed since.

A repository is recorded as missing only when GitHub says, for that node, that
it was not found. A query that fails, or a node that comes back with an error
or empty for any other reason, is a failed attempt: nothing is stored for the
repository and it is probed again later.

Whatever reading the files of one repository raises is a failure of that
repository alone, and a batch that fails is halved until the repository that
causes it is alone.
"""

import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from lean_explore.extract.discovery.github.client import GithubClient, GithubError
from lean_explore.extract.discovery.github.project_files import (
    clean_readme,
    normalise_probe,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import (
    SYSTEMIC_FAILURE_STREAK,
    DiscoveryStore,
    FailureLog,
    StageOutcome,
)
from lean_explore.extract.discovery.workers import finished_work

logger = logging.getLogger(__name__)

BATCH_SIZE = 25
_SPLIT_STATUSES = (200, 500, 502, 504)
"""Statuses of an answer that one repository can cause: errors instead of data,
or a query that was too large. The batch is halved until that repository is
alone."""

_NOT_FOUND = "NOT_FOUND"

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


def _node_failures(errors: list[dict[str, Any]]) -> tuple[set[Any], set[Any]]:
    """Sort the errors of a probe query by what they say about a node.

    Returns:
        The positions in ``nodes`` that GitHub reports as not found, and those
        of which it could not read something. A field that could not be read
        is null, exactly like a file that does not exist.
    """
    missing: set[Any] = set()
    unread: set[Any] = set()
    for error in errors:
        path = error.get("path") or []
        if len(path) < 2 or path[0] != "nodes":
            continue
        not_found = error.get("type") == _NOT_FOUND and len(path) == 2
        (missing if not_found else unread).add(path[1])
    return missing, unread


def _in_halves(
    ask: Callable[[list[dict[str, Any]]], list[dict[str, Any] | GithubError]],
    items: list[dict[str, Any]],
) -> list[dict[str, Any] | GithubError]:
    """Ask about a batch, halving it while one of its repositories may be at fault.

    Args:
        ask: Sends one query and returns one result per item, in order.
        items: Items of the batch.

    Returns:
        One result per item, in order: what ``ask`` returned, or the error that
        kept the item from being read.
    """
    try:
        return ask(items)
    except GithubError as error:
        if len(items) == 1 or error.status not in _SPLIT_STATUSES:
            logger.warning("Query failed for %d repositories: %s", len(items), error)
            return [error] * len(items)
    middle = len(items) // 2
    return _in_halves(ask, items[:middle]) + _in_halves(ask, items[middle:])


def _query_nodes(
    client: GithubClient, records: list[dict[str, Any]]
) -> list[dict[str, Any] | GithubError]:
    """Read the repository nodes of a batch with one query.

    Returns:
        For each record, in order: the repository node, ``{"missing": True}``
        when GitHub reports the node as not found, or an error when it could
        not read all of it.

    Raises:
        GithubError: If the query as a whole fails.
    """
    data, errors = client.graphql(
        PROBE_QUERY, {"ids": [record["node_id"] for record in records]}
    )
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(records):
        raise GithubError(200, "the answer does not match the query")
    missing, unread = _node_failures(errors)
    results: list[dict[str, Any] | GithubError] = []
    for position, node in enumerate(nodes):
        if position in unread:
            results.append(GithubError(200, "part of the node could not be read"))
        elif isinstance(node, dict) and node:
            results.append(node)
        elif position in missing:
            results.append({"missing": True})
        else:
            results.append(GithubError(200, "empty node without a not-found error"))
    return results


def _query_readmes(
    client: GithubClient, wanted: list[dict[str, Any]]
) -> list[dict[str, Any] | GithubError]:
    """Read one named README per repository with one query.

    Args:
        client: GitHub client.
        wanted: The ``node_id`` and the README ``name`` of each repository.

    Returns:
        For each repository, in order: ``{"readme": <text>}``, or an error when
        the README could not be read.

    Raises:
        GithubError: If the query as a whole fails.
    """
    data, errors = client.graphql(
        _readme_query([item["name"] for item in wanted]),
        {f"id{index}": item["node_id"] for index, item in enumerate(wanted)},
    )
    unread = {error["path"][0] for error in errors if error.get("path")}
    results: list[dict[str, Any] | GithubError] = []
    for index in range(len(wanted)):
        node = data.get(f"r{index}")
        if f"r{index}" in unread or not isinstance(node, dict):
            results.append(GithubError(200, "the README could not be read"))
        else:
            text = (node.get("object") or {}).get("text")
            results.append({"readme": clean_readme(text)})
    return results


def _fetch_other_readmes(
    client: GithubClient,
    results: list[dict[str, Any] | Exception],
    records: list[dict[str, Any]],
) -> None:
    """Fill in READMEs not named ``README.md``, in place.

    The result of a repository whose README could not be read is replaced by
    the error, so that a probe without its README is never stored.
    """
    pending = []
    for position, (probe, record) in enumerate(zip(results, records)):
        name = probe.get("readme_name") if isinstance(probe, dict) else None
        if name not in (None, "README.md"):
            wanted = {"node_id": record["node_id"], "name": name}
            pending.append((position, probe, wanted))
    if not pending:
        return
    readmes = _in_halves(
        lambda wanted: _query_readmes(client, wanted), [item[2] for item in pending]
    )
    for (position, probe, _), readme in zip(pending, readmes):
        if isinstance(readme, GithubError):
            results[position] = readme
        elif isinstance(probe, dict):
            probe.update(readme)


def _read_node(
    node: dict[str, Any] | GithubError, record: dict[str, Any]
) -> dict[str, Any] | Exception:
    """Turn the answer about one repository into a probe record or an error."""
    if isinstance(node, GithubError):
        return node
    if node.get("missing"):
        return {"pushed_at": record["pushed_at"], "missing": True}
    try:
        return normalise_probe(node, record["pushed_at"])
    except Exception as error:  # noqa: BLE001 - it must cost this repository alone
        logger.warning("Reading the probe of %s raised %r", record["key"], error)
        return error


def _probe_batch(
    client: GithubClient, batch: list[dict[str, Any]], log: FailureLog
) -> list[dict[str, Any] | Exception]:
    """Probe one batch; each result is a probe record or an error."""
    if log.aborted:
        return []
    try:
        nodes = _in_halves(lambda records: _query_nodes(client, records), batch)
        results = [_read_node(node, record) for node, record in zip(nodes, batch)]
        _fetch_other_readmes(client, results, batch)
        return results
    except Exception as error:  # noqa: BLE001 - one batch must not end the stage
        logger.warning("Probe of %d repositories raised %r", len(batch), error)
        return [error] * len(batch)


def _save_batch(
    store: DiscoveryStore,
    log: FailureLog,
    batch: list[dict[str, Any]],
    results: list[dict[str, Any] | Exception],
) -> None:
    """Store the probes of a batch, then count the repositories that failed."""
    failed = []
    for result, record in zip(results, batch):
        if isinstance(result, Exception):
            failed.append((record, result))
        else:
            store.save_stage("probes", record["key"], record["pushed_at"], result)
            log.succeeded()
    for record, error in failed:
        external = isinstance(error, GithubError) and error.external
        detail = str(error) if isinstance(error, GithubError) else repr(error)
        log.failed(record["key"], record["pushed_at"], "probe-failed", detail, external)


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
        abort_after: Repositories that fail in a row and so stop the stage.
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
    with finished_work(
        lambda batch: _probe_batch(client, batch, log), batches, jobs
    ) as finished:
        for done, (batch, results) in enumerate(finished, start=1):
            _save_batch(store, log, batch, results)
            if done % 40 == 0:
                logger.info("Probed %d of %d batches", done, len(batches))
    return log.close()
