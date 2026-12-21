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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TypeVar

from pydantic import TypeAdapter

from lean_explore.extract.discovery import json_values
from lean_explore.extract.discovery.github.client import (
    GithubClient,
    GithubError,
    GraphqlError,
)
from lean_explore.extract.discovery.github.project_files import (
    clean_readme,
    normalise_probe,
)
from lean_explore.extract.discovery.records import (
    MISSING_PROBE,
    ListedRepository,
    Probe,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import (
    SYSTEMIC_FAILURE_STREAK,
    DiscoveryStore,
    FailureLog,
    Stage,
    StageOutcome,
    current_record,
)
from lean_explore.extract.discovery.workers import finished_work

logger = logging.getLogger(__name__)

Item = TypeVar("Item")
Result = TypeVar("Result")

PROBES = Stage("probes", TypeAdapter(Probe))
"""Cached probes, computed from the push date of the repository."""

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


def _node_failures(errors: Sequence[GraphqlError]) -> tuple[set[object], set[object]]:
    """Sort the errors of a probe query by what they say about a node.

    Returns:
        The positions in ``nodes`` that GitHub reports as not found, and those
        of which it could not read something. A field that could not be read
        is null, exactly like a file that does not exist.
    """
    missing: set[object] = set()
    unread: set[object] = set()
    for error in errors:
        if len(error.path) < 2 or error.path[0] != "nodes":
            continue
        not_found = error.kind == _NOT_FOUND and len(error.path) == 2
        (missing if not_found else unread).add(error.path[1])
    return missing, unread


def _in_halves(
    ask: Callable[[list[Item]], list[Result | Exception]], items: list[Item]
) -> list[Result | Exception]:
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


def _read_node(node: dict[str, object], key: str) -> Probe | Exception:
    """Turn the node of one repository into its probe or an error."""
    try:
        return normalise_probe(node)
    except Exception as error:  # noqa: BLE001 - it must cost this repository alone
        logger.warning("Reading the probe of %s raised %r", key, error)
        return error


def _query_probes(
    client: GithubClient, repositories: list[ListedRepository]
) -> list[Probe | Exception]:
    """Probe a batch of repositories with one query.

    Returns:
        For each repository, in order: its probe, which says so when GitHub
        reports the node as not found, or an error when not all of it could be
        read.

    Raises:
        GithubError: If the query as a whole fails.
    """
    answer = client.graphql(
        PROBE_QUERY, {"ids": [repository.node_id for repository in repositories]}
    )
    nodes = answer.data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(repositories):
        raise GithubError(200, "the answer does not match the query")
    missing, unread = _node_failures(answer.errors)
    results: list[Probe | Exception] = []
    for position, (node, repository) in enumerate(zip(nodes, repositories)):
        if position in unread:
            results.append(GithubError(200, "part of the node could not be read"))
        elif isinstance(node, dict) and node:
            results.append(_read_node(node, repository.key))
        elif position in missing:
            results.append(MISSING_PROBE)
        else:
            results.append(GithubError(200, "empty node without a not-found error"))
    return results


@dataclass(frozen=True)
class _OtherReadme:
    """A README not named ``README.md``, to be read for the probe of a batch."""

    position: int
    probe: Probe
    node_id: str
    name: str


def _query_readmes(
    client: GithubClient, wanted: list[_OtherReadme]
) -> list[str | Exception]:
    """Read one named README per repository with one query.

    Returns:
        For each README, in order: its cleaned text, or an error when it could
        not be read.

    Raises:
        GithubError: If the query as a whole fails.
    """
    answer = client.graphql(
        _readme_query([item.name for item in wanted]),
        {f"id{index}": item.node_id for index, item in enumerate(wanted)},
    )
    unread = {error.path[0] for error in answer.errors if error.path}
    results: list[str | Exception] = []
    for index in range(len(wanted)):
        node = answer.data.get(f"r{index}")
        if f"r{index}" in unread or not isinstance(node, dict):
            results.append(GithubError(200, "the README could not be read"))
        else:
            blob = json_values.fields(node.get("object"))
            results.append(clean_readme(json_values.optional_text(blob.get("text"))))
    return results


def _fetch_other_readmes(
    client: GithubClient,
    results: list[Probe | Exception],
    repositories: list[ListedRepository],
) -> None:
    """Fill in READMEs not named ``README.md``, in place.

    The result of a repository whose README could not be read is replaced by
    the error, so that a probe without its README is never stored.
    """
    pending = [
        _OtherReadme(position, probe, repository.node_id, probe.readme_name)
        for position, (probe, repository) in enumerate(zip(results, repositories))
        if isinstance(probe, Probe) and probe.readme_name not in (None, "README.md")
    ]
    if not pending:
        return
    readmes = _in_halves(lambda wanted: _query_readmes(client, wanted), pending)
    for item, readme in zip(pending, readmes):
        results[item.position] = (
            replace(item.probe, readme=readme) if isinstance(readme, str) else readme
        )


def _probe_batch(
    client: GithubClient, batch: list[ListedRepository], log: FailureLog
) -> list[Probe | Exception]:
    """Probe one batch; each result is a probe or an error."""
    if log.aborted:
        return []
    try:
        results = _in_halves(lambda items: _query_probes(client, items), batch)
        _fetch_other_readmes(client, results, batch)
        return results
    except Exception as error:  # noqa: BLE001 - one batch must not end the stage
        logger.warning("Probe of %d repositories raised %r", len(batch), error)
        return [error] * len(batch)


def _save_batch(
    store: DiscoveryStore,
    log: FailureLog,
    batch: list[ListedRepository],
    results: list[Probe | Exception],
) -> None:
    """Store the probes of a batch, then count the repositories that failed."""
    failed = []
    for result, repository in zip(results, batch):
        if isinstance(result, Exception):
            failed.append((repository, result))
        else:
            store.save_result(PROBES, repository.key, repository.pushed_at, result)
            log.succeeded()
    for repository, error in failed:
        external = isinstance(error, GithubError) and error.external
        detail = str(error) if isinstance(error, GithubError) else repr(error)
        log.failed(
            repository.key, repository.pushed_at, "probe-failed", detail, external
        )


def probe_repositories(
    client: GithubClient,
    store: DiscoveryStore,
    repositories: list[ListedRepository],
    settings: DiscoverySettings,
    jobs: int = 4,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Probe repositories whose cached probe is missing or older than their push.

    Args:
        client: GitHub client.
        store: Discovery cache; probes are saved as each batch completes.
        repositories: Listed repositories to probe if needed.
        settings: Discovery settings (attempts and backoff).
        jobs: Number of queries in flight at once.
        abort_after: Repositories that fail in a row and so stop the stage.
        now: Time of the run; defaults to the current time.

    Returns:
        How many repositories were probed and how many of them failed.
    """
    cached = store.results(PROBES)
    now = now or datetime.now(timezone.utc)
    log = FailureLog(store, "probes", settings, now, abort_after)
    stale = [
        repository
        for repository in repositories
        if current_record(cached.get(repository.key), repository.pushed_at) is None
        and log.may_attempt(repository.key, repository.pushed_at)
    ]
    logger.info("Probing %d of %d repositories", len(stale), len(repositories))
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
