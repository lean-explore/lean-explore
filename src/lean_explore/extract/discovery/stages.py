"""Run the sources and classification stages.

Listing and probing live in their own modules. This module parses candidates in
parallel and classifies them. Both stages save every result as soon as it is
ready, record a failure against the one repository it concerns and carry on,
and stop early only when failures follow one another without a success.
"""

import asyncio
import hashlib
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from lean_explore.extract.discovery.classify import (
    AnswerError,
    ChatClient,
    build_messages,
    classify_messages,
    describe_repository,
    fingerprint,
)
from lean_explore.extract.discovery.funnel import Candidate, is_current_summary
from lean_explore.extract.discovery.git_runner import GitRunner
from lean_explore.extract.discovery.registry import package_name
from lean_explore.extract.discovery.retries import (
    SYSTEMIC_FAILURE_STREAK,
    FailureLog,
    StageOutcome,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SourceFailure, inspect_repository
from lean_explore.extract.discovery.store import DiscoveryStore
from lean_explore.extract.discovery.text_files import write_text_atomic

logger = logging.getLogger(__name__)


def _inspect_candidate(
    candidate: Candidate,
    log: FailureLog,
    work_directory: Path,
    settings: DiscoverySettings,
    options: dict[str, Any],
) -> dict[str, Any] | SourceFailure | None:
    """Parse one candidate; return its summary, its failure or None if stopped."""
    if log.aborted:
        return None
    try:
        return inspect_repository(
            candidate.record["clone_url"],
            candidate.probe["commit"],
            work_directory / package_name(candidate.record["full_name"]),
            settings,
            **options,
        )
    except SourceFailure as failure:
        return failure
    except Exception as error:  # noqa: BLE001 - one repository must not end the stage
        logger.warning("Parsing %s raised %r", candidate.record["key"], error)
        return SourceFailure("inspect-error", repr(error))


def _unparsed_candidates(
    store: DiscoveryStore, log: FailureLog, candidates: list[Candidate]
) -> list[Candidate]:
    """Select the candidates whose current commit is due to be parsed.

    A candidate is due when its probe names a commit, the cache holds no
    current summary of that commit and the failure log allows an attempt.
    """
    cached = store.stage("sources")
    return [
        candidate
        for candidate in candidates
        if candidate.probe.get("commit")
        and not is_current_summary(
            cached.get(candidate.record["key"]), candidate.probe["commit"]
        )
        and log.may_attempt(candidate.record["key"], candidate.probe["commit"])
    ]


def run_sources(
    store: DiscoveryStore,
    candidates: list[Candidate],
    settings: DiscoverySettings,
    work_directory: Path,
    jobs: int = 4,
    keep: bool = False,
    runner: GitRunner | None = None,
    worker_command: list[str] | None = None,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Parse the candidates whose current commit has not been parsed yet.

    A commit whose fetch, read or parse failed is tried again after a backoff,
    up to ``max_attempts`` times.

    Args:
        store: Discovery cache; each summary is saved as soon as it is ready.
        candidates: Candidates that passed the probe filters.
        settings: Discovery settings.
        work_directory: Directory for the temporary clones.
        jobs: Number of repositories fetched and parsed at once.
        keep: Keep the clones instead of deleting them.
        runner: Hardened git runner, for tests.
        worker_command: Command that starts the parse worker, for tests.
        abort_after: Failures in a row that stop the stage.
        now: Time of the run; defaults to the current time.

    Returns:
        How many repositories were parsed and how many of them failed.
    """
    now = now or datetime.now(timezone.utc)
    log = FailureLog(store, "sources", settings, now, abort_after)
    pending = _unparsed_candidates(store, log, candidates)
    logger.info("Parsing %d of %d candidates", len(pending), len(candidates))
    options = {"keep": keep, "runner": runner, "worker_command": worker_command}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(
                _inspect_candidate, candidate, log, work_directory, settings, options
            ): candidate
            for candidate in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            candidate = futures.pop(future)
            _save_summary(store, log, candidate, future.result())
            if done % 100 == 0:
                elapsed = time.monotonic() - started
                logger.info("Parsed %d of %d in %.0f s", done, len(pending), elapsed)
    return log.close()


def _save_summary(
    store: DiscoveryStore,
    log: FailureLog,
    candidate: Candidate,
    result: dict[str, Any] | SourceFailure | None,
) -> None:
    """Store a summary, or count the failure of one candidate."""
    key, commit = candidate.record["key"], candidate.probe["commit"]
    if isinstance(result, SourceFailure):
        logger.debug("Sources failed for %s: %s", key, result)
        log.failed([(key, commit)], result.reason, str(result))
    elif result is not None:
        store.save_stage("sources", key, commit, result)
        log.succeeded()


@dataclass(frozen=True)
class Prompt:
    """The classification prompt of one candidate.

    Attributes:
        key: Lowercase ``owner/name`` of the repository.
        stable: Repository data that enters the fingerprint.
        volatile: Repository data that changes without a push, such as stars.
        fingerprint: Hash of the instructions, the model, the commit and the
            stable data.
        revision: Commit the data was read from.
    """

    key: str
    stable: str
    volatile: str
    fingerprint: str
    revision: str | None


def build_prompts(
    candidates: list[Candidate], settings: DiscoverySettings, today: date
) -> list[Prompt]:
    """Build the classification prompt of every candidate."""
    prompts = []
    for candidate in candidates:
        stable, volatile = describe_repository(
            candidate.record, candidate.probe, candidate.sources, settings, today
        )
        revision = candidate.sources.get("revision")
        prompts.append(
            Prompt(
                candidate.record["key"],
                stable,
                volatile,
                fingerprint(stable, settings.model, revision),
                revision,
            )
        )
    return prompts


def write_prompt_sample(prompts: list[Prompt], directory: Path, count: int) -> Path:
    """Save the full messages of a seeded random sample of prompts.

    Returns:
        The JSON Lines file, one request per line.
    """
    sample = random.Random(0).sample(prompts, min(count, len(prompts)))
    lines = [
        json.dumps(
            {
                "repository": prompt.key,
                "fingerprint": prompt.fingerprint,
                "messages": build_messages(prompt.stable, prompt.volatile),
            },
            ensure_ascii=False,
        )
        for prompt in sorted(sample, key=lambda item: item.key)
    ]
    path = directory / "prompts.jsonl"
    write_text_atomic(path, "".join(f"{line}\n" for line in lines))
    return path


def refresh_delay_days(key: str, settings: DiscoverySettings) -> int:
    """Return the age in days at which a repository's verdict is refreshed.

    The age is ``reclassify_after_days`` plus a number of days derived from
    the repository's name, so the verdicts of one crawl do not all come due on
    the same day.
    """
    spread = max(settings.reclassify_spread_days, 0)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    jitter = int.from_bytes(digest[:4], "big") % (spread + 1)
    return settings.reclassify_after_days + jitter


def is_current(
    cached: tuple[str | None, dict[str, Any]] | None,
    prompt: Prompt,
    settings: DiscoverySettings,
    now: datetime,
) -> bool:
    """Tell whether a cached verdict needs no new request yet."""
    if cached is None or cached[0] != prompt.fingerprint:
        return False
    classified_at = datetime.fromisoformat(cached[1]["classified_at"])
    return (now - classified_at).days < refresh_delay_days(prompt.key, settings)


async def _classify_one(
    store: DiscoveryStore,
    log: FailureLog,
    prompt: Prompt,
    model: str,
    client: ChatClient,
) -> None:
    """Ask for one verdict and save it, or count the failure of this prompt."""
    if log.aborted:
        return
    messages = build_messages(prompt.stable, prompt.volatile)
    repository: list[tuple[str, str | None]] = [(prompt.key, prompt.fingerprint)]
    try:
        verdict, usage = await classify_messages(client, model, messages)
    except AnswerError as error:
        logger.warning("No valid answer for %s: %s", prompt.key, error)
        log.failed(repository, "answer-invalid", str(error), systemic=False)
        return
    except Exception as error:  # noqa: BLE001 - one prompt must not end the stage
        logger.warning("Request for %s failed: %r", prompt.key, error)
        log.failed(repository, "request-failed", repr(error))
        return
    record = {
        **asdict(verdict),
        **usage,
        "revision": prompt.revision,
        "model": model,
        "classified_at": log.now.isoformat(),
    }
    store.save_stage("classifications", prompt.key, prompt.fingerprint, record)
    log.succeeded()


async def classify_prompts(
    store: DiscoveryStore,
    prompts: list[Prompt],
    settings: DiscoverySettings,
    client: ChatClient,
    concurrency: int = 8,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Classify the prompts that have no current verdict and save the verdicts.

    Each verdict is saved when it arrives. A request that fails, or a model
    that keeps answering in the wrong format, is counted against that
    repository alone and tried again after a backoff, up to ``max_attempts``
    times.

    Args:
        store: Discovery cache.
        prompts: Prompts from ``build_prompts``.
        settings: Discovery settings; ``model`` must be set.
        client: Chat client, such as ``OpenRouterClient``.
        concurrency: Requests in flight at once.
        abort_after: Failed requests in a row that stop the stage.
        now: Time of the run; defaults to the current time.

    Returns:
        How many requests were made and how many of them failed.

    Raises:
        ValueError: If no model is configured.
    """
    if not settings.model:
        raise ValueError("Set the classification model in the settings file")
    model: str = settings.model
    now = now or datetime.now(timezone.utc)
    log = FailureLog(store, "classifications", settings, now, abort_after)
    cached = store.stage("classifications")
    pending = [
        prompt
        for prompt in prompts
        if not is_current(cached.get(prompt.key), prompt, settings, now)
        and log.may_attempt(prompt.key, prompt.fingerprint)
    ]
    logger.info("Classifying %d of %d candidates", len(pending), len(prompts))
    semaphore = asyncio.Semaphore(concurrency)

    async def limited(prompt: Prompt) -> None:
        async with semaphore:
            await _classify_one(store, log, prompt, model, client)

    await asyncio.gather(*(limited(prompt) for prompt in pending))
    return log.close()
