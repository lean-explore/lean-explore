"""Run the sources and classification stages and write the report.

Listing and probing live in their own modules. This module parses candidates in
parallel, classifies them (or, in a dry run, only builds and prices their
prompts) and writes the registry, the candidate list and the summary.
"""

import asyncio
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
    Verdict,
    build_messages,
    classify_messages,
    describe_repository,
    fingerprint,
    should_index,
)
from lean_explore.extract.discovery.funnel import Candidate, is_current_summary
from lean_explore.extract.discovery.registry import package_name
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import inspect_repository
from lean_explore.extract.discovery.store import DiscoveryStore

logger = logging.getLogger(__name__)


def _needs_parse(cached: tuple[str | None, dict[str, Any]] | None, commit: str) -> bool:
    """Tell whether a commit has no usable summary yet."""
    return not is_current_summary(cached, commit) or bool(
        cached and cached[1].get("error")
    )


def run_sources(
    store: DiscoveryStore,
    candidates: list[Candidate],
    settings: DiscoverySettings,
    work_directory: Path,
    jobs: int = 4,
    keep: bool = False,
) -> int:
    """Parse the candidates whose current commit has not been parsed yet.

    A commit whose fetch or reading failed is tried again on every run, since
    the failure may be temporary.

    Args:
        store: Discovery cache; each summary is saved as soon as it is ready.
        candidates: Candidates that passed the probe filters.
        settings: Discovery settings.
        work_directory: Directory for the temporary clones.
        jobs: Number of repositories fetched and parsed at once.
        keep: Keep the clones instead of deleting them.

    Returns:
        The number of repositories parsed.
    """
    cached = store.stage("sources")
    pending = [
        candidate
        for candidate in candidates
        if candidate.probe.get("commit")
        and _needs_parse(cached.get(candidate.record["key"]), candidate.probe["commit"])
    ]
    logger.info("Parsing %d of %d candidates", len(pending), len(candidates))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(
                inspect_repository,
                candidate.record["clone_url"],
                candidate.probe["commit"],
                work_directory / package_name(candidate.record["full_name"]),
                settings,
                keep,
            ): candidate
            for candidate in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            candidate = futures.pop(future)
            summary = future.result()
            store.save_stage(
                "sources", candidate.record["key"], summary["revision"], summary
            )
            if done % 100 == 0:
                elapsed = time.monotonic() - started
                logger.info("Parsed %d of %d in %.0f s", done, len(pending), elapsed)
    return len(pending)


@dataclass(frozen=True)
class Prompt:
    """The classification prompt of one candidate."""

    key: str
    stable: str
    volatile: str
    fingerprint: str


def build_prompts(
    candidates: list[Candidate], settings: DiscoverySettings, today: date
) -> list[Prompt]:
    """Build the classification prompt of every candidate."""
    prompts = []
    for candidate in candidates:
        stable, volatile = describe_repository(
            candidate.record, candidate.probe, candidate.sources, settings, today
        )
        prompts.append(
            Prompt(candidate.record["key"], stable, volatile, fingerprint(stable))
        )
    return prompts


def write_prompt_sample(prompts: list[Prompt], directory: Path, count: int) -> Path:
    """Save the full messages of a seeded random sample of prompts.

    Returns:
        The JSON Lines file, one request per line.
    """
    sample = random.Random(0).sample(prompts, min(count, len(prompts)))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "prompts.jsonl"
    with path.open("w", encoding="utf-8") as output:
        for prompt in sorted(sample, key=lambda item: item.key):
            line = {
                "repository": prompt.key,
                "fingerprint": prompt.fingerprint,
                "messages": build_messages(prompt.stable, prompt.volatile),
            }
            output.write(json.dumps(line, ensure_ascii=False) + "\n")
    return path


def is_current(
    cached: tuple[str | None, dict[str, Any]] | None,
    prompt: Prompt,
    settings: DiscoverySettings,
    now: datetime,
) -> bool:
    """Tell whether a cached verdict still applies to a prompt."""
    if cached is None or cached[0] != prompt.fingerprint:
        return False
    classified_at = datetime.fromisoformat(cached[1]["classified_at"])
    return (now - classified_at).days < settings.reclassify_after_days


async def classify_prompts(
    store: DiscoveryStore,
    prompts: list[Prompt],
    settings: DiscoverySettings,
    client: ChatClient,
    concurrency: int = 8,
) -> int:
    """Classify the prompts that have no current verdict and save the verdicts.

    Raises:
        ValueError: If no model is configured.
    """
    if not settings.model:
        raise ValueError("Set the classification model in the settings file")
    model: str = settings.model
    now = datetime.now(timezone.utc)
    cached = store.stage("classifications")
    pending = [
        p for p in prompts if not is_current(cached.get(p.key), p, settings, now)
    ]
    logger.info("Classifying %d of %d candidates", len(pending), len(prompts))
    semaphore = asyncio.Semaphore(concurrency)

    async def classify_one(prompt: Prompt) -> None:
        async with semaphore:
            messages = build_messages(prompt.stable, prompt.volatile)
            try:
                verdict, usage = await classify_messages(client, model, messages)
            except AnswerError as error:
                logger.warning("No valid answer for %s: %s", prompt.key, error)
                return
        record = {**asdict(verdict), **usage, "classified_at": now.isoformat()}
        store.save_stage("classifications", prompt.key, prompt.fingerprint, record)

    await asyncio.gather(*(classify_one(prompt) for prompt in pending))
    return len(pending)


def selected_verdict(
    cached: tuple[str | None, dict[str, Any]] | None, settings: DiscoverySettings
) -> dict[str, Any] | None:
    """Return a stored verdict if it selects the repository for indexing."""
    if cached is None:
        return None
    fields = {key: cached[1][key] for key in Verdict.__dataclass_fields__}
    return cached[1] if should_index(Verdict(**fields), settings) else None
