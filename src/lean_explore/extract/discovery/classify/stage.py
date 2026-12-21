"""Run the classification stage: build the prompts and collect the verdicts.

Every verdict is saved as soon as it arrives. A failure is recorded against the
one repository it concerns, and the stage stops early only when failed requests
or invalid answers follow one another without a verdict.
"""

import asyncio
import hashlib
import json
import logging
import random
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from pydantic import TypeAdapter

from lean_explore.extract.discovery.candidates import Candidate
from lean_explore.extract.discovery.classify.model import (
    AnswerError,
    ChatClient,
    TokenUsage,
    Verdict,
    build_messages,
    classify_messages,
    describe_repository,
    fingerprint,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import (
    SYSTEMIC_FAILURE_STREAK,
    DiscoveryStore,
    FailureLog,
    Stage,
    StageOutcome,
    StageResult,
    current_record,
    write_text_atomic,
)
from lean_explore.util.openrouter_client import is_overload, rejects_every_request

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Classification(Verdict):
    """A verdict as it is stored, with what it was given for.

    Attributes:
        prompt_tokens: Tokens sent for it, over all attempts.
        completion_tokens: Tokens answered, over all attempts.
        attempts: Answers it took.
        revision: Commit that was judged.
        model: Model that judged it.
        classified_at: Time of the run.
    """

    prompt_tokens: int
    completion_tokens: int
    attempts: int
    revision: str
    model: str
    classified_at: datetime


CLASSIFICATIONS = Stage("classifications", TypeAdapter(Classification))
"""Cached verdicts, computed from the fingerprint of the prompt."""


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
        max_answer_tokens: Most tokens the answer may take.
    """

    key: str
    stable: str
    volatile: str
    fingerprint: str
    revision: str
    max_answer_tokens: int

    @property
    def attempt_key(self) -> str:
        """What a failed attempt is counted for.

        The answer limit is part of it, so that a prompt whose answers were
        cut off is tried again at once with a higher one. It is not part of
        the fingerprint: a verdict does not depend on it.
        """
        return f"{self.fingerprint}-{self.max_answer_tokens}"


def build_prompts(
    candidates: list[Candidate], settings: DiscoverySettings, today: date
) -> list[Prompt]:
    """Build the classification prompt of every candidate."""
    prompts = []
    for candidate in candidates:
        stable, volatile = describe_repository(candidate, settings, today)
        revision = candidate.sources.revision
        prompts.append(
            Prompt(
                candidate.repository.key,
                stable,
                volatile,
                fingerprint(stable, settings.model, revision),
                revision,
                settings.max_answer_tokens,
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
    cached: StageResult[Classification] | None,
    prompt: Prompt,
    settings: DiscoverySettings,
    now: datetime,
) -> bool:
    """Tell whether a cached verdict needs no new request yet."""
    verdict = current_record(cached, prompt.fingerprint)
    if verdict is None:
        return False
    age = now - verdict.classified_at
    return age.days < refresh_delay_days(prompt.key, settings)


def _classification(
    verdict: Verdict, usage: TokenUsage, prompt: Prompt, model: str, now: datetime
) -> Classification:
    """Join a verdict with what it was given for."""
    return Classification(
        category=verdict.category,
        area=verdict.area,
        quality=verdict.quality,
        index=verdict.index,
        reason=verdict.reason,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        attempts=usage.attempts,
        revision=prompt.revision,
        model=model,
        classified_at=now,
    )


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
    try:
        verdict, usage = await classify_messages(
            client, model, messages, prompt.max_answer_tokens
        )
    except AnswerError as error:
        logger.warning("No valid answer for %s: %s", prompt.key, error)
        log.unusable(prompt.key, prompt.attempt_key, "answer-invalid", str(error))
        return
    except Exception as error:  # noqa: BLE001 - one prompt must not end the stage
        logger.warning("Request for %s failed: %r", prompt.key, error)
        log.failed(
            prompt.key,
            prompt.attempt_key,
            "request-failed",
            repr(error),
            external=rejects_every_request(error) or is_overload(error),
        )
        return
    record = _classification(verdict, usage, prompt, model, log.now)
    store.save_result(CLASSIFICATIONS, prompt.key, prompt.fingerprint, record)
    log.succeeded()


async def classify_prompts(
    store: DiscoveryStore,
    prompts: list[Prompt],
    settings: DiscoverySettings,
    client: ChatClient,
    concurrency: int = 8,
    limit: int | None = None,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Classify the prompts that have no current verdict and save the verdicts.

    Each verdict is saved when it arrives. A request that fails, or a prompt
    that the model keeps answering in the wrong format, is counted against that
    repository alone and tried again after a backoff, up to ``max_attempts``
    times. Another model, other instructions or another answer limit start
    again at once.

    Args:
        store: Discovery cache.
        prompts: Prompts from ``build_prompts``.
        settings: Discovery settings; ``model`` must be set.
        client: Chat client, such as ``OpenRouterClient``.
        concurrency: Requests in flight at once.
        limit: Most prompts to send, counting only those that are due; None
            for all.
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
    cached = store.results(CLASSIFICATIONS)
    pending = [
        prompt
        for prompt in prompts
        if not is_current(cached.get(prompt.key), prompt, settings, now)
        and log.may_attempt(prompt.key, prompt.attempt_key)
    ][:limit]
    logger.info("Classifying %d of %d candidates", len(pending), len(prompts))
    semaphore = asyncio.Semaphore(concurrency)

    async def limited(prompt: Prompt) -> None:
        async with semaphore:
            await _classify_one(store, log, prompt, model, client)

    await asyncio.gather(*(limited(prompt) for prompt in pending))
    return log.close()
