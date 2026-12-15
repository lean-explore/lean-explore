"""Classify candidate repositories with a language model.

The prompt holds a repository's metadata, a README excerpt and a sample of its
declaration statements. The answer must be one JSON object, which
``parse_answer`` validates; a malformed answer is sent back with the error and
asked for again. A verdict is cached under a fingerprint of the prompt and is
refreshed when the prompt changes or the verdict gets old.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from importlib import resources
from typing import Any, Protocol

from lean_explore.extract.discovery.filters import days_since
from lean_explore.extract.discovery.settings import DiscoverySettings

CATEGORIES = (
    "library",
    "formalization",
    "software",
    "course",
    "benchmark",
    "generated",
    "toy",
    "copy",
)
AREAS = (
    "algebra",
    "analysis",
    "number-theory",
    "combinatorics",
    "geometry",
    "topology",
    "category-theory",
    "logic",
    "probability",
    "physics",
    "computer-science",
    "programming",
    "mixed",
    "other",
)
ANSWER_KEYS = ("category", "area", "quality", "index", "reason")
MAX_REASON_CHARACTERS = 300
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def system_prompt() -> str:
    """Return the classification instructions shipped with the package."""
    return (
        resources.files("lean_explore.extract.discovery")
        .joinpath("prompt.txt")
        .read_text(encoding="utf-8")
    )


class AnswerError(ValueError):
    """A model answer that does not follow the required format."""


@dataclass(frozen=True)
class Verdict:
    """A validated classification of one repository."""

    category: str
    area: str
    quality: int
    index: bool
    reason: str


def _normalise_label(value: Any, allowed: tuple[str, ...], key: str) -> str:
    """Lowercase a label, join its words with hyphens and check it is allowed."""
    if not isinstance(value, str):
        raise AnswerError(f"{key} must be a string")
    label = "-".join(value.strip().lower().replace("_", " ").split())
    if label not in allowed:
        raise AnswerError(f"{key} must be one of {', '.join(allowed)}, not {value!r}")
    return label


def parse_answer(text: str) -> Verdict:
    """Validate a model answer and turn it into a verdict.

    The answer may be wrapped in a Markdown code fence. Labels are accepted in
    any case and with spaces or underscores for hyphens.

    Args:
        text: The model's reply.

    Returns:
        The verdict.

    Raises:
        AnswerError: If the reply is not one JSON object with valid fields.
    """
    stripped = _FENCE.sub("", text.strip())
    try:
        answer = json.loads(stripped)
    except json.JSONDecodeError as error:
        raise AnswerError(f"the answer is not valid JSON ({error.msg})") from error
    if not isinstance(answer, dict):
        raise AnswerError("the answer must be a JSON object")
    missing = [key for key in ANSWER_KEYS if key not in answer]
    if missing:
        raise AnswerError(f"missing keys: {', '.join(missing)}")
    quality = answer["quality"]
    if isinstance(quality, bool) or not isinstance(quality, int):
        raise AnswerError("quality must be an integer")
    if not 1 <= quality <= 5:
        raise AnswerError("quality must be between 1 and 5")
    if not isinstance(answer["index"], bool):
        raise AnswerError("index must be true or false")
    reason = answer["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise AnswerError("reason must be a non-empty string")
    return Verdict(
        category=_normalise_label(answer["category"], CATEGORIES, "category"),
        area=_normalise_label(answer["area"], AREAS, "area"),
        quality=quality,
        index=answer["index"],
        reason=" ".join(reason.split())[:MAX_REASON_CHARACTERS],
    )


def should_index(verdict: Verdict, settings: DiscoverySettings) -> bool:
    """Apply the selection rule to a verdict."""
    return (
        verdict.index
        and verdict.quality >= settings.min_quality
        and verdict.category in settings.index_categories
    )


def _mathlib_line(probe: dict[str, Any]) -> str:
    """Describe the Mathlib dependency of a probe."""
    mathlib = probe.get("mathlib")
    if not mathlib:
        return "not a dependency"
    return mathlib.get("input_rev") or mathlib.get("rev", "")[:12] or "unpinned"


def describe_repository(
    record: dict[str, Any],
    probe: dict[str, Any],
    sources: dict[str, Any],
    settings: DiscoverySettings,
    today: date,
) -> tuple[str, str]:
    """Write the user message of a classification prompt.

    Returns:
        The stable part (description, files, README, statements) and the
        volatile part (stars, forks, push date). Only the stable part enters
        the fingerprint, so a new star does not trigger a new classification.
    """
    readme = (probe.get("readme") or "")[: settings.readme_characters] or "(none)"
    samples = sources.get("samples") or []
    stable = [
        f"Repository: {record['full_name']}",
        f"Description: {record.get('description') or '(none)'}",
        f"Topics: {', '.join(record.get('topics') or []) or '(none)'}",
        f"Licence: {record.get('licence')}",
        f"Toolchain: {probe.get('toolchain')}; Mathlib: {_mathlib_line(probe)}",
        f"Lean files: {sources.get('lean_files', 0)}; authored declarations: "
        f"{sources.get('declarations', 0)} (theorems {sources.get('theorems', 0)}, "
        f"{sources.get('sorries', 0)} of them ending in sorry; "
        f"{sources.get('documented', 0)} with doc comments)",
        f'README excerpt:\n"""\n{readme}\n"""',
        "Declaration sample:",
        *(f"- {statement}" for statement in samples),
    ]
    pushed_days = days_since(record.get("pushed_at"), today)
    volatile = (
        f"Stars: {record.get('stars', 0)}; forks: {record.get('forks', 0)}; "
        f"created: {(record.get('created_at') or '')[:10]}; last push "
        f"{pushed_days} days ago; archived: {'yes' if record.get('archived') else 'no'}"
    )
    return "\n".join(stable), volatile


def build_messages(stable: str, volatile: str) -> list[dict[str, str]]:
    """Assemble the chat messages of one classification request."""
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"{stable}\n{volatile}"},
    ]


def fingerprint(stable: str) -> str:
    """Hash the instructions and the stable part of a prompt."""
    digest = hashlib.sha256((system_prompt() + "\0" + stable).encode("utf-8"))
    return digest.hexdigest()[:16]


class ChatClient(Protocol):
    """The part of ``OpenRouterClient`` that classification uses."""

    async def generate(self, model: str, messages: list, **kwargs: Any) -> Any:
        """Return a chat completion."""
        ...


async def classify_messages(
    client: ChatClient,
    model: str,
    messages: list[dict[str, str]],
    max_attempts: int = 3,
) -> tuple[Verdict, dict[str, int]]:
    """Ask for a verdict, sending malformed answers back with the error.

    Args:
        client: Chat client, such as ``OpenRouterClient``.
        model: Model identifier from the settings.
        messages: System and user messages from ``build_messages``.
        max_attempts: Most answers to request.

    Returns:
        The verdict and the token usage summed over the attempts.

    Raises:
        AnswerError: If every answer is malformed.
    """
    conversation = list(messages)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "attempts": 0}
    error = AnswerError("no answer requested")
    for _ in range(max_attempts):
        completion = await client.generate(
            model,
            conversation,
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        usage["attempts"] += 1
        if completion.usage:
            usage["prompt_tokens"] += completion.usage.prompt_tokens
            usage["completion_tokens"] += completion.usage.completion_tokens
        answer = completion.choices[0].message.content or ""
        try:
            return parse_answer(answer), usage
        except AnswerError as caught:
            error = caught
            conversation += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": f"That answer is invalid: {caught}. "
                    "Reply with the JSON object only.",
                },
            ]
    raise error


@dataclass(frozen=True)
class CostEstimate:
    """Estimated tokens and price of classifying a set of repositories."""

    requests: int
    system_tokens: int
    user_tokens: int
    output_tokens: int
    standard_dollars: float
    batch_dollars: float

    def as_dict(self) -> dict[str, Any]:
        """Return the estimate as a plain dictionary."""
        return asdict(self)


def estimate_cost(
    user_messages: list[str], settings: DiscoverySettings
) -> CostEstimate:
    """Estimate the price of one classification request per user message.

    Tokens are estimated from characters with ``characters_per_token``. The
    standard price assumes the shared instructions are cached after the first
    request; the batch price assumes no caching.
    """
    count = len(user_messages)
    system_tokens = round(len(system_prompt()) / settings.characters_per_token)
    user_tokens = round(
        sum(len(message) for message in user_messages) / settings.characters_per_token
    )
    output_tokens = count * settings.expected_output_tokens
    prices = settings.prices
    million = 1_000_000
    cached_requests = max(count - 1, 0)
    standard = (
        (system_tokens * min(count, 1) + user_tokens) * prices.input
        + system_tokens * cached_requests * prices.cached_input
        + output_tokens * prices.output
    ) / million
    batch = (
        (system_tokens * count + user_tokens) * prices.batch_input
        + output_tokens * prices.batch_output
    ) / million
    return CostEstimate(
        requests=count,
        system_tokens=system_tokens,
        user_tokens=user_tokens,
        output_tokens=output_tokens,
        standard_dollars=round(standard, 4),
        batch_dollars=round(batch, 4),
    )
