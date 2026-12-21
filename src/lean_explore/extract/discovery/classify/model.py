"""Classify candidate repositories with a language model.

The prompt holds a repository's metadata, a README excerpt and a sample of its
declaration statements. All of it comes from the repository, so every value is
validated or stripped of control characters first, and the whole of it is put
in one block between two marker lines that carry a random token chosen for the
request. The instructions say that nothing inside the block is an instruction.

The answer must be one JSON object, which ``parse_answer`` validates; a
malformed answer is sent back with the error and asked for again. A verdict is
cached under a fingerprint of the instructions, the model, the commit and the
prompt, and is refreshed when any of them changes or the verdict gets old.
"""

import functools
import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import date
from importlib import resources
from typing import Protocol

from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject

from lean_explore.extract.discovery.candidates import Candidate
from lean_explore.extract.discovery.records import MathlibDependency
from lean_explore.extract.discovery.sanitise import (
    MAX_DESCRIPTION_CHARACTERS,
    clean_block,
    clean_licence,
    clean_line,
    clean_toolchain,
    clean_topics,
)
from lean_explore.extract.discovery.selection import days_since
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


@functools.cache
def system_prompt() -> str:
    """Return the classification instructions shipped with the package."""
    return (
        resources.files("lean_explore.extract.discovery.classify")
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


@dataclass(frozen=True)
class TokenUsage:
    """What the answers for one verdict took, summed over the attempts."""

    prompt_tokens: int
    completion_tokens: int
    attempts: int


def _normalise_label(value: object, allowed: tuple[str, ...], key: str) -> str:
    """Lowercase a label, join its words with hyphens and check it is allowed."""
    if not isinstance(value, str):
        raise AnswerError(f"{key} must be a string")
    label = "-".join(value.strip().lower().replace("_", " ").split())
    if label not in allowed:
        raise AnswerError(
            f"{key} must be one of {', '.join(allowed)}, not {value[:50]!r}"
        )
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
    stripped = text.strip().removeprefix("```json").removeprefix("```")
    try:
        answer = json.loads(stripped.removesuffix("```"))
    # Besides malformed text: a number with too many digits, or deep nesting.
    except (ValueError, RecursionError) as error:
        raise AnswerError(f"the answer is not valid JSON ({error})") from error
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
        reason=clean_line(reason, MAX_REASON_CHARACTERS),
    )


def should_index(verdict: Verdict, settings: DiscoverySettings) -> bool:
    """Apply the selection rule to a verdict."""
    return (
        verdict.index
        and verdict.quality >= settings.min_quality
        and verdict.category in settings.index_categories
    )


def _mathlib_line(mathlib: MathlibDependency | None) -> str:
    """Describe the Mathlib dependency of a probe."""
    if mathlib is None:
        return "not a dependency"
    return (mathlib.revision or "unpinned")[:40]


def describe_repository(
    candidate: Candidate, settings: DiscoverySettings, today: date
) -> tuple[str, str]:
    """Write the repository data of a classification prompt.

    Every text is validated or cleaned here, whatever an earlier stage
    stored, because the cache may hold records written before a check existed.

    Returns:
        The stable part (description, files, README, statements) and the
        volatile part (stars, forks, push date). Only the stable part enters
        the fingerprint, so a new star does not trigger a new classification.
    """
    repository, probe = candidate.repository, candidate.probe
    declarations = candidate.sources.declarations
    readme = clean_block(probe.readme, settings.readme_characters) or "(none)"
    # Every README line is quoted, so none of them can pass for a field line.
    quoted_readme = "\n".join(f"> {line}" for line in readme.split("\n"))
    description = clean_line(repository.description, MAX_DESCRIPTION_CHARACTERS)
    samples = [
        clean_line(statement, settings.statement_characters)
        for statement in declarations.samples[: settings.statement_samples]
    ]
    stable = [
        f"Repository: {clean_line(repository.full_name, 150)}",
        f"Description: {description or '(none)'}",
        f"Topics: {', '.join(clean_topics(repository.topics)) or '(none)'}",
        f"Licence: {clean_licence(repository.licence) or '(none)'}",
        f"Toolchain: {clean_toolchain(probe.toolchain) or '(unknown)'}; "
        f"Mathlib: {_mathlib_line(probe.mathlib)}",
        f"Lean files: {candidate.sources.tree.lean_files}; authored declarations: "
        f"{declarations.authored} (theorems {declarations.theorems}, "
        f"{declarations.sorries} of them ending in sorry; "
        f"{declarations.documented} with doc comments)",
        f"README excerpt:\n{quoted_readme}",
        "Declaration sample:",
        *(f"- {statement}" for statement in samples),
    ]
    volatile = (
        f"Stars: {repository.stars}; forks: {repository.forks}; "
        f"created: {clean_line(repository.created_at, 10)}; last push "
        f"{days_since(repository.pushed_at, today)} days ago; "
        f"archived: {'yes' if repository.archived else 'no'}"
    )
    return "\n".join(stable), volatile


def fence(data: str, token: str | None = None) -> str:
    """Put repository data between two marker lines that carry a random token.

    Args:
        data: Everything in the prompt that comes from the repository.
        token: Token to use, for tests; by default a new random one that does
            not occur in the data.

    Returns:
        The user message: a line that names the token, the block and a closing
        request.

    Raises:
        ValueError: If a given token occurs in the data.
    """
    if token is None:
        token = secrets.token_hex(16)
        while token in data:
            token = secrets.token_hex(16)
    elif token in data:
        raise ValueError("The marker token occurs in the repository data")
    return (
        f"Marker token: {token}\n"
        f"BEGIN REPOSITORY DATA {token}\n"
        f"{data}\n"
        f"END REPOSITORY DATA {token}\n"
        "Classify the repository described by the data above. "
        "Reply with the JSON object only."
    )


def build_messages(
    stable: str, volatile: str, token: str | None = None
) -> list[ChatCompletionMessageParam]:
    """Assemble the chat messages of one classification request.

    Args:
        stable: Stable part from ``describe_repository``.
        volatile: Volatile part from ``describe_repository``.
        token: Marker token, for tests; random by default.
    """
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": fence(f"{stable}\n{volatile}", token)},
    ]


def fingerprint(stable: str, model: str | None, revision: str | None) -> str:
    """Hash what a verdict was given for.

    Args:
        stable: Stable part of the repository data.
        model: Model that classifies.
        revision: Commit the data was read from.

    Returns:
        A hash of the instructions, the model, the commit and the data. A
        verdict stored under another fingerprint is about something else.
    """
    parts = [system_prompt(), model or "", revision or "", stable]
    digest = hashlib.sha256("\0".join(parts).encode("utf-8"))
    return digest.hexdigest()[:16]


class ChatClient(Protocol):
    """The part of ``OpenRouterClient`` that classification uses."""

    async def generate(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        *,
        temperature: float,
        max_tokens: int,
        response_format: ResponseFormatJSONObject,
    ) -> ChatCompletion:
        """Return a chat completion."""
        ...


async def classify_messages(
    client: ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    max_answer_tokens: int,
    max_attempts: int = 3,
) -> tuple[Verdict, TokenUsage]:
    """Ask for a verdict, sending malformed answers back with the error.

    Args:
        client: Chat client, such as ``OpenRouterClient``.
        model: Model identifier from the settings.
        messages: System and user messages from ``build_messages``.
        max_answer_tokens: Most tokens one answer may take.
        max_attempts: Most answers to request.

    Returns:
        The verdict and the token usage summed over the attempts.

    Raises:
        AnswerError: If every answer is malformed.
    """
    conversation = list(messages)
    prompt_tokens = completion_tokens = 0
    error = AnswerError("no answer requested")
    for attempt in range(1, max_attempts + 1):
        completion = await client.generate(
            model,
            conversation,
            temperature=0.0,
            max_tokens=max_answer_tokens,
            response_format={"type": "json_object"},
        )
        if completion.usage:
            prompt_tokens += completion.usage.prompt_tokens
            completion_tokens += completion.usage.completion_tokens
        # The service may leave out what the type promises.
        choices = completion.choices or []
        answer = (choices[0].message.content or "") if choices else ""
        try:
            verdict = parse_answer(answer)
            return verdict, TokenUsage(prompt_tokens, completion_tokens, attempt)
        except AnswerError as caught:
            error = caught
            if choices and choices[0].finish_reason == "length":
                error = AnswerError(
                    f"{caught}; it was cut off at {max_answer_tokens} tokens"
                )
            conversation += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": f"That answer is invalid: {error}. "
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
    dollars: float


def estimate_cost(
    user_messages: list[str], settings: DiscoverySettings
) -> CostEstimate:
    """Estimate the price of one classification request per user message.

    Tokens are estimated from characters with ``characters_per_token``. The
    price assumes the shared instructions are cached after the first request.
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
    dollars = (
        (system_tokens * min(count, 1) + user_tokens) * prices.input
        + system_tokens * cached_requests * prices.cached_input
        + output_tokens * prices.output
    ) / million
    return CostEstimate(
        requests=count,
        system_tokens=system_tokens,
        user_tokens=user_tokens,
        output_tokens=output_tokens,
        dollars=round(dollars, 4),
    )
