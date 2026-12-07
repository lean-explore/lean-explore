"""Send prompts through a provider with journaling, bounded retries and caps.

``JournaledGenerator`` is a production ``TextGenerator``: the informalization
step calls it exactly as it calls a provider. A prompt answered in an earlier
run is answered from the journal at no cost, so a resumed run sends only what
is missing and rebuilds identical requests. Every attempt first reserves the
most it can cost (see ``reservation_for``), and the ledger refuses an attempt
whose reservation would pass a cap. An attempt that costs more than its
reservation, which only a price or a provider that ignores the output cap
can cause, stops the run once it is journaled.

A transient failure (a rate limit, a server error, a timeout, a dropped
connection) is retried after an exponential pause with jitter, longer when
the response asks for it with ``Retry-After``. It does not count against the
prompt's attempt limit, so a resumed run tries the prompt again.
"""

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from benchmarks.informalizer_v4.common import sha256_text
from benchmarks.informalizer_v4.config import ModelSettings, Price, check_price
from benchmarks.informalizer_v4.costs import list_cost
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.plan import RefusedToSpend
from benchmarks.informalizer_v4.providers import (
    CURRENT_CALL,
    retry_after_seconds,
    transient_reason,
)
from lean_explore.util.text_generation import ProviderConfigurationError, TextGenerator

PROMPT_MARGIN_TOKENS = 256
"""Tokens reserved beyond the prompt's own, for the chat template."""


class ReplayMissing(ProviderConfigurationError):
    """A replay asked for a prompt that the journal does not hold."""


class SpendBoundBroken(ProviderConfigurationError):
    """An attempt cost more than the most it was reserved to cost."""


@dataclass(frozen=True)
class Backoff:
    """Pauses between transient failures of one call."""

    base_seconds: float = 2.0
    cap_seconds: float = 60.0
    retry_after_cap_seconds: float = 300.0
    """Longest ``Retry-After`` honoured; a longer one is cut to this."""

    def delay(
        self, failures: int, retry_after: float | None, rng: random.Random
    ) -> float:
        """Seconds to wait after the ``failures``-th transient failure in a row.

        The wait doubles from ``base_seconds`` up to ``cap_seconds`` and is
        drawn uniformly from its upper half, so concurrent calls spread out.
        A ``Retry-After`` longer than that is waited out, up to its own cap.
        """
        wait = min(self.cap_seconds, self.base_seconds * 2 ** (failures - 1))
        delay = rng.uniform(wait / 2, wait)
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.retry_after_cap_seconds))
        return delay


@dataclass(frozen=True)
class Attempt:
    """What one attempt returned."""

    text: str | None
    transient: str | None
    """Why the attempt may succeed later, or None."""

    retry_after: float | None


def prompt_bytes(prompt: str) -> int:
    """UTF-8 length of a prompt, which bounds its tokens."""
    return len(prompt.encode("utf-8"))


def reservation_for(prompt_size: int, settings: ModelSettings, price: Price) -> float:
    """The most one attempt can cost, in dollars, for a prompt of ``prompt_size`` bytes.

    Input: a byte-level tokenizer makes no token shorter than one byte, so
    a prompt takes at most one token per UTF-8 byte; ``PROMPT_MARGIN_TOKENS``
    covers the chat template and ``request_overhead_tokens`` what a tool
    adds. Output: at most the request's output cap, reasoning included, all
    at the output price.

    For OpenRouter, which sends the cap as ``max_tokens``, this bounds the
    attempt's cost at the listed prices. Codex cannot limit a turn, so a
    ``codex-server`` reservation holds only while the turn stays within the
    cap and the tool's context within ``request_overhead_tokens``.

    Raises:
        ValueError: If the settings have no output cap.
    """
    if settings.output_cap is None:
        raise ValueError(f"{settings.label}: no output cap, so no reservation")
    tokens = (
        prompt_size + PROMPT_MARGIN_TOKENS + settings.estimate.request_overhead_tokens
    )
    return (tokens * price.input + settings.output_cap * price.output) / 1e6


@dataclass(frozen=True)
class Pricing:
    """Turns token counts into dollars for one role."""

    price: Price
    settings: ModelSettings

    def __post_init__(self) -> None:
        """Refuse a zero per-token price for a paid role (see ``check_price``)."""
        check_price(self.settings, self.price)

    def reservation(self, prompt: str) -> float:
        """The most one attempt can cost, held before it is sent."""
        return reservation_for(prompt_bytes(prompt), self.settings, self.price)

    def from_usage(self, usage: dict[str, Any]) -> float:
        """Dollars of recorded token usage at this role's list prices."""
        return list_cost(usage, self.price)

    def cost(self, call: dict[str, Any], reserved: float) -> tuple[float, str]:
        """Return a finished call's cost and where the figure comes from.

        A cost the provider reports is used as is. Recorded token usage is
        priced at list prices, which is how plan-based usage is converted.
        A call whose usage lacks the prompt or the completion count keeps its
        reservation: the visible text says nothing of the reasoning tokens
        billed, and a failed call may have been billed too.
        """
        usage = call.get("usage") or {}
        if usage.get("reported_cost") is not None:
            return float(usage["reported_cost"]), "reported"
        counted = ("prompt_tokens", "completion_tokens")
        if all(usage.get(name) is not None for name in counted):
            return self.from_usage(usage), "list_prices"
        return reserved, "reservation"


class JournaledGenerator:
    """A ``TextGenerator`` that journals, retries within bounds, and caps spend."""

    def __init__(
        self,
        inner: TextGenerator | None,
        journal: CallJournal,
        ledger: Ledger,
        account: str,
        pricing: Pricing,
        *,
        replay_only: bool = False,
        valid: Callable[[str], bool] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        """Wrap a provider.

        Args:
            inner: The provider; None only for a replay.
            journal: The role's journal.
            ledger: The run's spending ledger.
            account: Ledger account charged for the calls.
            pricing: Prices of the role's model.
            replay_only: Answer only from the journal and fail on any prompt
                it lacks; used by the audit, which sends nothing.
            valid: Test an answer must pass to be returned, such as parsing
                as a grader verdict. An answer that fails it is journaled,
                charged and retried like an empty one.
            sleep: Waits between transient failures; tests pass a stub.
            rng: Source of the backoff's jitter.

        Raises:
            RefusedToSpend: If a paid provider is wrapped with a ledger that
                sets no finite cap for the account or the run.
        """
        paid = inner is not None and pricing.settings.provider != "fake"
        caps = (ledger.caps.get(account, math.inf), ledger.overall_cap)
        if paid and not all(math.isfinite(cap) for cap in caps):
            raise RefusedToSpend(f"{account}: a paid provider needs finite caps")
        self.inner = inner
        self.journal = journal
        self.ledger = ledger
        self.account = account
        self.pricing = pricing
        self.settings = pricing.settings
        self.replay_only = replay_only
        self.valid = valid
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.backoff = Backoff()

    def usable(self, text: str | None) -> bool:
        """Whether an answer is non-empty and passes the role's test."""
        return bool(text and text.strip()) and (
            self.valid is None or self.valid(text or "")
        )

    async def generate(self, prompt: str, key: str | None = None) -> str | None:
        """Answer a prompt from the journal or the provider.

        Args:
            prompt: The whole request.
            key: Journal key; production calls give none and are keyed by the
                prompt's digest.

        Returns:
            The answer, or None when no allowed attempt gave a usable one.

        Raises:
            SpendCapReached: If an attempt would pass a spending cap.
            SpendBoundBroken: If an attempt cost more than its reservation.
            ReplayMissing: If replaying and the journal lacks the prompt.
            ProviderConfigurationError: If the provider rejects the request
                for a reason no retry can fix.
        """
        digest = sha256_text(prompt)
        key = key or f"prompt:{digest}"
        earlier = self.journal.answer(key, digest, self.valid)
        if earlier is not None:
            return earlier
        if self.replay_only or self.inner is None:
            if self.journal.attempts(key):
                return None  # Every journaled attempt failed, as in the run.
            raise ReplayMissing(f"the journal has no answer for {key}")
        return await self._send(key, prompt, digest)

    async def _send(self, key: str, prompt: str, digest: str) -> str | None:
        """Send attempts until one is usable or a bound is reached.

        An attempt that fails transiently is followed by a pause (see
        ``Backoff``) and counts only against ``transient_retries``. Any other
        failed or unusable attempt counts against ``attempts_per_call`` and,
        across runs, against ``max_attempts_per_prompt``.
        """
        counted = transient = 0
        limit = self.settings.max_attempts_per_prompt
        while counted < self.settings.attempts_per_call:
            if self.journal.counted_attempts(key) >= limit:
                return None
            attempt = await self._attempt(key, prompt, digest)
            if attempt.transient is None:
                if self.usable(attempt.text):
                    return attempt.text
                counted += 1
                continue
            transient += 1
            if transient > self.settings.transient_retries:
                return None
            await self.sleep(
                self.backoff.delay(transient, attempt.retry_after, self.rng)
            )
        return None

    async def _attempt(self, key: str, prompt: str, digest: str) -> Attempt:
        """Send one attempt, journaling it whatever happens."""
        assert self.inner is not None
        reserved = self.pricing.reservation(prompt)
        self.ledger.reserve(self.account, reserved)
        call = self.journal.start(key, prompt, digest, reserved)
        details: dict[str, Any] = {}
        token = CURRENT_CALL.set(details)
        started = time.perf_counter()
        text: str | None = None
        error: str | None = None
        retry_after: float | None = None
        try:
            text = await self.inner.generate(prompt)
        except ProviderConfigurationError as failure:
            error = repr(failure)
            raise
        except Exception as failure:  # One failed attempt must not end the run.
            error = repr(failure)
            details["transient"] = transient_reason(failure)
            retry_after = retry_after_seconds(failure)
        except BaseException as failure:  # Cancelled: keep the reservation.
            error = repr(failure)
            raise
        finally:
            CURRENT_CALL.reset(token)
            if self.usable(text):
                details.pop("transient", None)
            cost = self._finish(call, details, text, error, reserved, started)
        if cost > reserved * (1 + 1e-9):
            raise SpendBoundBroken(
                f"{self.account}: call {call} cost ${cost:.6f}, more than the "
                f"${reserved:.6f} reserved for it; check prices.json and the "
                "output cap before resuming"
            )
        return Attempt(text, details.get("transient"), retry_after)

    def _finish(
        self,
        call: str,
        details: dict[str, Any],
        text: str | None,
        error: str | None,
        reserved: float,
        started: float,
    ) -> float:
        """Journal an attempt's outcome, settle its reservation, return its cost."""
        cost, source = self.pricing.cost(details, reserved)
        self.journal.finish(
            call,
            {
                "text": text,
                "usable": self.usable(text),
                "error": error,
                "transient": details.get("transient"),
                "usage": details.get("usage"),
                "raw": details.get("raw"),
                "served_model": details.get("served_model"),
                "served_provider": details.get("served_provider"),
                "finish_reason": details.get("finish_reason"),
                "cost_usd": cost,
                "cost_source": source,
                "requested_model": self.settings.model,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        self.ledger.settle(self.account, reserved, cost)
        return cost

    async def close(self) -> None:
        """Stop the provider, if it keeps a process running."""
        close = getattr(self.inner, "close", None)
        if close is not None:
            await close()
