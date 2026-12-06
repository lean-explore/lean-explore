"""Send prompts through a provider with journaling, bounded retries and caps.

``JournaledGenerator`` is a production ``TextGenerator``: the informalization
step calls it exactly as it calls a provider. A prompt answered in an earlier
run is answered from the journal at no cost, so a resumed run sends only what
is missing and rebuilds identical requests. Every attempt reserves its
worst-case cost first, and the ledger stops the run before a cap is passed.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from benchmarks.informalizer_v4.common import sha256_text
from benchmarks.informalizer_v4.config import ModelSettings, Price
from benchmarks.informalizer_v4.costs import list_cost
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.providers import CURRENT_CALL
from lean_explore.util.text_generation import ProviderConfigurationError, TextGenerator

PROMPT_HEADROOM = 1.25
"""Factor on the proxy prompt count when reserving, for tokenizer error."""


class ReplayMissing(ProviderConfigurationError):
    """A replay asked for a prompt that the journal does not hold."""


def reservation_for(prompt_tokens: int, settings: ModelSettings, price: Price) -> float:
    """Worst-case dollars of one attempt whose prompt has ``prompt_tokens``.

    The prompt count gets headroom for tokenizer error, and the output is
    the cap sent with the request or, without one, the configured reserve.
    """
    tokens = (
        prompt_tokens * PROMPT_HEADROOM
        + settings.estimate.request_overhead_tokens
        + 256
    )
    output = settings.output_cap or settings.reserve_output_tokens
    return (tokens * price.input + output * price.output) / 1e6


@dataclass(frozen=True)
class Pricing:
    """Turns token counts into dollars for one role."""

    price: Price
    settings: ModelSettings
    counter: Callable[[str], int]

    def reservation(self, prompt: str) -> float:
        """Worst-case dollars of one attempt, held before it is sent."""
        return reservation_for(self.counter(prompt), self.settings, self.price)

    def from_usage(self, usage: dict[str, Any]) -> float:
        """Dollars of recorded token usage at this role's list prices."""
        return list_cost(usage, self.price)

    def cost(
        self, call: dict[str, Any], reserved: float, prompt: str, text: str | None
    ) -> tuple[float, str]:
        """Return a finished call's cost and where the figure comes from.

        A cost the provider reports is used as is. Recorded token usage is
        priced at list prices, which is how plan-based usage is converted.
        An answer without usage is priced from proxy token counts. A failed
        call without usage keeps its reservation, since it may have been
        billed.
        """
        usage = call.get("usage")
        if usage and usage.get("reported_cost") is not None:
            return float(usage["reported_cost"]), "reported"
        if usage and usage.get("prompt_tokens") is not None:
            return self.from_usage(usage), "list_prices"
        if text is not None:
            estimate = {
                "prompt_tokens": self.counter(prompt)
                + self.settings.estimate.request_overhead_tokens,
                "completion_tokens": self.counter(text),
            }
            return self.from_usage(estimate), "estimated"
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
        """
        self.inner = inner
        self.journal = journal
        self.ledger = ledger
        self.account = account
        self.pricing = pricing
        self.settings = pricing.settings
        self.replay_only = replay_only

    async def generate(self, prompt: str, key: str | None = None) -> str | None:
        """Answer a prompt from the journal or the provider.

        Args:
            prompt: The whole request.
            key: Journal key; production calls give none and are keyed by the
                prompt's digest.

        Returns:
            The answer, or None when every allowed attempt failed.

        Raises:
            SpendCapReached: If an attempt would pass a spending cap.
            ReplayMissing: If replaying and the journal lacks the prompt.
            ProviderConfigurationError: If the provider rejects the request
                for a reason no retry can fix.
        """
        digest = sha256_text(prompt)
        key = key or f"prompt:{digest}"
        earlier = self.journal.answer(key, digest)
        if earlier is not None:
            return earlier
        if self.replay_only or self.inner is None:
            if self.journal.attempts(key):
                return None  # Every journaled attempt failed, as in the run.
            raise ReplayMissing(f"the journal has no answer for {key}")
        for _ in range(self.settings.attempts_per_call):
            if self.journal.attempts(key) >= self.settings.max_attempts_per_prompt:
                return None
            text = await self._attempt(key, prompt, digest)
            if text is not None and text.strip():
                return text
        return None

    async def _attempt(self, key: str, prompt: str, digest: str) -> str | None:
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
        try:
            text = await self.inner.generate(prompt)
        except ProviderConfigurationError as failure:
            error = repr(failure)
            raise
        except Exception as failure:  # One failed attempt must not end the run.
            error = repr(failure)
        except BaseException as failure:  # Cancelled: keep the reservation.
            error = repr(failure)
            raise
        finally:
            CURRENT_CALL.reset(token)
            self._finish(call, details, (prompt, text), error, reserved, started)
        return text

    def _finish(
        self,
        call: str,
        details: dict[str, Any],
        exchange: tuple[str, str | None],
        error: str | None,
        reserved: float,
        started: float,
    ) -> None:
        """Journal an attempt's outcome and settle its reservation."""
        prompt, text = exchange
        cost, source = self.pricing.cost(details, reserved, prompt, text)
        self.journal.finish(
            call,
            {
                "text": text,
                "error": error,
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

    async def close(self) -> None:
        """Stop the provider, if it keeps a process running."""
        close = getattr(self.inner, "close", None)
        if close is not None:
            await close()
