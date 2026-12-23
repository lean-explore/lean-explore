"""Choose who serves an OpenRouter request, and keep account of its price.

OpenRouter passes a request on to one of many hosts of a model, which differ
in price and in how they run it. A long run names the hosts it was tested
with, and stops when it has spent what it may.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)

HOSTS_VARIABLE = "LEAN_EXPLORE_OPENROUTER_HOSTS"
"""Hosts that may answer, by OpenRouter's names, separated by commas."""

LIMIT_VARIABLE = "LEAN_EXPLORE_OPENROUTER_MAX_COST"
"""Dollars that the requests of one process may cost together."""

_REQUESTS_PER_REPORT = 100


class SpendingLimitReached(RuntimeError):
    """The requests of this process have cost as much as they may."""


def _limit_from_environment() -> float | None:
    """Read the spending limit.

    Raises:
        ValueError: If the variable is set to something that is not a
            positive number, which must not pass for "no limit".
    """
    text = os.getenv(LIMIT_VARIABLE, "").strip()
    if not text:
        return None
    try:
        limit = float(text)
    except ValueError:
        limit = 0.0
    if not 0 < limit < float("inf"):
        raise ValueError(f"{LIMIT_VARIABLE} must be a positive number, not {text!r}")
    return limit


@dataclass
class Spending:
    """What the requests of one generator have cost.

    Requests in flight when the limit is reached are still answered and paid
    for, so the total can end above it by what they cost.
    """

    limit: float | None = field(default_factory=_limit_from_environment)
    dollars: float = 0.0
    requests: int = 0
    unpriced: bool = False
    """Whether an answer came without its price, so the total is too low."""

    def check(self) -> None:
        """Refuse another request once the limit is reached.

        Raises:
            SpendingLimitReached: If nothing is left to spend, or if an
                answer named no price, as nobody can then tell.
        """
        if self.limit is None:
            return
        if self.unpriced:
            raise SpendingLimitReached(
                f"{LIMIT_VARIABLE} is set, but an answer came without its price"
            )
        if self.dollars >= self.limit:
            raise SpendingLimitReached(
                f"Spent ${self.dollars:.2f} of the ${self.limit:.2f} that "
                f"{LIMIT_VARIABLE} allows"
            )

    def add(self, response: ChatCompletion) -> None:
        """Count an answered request, and log the total now and then."""
        cost = getattr(getattr(response, "usage", None), "cost", None)
        if isinstance(cost, (int, float)):
            self.dollars += cost
        else:
            self.unpriced = True
        self.requests += 1
        if self.requests % _REQUESTS_PER_REPORT == 0:
            logger.info(
                "OpenRouter: %d requests, $%.2f so far", self.requests, self.dollars
            )


def request_body(reasoning_effort: str | None) -> dict[str, Any]:
    """Build the part of a request that only OpenRouter understands.

    Args:
        reasoning_effort: Reasoning effort to request; None leaves the
            model's default.

    Returns:
        The fields to send beside the standard ones, none by default.
    """
    body: dict[str, Any] = {}
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}
    hosts = [host.strip() for host in os.getenv(HOSTS_VARIABLE, "").split(",")]
    hosts = [host for host in hosts if host]
    if hosts:
        body["provider"] = {"only": hosts}
    return body
