"""Token usage and dollars recorded in the journals.

Completion tokens, as both providers report them, include the hidden
reasoning tokens; visible output is the difference. Reasoning dollars are the
reasoning tokens at the output price. When the provider reports the call's
cost, that cost is split in the same proportions as the list-price cost.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from benchmarks.informalizer_v4.config import Price
from benchmarks.informalizer_v4.journal import CallJournal

PER_MILLION = 1e6


@dataclass
class Usage:
    """Calls, tokens and dollars of one role or a sum of roles."""

    calls: int = 0
    failed: int = 0
    unfinished: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    visible_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    reasoning_usd: float = 0.0
    sources: Counter[str] = field(default_factory=Counter)

    @property
    def reasoning_share(self) -> float:
        """Share of the dollars spent on hidden reasoning."""
        return self.reasoning_usd / self.cost_usd if self.cost_usd > 0 else 0.0

    def add(self, other: "Usage") -> None:
        """Add another usage into this one."""
        for name in (
            "calls",
            "failed",
            "unfinished",
            "prompt_tokens",
            "cached_tokens",
            "visible_tokens",
            "reasoning_tokens",
            "cost_usd",
            "reasoning_usd",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.sources.update(other.sources)

    def as_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {
            "calls": self.calls,
            "failed": self.failed,
            "unfinished": self.unfinished,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "visible_tokens": self.visible_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "reasoning_usd": round(self.reasoning_usd, 6),
            "reasoning_share": round(self.reasoning_share, 4),
            "cost_sources": dict(sorted(self.sources.items())),
        }


def list_cost(usage: Mapping[str, Any], price: Price) -> float:
    """Dollars of one call's token usage at list prices."""
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int(usage.get("cached_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached_price = price.cached_input if price.cached_input is not None else price.input
    dollars = (prompt - cached) * price.input + cached * cached_price
    return (dollars + completion * price.output) / PER_MILLION


def _reasoning_dollars(
    usage: Mapping[str, Any], price: Price, cost: float, source: str
) -> float:
    """Dollars of one call's reasoning tokens."""
    reasoning = int(usage.get("reasoning_tokens") or 0)
    at_list = reasoning * price.output / PER_MILLION
    if source != "reported":
        return at_list
    whole = list_cost(usage, price)
    return cost * at_list / whole if whole > 0 else 0.0


def journal_usage(journal: CallJournal, price: Price) -> Usage:
    """Sum one journal's calls.

    A call that never finished counts its reservation as its cost, as the
    spending ledger does.
    """
    total = Usage()
    for start, finish in journal.calls():
        total.calls += 1
        if finish is None:
            total.unfinished += 1
            total.cost_usd += float(start["reserved_usd"])
            total.sources["unfinished"] += 1
            continue
        usage = finish.get("usage") or {}
        cost = float(finish.get("cost_usd") or 0.0)
        source = str(finish.get("cost_source") or "unknown")
        completion = int(usage.get("completion_tokens") or 0)
        reasoning = int(usage.get("reasoning_tokens") or 0)
        total.failed += 1 if finish.get("error") else 0
        total.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        total.cached_tokens += int(usage.get("cached_tokens") or 0)
        total.reasoning_tokens += reasoning
        total.visible_tokens += max(0, completion - reasoning)
        total.cost_usd += cost
        total.reasoning_usd += _reasoning_dollars(usage, price, cost, source)
        total.sources[source] += 1
    return total


def per_thousand(dollars: float, count: int) -> float | None:
    """Dollars per 1,000 units, or None without units."""
    return 1000 * dollars / count if count else None


def frontier(points: Iterable[Mapping[str, Any]]) -> list[str]:
    """Arms that no other arm beats on both wrong rate and cost.

    Args:
        points: One mapping per arm with ``arm``, ``wrong_rate`` and
            ``cost_per_1000``; arms without a cost are left out.

    Returns:
        Identifiers of the non-dominated arms, cheapest first.
    """
    usable = [p for p in points if p.get("cost_per_1000") is not None]
    kept = []
    for point in usable:
        dominated = any(
            other["wrong_rate"] <= point["wrong_rate"]
            and other["cost_per_1000"] <= point["cost_per_1000"]
            and (
                other["wrong_rate"] < point["wrong_rate"]
                or other["cost_per_1000"] < point["cost_per_1000"]
            )
            for other in usable
        )
        if not dominated:
            kept.append(point)
    kept.sort(key=lambda p: (p["cost_per_1000"], p["wrong_rate"], p["arm"]))
    return [p["arm"] for p in kept]
