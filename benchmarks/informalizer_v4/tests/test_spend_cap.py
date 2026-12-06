"""Spending caps stop a run before they are passed, and a resumed run pays once."""

import asyncio
import dataclasses
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.config import (
    Arm,
    Price,
    load_arms,
    load_assumptions,
    load_prices,
)
from benchmarks.informalizer_v4.generate import arm_directory, generate_arm
from benchmarks.informalizer_v4.journal import CallJournal, Ledger, SpendCapReached
from benchmarks.informalizer_v4.population import build_frame, read_rows
from benchmarks.informalizer_v4.providers import FakeGenerator, record
from benchmarks.informalizer_v4.reference import load_export
from benchmarks.informalizer_v4.sample import make_sample, sample_from_body
from benchmarks.informalizer_v4.tiers import (
    Tier,
)
from benchmarks.informalizer_v4.tokens import character_counter

ARM = "exact__deepseek-flash-1017__none__g8"


class FullReservation(FakeGenerator):
    """An offline generator whose every call costs the most it was allowed to."""

    def __init__(self, pricing: Pricing) -> None:
        """Create the generator; ``pricing`` is the arm's."""
        super().__init__(character_counter())
        self.pricing = pricing

    async def generate(self, prompt: str) -> str | None:
        """Answer offline and report the call's reservation as its cost."""
        text = await super().generate(prompt)
        cost = self.pricing.reservation(prompt)
        record(
            usage={"prompt_tokens": 1, "completion_tokens": 1, "reported_cost": cost}
        )
        return text


def offline_arm(config_dir: Path) -> Arm:
    """The DeepSeek arm without reasoning, answered offline."""
    (arm,) = load_arms(
        config_dir / "arms.json",
        load_assumptions(config_dir / "assumptions.json"),
        [ARM],
    )
    return dataclasses.replace(
        arm, model=dataclasses.replace(arm.model, provider="fake")
    )


def test_ledger_refuses_to_pass_a_cap() -> None:
    """Account and overall caps hold; an account without a cap spends nothing."""
    ledger = Ledger({"a": 1.0, "b": 5.0}, overall_cap=1.5)
    ledger.reserve("a", 0.6)
    ledger.settle("a", 0.6, 0.5)
    with pytest.raises(SpendCapReached, match="its cap"):
        ledger.reserve("a", 0.6)
    ledger.reserve("b", 0.9)
    with pytest.raises(SpendCapReached, match="overall cap"):
        ledger.reserve("b", 0.2)
    with pytest.raises(SpendCapReached, match="no spending cap"):
        ledger.reserve("c", 0.0)


def test_a_call_that_would_pass_the_cap_is_never_sent(
    tmp_path: Path, config_dir: Path
) -> None:
    """The reservation is checked before the provider is called."""
    arm = offline_arm(config_dir)
    fake = FakeGenerator(character_counter())
    pricing = Pricing(Price(input=1.0, output=1.0), arm.model)
    generator = JournaledGenerator(
        fake, CallJournal(tmp_path), Ledger({"x": 0.008}, 1.0), "x", pricing
    )
    with pytest.raises(SpendCapReached):
        asyncio.run(generator.generate("Declaration name: Demo.a\n"))
    assert fake.calls == 0


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"reported_cost": 0.5}, (0.5, "reported")),
        ({"prompt_tokens": 1000, "completion_tokens": 2000}, (0.003, "list_prices")),
        ({"prompt_tokens": 1000}, (0.25, "reservation")),
        (None, (0.25, "reservation")),
    ],
)
def test_a_call_without_full_usage_keeps_its_reservation(
    config_dir: Path, usage: dict[str, Any] | None, expected: tuple[float, str]
) -> None:
    """Visible text says nothing of reasoning tokens, so it is not priced."""
    arm = offline_arm(config_dir)
    pricing = Pricing(Price(input=1.0, output=1.0), arm.model)
    cost, source = pricing.cost({"usage": usage}, 0.25)
    assert (cost, source) == (pytest.approx(expected[0]), expected[1])


def test_cap_stops_production_and_resume_pays_once(
    tmp_path: Path, databases: dict[str, Path], export: Path, config_dir: Path
) -> None:
    """A capped arm stops within its cap; a resumed run sends only the rest.

    Every call costs its whole reservation, the worst a provider honouring
    the output cap can charge, and the spending still stays under the cap.
    """
    rows = {key: read_rows(path) for key, path in databases.items()}
    frame = build_frame(rows, ["parser", "exact"], load_export(export).kinds())
    sample = sample_from_body(make_sample(Tier("pilot", "files", 3, seed=1), frame))
    arm = offline_arm(config_dir)
    price = Price(input=1.0, output=1.0)
    prices = dataclasses.replace(
        load_prices(config_dir / "prices.json"), entries={arm.model.price: price}
    )
    pricing = Pricing(price, arm.model)
    root = tmp_path / "run"

    def run(ledger: Ledger, generator: FakeGenerator) -> dict[str, Any]:
        database = databases["exact"]
        return asyncio.run(
            generate_arm(arm, sample, database, root, ledger, prices, lambda: generator)
        )

    cap = 2.5 * pricing.reservation("Declaration name: x\n" * arm.model.group_size)
    with pytest.raises(SpendCapReached):
        run(Ledger({arm.id: cap}, 100.0), FullReservation(pricing))
    journal = CallJournal(arm_directory(root, arm.id))
    finished = sum(1 for _, finish in journal.calls() if finish)
    assert finished >= 1 and journal.charged() <= cap
    resumed = FullReservation(pricing)
    summary = run(Ledger({arm.id: 1e9}, 1e9), resumed)
    assert summary["stopped_by"] is None
    assert not summary["missing_graded"]
    assert resumed.calls == summary["calls"] - finished
