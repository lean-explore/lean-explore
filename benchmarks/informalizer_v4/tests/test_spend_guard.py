"""No code path builds a paying client without the plan, the confirmation and caps."""

import asyncio
import math
import subprocess
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.config import ModelSettings, Price
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.plan import (
    CONFIRM_VARIABLE,
    RefusedToSpend,
    SpendApproval,
)
from benchmarks.informalizer_v4.providers import FakeGenerator, build_generator
from benchmarks.informalizer_v4.tokens import character_counter
from lean_explore.util.text_generation import OpenRouterGenerator

PLAN_ID = "0123456789abcdef"
APPROVAL = SpendApproval(PLAN_ID, {"arm": 5.0, "uncapped": math.inf})


def settings(provider: str = "openrouter", **changes: Any) -> ModelSettings:
    """Paid settings with an output cap and, for OpenRouter, a pin."""
    values: dict[str, Any] = {
        "label": "arm",
        "provider": provider,
        "model": "test/model",
        "price": "p",
        "output_cap": 4096,
        "provider_pin": "deepseek" if provider == "openrouter" else None,
    }
    return ModelSettings(**{**values, **changes})


def build(role: ModelSettings, account: str = "arm", approval: Any = APPROVAL) -> Any:
    """Ask for a client the way the commands do."""
    return build_generator(role, character_counter(), account, approval)


@pytest.mark.usefixtures("no_network")
def test_a_paid_client_needs_every_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Approval, confirmation, a finite cap, bounds and a key, each in turn."""
    monkeypatch.delenv(CONFIRM_VARIABLE, raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for provider in ("openrouter", "codex-server"):
        with pytest.raises(RefusedToSpend, match="paid command"):
            build(settings(provider), approval=None)
        with pytest.raises(RefusedToSpend, match=CONFIRM_VARIABLE):
            build(settings(provider))
    monkeypatch.setenv(CONFIRM_VARIABLE, PLAN_ID)
    for account in ("uncapped", "unknown"):
        with pytest.raises(RefusedToSpend, match="no spending cap"):
            build(settings(), account)
    with pytest.raises(RefusedToSpend, match="output cap"):
        build(settings(output_cap=None))
    with pytest.raises(RefusedToSpend, match="provider_pin"):
        build(settings(provider_pin=None))
    with pytest.raises(RefusedToSpend, match="OPENROUTER_API_KEY is not set"):
        build(settings())
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert isinstance(build(settings()), OpenRouterGenerator)


def test_the_offline_provider_needs_nothing() -> None:
    """Fixture runs and tests build the fake provider without any approval."""
    assert isinstance(build(settings("fake"), approval=None), FakeGenerator)


def test_a_paid_provider_is_never_wrapped_with_unlimited_caps(tmp_path: Path) -> None:
    """An offline run's ledger cannot carry a paying client."""
    unlimited = Ledger({"arm": math.inf}, math.inf)
    pricing = Pricing(Price(input=1.0, output=1.0), settings())
    inner = FakeGenerator(character_counter())
    with pytest.raises(RefusedToSpend, match="finite caps"):
        JournaledGenerator(inner, CallJournal(tmp_path), unlimited, "arm", pricing)
    capped_account = Ledger({"arm": 1.0}, math.inf)
    with pytest.raises(RefusedToSpend, match="finite caps"):
        JournaledGenerator(inner, CallJournal(tmp_path), capped_account, "arm", pricing)
    offline = Pricing(Price(input=0.0, output=0.0), settings("fake"))
    JournaledGenerator(inner, CallJournal(tmp_path), unlimited, "arm", offline)


@pytest.mark.usefixtures("no_network")
def test_no_network_refuses_processes() -> None:
    """The fixture stops a process that could reach a provider on its own."""
    with pytest.raises(AssertionError, match="process"):
        subprocess.run(["true"], check=False)

    async def spawn() -> None:
        await asyncio.create_subprocess_exec("true")

    with pytest.raises(AssertionError, match="process"):
        asyncio.run(spawn())
