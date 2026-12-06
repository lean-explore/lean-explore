"""Each request's cost is bounded before it is sent, and a breach stops the run."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4.calls import (
    PROMPT_MARGIN_TOKENS,
    JournaledGenerator,
    Pricing,
    SpendBoundBroken,
    reservation_for,
)
from benchmarks.informalizer_v4.config import (
    ModelSettings,
    Price,
    load_arms,
    load_assumptions,
    load_grading,
)
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.providers import (
    ProviderMismatch,
    RecordingOpenRouterClient,
)
from benchmarks.informalizer_v4.tests.openrouter_fakes import (
    ScriptedClient,
    completion,
)
from lean_explore.util.text_generation import OpenRouterGenerator

PRICE = Price(input=2.0, output=10.0)


def pinned(**changes: Any) -> ModelSettings:
    """OpenRouter settings pinned to DeepSeek with a 4,096-token cap."""
    values: dict[str, Any] = {
        "label": "arm",
        "provider": "openrouter",
        "model": "test/model",
        "price": "p",
        "output_cap": 4096,
        "provider_pin": "deepseek",
    }
    return ModelSettings(**{**values, **changes})


def generator(
    directory: Path, outcomes: list[object], settings: ModelSettings
) -> tuple[JournaledGenerator, ScriptedClient]:
    """A journaled OpenRouter generator over a scripted client."""
    client = ScriptedClient(outcomes)
    inner = OpenRouterGenerator(
        settings.model,
        "high",
        client=RecordingOpenRouterClient(settings, client),  # type: ignore[arg-type]
    )
    wrapped = JournaledGenerator(
        inner,
        CallJournal(directory),
        Ledger({"arm": 10.0}, 10.0),
        "arm",
        Pricing(PRICE, settings),
    )
    return wrapped, client


def test_reservation_is_prompt_bytes_and_output_cap() -> None:
    """Hand-computed: 20 bytes of prompt, 4,096 output tokens."""
    settings = pinned()
    expected = ((20 + PROMPT_MARGIN_TOKENS) * 2.0 + 4096 * 10.0) / 1e6
    assert Pricing(PRICE, settings).reservation("é" * 10) == pytest.approx(expected)
    with pytest.raises(ValueError, match="no output cap"):
        reservation_for(20, pinned(output_cap=None), PRICE)


def test_request_carries_the_cap_and_the_pin(tmp_path: Path) -> None:
    """The cap goes out as max_tokens; fallbacks to other providers are off."""
    wrapped, client = generator(tmp_path, [completion("answer")], pinned())
    assert asyncio.run(wrapped.generate("Declaration name: a\n")) == "answer"
    (request,) = client.completions.requests
    assert request["max_tokens"] == 4096
    assert request["extra_body"]["provider"] == {
        "only": ["deepseek"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert request["extra_body"]["reasoning"] == {"effort": "high"}
    smaller = RecordingOpenRouterClient(pinned()).request("m", [], 0.0, 1000)
    assert smaller["max_tokens"] == 1000


@pytest.mark.parametrize("served", ["Novita", None])
def test_another_provider_stops_the_run(tmp_path: Path, served: str | None) -> None:
    """The answer is discarded, the call is journaled and paid, and the run stops."""
    wrapped, _ = generator(tmp_path, [completion("answer", provider=served)], pinned())
    with pytest.raises(ProviderMismatch):
        asyncio.run(wrapped.generate("Declaration name: a\n"))
    ((_, finish),) = CallJournal(tmp_path).calls()
    assert finish is not None and finish["text"] is None
    assert finish["cost_usd"] == pytest.approx(0.001)
    assert wrapped.ledger.committed["arm"] == pytest.approx(0.001)


def test_provider_names_compare_without_case_or_punctuation(tmp_path: Path) -> None:
    """A slug matches its display name; an explicit name overrides the pin."""
    settings = pinned(provider_pin="novita", provider_name="NovitaAI")
    wrapped, _ = generator(tmp_path, [completion("ok", provider="Novita AI")], settings)
    assert asyncio.run(wrapped.generate("Declaration name: a\n")) == "ok"


def test_a_call_costing_more_than_its_reservation_stops_the_run(
    tmp_path: Path,
) -> None:
    """A reported cost above the bound is journaled and settled, then stops."""
    wrapped, _ = generator(tmp_path, [completion("answer", cost=5.0)], pinned())
    with pytest.raises(SpendBoundBroken, match="more than"):
        asyncio.run(wrapped.generate("Declaration name: a\n"))
    assert wrapped.ledger.committed["arm"] == pytest.approx(5.0)


def test_paid_roles_need_a_cap_and_a_pin(tmp_path: Path, config_dir: Path) -> None:
    """Arms size their cap by effort and group size; missing bounds fail loading."""
    assumptions = load_assumptions(config_dir / "assumptions.json")
    arms = load_arms(config_dir / "arms.json", assumptions)
    raw = json.loads((config_dir / "arms.json").read_text(encoding="utf-8"))
    for arm in arms:
        per = raw["models"][arm.model_key]["output_cap_per_declaration"][arm.effort]
        assert arm.model.output_cap == per * arm.model.group_size
    deepseek = raw["models"]["deepseek-flash-1017"]
    del deepseek["output_cap_per_declaration"]["high"]
    (config_dir / "arms.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="needs an output cap"):
        load_arms(config_dir / "arms.json", assumptions)
    del deepseek["provider_pin"]
    deepseek["output_cap_per_declaration"]["high"] = 4096
    (config_dir / "arms.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="provider_pin"):
        load_arms(config_dir / "arms.json", assumptions)
    grading = json.loads((config_dir / "grading.json").read_text(encoding="utf-8"))
    del grading["reviewer"]["provider_pin"]
    (tmp_path / "grading.json").write_text(json.dumps(grading), encoding="utf-8")
    with pytest.raises(ValueError, match="provider_pin"):
        load_grading(tmp_path / "grading.json", assumptions)


def test_a_zero_price_is_refused_for_a_role_billed_per_token() -> None:
    """Only an entry marked subscription or free may list a zero price."""
    with pytest.raises(ValueError, match="at zero"):
        Pricing(Price(input=0.0, output=10.0), pinned())
    Pricing(Price(input=0.0, output=0.0, billing="subscription"), pinned())
    Pricing(Price(input=0.0, output=0.0, billing="free"), pinned())
    Pricing(Price(input=0.0, output=0.0), pinned(provider="fake"))
    with pytest.raises(ValueError, match="negative"):
        Price(input=-1.0, output=1.0)
    with pytest.raises(ValueError, match="billing"):
        Price(input=1.0, output=1.0, billing="monthly")
