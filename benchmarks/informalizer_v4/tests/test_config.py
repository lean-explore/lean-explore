"""The arm matrix, assumptions, grading, prices and tiers load and validate."""

import json
from pathlib import Path

import pytest

from benchmarks.informalizer_v4.config import (
    CONFIG_DIRECTORY,
    load_arms,
    load_assumptions,
    load_grading,
    load_prices,
)
from benchmarks.informalizer_v4.tiers import (
    load_tiers,
)


def test_default_matrix_has_every_arm(config_dir: Path) -> None:
    """Terra at three efforts with groups of 8 and 16, DeepSeek at three efforts."""
    arms = load_arms(
        config_dir / "arms.json", load_assumptions(config_dir / "assumptions.json")
    )
    identifiers = [arm.id for arm in arms]
    assert len(identifiers) == 21
    assert identifiers[0] == "exact__deepseek-flash-1017__high__g8"
    for expected in (
        "exact__terra__none__g16",
        "parser__terra__low__g8",
        "exact__terra__high__g16",
        "exact__deepseek-flash-1017__none__g8",
        "parser__deepseek-flash-1017__high__g8",
        "main__deepseek-flash-1017__high__g8",
    ):
        assert expected in identifiers


def test_the_pilot_starts_with_deepseek_at_high_effort() -> None:
    """The shipped pilot list names real arms, DeepSeek high first, then Terra."""
    pilot = load_tiers(CONFIG_DIRECTORY / "tiers.json").tiers["pilot"].arms
    assert pilot == (
        "exact__deepseek-flash-1017__high__g8",
        "exact__terra__none__g8",
        "exact__terra__low__g8",
        "exact__terra__high__g8",
    )
    assumptions = load_assumptions(CONFIG_DIRECTORY / "assumptions.json")
    arms = load_arms(CONFIG_DIRECTORY / "arms.json", assumptions, list(pilot))
    assert [arm.id for arm in arms] == list(pilot)


def test_efforts_and_reasoning_assumptions(config_dir: Path) -> None:
    """Each arm passes its effort and carries its own reasoning figure."""
    arms = {
        arm.id: arm
        for arm in load_arms(
            config_dir / "arms.json", load_assumptions(config_dir / "assumptions.json")
        )
    }
    low = arms["exact__deepseek-flash-1017__low__g8"]
    assert low.model.reasoning_effort == "low"
    assert low.model.estimate.reasoning_tokens_per_declaration == 1400
    off = arms["exact__deepseek-flash-1017__none__g8"]
    assert off.model.reasoning_effort == "none"
    assert off.model.estimate.reasoning_tokens_per_declaration == 0
    assert not off.reasons
    terra = arms["exact__terra__none__g16"]
    assert terra.model.group_size == 16
    assert terra.model.estimate.request_overhead_tokens == 3000


def _matrix(tmp_path: Path, config_dir: Path, block: dict) -> Path:
    """An arms file with one matrix block."""
    raw = json.loads((config_dir / "arms.json").read_text())
    raw["matrix"] = [block]
    path = tmp_path / "arms-one.json"
    path.write_text(json.dumps(raw))
    return path


def test_codex_has_no_default_effort(tmp_path: Path, config_dir: Path) -> None:
    """The Codex provider always sends an effort, so ``default`` is refused."""
    path = _matrix(
        tmp_path,
        config_dir,
        {
            "model": "terra",
            "inputs": ["exact"],
            "efforts": ["default"],
            "group_sizes": [8],
        },
    )
    with pytest.raises(ValueError, match="does not take effort"):
        load_arms(path, load_assumptions(config_dir / "assumptions.json"))


def test_default_effort_sends_none(tmp_path: Path, config_dir: Path) -> None:
    """OpenRouter's ``default`` effort leaves the model's own default."""
    path = _matrix(
        tmp_path,
        config_dir,
        {
            "model": "deepseek-flash-1017",
            "inputs": ["exact"],
            "efforts": ["default"],
            "group_sizes": [8],
        },
    )
    (arm,) = load_arms(path, load_assumptions(config_dir / "assumptions.json"))
    assert arm.model.reasoning_effort is None
    assert arm.reasons


def test_selection_rejects_unknown_arms(config_dir: Path) -> None:
    """Selecting an arm that does not exist fails loudly."""
    assumptions = load_assumptions(config_dir / "assumptions.json")
    (arm,) = load_arms(config_dir / "arms.json", assumptions, ["exact__terra__low__g8"])
    assert arm.effort == "low"
    with pytest.raises(ValueError, match="no such arms"):
        load_arms(config_dir / "arms.json", assumptions, ["exact__terra__xhigh__g8"])


def test_grading_prices_and_tiers(config_dir: Path) -> None:
    """Grading takes its estimates from the assumptions; prices start unconfirmed."""
    grading = load_grading(
        config_dir / "grading.json", load_assumptions(config_dir / "assumptions.json")
    )
    assert grading.reviewer.estimate.reasoning_tokens_per_request == 2500
    assert grading.flag_rate_assumption == 0.12
    prices = load_prices(config_dir / "prices.json")
    assert not prices.confirmed
    with pytest.raises(ValueError, match="no price"):
        prices.price("missing/model")
    tiers = load_tiers(CONFIG_DIRECTORY / "tiers.json")
    assert tiers.tiers["certification"].looks == ((32188, 0), (57737, 1))
    assert tiers.tiers["pilot"].min_declarations == 700
