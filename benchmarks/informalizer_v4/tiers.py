"""Sample tiers and the targets they are judged against, from ``tiers.json``."""

from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.informalizer_v4.common import read_json


@dataclass(frozen=True)
class Tier:
    """One sample tier."""

    name: str
    design: str
    """``files`` (whole files) or ``declarations`` (stratified random)."""

    size: int
    """Files for ``files``, graded declarations for ``declarations``."""

    seed: int
    min_declarations: int = 0
    """Files design: keep drawing files until this many declarations."""

    supplement_per_class: int = 0
    looks: tuple[tuple[int, int], ...] = ()
    """Certification looks: (cumulative graded declarations, acceptance number)."""

    stage_size: int = 500
    """Declarations generated and graded per stage before the stopping check."""

    input_allocation: dict[str, int] = field(default_factory=dict)
    """Declarations design: graded declarations per parser-route input label
    (``wrong``, ``additions``, ``exact``) instead of proportional allocation;
    they sum to ``size``."""

    arms: tuple[str, ...] = ()
    """Arms the tier runs when ``--arms`` is not given, in launch order;
    empty runs every arm."""


@dataclass(frozen=True)
class TiersConfig:
    """Tier definitions and the targets they are judged against."""

    target_wrong_rate: float
    confidence: float
    population_declarations: int
    futility_minimum: int
    tiers: dict[str, Tier]
    population_files: int = 0
    """Files of the population, for projecting the files design."""


def load_tiers(path: Path) -> TiersConfig:
    """Read ``tiers.json``."""
    raw = read_json(path)
    tiers = {}
    for name, value in raw["tiers"].items():
        looks = tuple((int(n), int(a)) for n, a in value.pop("looks", ()))
        arms = tuple(str(arm) for arm in value.pop("arms", ()))
        tier = Tier(name=name, looks=looks, arms=arms, **value)
        if tier.design not in ("files", "declarations") or tier.size < 1:
            raise ValueError(f"tier {name}: unknown design or empty size")
        allocation = tier.input_allocation
        if allocation and (
            tier.design != "declarations" or sum(allocation.values()) != tier.size
        ):
            raise ValueError(
                f"tier {name}: input_allocation needs the declarations design "
                "and must sum to size"
            )
        tiers[name] = tier
    return TiersConfig(
        target_wrong_rate=raw["target_wrong_rate"],
        confidence=raw["confidence"],
        population_declarations=raw["population_declarations"],
        futility_minimum=raw.get("futility_minimum", 500),
        tiers=tiers,
        population_files=raw.get("population_files", 0),
    )
