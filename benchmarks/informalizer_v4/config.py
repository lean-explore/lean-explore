"""Read and validate the benchmark's JSON configuration files.

``arms.json`` names the generation models and the arm matrix (input route,
model, reasoning effort, group size), ``grading.json`` the two grader stages,
``assumptions.json`` the token figures a dry run cannot measure, ``prices.json``
the prices every estimate and spend guard uses, and ``tiers.json`` the sample
sizes, seeds and stopping rule. Paths to databases and exports are
command-line arguments, not configuration.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import read_json, sha256_file

CONFIG_DIRECTORY = Path(__file__).parent / "config"
"""Default location of the configuration files."""

INPUTS = ("parser", "exact", "main")
"""Input databases an arm can read: V4 parser route, V4 exact route, main."""

PROVIDER_EFFORTS = {
    "openrouter": ("none", "minimal", "low", "medium", "high", "xhigh", "default"),
    "codex-server": ("none", "minimal", "low", "medium", "high", "xhigh"),
    "fake": ("none", "minimal", "low", "medium", "high", "xhigh", "default"),
}
"""Reasoning efforts each provider passes on, as production sends them.

OpenRouter sends ``reasoning.effort`` when an effort is given; ``none``
switches reasoning off and ``default`` sends nothing, which leaves the
model's own default (DeepSeek Flash reasons by default). Both Codex providers
send the effort with every turn and treat no effort as ``none``, so they have
no separate default. Whether a model honours each level is the model's
matter; the journal records the reasoning tokens it actually used.
"""

PROVIDERS = tuple(PROVIDER_EFFORTS)
"""Providers whose token usage the benchmark can record."""


@dataclass(frozen=True)
class EstimateAssumptions:
    """Quantities a dry run cannot measure, stated so the owner can check them."""

    output_tokens_per_declaration: int = 180
    """Visible answer tokens per described declaration, JSON key included."""

    reasoning_tokens_per_declaration: int = 0
    """Hidden reasoning tokens per described declaration."""

    request_overhead_tokens: int = 0
    """Tokens a provider adds to every request, such as a tool's own context."""

    output_tokens_per_request: int = 0
    """Visible answer tokens per grading request."""

    reasoning_tokens_per_request: int = 0
    """Hidden reasoning tokens per grading request."""


@dataclass(frozen=True)
class ModelSettings:
    """How one role sends its requests."""

    label: str
    provider: str
    model: str
    price: str
    """Key of this model's entry in ``prices.json``."""

    reasoning_effort: str | None = None
    """Effort passed to production's generator; None is the provider default."""

    temperature: float | None = 0.3
    """None sends no temperature, for models that refuse one."""

    group_size: int = 8
    """Declarations per request (generation only)."""

    max_concurrent: int = 8
    output_cap: int | None = None
    """Output tokens one request may produce, reasoning included.

    OpenRouter receives it as ``max_tokens``, which bounds reasoning and
    answer together. Codex cannot limit a turn, so for ``codex-server`` the
    cap is reserved but not sent. Every paid role needs one; a generation
    arm's comes from ``output_cap_per_declaration`` in ``arms.json``."""

    provider_pin: str | None = None
    """OpenRouter provider slug to require, with fallbacks disabled; every
    OpenRouter role needs one."""

    provider_name: str | None = None
    """Provider the response must name; by default the pin. Both are compared
    without case or punctuation."""

    attempts_per_call: int = 1
    """Attempts of one call before it is reported as failed."""

    max_attempts_per_prompt: int = 3
    """Attempts of one prompt across resumed runs; transient failures and
    calls that never finished do not count."""

    transient_retries: int = 6
    """Transient failures of one call retried after a pause before it is
    reported as failed."""

    estimate: EstimateAssumptions = field(default_factory=EstimateAssumptions)

    def __post_init__(self) -> None:
        """Reject settings that would make a run ill-defined."""
        if self.provider not in PROVIDERS:
            raise ValueError(f"{self.label}: provider must be one of {PROVIDERS}")
        if not self.model.strip() or not self.price.strip():
            raise ValueError(f"{self.label}: model and price must be named")
        positive = (
            self.group_size,
            self.max_concurrent,
            self.attempts_per_call,
            self.max_attempts_per_prompt,
        )
        if min(positive) < 1 or (self.output_cap is not None and self.output_cap < 1):
            raise ValueError(f"{self.label}: counts and limits must be positive")
        if self.transient_retries < 0:
            raise ValueError(f"{self.label}: transient_retries must not be negative")

    def unbounded(self) -> str | None:
        """Say what keeps a paid role's spending per request unbounded, if anything.

        A paid role needs an output cap, and an OpenRouter role a provider
        pin, so that each request's cost is known before it is sent.
        """
        if self.provider == "fake":
            return None
        if self.output_cap is None:
            return (
                f"{self.label}: a paid role needs an output cap (output_cap, or "
                "output_cap_per_declaration for its effort in arms.json)"
            )
        if self.provider == "openrouter" and not self.provider_pin:
            return f"{self.label}: an OpenRouter role needs provider_pin"
        return None


@dataclass(frozen=True)
class Arm:
    """One generation arm: input route, model, reasoning effort, group size."""

    input: str
    model_key: str
    """Label of the model in ``arms.json``."""

    effort: str
    """Effort as configured; ``default`` means none is sent."""

    model: ModelSettings

    @property
    def id(self) -> str:
        """Directory-safe identifier, such as ``exact__terra__none__g16``."""
        return (
            f"{self.input}__{self.model_key}__{self.effort}__g{self.model.group_size}"
        )

    @property
    def reasons(self) -> bool:
        """Whether the arm asks the model to reason."""
        return self.effort != "none"


def _settings(label: str, raw: Mapping[str, Any]) -> ModelSettings:
    """Build model settings from a JSON object, rejecting unknown keys."""
    known = {item.name for item in fields(ModelSettings)} - {"label", "estimate"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{label}: unknown settings {sorted(unknown)}")
    return ModelSettings(label=label, **raw)


def load_assumptions(path: Path) -> dict[str, Any]:
    """Read ``assumptions.json``."""
    return dict(read_json(path))


def generation_assumptions(
    assumptions: Mapping[str, Any], model_key: str, effort: str
) -> EstimateAssumptions:
    """Token assumptions of one generation model at one effort.

    Raises:
        ValueError: If the file has no reasoning figure for that effort.
    """
    entry = assumptions["generation"].get(model_key)
    if entry is None or effort not in entry["reasoning_tokens_per_declaration"]:
        raise ValueError(f"assumptions.json has no figures for {model_key} at {effort}")
    return EstimateAssumptions(
        output_tokens_per_declaration=entry["output_tokens_per_declaration"],
        reasoning_tokens_per_declaration=entry["reasoning_tokens_per_declaration"][
            effort
        ],
        request_overhead_tokens=entry.get("request_overhead_tokens", 0),
    )


def _expand(raw: Mapping[str, Any]) -> list[tuple[str, str, str, int]]:
    """List (input, model, effort, group size) for every arm the file names."""
    entries = []
    for block in raw["matrix"]:
        for input_name in block["inputs"]:
            for effort in block["efforts"]:
                for group_size in block["group_sizes"]:
                    entries.append(
                        (input_name, block["model"], effort, int(group_size))
                    )
    return entries


def arm_settings(
    key: str,
    raw: Mapping[str, Any],
    effort: str,
    group_size: int,
    assumptions: Mapping[str, Any],
) -> ModelSettings:
    """Settings of one arm, with an output cap sized for its effort and group.

    A model's ``output_cap_per_declaration`` gives, for each effort, the
    output tokens one declaration may take, reasoning included; an arm's cap
    is that figure times its group size.

    Raises:
        ValueError: If the effort is unknown to the provider, or a paid
            model has no cap for it.
    """
    entry = dict(raw)
    per_declaration = dict(entry.pop("output_cap_per_declaration", None) or {})
    if "output_cap" in entry:
        raise ValueError(f"{key}: give output_cap_per_declaration by effort instead")
    cap = per_declaration.get(effort)
    settings = _settings(
        f"{key}__{effort}__g{group_size}",
        {
            **entry,
            "reasoning_effort": None if effort == "default" else effort,
            "group_size": group_size,
            "output_cap": None if cap is None else int(cap) * group_size,
        },
    )
    if effort not in PROVIDER_EFFORTS[settings.provider]:
        raise ValueError(f"{key}: {settings.provider} does not take effort {effort!r}")
    problem = settings.unbounded()
    if problem:
        raise ValueError(f"arms.json: {problem}")
    return dataclasses.replace(
        settings, estimate=generation_assumptions(assumptions, key, effort)
    )


def load_arms(
    path: Path, assumptions: Mapping[str, Any], selected: Sequence[str] | None = None
) -> list[Arm]:
    """Read the arm matrix.

    Args:
        path: ``arms.json``.
        assumptions: Contents of ``assumptions.json``.
        selected: Arm identifiers to keep; None keeps every arm.

    Returns:
        The arms, in file order.

    Raises:
        ValueError: If an arm names an unknown input, model or effort, has no
            output cap or provider pin it needs, appears twice, or a selected
            arm does not exist.
    """
    raw = read_json(path)
    models = {
        label: value
        for label, value in raw["models"].items()
        if not label.startswith("_")
    }
    arms = []
    for input_name, key, effort, group_size in _expand(raw):
        if input_name not in INPUTS or key not in models:
            raise ValueError(f"unknown input or model: {input_name}, {key}")
        settings = arm_settings(key, models[key], effort, group_size, assumptions)
        arms.append(Arm(input_name, key, effort, settings))
    identifiers = [arm.id for arm in arms]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("an arm is listed twice")
    if selected:
        missing = set(selected) - set(identifiers)
        if missing:
            raise ValueError(f"no such arms: {sorted(missing)}")
        arms = [arm for arm in arms if arm.id in selected]
    return arms


@dataclass(frozen=True)
class PacketSettings:
    """What a grader is shown besides the description."""

    max_terms: int = 12
    max_term_characters: int = 700
    max_signature_characters: int = 4000
    max_value_characters: int = 1500
    max_fields: int = 24
    include_docstring: bool = False


@dataclass(frozen=True)
class GradingConfig:
    """The two grader stages and the audit of unflagged descriptions."""

    first_pass: ModelSettings
    reviewer: ModelSettings
    first_pass_votes: int = 1
    """A description is flagged when any first-pass vote is not faithful."""

    escalation_votes: int = 3
    """Reviewer votes on an item whose first review is not faithful."""

    audit_fraction: float = 0.05
    """Chance that an unflagged description is also sent to the reviewer.

    Each description is drawn independently from a hash of its identifier,
    so the audit stays the same random subset when a staged run grows."""

    audit_seed: int = 7
    packet: PacketSettings = field(default_factory=PacketSettings)
    flag_rate_assumption: float = 0.12
    """Share of descriptions the first pass flags, for estimates only."""

    escalation_rate_assumption: float = 0.4
    """Share of reviewed items escalated, for estimates only."""


def load_grading(path: Path, assumptions: Mapping[str, Any]) -> GradingConfig:
    """Read ``grading.json``, with estimate figures from ``assumptions.json``."""
    raw = dict(read_json(path))
    raw.pop("_comment", None)
    figures = assumptions["grading"]
    stages = {}
    for stage in ("first_pass", "reviewer"):
        settings = _settings(stage, raw.pop(stage))
        problem = settings.unbounded()
        if problem:
            raise ValueError(f"grading.json: {problem}")
        estimate = EstimateAssumptions(**figures[stage])
        stages[stage] = dataclasses.replace(settings, estimate=estimate)
    packet = PacketSettings(**raw.pop("packet", {}))
    config = GradingConfig(
        stages["first_pass"],
        stages["reviewer"],
        packet=packet,
        flag_rate_assumption=figures["flag_rate"],
        escalation_rate_assumption=figures["escalation_rate"],
        **raw,
    )
    if config.first_pass_votes < 1 or config.escalation_votes < 1:
        raise ValueError("vote counts must be positive")
    if not 0 <= config.audit_fraction <= 1:
        raise ValueError("audit_fraction must lie in [0, 1]")
    return config


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens."""

    input: float
    output: float
    cached_input: float | None = None
    source: str = ""


@dataclass(frozen=True)
class Prices:
    """The prices file, with when, where and whether its prices were checked."""

    as_of: str
    source: str
    status: str
    entries: dict[str, Price]
    sha256: str

    @property
    def confirmed(self) -> bool:
        """Whether the owner marked the prices as checked."""
        return self.status == "confirmed"

    def price(self, key: str) -> Price:
        """Return one model's price, failing loudly when it is missing."""
        if key not in self.entries:
            raise ValueError(f"prices.json has no price for {key!r}")
        return self.entries[key]


def load_prices(path: Path) -> Prices:
    """Read ``prices.json``; every entry needs input and output prices."""
    raw = read_json(path)
    entries = {
        key: Price(**value)
        for key, value in raw["per_million_tokens"].items()
        if not key.startswith("_")
    }
    if not raw.get("as_of") or not raw.get("source"):
        raise ValueError("prices.json needs as_of and source")
    return Prices(
        raw["as_of"], raw["source"], raw["status"], entries, sha256_file(path)
    )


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
        tier = Tier(name=name, looks=looks, **value)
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
