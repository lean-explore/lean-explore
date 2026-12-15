"""Thresholds, model and prices for repository discovery.

Every value has a default except the language model and its prices, which come
from a JSON settings file or from environment variables so that no model is
named in the code.
"""

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

MODEL_ENVIRONMENT_VARIABLE = "LEAN_EXPLORE_DISCOVERY_MODEL"
SETTINGS_ENVIRONMENT_VARIABLE = "LEAN_EXPLORE_DISCOVERY_SETTINGS"


@dataclass(frozen=True)
class Prices:
    """Language model prices in US dollars per million tokens."""

    input: float = 0.0
    output: float = 0.0
    cached_input: float = 0.0
    batch_input: float = 0.0
    batch_output: float = 0.0


@dataclass(frozen=True)
class DiscoverySettings:
    """Settings of every discovery stage.

    Attributes:
        search_query: GitHub search qualifiers that select Lean repositories.
        earliest_creation: First creation date the full listing covers.
        excluded_licence_markers: Substrings of SPDX identifiers that rule a
            licence out, such as NonCommercial and NoDerivatives.
        min_stars: Fewest stars a repository needs.
        min_size_kilobytes: Smallest repository size GitHub reports.
        min_toolchain_minor: Oldest Lean 4 release accepted, as ``v4.<minor>``.
        min_declarations: Fewest declarations, of those source extraction
            stores, a repository needs.
        max_lean_files: Repositories with more Lean files are not parsed.
        copy_share: Share of Lean files under a registered package's directory
            above which a repository counts as a copy of that package.
        generated_share: Share of files or declarations with numbered names
            above which a large repository counts as generated.
        declaration_cap: Most declarations indexed from one repository, used
            for the volume estimate.
        readme_characters: Length of the README excerpt in prompts.
        statement_samples: Number of declaration statements in prompts.
        statement_characters: Length of each statement in prompts.
        index_categories: Categories that may be indexed after classification.
        min_quality: Lowest quality score that may be indexed.
        reclassify_after_days: Age after which a cached verdict is refreshed.
        model: OpenRouter model identifier for classification.
        prices: Prices of that model.
        characters_per_token: Ratio used to estimate prompt tokens.
        expected_output_tokens: Estimated length of one answer in tokens.
    """

    search_query: str = "language:Lean"
    earliest_creation: str = "2013-01-01"
    excluded_licence_markers: tuple[str, ...] = ("-NC", "-ND")
    min_stars: int = 0
    min_size_kilobytes: int = 8
    min_toolchain_minor: int = 9
    min_declarations: int = 25
    max_lean_files: int = 20000
    copy_share: float = 0.5
    generated_share: float = 0.8
    declaration_cap: int = 10000
    readme_characters: int = 1500
    statement_samples: int = 12
    statement_characters: int = 240
    index_categories: tuple[str, ...] = ("library", "formalization", "software")
    min_quality: int = 3
    reclassify_after_days: int = 30
    model: str | None = None
    prices: Prices = field(default_factory=Prices)
    characters_per_token: float = 3.2
    expected_output_tokens: int = 90


def _coerce(name: str, value: Any) -> Any:
    """Convert a JSON value to the type the settings field expects."""
    if name == "prices":
        return Prices(**value)
    if isinstance(value, list):
        return tuple(value)
    return value


def load_settings(path: Path | None = None) -> DiscoverySettings:
    """Read settings from a JSON file and the environment.

    The file is ``path``, else the one named by ``LEAN_EXPLORE_DISCOVERY_SETTINGS``;
    without either, the defaults apply. ``LEAN_EXPLORE_DISCOVERY_MODEL`` overrides
    the model of the file.

    Args:
        path: Optional settings file.

    Returns:
        The settings.

    Raises:
        ValueError: If the file names a setting that does not exist.
    """
    values: dict[str, Any] = {}
    settings_path = path or os.getenv(SETTINGS_ENVIRONMENT_VARIABLE)
    if settings_path:
        raw = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        known = {item.name for item in fields(DiscoverySettings)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown discovery settings: {', '.join(unknown)}")
        values = {name: _coerce(name, value) for name, value in raw.items()}
    model = os.getenv(MODEL_ENVIRONMENT_VARIABLE)
    if model:
        values["model"] = model
    return DiscoverySettings(**values)
