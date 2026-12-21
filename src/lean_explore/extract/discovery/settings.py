"""Thresholds, limits, model and prices for repository discovery.

Every value has a default except the language model and its prices, which come
from a JSON settings file or from environment variables so that no model is
named in the code. Values read from the file are checked against the type of
the setting, so a mistyped value fails when the settings are loaded and not in
the middle of a stage.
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


@dataclass(frozen=True)
class DiscoverySettings:
    """Settings of every discovery stage.

    Attributes:
        search_query: GitHub search qualifiers that select Lean repositories.
        earliest_creation: First creation date the full listing covers.
        listing_tolerance: Share of the results GitHub counts that a listing
            may fail to return and still be complete.
        excluded_licence_markers: Substrings of SPDX identifiers that rule a
            licence out, such as NonCommercial and NoDerivatives.
        min_stars: Fewest stars a repository needs.
        min_size_kilobytes: Smallest repository size GitHub reports.
        max_size_kilobytes: Largest repository size GitHub reports.
        min_toolchain_minor: Oldest Lean 4 release accepted, as ``v4.<minor>``.
        min_declarations: Fewest declarations, of those source extraction
            stores, a repository needs.
        max_tree_paths: Most paths read from a commit's file listing.
        max_listing_bytes: Most bytes read from a commit's file listing; also
            the most bytes git may download for the commit's trees.
        max_lean_files: Repositories with more Lean files are not parsed.
        max_file_bytes: Largest Lean file fetched.
        max_source_bytes: Most bytes of Lean files written for one repository;
            also the most bytes git may download for them.
        git_timeout_seconds: Time one git command may take.
        parse_timeout_seconds: Time parsing one repository may take.
        copy_share: Share of Lean files in a registered package's module
            directories above which a repository counts as a copy of it.
        generated_share: Share of files or declarations with numbered names
            above which a large repository counts as generated.
        max_attempts: Failed attempts on one input after which a repository is
            parked.
        retry_backoff_hours: Wait after the first failure; doubled after each
            further one.
        max_stage_failure_share: Share of a stage's repositories that may fail
            before the stage exits with an error.
        declaration_cap: Most declarations the index build may take from one
            repository; written into every registry entry.
        new_declaration_budget: Most declarations, after the cap, that one
            report may add to the registry through newly selected packages.
        review_declarations: A newly selected package with more declarations
            is held for review instead of entering the registry.
        approved_repositories: Lowercase ``owner/name`` of repositories that
            were reviewed and are never held.
        max_not_probed_share: Share of repositories without a probe above
            which the registry is not replaced.
        max_not_parsed_share: The same for repositories not parsed yet.
        max_fetch_failed_share: The same for repositories whose fetch, read or
            parse failed.
        max_selected_drop_share: Share of the previous registry's packages
            that may disappear before the registry is not replaced.
        readme_characters: Length of the README excerpt in prompts.
        statement_samples: Number of declaration statements in prompts.
        statement_characters: Length of each statement in prompts.
        index_categories: Categories that may be indexed after classification.
        min_quality: Lowest quality score that may be indexed.
        reclassify_after_days: Age after which a cached verdict is refreshed.
        reclassify_spread_days: Days over which the refresh of verdicts of the
            same age is spread.
        max_answer_tokens: Most tokens one model answer may take, counting
            what a reasoning model spends before it answers.
        model: OpenRouter model identifier for classification.
        prices: Prices of that model.
        characters_per_token: Ratio used to estimate prompt tokens.
        expected_output_tokens: Estimated length of one answer in tokens.
    """

    search_query: str = "language:Lean"
    earliest_creation: str = "2013-01-01"
    listing_tolerance: float = 0.02
    excluded_licence_markers: tuple[str, ...] = ("-NC", "-ND")
    min_stars: int = 0
    min_size_kilobytes: int = 8
    max_size_kilobytes: int = 4_000_000
    min_toolchain_minor: int = 9
    min_declarations: int = 25
    max_tree_paths: int = 200_000
    max_listing_bytes: int = 32_000_000
    max_lean_files: int = 20000
    max_file_bytes: int = 2_000_000
    max_source_bytes: int = 300_000_000
    git_timeout_seconds: int = 600
    parse_timeout_seconds: int = 900
    copy_share: float = 0.5
    generated_share: float = 0.8
    max_attempts: int = 4
    retry_backoff_hours: float = 12.0
    max_stage_failure_share: float = 0.2
    declaration_cap: int = 10000
    new_declaration_budget: int = 50000
    review_declarations: int = 25000
    approved_repositories: tuple[str, ...] = ()
    max_not_probed_share: float = 0.05
    max_not_parsed_share: float = 0.05
    max_fetch_failed_share: float = 0.05
    max_selected_drop_share: float = 0.2
    readme_characters: int = 1500
    statement_samples: int = 12
    statement_characters: int = 240
    index_categories: tuple[str, ...] = ("library", "formalization", "software")
    min_quality: int = 3
    reclassify_after_days: int = 30
    reclassify_spread_days: int = 14
    max_answer_tokens: int = 1000
    model: str | None = None
    prices: Prices = field(default_factory=Prices)
    characters_per_token: float = 3.2
    expected_output_tokens: int = 90


def _number(name: str, value: object, integer: bool) -> int | float:
    """Check that a JSON value is a non-negative number of the wanted kind."""
    wanted = "an integer" if integer else "a number"
    if isinstance(value, bool) or not isinstance(
        value, int if integer else (int, float)
    ):
        raise ValueError(f"Setting {name} must be {wanted}, not {value!r}")
    if value < 0:
        raise ValueError(f"Setting {name} must not be negative")
    return value if integer else float(value)


def _strings(name: str, value: object) -> tuple[str, ...]:
    """Check that a JSON value is a list of strings."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Setting {name} must be a list of strings, not {value!r}")
    return tuple(value)


def _prices(value: object) -> Prices:
    """Check that a JSON value is an object of known prices."""
    if not isinstance(value, dict):
        raise ValueError(f"Setting prices must be an object, not {value!r}")
    known = {item.name for item in fields(Prices)}
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"Unknown prices: {', '.join(unknown)}")
    return Prices(
        **{
            name: float(_number(f"prices.{name}", price, integer=False))
            for name, price in value.items()
        }
    )


def _coerce(name: str, value: object, default: object) -> object:
    """Check a JSON value against the type of the setting's default."""
    if name == "prices":
        return _prices(value)
    if name == "model":
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Setting model must be a string, not {value!r}")
        return value
    if isinstance(default, tuple):
        return _strings(name, value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f"Setting {name} must be a string, not {value!r}")
        return value
    return _number(name, value, integer=isinstance(default, int))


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
        ValueError: If the file is not a JSON object, names a setting that
            does not exist or gives one a value of the wrong type.
    """
    values: dict[str, Any] = {}
    settings_path = path or os.getenv(SETTINGS_ENVIRONMENT_VARIABLE)
    if settings_path:
        raw = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("The discovery settings file must hold a JSON object")
        defaults = {
            item.name: getattr(DiscoverySettings(), item.name)
            for item in fields(DiscoverySettings)
        }
        unknown = sorted(set(raw) - set(defaults))
        if unknown:
            raise ValueError(f"Unknown discovery settings: {', '.join(unknown)}")
        values = {
            name: _coerce(name, value, defaults[name]) for name, value in raw.items()
        }
    model = os.getenv(MODEL_ENVIRONMENT_VARIABLE)
    if model:
        values["model"] = model
    return DiscoverySettings(**values)
