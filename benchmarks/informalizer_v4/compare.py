"""Paired comparisons of arms and the reasoning-by-input interaction.

Every arm describes the same sampled declarations, so arms are compared on
the declarations they share: the exact McNemar test uses the declarations
wrong in one arm and not in the other. With whole files sampled, errors may
cluster within a file, so each test is repeated over files, which are
independent.
"""

import itertools
from collections import Counter
from collections.abc import Mapping
from typing import Any

from benchmarks.informalizer_v4.input_status import STATUSES
from benchmarks.informalizer_v4.sample import Sample
from benchmarks.informalizer_v4.stats import mcnemar_exact

FACTORS = ("input", "model_key", "effort", "group_size")
"""What an arm fixes; one-factor pairs differ in exactly one of these."""


def paired_comparison(
    first: Mapping[str, str], second: Mapping[str, str]
) -> dict[str, Any]:
    """Exact McNemar test of wrong verdicts on the declarations both arms share."""
    common = [
        name
        for name in first
        if name in second and "no_reference" not in (first[name], second[name])
    ]
    only_first = sum(1 for n in common if first[n] == "wrong" != second[n])
    only_second = sum(1 for n in common if second[n] == "wrong" != first[n])
    both = sum(1 for n in common if first[n] == "wrong" == second[n])
    return {
        "pairs": len(common),
        "only_first": only_first,
        "only_second": only_second,
        "both": both,
        "p_value": mcnemar_exact(only_first, only_second),
    }


def file_sign_test(
    first: Mapping[str, str], second: Mapping[str, str], modules: Mapping[str, str]
) -> dict[str, Any]:
    """Sign test over files of the difference in wrong counts."""
    difference: Counter[str] = Counter()
    for name, verdict in first.items():
        if name in second:
            change = int(verdict == "wrong") - int(second[name] == "wrong")
            difference[modules.get(name, "unknown")] += change
    more_first = sum(1 for d in difference.values() if d > 0)
    more_second = sum(1 for d in difference.values() if d < 0)
    return {
        "files_more_wrong_in_first": more_first,
        "files_more_wrong_in_second": more_second,
        "p_value": mcnemar_exact(more_first, more_second),
    }


def one_factor_pairs(
    summaries: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, str, str]]:
    """Pairs of arms that differ in exactly one factor, with that factor."""
    pairs = []
    for first, second in itertools.combinations(sorted(summaries), 2):
        differ = [f for f in FACTORS if summaries[first][f] != summaries[second][f]]
        if len(differ) == 1:
            pairs.append((first, second, differ[0]))
    return pairs


def comparisons(
    table: Mapping[str, Mapping[str, str]],
    summaries: Mapping[str, Mapping[str, Any]],
    sample: Sample,
) -> list[dict[str, Any]]:
    """Paired tests of every pair of arms that differ in one factor."""
    results = []
    for first, second, factor in one_factor_pairs(summaries):
        a, b = table.get(first, {}), table.get(second, {})
        result: dict[str, Any] = {"first": first, "second": second, "factor": factor}
        result.update(paired_comparison(a, b))
        if sample.design == "files":
            result["by_file"] = file_sign_test(a, b, sample.modules)
        results.append(result)
    return results


def interaction_tests(
    table: Mapping[str, Mapping[str, str]],
    summaries: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Does reasoning help less once inputs are exact?

    For each model, reasoning effort and group size with all four arms
    (parser and exact route, reasoning off and on), every shared
    declaration gets the contrast (parser off - parser on) - (exact off -
    exact on) of its wrong indicators. A sign test on the non-zero
    contrasts, the exact McNemar test on them, tests whether the benefit of
    reasoning differs between the routes. When ``modules`` is given (whole
    files were sampled), the same test runs on each file's summed contrast.
    """
    index = {tuple(s[f] for f in FACTORS): arm for arm, s in summaries.items()}
    results = []
    for route, model, effort, group in sorted(index):
        if route != "parser" or effort == "none":
            continue
        keys = {
            "parser_off": ("parser", model, "none", group),
            "parser_on": ("parser", model, effort, group),
            "exact_off": ("exact", model, "none", group),
            "exact_on": ("exact", model, effort, group),
        }
        if all(key in index for key in keys.values()):
            arms = {label: index[key] for label, key in keys.items()}
            results.append(_interaction(table, (model, effort, group), arms, modules))
    return results


def _interaction(
    table: Mapping[str, Mapping[str, str]],
    setting: tuple[str, str, int],
    arms: Mapping[str, str],
    modules: Mapping[str, str] | None,
) -> dict[str, Any]:
    """The interaction contrast of one model, effort and group size."""
    verdicts = {label: table.get(arm, {}) for label, arm in arms.items()}
    shared = set.intersection(*(set(v) for v in verdicts.values()))
    names = sorted(
        n for n in shared if all(v[n] != "no_reference" for v in verdicts.values())
    )

    def wrong(label: str, name: str) -> int:
        return int(verdicts[label][name] == "wrong")

    contrasts = [
        (wrong("parser_off", n) - wrong("parser_on", n))
        - (wrong("exact_off", n) - wrong("exact_on", n))
        for n in names
    ]
    positive = sum(1 for c in contrasts if c > 0)
    negative = sum(1 for c in contrasts if c < 0)
    result: dict[str, Any] = {
        "model": setting[0],
        "effort": setting[1],
        "group_size": setting[2],
        "arms": dict(arms),
        "declarations": len(names),
        "wrong": {label: sum(wrong(label, n) for n in names) for label in arms},
        "reasoning_helps_more_on_parser": positive,
        "reasoning_helps_more_on_exact": negative,
        "p_value": mcnemar_exact(positive, negative),
    }
    if modules is not None:
        result["by_file"] = _by_file(names, contrasts, modules)
    return result


def _by_file(
    names: list[str], contrasts: list[int], modules: Mapping[str, str]
) -> dict[str, Any]:
    """The interaction sign test over files' summed contrasts."""
    by_file: Counter[str] = Counter()
    for name, contrast in zip(names, contrasts):
        by_file[modules.get(name, "unknown")] += contrast
    files_parser = sum(1 for c in by_file.values() if c > 0)
    files_exact = sum(1 for c in by_file.values() if c < 0)
    return {
        "files_reasoning_helps_more_on_parser": files_parser,
        "files_reasoning_helps_more_on_exact": files_exact,
        "p_value": mcnemar_exact(files_parser, files_exact),
    }


def route_pairs_by_input(
    table: Mapping[str, Mapping[str, str]],
    summaries: Mapping[str, Mapping[str, Any]],
    sample: Sample,
) -> dict[str, list[dict[str, Any]]]:
    """Each parser-route arm and its exact-route twin, compared within each label.

    Within ``wrong`` the pair measures what exact inputs change; within
    ``exact`` both arms read the same assumptions and should not differ.
    """
    twins = [
        (first, second)
        for first, second, factor in one_factor_pairs(summaries)
        if factor == "input"
        and {summaries[first]["input"], summaries[second]["input"]}
        == {"exact", "parser"}
    ]
    result = {}
    for status in STATUSES:
        names = {n for n, s in sample.input_status.items() if s == status}
        if not names:
            continue
        result[status] = [
            {
                "first": first,
                "second": second,
                **paired_comparison(
                    {n: v for n, v in table.get(first, {}).items() if n in names},
                    {n: v for n, v in table.get(second, {}).items() if n in names},
                ),
            }
            for first, second in twins
        ]
    return result


def interactions_by_input(
    table: Mapping[str, Mapping[str, str]],
    summaries: Mapping[str, Mapping[str, Any]],
    sample: Sample,
) -> dict[str, list[dict[str, Any]]]:
    """The interaction tests within each parser-route input label.

    Where the parser-route input is exact, both routes show the model the
    same assumptions, so a route effect there is not an input effect; the
    interaction is expected among declarations whose parser input is wrong.
    """
    result = {}
    for status in STATUSES:
        names = {n for n, s in sample.input_status.items() if s == status}
        if not names:
            continue
        subset = {
            arm: {n: v for n, v in verdicts.items() if n in names}
            for arm, verdicts in table.items()
        }
        result[status] = interaction_tests(subset, summaries)
    return result
