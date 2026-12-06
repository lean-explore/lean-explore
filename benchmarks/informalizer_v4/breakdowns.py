"""Verdicts of one arm broken down by stratum, class, input label and file.

The input-label breakdown answers how often a wrong parser-route input
yields a wrong description: within one label, the main sample is a
stratified random sample with equal inclusion probabilities, so each label's
rate and exact interval stand on their own. When a tier fixes the number of
declarations per label, the overall rate is the labels' rates weighted by
their frame shares, and its upper bound is the weighted sum of per-label
exact bounds, each at its share of the error allowance (Bonferroni), which
is conservative.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

from benchmarks.informalizer_v4.config import TiersConfig
from benchmarks.informalizer_v4.input_status import STATUSES
from benchmarks.informalizer_v4.sample import Sample
from benchmarks.informalizer_v4.stats import (
    clopper_pearson,
    design_effect,
    intracluster_correlation,
    lower_bound,
    upper_bound,
)


def strata_breakdown(
    verdicts: Mapping[str, str], strata: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """Verdict counts by sampling stratum."""
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for name, verdict in verdicts.items():
        groups[strata.get(name, "unknown")][verdict] += 1
    return {
        key: {
            "n": sum(counts.values()),
            "wrong": counts["wrong"],
            "incomplete": counts["incomplete"],
            "unresolved": counts["unresolved"] + counts["undescribed"],
        }
        for key, counts in sorted(groups.items())
    }


def class_breakdown(
    verdicts: Mapping[str, str], sample: Sample, confidence: float
) -> dict[str, dict[str, Any]]:
    """Wrong rate by declaration class over the main sample and the supplement.

    Within a class, the main sample and the supplement are both random, so
    their union is a random sample of the class. Class rates are reported on
    their own and never pooled into the overall rate.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for name, verdict in verdicts.items():
        klass = sample.classes.get(name)
        if klass is None or verdict == "no_reference":
            continue
        groups[klass].append(verdict)
        if name in sample.context_differs:
            groups["context_differs"].append(verdict)
    return {
        key: {
            "n": len(values),
            "wrong": values.count("wrong"),
            "wrong_upper": upper_bound(values.count("wrong"), len(values), confidence),
        }
        for key, values in sorted(groups.items())
    }


def input_breakdown(
    verdicts: Mapping[str, str], sample: Sample, confidence: float
) -> dict[str, dict[str, Any]]:
    """Wrong rate of the main sample by parser-route input label."""
    groups: dict[str, list[str]] = defaultdict(list)
    routes: dict[str, Counter[str]] = defaultdict(Counter)
    for name, verdict in verdicts.items():
        status = sample.input_status.get(name)
        if status is None or verdict == "no_reference":
            continue
        groups[status].append(verdict)
        routes[status][sample.exact_route.get(name, "unknown")] += 1
    result = {}
    for status in STATUSES:
        values = groups.get(status)
        if not values:
            continue
        wrong = values.count("wrong")
        not_faithful = wrong + values.count("incomplete")
        result[status] = {
            "n": len(values),
            "wrong": wrong,
            "wrong_rate": wrong / len(values),
            "wrong_interval": list(clopper_pearson(wrong, len(values))),
            "wrong_upper": upper_bound(wrong, len(values), confidence),
            "not_faithful": not_faithful,
            "exact_route": dict(sorted(routes[status].items())),
        }
    return result


def label_weights(sample: Sample) -> dict[str, float]:
    """Frame share of each input label."""
    total = sum(sample.frame_input_counts.values())
    return {k: n / total for k, n in sample.frame_input_counts.items() if total}


def weighted_estimate(
    by_label: Mapping[str, Mapping[str, Any]], sample: Sample, confidence: float
) -> dict[str, Any] | None:
    """Frame-weighted wrong rate and its conservative exact upper bound.

    Returns None unless the tier fixed declarations per label; the bound is
    None while some label with frame members has no graded declaration.
    """
    if not sample.input_allocation:
        return None
    weights = label_weights(sample)
    split = 1 - (1 - confidence) / max(1, len(weights))
    rate, upper = 0.0, 0.0
    for status, weight in weights.items():
        row = by_label.get(status)
        if not row:
            return {"rate": None, "upper": None, "weights": weights}
        rate += weight * row["wrong_rate"]
        upper += weight * upper_bound(row["wrong"], row["n"], split)
    return {"rate": rate, "upper": min(1.0, upper), "weights": weights}


def weighted_status(
    by_label: Mapping[str, Mapping[str, Any]],
    estimate: Mapping[str, Any],
    tiers: TiersConfig,
) -> str:
    """Stopping status of a tier that fixed declarations per input label.

    The population rate is at least any label's weight times that label's
    rate, so a weighted exact lower bound above the target in any label rules
    the target out; the labels share the error allowance.
    """
    weights = estimate["weights"]
    split = 1 - (1 - tiers.confidence) / max(1, len(weights))
    for status, weight in weights.items():
        row = by_label.get(status)
        if row and row["n"] >= tiers.futility_minimum:
            if (
                weight * lower_bound(row["wrong"], row["n"], split)
                > tiers.target_wrong_rate
            ):
                return "futile: the target is ruled out"
    if estimate["upper"] is None:
        return "no data"
    if estimate["upper"] <= tiers.target_wrong_rate:
        return "within target"
    return "not ruled out"


def file_breakdown(
    verdicts: Mapping[str, str], modules: Mapping[str, str], confidence: float
) -> dict[str, Any]:
    """Wrong verdicts by file, with the clustering they show."""
    clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for name, verdict in verdicts.items():
        if verdict != "no_reference":
            cluster = clusters[modules.get(name, "unknown")]
            cluster[0] += 1
            cluster[1] += verdict == "wrong"
    pairs = [(size, wrong) for size, wrong in clusters.values()]
    if not pairs:
        return {"files": 0}
    with_wrong = sum(1 for _, wrong in pairs if wrong)
    correlation = intracluster_correlation(pairs)
    mean_size = sum(size for size, _ in pairs) / len(pairs)
    return {
        "files": len(pairs),
        "files_with_wrong": with_wrong,
        "share_of_files_with_wrong_upper": upper_bound(
            with_wrong, len(pairs), confidence
        ),
        "intracluster_correlation": correlation,
        "design_effect": None
        if correlation is None
        else design_effect(mean_size, correlation),
        "wrong_by_file": {m: c[1] for m, c in sorted(clusters.items()) if c[1]},
    }
