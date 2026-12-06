"""Verdicts of one arm broken down by stratum, class, input label and file.

The input-label breakdown answers how often a wrong parser-route input
yields a wrong description: within one label, the main sample is a
stratified random sample with equal inclusion probabilities, so each label's
rate and exact interval stand on their own. When a tier fixes the number of
declarations per label, the overall rate is the labels' rates weighted by
their frame shares, and its upper bound is the weighted sum of per-label
exact bounds, each at its share of the error allowance (Bonferroni), which
is conservative.

Errors are counted as in the unweighted analysis (see ``error_counts``): an
undescribed declaration is always an error, and an unresolved item is
bounded both ways, as faithful for the lower figures and as wrong for the
upper ones.

Exact bounds treat graded declarations as independent. A sample of whole
files is not: errors can cluster within a file, so for that design the file
breakdown adds a bootstrap over files beside the exact bounds.
"""

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from benchmarks.informalizer_v4.input_status import STATUSES
from benchmarks.informalizer_v4.sample import Sample
from benchmarks.informalizer_v4.stats import (
    clopper_pearson,
    design_effect,
    intracluster_correlation,
    lower_bound,
    upper_bound,
)
from benchmarks.informalizer_v4.tiers import (
    TiersConfig,
)


def error_counts(verdicts: Iterable[str]) -> dict[str, int]:
    """Count errors with unresolved items bounded both ways.

    An undescribed declaration is a failure of the informalizer and always
    counts as an error. An unresolved item's verdict is unknown:
    ``errors_low`` counts it as faithful and ``errors_high`` as wrong, so the
    true error count lies between them. Futility is judged on
    ``errors_low`` and certification on ``errors_high``.
    """
    counts = Counter(verdicts)
    low = counts["wrong"] + counts["undescribed"]
    return {
        "wrong": counts["wrong"],
        "undescribed": counts["undescribed"],
        "unresolved": counts["unresolved"],
        "errors_low": low,
        "errors_high": low + counts["unresolved"],
    }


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

    The union of the two is a simple random sample of a class only when the
    main sample gives every member of the class the same chance, as the
    proportional declarations design does, and the supplement topped the
    class up at random. It is not one under the files design, which takes
    whole files; under a fixed input-label allocation, which samples labels
    at different rates; or for a class that also holds declarations topped
    up for ``context_differs``, which that group over-represents. Treat
    class rates as descriptive outside the first case. They are never pooled
    into the overall rate.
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
        errors = error_counts(values)
        wrong = errors["wrong"]
        result[status] = {
            "n": len(values),
            **errors,
            "wrong_rate": wrong / len(values),
            "wrong_interval": list(clopper_pearson(wrong, len(values))),
            "wrong_upper": upper_bound(wrong, len(values), confidence),
            "error_upper": upper_bound(errors["errors_high"], len(values), confidence),
            "not_faithful": wrong + values.count("incomplete"),
            "exact_route": dict(sorted(routes[status].items())),
        }
    return result


def label_weights(sample: Sample) -> dict[str, float]:
    """Frame share of each input label."""
    total = sum(sample.frame_input_counts.values())
    return {k: n / total for k, n in sample.frame_input_counts.items() if total}


WEIGHTED_COUNTS = {
    "rate": "wrong",
    "error_rate_low": "errors_low",
    "error_rate_high": "errors_high",
}
"""Weighted rate keys and the per-label count each one weights."""

WEIGHTED_UPPERS = {
    "wrong_upper": "wrong",
    "error_upper_if_unresolved_faithful": "errors_low",
    "error_upper": "errors_high",
}
"""Weighted upper-bound keys and the per-label count each one bounds."""


def weighted_estimate(
    by_label: Mapping[str, Mapping[str, Any]], sample: Sample, confidence: float
) -> dict[str, Any] | None:
    """Frame-weighted rates and their conservative exact upper bounds.

    ``rate`` and ``wrong_upper`` count wrong verdicts only. The error figures
    count undescribed declarations as errors and bound unresolved items both
    ways (see ``error_counts``); ``error_upper``, with every unresolved item
    counted as wrong, is the bound the stopping rule certifies against.

    Returns None unless the tier fixed declarations per label; the figures
    are None while some label with frame members has no graded declaration.
    """
    if not sample.input_allocation:
        return None
    weights = label_weights(sample)
    split = 1 - (1 - confidence) / max(1, len(weights))
    keys = [*WEIGHTED_COUNTS, *WEIGHTED_UPPERS]
    if any(not by_label.get(status) for status in weights):
        return {**dict.fromkeys(keys), "weights": weights}
    result: dict[str, Any] = {"weights": weights}
    for key, count in WEIGHTED_COUNTS.items():
        result[key] = sum(
            weight * by_label[status][count] / by_label[status]["n"]
            for status, weight in weights.items()
        )
    for key, count in WEIGHTED_UPPERS.items():
        total = sum(
            weight * upper_bound(by_label[status][count], by_label[status]["n"], split)
            for status, weight in weights.items()
        )
        result[key] = min(1.0, total)
    return result


def weighted_status(
    by_label: Mapping[str, Mapping[str, Any]],
    estimate: Mapping[str, Any],
    tiers: TiersConfig,
) -> str:
    """Stopping status of a tier that fixed declarations per input label.

    The population rate is at least any label's weight times that label's
    rate, so a weighted exact lower bound above the target in any label rules
    the target out; the labels share the error allowance. Futility counts
    unresolved items as faithful, and certification counts them as wrong.
    """
    weights = estimate["weights"]
    split = 1 - (1 - tiers.confidence) / max(1, len(weights))
    for status, weight in weights.items():
        row = by_label.get(status)
        if row and row["n"] >= tiers.futility_minimum:
            if (
                weight * lower_bound(row["errors_low"], row["n"], split)
                > tiers.target_wrong_rate
            ):
                return "futile: the target is ruled out"
    if estimate["error_upper"] is None:
        return "no data"
    if estimate["error_upper"] <= tiers.target_wrong_rate:
        return "within target"
    return "not ruled out"


BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261206


def cluster_bootstrap_upper(
    clusters: Sequence[tuple[int, int]],
    confidence: float,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> float | None:
    """One-sided percentile bootstrap upper bound on a rate, resampling whole clusters.

    Each draw takes as many clusters as there are, with replacement, and
    computes their events over their size; the bound is the ``confidence``
    quantile of the draws. Unlike an exact bound on independent trials, it
    allows for events that cluster, as wrong descriptions may within a file.
    It is not exact: it is 0 whenever no event was seen, and it is unreliable
    with few clusters or few events, so it is reported beside the exact
    bound and never replaces it. The fixed seed keeps the analysis
    reproducible.

    Args:
        clusters: ``(size, events)`` of each cluster.
        confidence: One-sided confidence.
        draws: Bootstrap draws.
        seed: Seed of the draws.

    Returns:
        The bound, or None without clusters.
    """
    if not clusters:
        return None
    rng = random.Random(seed)
    count = len(clusters)
    rates = []
    for _ in range(draws):
        size = events = 0
        for _ in range(count):
            cluster_size, cluster_events = clusters[rng.randrange(count)]
            size += cluster_size
            events += cluster_events
        rates.append(events / size if size else 0.0)
    rates.sort()
    return rates[min(draws - 1, math.ceil(confidence * draws) - 1)]


ERROR_VERDICTS = frozenset({"wrong", "undescribed", "unresolved"})
"""Verdicts ``errors_high`` counts (see ``error_counts``)."""


def file_breakdown(
    verdicts: Mapping[str, str],
    modules: Mapping[str, str],
    confidence: float,
    bootstrap: bool = False,
) -> dict[str, Any]:
    """Wrong verdicts by file, with the clustering they show.

    With ``bootstrap``, for a sample of whole files, it adds file-bootstrap
    upper bounds on the wrong rate and on the error rate with unresolved
    items counted as wrong (see ``cluster_bootstrap_upper``).
    """
    clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for name, verdict in verdicts.items():
        if verdict != "no_reference":
            cluster = clusters[modules.get(name, "unknown")]
            cluster[0] += 1
            cluster[1] += verdict == "wrong"
            cluster[2] += verdict in ERROR_VERDICTS
    pairs = [(size, wrong) for size, wrong, _ in clusters.values()]
    if not pairs:
        return {"files": 0}
    with_wrong = sum(1 for _, wrong in pairs if wrong)
    correlation = intracluster_correlation(pairs)
    mean_size = sum(size for size, _ in pairs) / len(pairs)
    result = {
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
    if bootstrap:
        errors = [(size, error) for size, _, error in clusters.values()]
        result["wrong_upper_file_bootstrap"] = cluster_bootstrap_upper(
            pairs, confidence
        )
        result["error_upper_file_bootstrap"] = cluster_bootstrap_upper(
            errors, confidence
        )
    return result
