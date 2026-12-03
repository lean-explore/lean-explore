"""Reproduce the paired, stratified module bootstrap of the saved experiment."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap_design(references: list[dict], files: Path) -> list[tuple]:
    """Draw modules within each stratum, preserving declaration clusters."""
    selection = json.loads(files.read_text())
    strata = {row["module"]: row["stratum"] for row in selection["files"]}
    groups = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(references):
        groups[strata[row["module"]]][row["module"]].append(index)
    random = np.random.default_rng(0)
    design = []
    for stratum in sorted(groups):
        indices = list(groups[stratum].values())
        draws = random.integers(0, len(indices), size=(10000, len(indices)))
        design.append((indices, draws))
    return design


def interval(values: np.ndarray, design: list[tuple]) -> list[float]:
    """Return a percentile interval with equal stratum weight."""
    replicates = np.zeros(10000)
    for indices, draws in design:
        sums = np.array([values[group].sum() for group in indices])
        counts = np.array([len(group) for group in indices])
        replicates += sums[draws].sum(axis=1) / counts[draws].sum(axis=1) / len(design)
    return [float(value) for value in np.quantile(replicates, [0.025, 0.975])]


def metric_values(results: list[dict], references: list[dict]) -> dict:
    """Return each metric in the same frozen declaration order for every arm."""
    groups = defaultdict(dict)
    for row in results:
        groups[row["arm"]][row["name"]] = row
    values = {}
    for arm, entries in groups.items():
        ordered = [entries[row["name"]] for row in references]
        values[arm] = {
            "faithful": np.array([float(row["faithful"]) for row in ordered]),
            "no_major": np.array([float(row["majors"] == 0) for row in ordered]),
            "score": np.array([row["score"] for row in ordered]),
        }
    return values


def verify_intervals(directory: Path, references: list, results: list) -> None:
    """Recompute every stored semantic interval and paired difference."""
    summary = json.loads((directory / "semantic-summary.json").read_text())
    design = bootstrap_design(references, Path(__file__).parent / "files.json")
    values = metric_values(results, references)
    for arm, metrics in values.items():
        for metric, vector in metrics.items():
            saved = summary["arms"][arm][metric]
            if not np.allclose(interval(vector, design), saved["interval"], atol=1e-12):
                raise ValueError(f"Bootstrap mismatch: {arm}/{metric}")
    for pair, metrics in summary["comparisons"].items():
        first, second = pair.split(":")
        for metric, saved in metrics.items():
            differences = values[first][metric] - values[second][metric]
            if abs(float(differences.mean()) - saved["difference"]) > 1e-12:
                raise ValueError(f"Paired difference mismatch: {pair}/{metric}")
            if not np.allclose(
                interval(differences, design), saved["interval"], atol=1e-12
            ):
                raise ValueError(f"Paired interval mismatch: {pair}/{metric}")
