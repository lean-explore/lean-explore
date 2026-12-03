"""Which runs are compared, and how differences between them are tested.

Run labels have the form ``<model>-<effort>/<arm>``, for example
``deepseek-low/per-file``. By default every run is compared with the published
descriptions, the per-file arm with the current arm of the same model and
effort, and the low effort with the default effort of the same model and arm.
"""

import numpy as np


def default_pairs(labels: list[str]) -> list[str]:
    """The comparisons to report for a set of run labels, as ``first:second``."""
    present = set(labels)
    pairs = [f"{label}:published" for label in labels if label != "published"]
    for label in labels:
        if label.rsplit("/", 1)[-1] in {"per-file", "batched"}:
            current = label.rsplit("/", 1)[0] + "/current"
            if current in present:
                pairs.append(f"{label}:{current}")
    for label in labels:
        model_effort, _, arm = label.partition("/")
        if model_effort.endswith("-low"):
            default = model_effort.removesuffix("-low") + "-default/" + arm
            if default in present:
                pairs.append(f"{label}:{default}")
    return pairs


def bootstrap_interval(
    differences: np.ndarray, seed: int = 0, groups: list[str] | None = None
) -> tuple[float, float]:
    """Paired 95% interval, resampling whole groups when supplied.

    Cluster draws retain every query variant in the selected group. Replicate
    means stay weighted by query count, matching the reported point difference.
    """
    differences = np.asarray(differences, dtype=float)
    if (
        differences.ndim != 1
        or not len(differences)
        or not np.isfinite(differences).all()
    ):
        raise ValueError("differences must be a non-empty finite vector")
    if groups is not None and len(groups) != len(differences):
        raise ValueError("groups must align with differences")
    generator = np.random.default_rng(seed)
    if groups is None:
        samples = generator.integers(0, len(differences), (10_000, len(differences)))
        means = differences[samples].mean(axis=1)
    else:
        indices = {group: index for index, group in enumerate(dict.fromkeys(groups))}
        membership = np.array([indices[group] for group in groups])
        totals = np.bincount(membership, weights=differences)
        sizes = np.bincount(membership)
        samples = generator.integers(0, len(indices), (10_000, len(indices)))
        means = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
