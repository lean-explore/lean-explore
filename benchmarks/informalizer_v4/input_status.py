"""Whether the parser route shows each declaration's assumptions as Lean does.

A ground-truth comparison of parser-route statement contexts against the
statements a Lean build exports writes one JSON line per finding:
``name``, ``module``, ``status`` (``mismatch`` or ``lean-additions``),
``category`` and ``causes``; a declaration may appear in several files, one
per category. This module reads those files into one label per declaration:

- ``wrong``: the parser-route input states a different set of assumptions
  than Lean (status ``mismatch``);
- ``additions``: Lean adds binders the source does not show, such as those
  of a derived constant (status ``lean-additions``);
- ``exact``: the comparison found no difference. The files list findings
  only, so a declaration of a compared module that no file names is exact.

Lines with status ``exact`` are accepted too, so a complete status file can
replace the findings. The labels describe the parser build the comparison
ran on; the sample records their digest.
"""

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.informalizer_v4.common import sha256_file, sha256_json

STATUSES = ("wrong", "additions", "exact")
"""Labels, most severe first; a declaration gets the most severe it has."""

_FROM_RECORD = {"mismatch": "wrong", "lean-additions": "additions", "exact": "exact"}
DEFAULT_PREFIXES = ("Mathlib",)
"""Module prefixes the comparison covered."""


@dataclass
class InputLabels:
    """Parser-route input labels from a ground-truth comparison."""

    labels: dict[str, str]
    categories: dict[str, list[str]] = field(default_factory=dict)
    prefixes: tuple[str, ...] = DEFAULT_PREFIXES
    sha256: str = ""

    def covers(self, module: str) -> bool:
        """Whether the comparison covered a module."""
        return any(module == p or module.startswith(f"{p}.") for p in self.prefixes)

    def status(self, name: str, module: str) -> str | None:
        """A declaration's label, or None outside the compared modules."""
        if name in self.labels:
            return self.labels[name]
        return "exact" if self.covers(module) else None


def label_files(paths: Iterable[Path]) -> list[Path]:
    """The JSON Lines files named, with directories expanded, sorted."""
    files: list[Path] = []
    for path in paths:
        files += sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    return files


def load_input_labels(
    paths: Sequence[Path], prefixes: Sequence[str] = DEFAULT_PREFIXES
) -> InputLabels:
    """Read the comparison's findings into one label per declaration.

    Args:
        paths: Files or directories of JSON Lines findings.
        prefixes: Module prefixes the comparison covered.

    Raises:
        ValueError: If no file is found or a line has an unknown status.
    """
    files = label_files(paths)
    if not files:
        raise ValueError(f"no input status files in {[str(p) for p in paths]}")
    rank = {status: index for index, status in enumerate(STATUSES)}
    labels: dict[str, str] = {}
    categories: dict[str, set[str]] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            label = _FROM_RECORD.get(record.get("status", ""))
            if label is None:
                raise ValueError(f"{path}: unknown status {record.get('status')!r}")
            name = record["name"]
            if name not in labels or rank[label] < rank[labels[name]]:
                labels[name] = label
            if label != "exact":
                categories.setdefault(name, set()).add(record.get("category", label))
    digest = sha256_json(
        {"files": [[p.name, sha256_file(p)] for p in files], "prefixes": prefixes}
    )
    return InputLabels(
        labels,
        {name: sorted(found) for name, found in categories.items()},
        tuple(prefixes),
        digest,
    )


def label_counts(statuses: Iterable[str]) -> dict[str, int]:
    """How many members carry each label, in ``STATUSES`` order."""
    counts = Counter(statuses)
    return {status: counts[status] for status in STATUSES if counts[status]}
