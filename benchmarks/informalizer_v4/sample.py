"""Draw and freeze the declarations each tier grades.

Two designs. ``files`` takes whole files at random, as the earlier
comparisons did; every declaration of a chosen file is generated and graded.
``declarations`` draws a stratified simple random sample of declarations
across the whole frame, with proportional allocation so that every
declaration has the same inclusion probability; each sampled declaration is
generated inside its production request group, and only the sampled ones are
graded. An optional supplement adds members of rare classes that the
proportional sample covers thinly; it is reported per class and never pooled
into the overall rate. With ground-truth input labels, a tier may instead fix
the number of declarations for each parser-route input label (wrong,
additions, exact); the overall rate is then weighted back to the frame.

The graded list is stored in a random order, so that every prefix is itself a
random subsample: a sequential run grades prefixes and stops early.
"""

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import read_json, sha256_json, write_json
from benchmarks.informalizer_v4.config import Tier
from benchmarks.informalizer_v4.population import COMMON_CLASSES, Frame, Member

SAMPLE_FILE = "sample.json"


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` across strata in proportion to their sizes.

    Uses the largest-remainder method, ties broken by stratum name, so the
    allocation is deterministic and sums exactly to ``total``.
    """
    population = sum(sizes.values())
    if total > population:
        raise ValueError(f"cannot draw {total} from a frame of {population}")
    quotas = {key: total * size / population for key, size in sizes.items()}
    counts = {key: int(quota) for key, quota in quotas.items()}
    order = sorted(quotas, key=lambda key: (counts[key] - quotas[key], key))
    for key in order[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def _strata(members: Sequence[Member]) -> dict[str, list[str]]:
    """Member names by stratum, each list sorted."""
    strata: dict[str, list[str]] = defaultdict(list)
    for member in members:
        strata[member.stratum].append(member.name)
    return {key: sorted(names) for key, names in sorted(strata.items())}


def _allocate_labels(
    sizes: Mapping[str, int], allocation: Mapping[str, int]
) -> dict[str, int]:
    """Give each input label its own total, split over its strata in proportion."""
    counts: dict[str, int] = dict.fromkeys(sizes, 0)
    for status, total in allocation.items():
        group = {k: n for k, n in sizes.items() if k.split("|")[1] == status}
        if total > sum(group.values()):
            raise ValueError(
                f"input_allocation asks {total} {status} declarations; "
                f"the frame has {sum(group.values())}"
            )
        if total:
            counts.update(allocate(group, total))
    return counts


def draw_declarations(
    frame: Frame, size: int, seed: int, allocation: Mapping[str, int] | None = None
) -> list[str]:
    """Draw a stratified random sample, in random order.

    Without ``allocation`` the sample is proportional to the strata. With it,
    each parser-route input label gets its own number of declarations, spread
    over that label's strata in proportion, so every declaration of one
    label has the same inclusion probability.
    """
    strata = _strata(frame.members)
    sizes = {key: len(names) for key, names in strata.items()}
    if not allocation:
        counts = allocate(sizes, size)
    else:
        if not frame.labels_sha256:
            raise ValueError("input_allocation needs input labels (--input-status)")
        counts = _allocate_labels(sizes, allocation)
    drawn = []
    for key, names in strata.items():
        drawn += random.Random(f"{seed}:{key}").sample(names, counts[key])
    random.Random(f"{seed}:order").shuffle(drawn)
    return drawn


def draw_supplement(
    frame: Frame, drawn: Sequence[str], per_class: int, seed: int
) -> list[str]:
    """Top up each rare class, and route-differing declarations, to ``per_class``."""
    if per_class <= 0:
        return []
    taken = set(drawn)
    members = frame.by_name()
    groups: dict[str, list[str]] = defaultdict(list)
    for member in frame.members:
        if member.klass not in COMMON_CLASSES:
            groups[member.klass].append(member.name)
        if member.context_differs:
            groups["context_differs"].append(member.name)
    extra: list[str] = []
    for key in sorted(groups):
        have = sum(
            1
            for name in taken
            if members[name].klass == key
            or (key == "context_differs" and members[name].context_differs)
        )
        pool = sorted(set(groups[key]) - taken)
        chosen = random.Random(f"{seed}:supplement:{key}").sample(
            pool, min(len(pool), max(0, per_class - have))
        )
        extra += chosen
        taken.update(chosen)
    return extra


def draw_files(
    frame: Frame, count: int, seed: int, min_declarations: int = 0
) -> list[str]:
    """Draw modules uniformly at random.

    Takes ``count`` files in a seeded random order, then further files in the
    same order until they hold ``min_declarations`` frame members.
    """
    sizes: dict[str, int] = defaultdict(int)
    for member in frame.members:
        sizes[member.module] += 1
    order = sorted(sizes)
    if count > len(order):
        raise ValueError(f"cannot draw {count} files from {len(order)}")
    random.Random(f"{seed}:files").shuffle(order)
    chosen: list[str] = []
    total = 0
    for module in order:
        if len(chosen) >= count and total >= min_declarations:
            break
        chosen.append(module)
        total += sizes[module]
    return sorted(chosen)


@dataclass(frozen=True)
class Sample:
    """A frozen tier sample."""

    tier: str
    design: str
    seed: int
    graded: tuple[str, ...]
    """Declarations graded, in random order."""

    supplement: tuple[str, ...]
    files: tuple[str, ...]
    strata: dict[str, str]
    modules: dict[str, str]
    looks: tuple[tuple[int, int], ...]
    stage_size: int
    frame_sha256: str
    sha256: str
    classes: dict[str, str] = field(default_factory=dict)
    context_differs: frozenset[str] = frozenset()
    input_status: dict[str, str] = field(default_factory=dict)
    """Parser-route input label of each sampled declaration, when known."""

    exact_route: dict[str, str] = field(default_factory=dict)
    input_allocation: dict[str, int] = field(default_factory=dict)
    frame_input_counts: dict[str, int] = field(default_factory=dict)
    """Frame members by input label: the population weights of the labels."""

    def graded_through(self, through: int | None) -> list[str]:
        """The first ``through`` graded declarations, or all of them."""
        return list(self.graded if through is None else self.graded[:through])

    def all_graded(self, through: int | None) -> list[str]:
        """The graded prefix and the supplement."""
        return self.graded_through(through) + list(self.supplement)


def make_sample(tier: Tier, frame: Frame) -> dict:
    """Draw a tier's sample and describe it as a JSON object."""
    files: list[str] = []
    supplement: list[str] = []
    if tier.design == "files":
        files = draw_files(frame, tier.size, tier.seed, tier.min_declarations)
        chosen = set(files)
        graded = [m.name for m in frame.members if m.module in chosen]
        random.Random(f"{tier.seed}:order").shuffle(graded)
    else:
        graded = draw_declarations(frame, tier.size, tier.seed, tier.input_allocation)
        supplement = draw_supplement(
            frame, graded, tier.supplement_per_class, tier.seed
        )
    return {
        "tier": tier.name,
        "design": tier.design,
        "seed": tier.seed,
        "graded": graded,
        "supplement": supplement,
        "files": files,
        **_attributes(frame, graded + supplement),
        "looks": [list(look) for look in tier.looks],
        "stage_size": tier.stage_size,
        "input_allocation": dict(tier.input_allocation),
        "frame": {
            "size": len(frame.members),
            "sha256": frame.sha256,
            "excluded": frame.excluded,
            "databases": frame.databases,
            "input_status": frame.input_counts(),
            "labels_sha256": frame.labels_sha256,
        },
    }


def _attributes(frame: Frame, named: Sequence[str]) -> dict[str, Any]:
    """What the analysis needs to know about each sampled declaration."""
    members = frame.by_name()
    chosen = [members[name] for name in named]
    return {
        "strata": {m.name: m.stratum for m in chosen},
        "modules": {m.name: m.module for m in chosen},
        "classes": {m.name: m.klass for m in chosen},
        "context_differs": sorted(m.name for m in chosen if m.context_differs),
        "input_status": {m.name: m.input_status for m in chosen if m.input_status},
        "exact_route": {m.name: m.exact_route for m in chosen if m.exact_route},
    }


def freeze_sample(run_root: Path, body: dict) -> str:
    """Write the sample with its own digest; refuse to replace a different one."""
    digest = sha256_json(body)
    path = run_root / SAMPLE_FILE
    if path.exists() and read_json(path).get("sha256") != digest:
        raise ValueError(f"{path} exists with a different sample; use a new run root")
    write_json(path, {**body, "sha256": digest})
    return digest


def load_sample(run_root: Path) -> Sample:
    """Read a frozen sample and verify its digest."""
    raw = read_json(run_root / SAMPLE_FILE)
    digest = raw.pop("sha256")
    if sha256_json(raw) != digest:
        raise ValueError(f"{run_root / SAMPLE_FILE} does not match its digest")
    return sample_from_body(raw)


def sample_from_body(raw: dict) -> Sample:
    """Build a sample from its JSON description, without the digest field."""
    body = {key: value for key, value in raw.items() if key != "sha256"}
    digest = sha256_json(body)
    return Sample(
        tier=raw["tier"],
        design=raw["design"],
        seed=raw["seed"],
        graded=tuple(raw["graded"]),
        supplement=tuple(raw["supplement"]),
        files=tuple(raw["files"]),
        strata=raw["strata"],
        modules=raw["modules"],
        looks=tuple((n, a) for n, a in raw["looks"]),
        stage_size=raw["stage_size"],
        frame_sha256=raw["frame"]["sha256"],
        sha256=digest,
        classes=raw.get("classes", {}),
        context_differs=frozenset(raw.get("context_differs", ())),
        input_status=raw.get("input_status", {}),
        exact_route=raw.get("exact_route", {}),
        input_allocation=raw.get("input_allocation", {}),
        frame_input_counts=raw["frame"].get("input_status", {}),
    )
