"""Sampling is deterministic, proportional, and frozen with a digest."""

from collections import Counter
from pathlib import Path

import pytest

from benchmarks.informalizer_v4 import sample as sampling
from benchmarks.informalizer_v4.input_status import load_input_labels
from benchmarks.informalizer_v4.population import Frame, build_frame, read_rows
from benchmarks.informalizer_v4.reference import load_export
from benchmarks.informalizer_v4.tiers import (
    Tier,
)


def frame_of(databases: dict[str, Path], export: Path) -> Frame:
    """The frame of the test databases."""
    rows = {key: read_rows(path) for key, path in databases.items()}
    return build_frame(rows, ["parser", "exact"], load_export(export).kinds())


def test_allocation_is_proportional_and_sums_exactly() -> None:
    """Largest remainders give the leftover unit to the largest remainder."""
    assert sampling.allocate({"a": 50, "b": 30, "c": 20}, 7) == {"a": 4, "b": 2, "c": 1}


def test_frame_classes_and_route_differences(
    databases: dict[str, Path], export: Path
) -> None:
    """Generated declarations are classified by notes; perturbed routes differ."""
    members = frame_of(databases, export).by_name()
    assert members["add_zero'"].klass == "to_additive_or_dual"
    assert members["Demo.double_apply"].klass == "simps"
    assert members["Demo.refl_le"].klass == "alias"
    assert members["Demo.comp_id'_assoc"].klass == "reassoc"
    assert members["Demo.instMulNat"].klass == "anonymous_instance"
    assert members["Demo.swap_swap"].context_differs
    assert not members["Demo.Order.lemma4"].context_differs


def test_declaration_sample_is_deterministic(
    databases: dict[str, Path], export: Path
) -> None:
    """The same seed draws the same sample; another seed draws another."""
    frame = frame_of(databases, export)
    first = sampling.draw_declarations(frame, 12, seed=5)
    assert first == sampling.draw_declarations(frame, 12, seed=5)
    assert first != sampling.draw_declarations(frame, 12, seed=6)
    assert len(set(first)) == 12


def test_declaration_sample_follows_the_allocation(
    databases: dict[str, Path], export: Path
) -> None:
    """Each stratum gets its proportional share."""
    frame = frame_of(databases, export)
    drawn = sampling.draw_declarations(frame, 12, seed=5)
    members = frame.by_name()
    sizes = Counter(member.stratum for member in frame.members)
    expected = {k: v for k, v in sampling.allocate(dict(sizes), 12).items() if v}
    assert Counter(members[name].stratum for name in drawn) == Counter(expected)


def labelled_frame(databases: dict[str, Path], export: Path, labels: Path) -> Frame:
    """The frame of the test databases with ground-truth input labels."""
    rows = {key: read_rows(path) for key, path in databases.items()}
    found = load_input_labels([labels], ("Demo",))
    kinds = load_export(export).kinds()
    return build_frame(rows, ["parser", "exact"], kinds, found)


def test_input_labels_enter_the_strata(
    databases: dict[str, Path], export: Path, labels: Path
) -> None:
    """Listed findings label wrong or additions; every other member is exact."""
    frame = labelled_frame(databases, export, labels)
    members = frame.by_name()
    assert members["Demo.swap_swap"].input_status == "wrong"
    assert members["Demo.swap_swap"].stratum == "theorem|wrong"
    assert members["Demo.Order.lemma5"].input_status == "additions"
    assert members["Demo.Order.lemma4"].input_status == "exact"
    assert members["Demo.Order.lemma4"].exact_route == "environment"
    assert frame.input_counts() == {"wrong": 2, "additions": 1, "exact": 30}
    outside = load_input_labels([labels], ("Other",))
    rows = {key: read_rows(path) for key, path in databases.items()}
    kinds = load_export(export).kinds()
    excluded = build_frame(rows, ["parser", "exact"], kinds, outside)
    listed = {"Demo.swap_swap", "Demo.Order.lemma3", "Demo.Order.lemma5"}
    assert {m.name for m in excluded.members} == listed
    assert excluded.excluded["outside the input comparison"] == 30


def test_input_allocation_draws_each_label_separately(
    databases: dict[str, Path], export: Path, labels: Path
) -> None:
    """A tier that fixes labels draws exactly that many of each."""
    frame = labelled_frame(databases, export, labels)
    allocation = {"wrong": 2, "additions": 1, "exact": 7}
    tier = Tier("inputs", "declarations", 10, seed=4, input_allocation=allocation)
    sample = sampling.sample_from_body(sampling.make_sample(tier, frame))
    drawn = Counter(sample.input_status[name] for name in sample.graded)
    assert drawn == Counter(allocation)
    assert sample.frame_input_counts == {"wrong": 2, "additions": 1, "exact": 30}
    with pytest.raises(ValueError, match="input labels"):
        sampling.make_sample(tier, frame_of(databases, export))


def test_files_are_drawn_until_the_minimum(
    databases: dict[str, Path], export: Path
) -> None:
    """The files design keeps drawing files until enough declarations are in."""
    frame = frame_of(databases, export)
    files = sampling.draw_files(frame, 1, seed=3, min_declarations=25)
    assert sum(1 for member in frame.members if member.module in files) >= 25


def test_frozen_sample_round_trips_and_is_never_replaced(
    tmp_path: Path, databases: dict[str, Path], export: Path
) -> None:
    """A frozen sample loads with its digest; a different one is refused."""
    frame = frame_of(databases, export)
    body = sampling.make_sample(
        Tier("screening", "declarations", 10, seed=2, supplement_per_class=2), frame
    )
    digest = sampling.freeze_sample(tmp_path, body)
    loaded = sampling.load_sample(tmp_path)
    assert loaded.sha256 == digest
    assert list(loaded.graded) == body["graded"]
    assert sampling.freeze_sample(tmp_path, body) == digest
    other = sampling.make_sample(Tier("screening", "declarations", 10, seed=3), frame)
    with pytest.raises(ValueError, match="different sample"):
        sampling.freeze_sample(tmp_path, other)


def test_tampered_sample_is_rejected(
    tmp_path: Path, databases: dict[str, Path], export: Path
) -> None:
    """Editing the frozen file breaks its digest."""
    frame = frame_of(databases, export)
    sampling.freeze_sample(
        tmp_path, sampling.make_sample(Tier("pilot", "files", 1, seed=1), frame)
    )
    path = tmp_path / sampling.SAMPLE_FILE
    path.write_text(path.read_text().replace('"seed": 1', '"seed": 9'))
    with pytest.raises(ValueError, match="digest"):
        sampling.load_sample(tmp_path)
