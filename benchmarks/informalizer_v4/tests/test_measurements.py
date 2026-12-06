"""A finished run's journals replace the token assumptions of the next estimate."""

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4.__main__ import main
from benchmarks.informalizer_v4.common import write_json, write_jsonl
from benchmarks.informalizer_v4.config import CONFIG_DIRECTORY, load_assumptions
from benchmarks.informalizer_v4.journal import CallJournal
from benchmarks.informalizer_v4.measurements import (
    MEASURED_FILE,
    apply_measurements,
    measure_run,
)
from benchmarks.informalizer_v4.tests.test_flow import FIRST_PAID_ARM, common

PROMPT = "x" * 320
"""Ten tokens to the test counter."""


def counter(text: str) -> int:
    """One token per 32 characters."""
    return len(text) // 32


def journal(directory: Path, calls: list[dict[str, int] | None]) -> None:
    """A journal whose calls report the given usage; None never finished."""
    record = CallJournal(directory)
    for number, usage in enumerate(calls):
        call = record.start(f"k{number}", PROMPT, f"sha{number}", 1.0)
        if usage is not None:
            record.finish(call, {"usage": usage, "cost_usd": 0.0})


def arm(root: Path, name: str, effort: str, targets: int, **extra: Any) -> Path:
    """An arm's summary in a run root."""
    directory = root / "generation" / name
    directory.mkdir(parents=True)
    summary = {
        "arm": name,
        "model_key": "terra",
        "effort": effort,
        "targets": targets,
        "stopped_by": None,
        **extra,
    }
    write_json(directory / "summary.json", summary)
    return directory


def run_root(tmp_path: Path) -> Path:
    """Two finished Terra arms, one stopped arm and a graded first pass."""
    root = tmp_path / "pilot"
    usage = {"prompt_tokens": 3010, "completion_tokens": 1200, "reasoning_tokens": 800}
    journal(arm(root, "a", "high", 4), [usage, usage, None])
    journal(arm(root, "b", "none", 2), [{**usage, "reasoning_tokens": 0}])
    stopped = arm(root, "c", "low", 99, stopped_by="SpendCapReached('cap')")
    journal(stopped, [usage])
    grading = root / "grading"
    journal(grading / "first_pass", [{"prompt_tokens": 50, "completion_tokens": 90}])
    write_jsonl(grading / "assignments.jsonl", [])
    outcomes = [
        {"item": "1", "flagged": True, "review": [{}, {}]},
        {"item": "2", "flagged": True, "review": [{}]},
        {"item": "3", "flagged": False, "review": [{}]},
        {"item": "4", "flagged": False, "review": []},
    ]
    write_jsonl(grading / "outcomes.jsonl", outcomes)
    return root


def test_recorded_tokens_replace_the_assumed_ones(tmp_path: Path) -> None:
    """Per declaration, per request, the overhead and the grading rates."""
    figures = measure_run(run_root(tmp_path), counter)
    assert figures["skipped_incomplete_arms"] == ["c"]
    high = figures["generation"]["terra"]["high"]
    assert (high["calls"], high["declarations"], high["reasoning_tokens"]) == (
        2,
        4,
        1600,
    )
    before = load_assumptions(CONFIG_DIRECTORY / "assumptions.json")
    after = apply_measurements(before, figures)
    terra = after["generation"]["terra"]
    assert terra["reasoning_tokens_per_declaration"]["high"] == 400
    assert terra["reasoning_tokens_per_declaration"]["none"] == 0
    assert terra["reasoning_tokens_per_declaration"]["low"] == 300
    # 3 requests: 3,600 completion less 1,600 reasoning over 6 declarations.
    assert terra["output_tokens_per_declaration"] == 333
    # 3,010 recorded less 10 counted prompt tokens per request.
    assert terra["request_overhead_tokens"] == 3000
    grading = after["grading"]
    assert grading["first_pass"]["output_tokens_per_request"] == 90
    assert grading["first_pass"]["reasoning_tokens_per_request"] == 0
    assert grading["reviewer"] == before["grading"]["reviewer"]
    assert (grading["flag_rate"], grading["escalation_rate"]) == (0.5, 0.3333)
    assert "terra request overhead" in after["measured"]["replaced"]
    assert (
        before["generation"]["terra"]["reasoning_tokens_per_declaration"]["high"]
        == 2000
    )


def test_overhead_is_never_negative(tmp_path: Path) -> None:
    """A tokenizer that overcounts leaves the overhead at zero."""
    root = tmp_path / "over"
    usage = {"prompt_tokens": 4, "completion_tokens": 10, "reasoning_tokens": 0}
    journal(arm(root, "a", "none", 1), [usage])
    before = load_assumptions(CONFIG_DIRECTORY / "assumptions.json")
    after = apply_measurements(before, measure_run(root, counter))
    assert after["generation"]["terra"]["request_overhead_tokens"] == 0


@pytest.mark.usefixtures("no_network")
def test_estimate_reprices_the_tiers_from_a_finished_run(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    labels: Path,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The offline provider reasons not at all, so the new estimate prices none."""
    root = tmp_path / "pilot"
    args = [*common(config_dir, databases, export, root), "--arms", FIRST_PAID_ARM]
    offline = ["--provider-override", "fake", *args]
    assert main(["sample", "--tier", "pilot", *args]) == 0
    assert main(["generate", *offline]) == 0
    assert main(["grade", *offline]) == 0
    out = tmp_path / "estimate"
    args += ["--input-status", str(labels), "--input-prefix", "Demo"]
    args += ["--out", str(out), "--measured-from", str(root)]
    capsys.readouterr()
    assert main(["estimate", *args]) == 0
    assert "reasoning tok/decl" in capsys.readouterr().out
    written = json.loads((out / MEASURED_FILE).read_text())
    deepseek = written["generation"]["deepseek-flash-1017"]
    assert deepseek["reasoning_tokens_per_declaration"]["high"] == 0
    assert deepseek["reasoning_tokens_per_declaration"]["low"] == 1400
    tiers = json.loads((out / "estimate-tiers.json").read_text())
    for name in ("measured", "projection"):
        for tier in tiers[name].values():
            assert tier["generation"][FIRST_PAID_ARM]["reasoning_tokens"] == 0
