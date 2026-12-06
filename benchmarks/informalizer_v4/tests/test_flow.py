"""The whole flow offline, and the guards that keep a paid run from starting."""

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4 import runner
from benchmarks.informalizer_v4.__main__ import main
from benchmarks.informalizer_v4.plan import (
    CONFIRM_VARIABLE,
    RefusedToSpend,
    ensure_mode,
)

ARM = "exact__deepseek-flash-1017__none__g8"
FIRST_PAID_ARM = "exact__deepseek-flash-1017__high__g8"
"""The arm the runbook launches first, alone, on the pilot tier."""

LOCK_FILE = ".paid-run.lock"


def common(
    config_dir: Path, databases: dict[str, Path], export: Path, root: Path
) -> list[str]:
    """Arguments every command of a test run shares."""
    args = [
        "--config-dir",
        str(config_dir),
        "--tiers",
        str(config_dir / "tiers.json"),
        "--reference",
        str(export),
        "--run-root",
        str(root),
        "--tokenizer",
        "chars",
    ]
    for key, path in databases.items():
        args += ["--db", f"{key}={path}"]
    return args


def test_missing_configuration_files_are_named(
    tmp_path: Path, databases: dict[str, Path], export: Path, config_dir: Path
) -> None:
    """A command that loads the configuration says which files it lacks."""
    (config_dir / "grading.json").unlink()
    (config_dir / "prices.json").unlink()
    args = common(config_dir, databases, export, tmp_path / "run")
    with pytest.raises(SystemExit, match="lacks grading.json, prices.json"):
        main(["sample", "--tier", "pilot", *args])


@pytest.mark.usefixtures("no_network")
def test_offline_flow_end_to_end(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sample, dry run, generate, grade, analyze, report and audit, all offline."""
    root = tmp_path / "run"
    args = common(config_dir, databases, export, root)
    assert main(["sample", "--tier", "screening", *args]) == 0
    assert main(["dry-run", *args]) == 0
    printed = capsys.readouterr().out
    assert "Plan id" in printed and "reasoning $" in printed
    estimate = json.loads((root / "estimate.json").read_text())["generation"]
    assert len(estimate) == 21
    assert estimate["exact__deepseek-flash-1017__high__g8"]["reasoning_tokens"] > 0
    assert estimate[ARM]["reasoning_tokens"] == 0
    for command in ("generate", "grade"):
        assert main([command, "--provider-override", "fake", *args]) == 0
    assert main(["analyze", *args]) == 0
    assert main(["report", *args]) == 0
    report = (root / "report.md").read_text()
    assert "Does reasoning matter less with exact inputs?" in report
    analysis = json.loads((root / "analysis.json").read_text())
    assert analysis["gold"]["wrong:all"]["items"] == 40
    # Terra low and high at group sizes 8 and 16; DeepSeek low and high.
    assert len(analysis["interactions"]) == 6
    assert main(["audit", *args]) == 0
    audit = json.loads((root / "audit.json").read_text())
    assert audit["ok"]
    assert {check["check"] for check in audit["checks"] if check["ok"]} >= {
        "journal prompts",
        "generation replay",
        "grading outcomes",
        "grading prompts",
        "analysis",
    }
    with pytest.raises(RefusedToSpend):
        ensure_mode(root, "paid")


@pytest.mark.usefixtures("no_network")
def test_paid_run_needs_plan_confirmed_prices_and_confirmation(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every missing approval stops a paid command before anything is sent."""
    root = tmp_path / "paid"
    args = [*common(config_dir, databases, export, root), "--arms", FIRST_PAID_ARM]
    assert main(["sample", "--tier", "pilot", *args]) == 0
    assert main(["generate", *args]) == 2
    assert "dry run" in capsys.readouterr().err
    assert main(["dry-run", *args]) == 0
    printed = capsys.readouterr().out
    assert f"| {FIRST_PAID_ARM} |" in printed and "| run |" in printed
    assert "no batch route" in printed
    used = json.loads((root / "estimate.json").read_text())["prices"]["used"]
    assert used[0]["effort"] == "high" and used[0]["provider"] == "openrouter"
    assert main(["generate", *args]) == 2
    assert "not confirmed" in capsys.readouterr().err
    prices_path = config_dir / "prices.json"
    prices = json.loads(prices_path.read_text())
    prices["status"] = "confirmed"
    prices_path.write_text(json.dumps(prices))
    assert main(["generate", *args]) == 2
    assert "changed since the dry run" in capsys.readouterr().err
    assert main(["dry-run", *args]) == 0
    plan = json.loads((root / "plan.json").read_text())
    monkeypatch.setenv(CONFIRM_VARIABLE, "not-the-plan")
    assert main(["generate", *args]) == 2
    assert plan["id"] in capsys.readouterr().err
    assert not (root / "generation").exists()
    assert set(plan["caps"]) == {
        FIRST_PAID_ARM,
        "grading:first_pass",
        "grading:reviewer",
    }


@pytest.mark.usefixtures("no_network")
def test_an_arm_stopped_by_its_cap_is_never_presented_as_complete(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stopped arm is not graded, and the analysis lists it apart."""
    root = tmp_path / "stopped"
    arms = f"{ARM},{FIRST_PAID_ARM}"
    args = [*common(config_dir, databases, export, root), "--arms", arms]
    offline = ["--provider-override", "fake", *args]
    assert main(["sample", "--tier", "pilot", *args]) == 0
    assert main(["generate", *offline]) == 0
    path = root / "generation" / FIRST_PAID_ARM / "summary.json"
    summary = json.loads(path.read_text())
    summary["stopped_by"] = "SpendCapReached('cap')"
    path.write_text(json.dumps(summary))
    capsys.readouterr()
    assert main(["grade", *offline]) == 0
    graded = json.loads(capsys.readouterr().out)
    assert set(graded["skipped_incomplete_arms"]) == {FIRST_PAID_ARM}
    assignments = (root / "grading" / "assignments.jsonl").read_text()
    assert FIRST_PAID_ARM not in assignments and ARM in assignments
    assert main(["analyze", *args]) == 0
    analysis = json.loads((root / "analysis.json").read_text())
    assert set(analysis["arms"]) == {ARM}
    assert analysis["incomplete_arms"][FIRST_PAID_ARM]["stopped_by"]
    assert main(["report", *args]) == 0
    report = (root / "report.md").read_text()
    assert "## Incomplete arms" in report and f"`{FIRST_PAID_ARM}`" in report


@pytest.mark.usefixtures("no_network")
def test_a_new_dry_run_must_name_the_arms_already_generated(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Adding arms to a run root keeps the generated ones in the plan."""
    root = tmp_path / "grow"
    first = [*common(config_dir, databases, export, root), "--arms", ARM]
    assert main(["sample", "--tier", "pilot", *first]) == 0
    assert main(["dry-run", *first]) == 0
    assert main(["generate", "--provider-override", "fake", *first]) == 0
    capsys.readouterr()
    only_new = [*common(config_dir, databases, export, root), "--arms", FIRST_PAID_ARM]
    assert main(["dry-run", *only_new]) == 2
    assert ARM in capsys.readouterr().err
    both = [*only_new[:-1], f"{ARM},{FIRST_PAID_ARM}"]
    assert main(["dry-run", *both]) == 0
    plan = json.loads((root / "plan.json").read_text())
    assert set(plan["arms"]) == {ARM, FIRST_PAID_ARM}


@pytest.mark.usefixtures("no_network")
def test_without_arms_the_tier_list_and_then_the_plan_apply(
    tmp_path: Path, databases: dict[str, Path], export: Path, config_dir: Path
) -> None:
    """dry-run takes the tier's arms in order, generate the plan's, all takes all."""
    tiers_path = config_dir / "tiers.json"
    tiers = json.loads(tiers_path.read_text())
    tiers["tiers"]["pilot"]["arms"] = [FIRST_PAID_ARM, ARM]
    tiers_path.write_text(json.dumps(tiers))
    root = tmp_path / "defaults"
    args = common(config_dir, databases, export, root)
    assert main(["sample", "--tier", "pilot", *args]) == 0
    assert main(["dry-run", *args]) == 0
    plan = json.loads((root / "plan.json").read_text())
    assert list(plan["arms"]) == [FIRST_PAID_ARM, ARM]
    assert main(["generate", "--provider-override", "fake", *args]) == 0
    generated = {path.name for path in (root / "generation").iterdir()}
    assert generated == {FIRST_PAID_ARM, ARM}
    assert main(["dry-run", *args, "--arms", "all"]) == 0
    assert len(json.loads((root / "plan.json").read_text())["arms"]) == 21


@pytest.mark.usefixtures("no_network")
def test_estimate_leaves_the_gold_items_out_when_asked(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    labels: Path,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--no-gold removes the gold items from every tier's grading estimate."""
    args = common(config_dir, databases, export, tmp_path / "run")
    args += [
        "--arms",
        FIRST_PAID_ARM,
        "--project-tiers",
        str(config_dir / "tiers.json"),
    ]
    args += ["--input-status", str(labels), "--input-prefix", "Demo"]
    items = {}
    for flag in ([], ["--no-gold"]):
        out = tmp_path / ("no-gold" if flag else "gold")
        assert main(["estimate", *args, "--out", str(out), *flag]) == 0
        measured = json.loads((out / "estimate-tiers.json").read_text())["measured"]
        items[bool(flag)] = measured["pilot"]["grading"]["items"]
    assert "leaves out the gold items" in capsys.readouterr().out
    assert items[False] - items[True] == 80


@pytest.mark.usefixtures("no_network")
def test_dry_run_refuses_a_zero_price_billed_per_token(
    tmp_path: Path, databases: dict[str, Path], export: Path, config_dir: Path
) -> None:
    """No plan is written while a paid role would be priced at nothing."""
    root = tmp_path / "zero"
    args = [*common(config_dir, databases, export, root), "--arms", FIRST_PAID_ARM]
    assert main(["sample", "--tier", "pilot", *args]) == 0
    prices_path = config_dir / "prices.json"
    prices = json.loads(prices_path.read_text())
    prices["per_million_tokens"]["test/reviewer"]["input"] = 0.0
    prices_path.write_text(json.dumps(prices))
    with pytest.raises(ValueError, match="at zero"):
        main(["dry-run", *args])
    assert not (root / "plan.json").exists()


@pytest.mark.usefixtures("no_network")
def test_the_run_lock_is_taken_before_the_ledger_is_loaded(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No journal is summed, and no run file written, outside the lock."""
    root = tmp_path / "locked"
    args = [*common(config_dir, databases, export, root), "--arms", ARM]
    offline = ["--provider-override", "fake", *args]
    assert main(["sample", "--tier", "pilot", *args]) == 0
    (root / LOCK_FILE).write_text("4242")
    for command in ("generate", "grade"):
        with pytest.raises(RuntimeError, match="another run"):
            main([command, *offline])
    assert not (root / "run_mode.json").exists()
    (root / LOCK_FILE).unlink()
    held = []
    real = runner.ledger_for

    def ledger_for(*arguments: Any) -> Any:
        held.append((root / LOCK_FILE).exists())
        return real(*arguments)

    monkeypatch.setattr(runner, "ledger_for", ledger_for)
    for command in ("generate", "grade"):
        assert main([command, *offline]) == 0
    assert held == [True, True] and not (root / LOCK_FILE).exists()


@pytest.mark.usefixtures("no_network")
def test_input_labels_flow_into_the_report(
    tmp_path: Path,
    databases: dict[str, Path],
    export: Path,
    labels: Path,
    config_dir: Path,
) -> None:
    """A tier with fixed input labels reports each label and a weighted rate."""
    root = tmp_path / "inputs"
    arms = f"{FIRST_PAID_ARM},parser__deepseek-flash-1017__high__g8"
    args = [*common(config_dir, databases, export, root), "--arms", arms]
    args += ["--input-status", str(labels), "--input-prefix", "Demo"]
    assert main(["sample", "--tier", "inputs", *args]) == 0
    assert main(["dry-run", *args]) == 0
    for command in ("generate", "grade"):
        assert main([command, "--provider-override", "fake", *args]) == 0
    assert main(["analyze", *args]) == 0
    analysis = json.loads((root / "analysis.json").read_text())
    result = analysis["arms"][FIRST_PAID_ARM]
    assert set(result["inputs"]) == {"wrong", "additions", "exact"}
    assert result["inputs"]["wrong"]["n"] == 2
    assert result["weighted"]["rate"] is not None
    assert main(["report", *args]) == 0
    report = (root / "report.md").read_text()
    assert "Wrong inputs and wrong descriptions" in report
    twins = analysis["route_pairs_by_input"]["wrong"]
    assert len(twins) == 1 and twins[0]["pairs"] == 2
    assert "Route twins on wrong inputs" in report
    assert main(["audit", *args]) == 0
