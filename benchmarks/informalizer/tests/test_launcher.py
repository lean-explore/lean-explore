"""Exercise stage selection with local command substitutes and no network."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).parents[1] / "run.sh"


def run_launcher(tmp_path, mode, confirmed, compressed, overrides=None):
    """Run the launcher with local command substitutes."""
    script = tmp_path / "benchmarks/informalizer/run.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(RUNNER, script)
    (tmp_path / "src/lean_explore/parser").mkdir(parents=True)
    work = tmp_path / "work"
    (work / "inputs").mkdir(parents=True)
    (work / "inputs/manifest.json").write_text("{}")
    database = tmp_path / "database.db"
    database.touch()
    commands = tmp_path / "commands"
    commands.mkdir()
    cargo = commands / "cargo"
    cargo.write_text("#!/bin/sh\nexit 0\n")
    cargo.chmod(0o755)
    planner = tmp_path / "target/release/lean-informal"
    planner.parent.mkdir(parents=True)
    planner.write_text("#!/bin/sh\nexit 0\n")
    planner.chmod(0o755)
    python = commands / "python-stub"
    python.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "with open(os.environ['CALL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if ('--validate-only' in sys.argv and 'arm_batched' in sys.argv[2]\n"
        "    and os.environ.get('FAIL_PREFLIGHT')):\n"
        "    raise SystemExit('Saved batch plan changed')\n"
        "if sys.argv[2].endswith('estimate_cost'):\n"
        "    out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text('Local test estimate')\n"
    )
    python.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    environment = dict(
        os.environ,
        PATH=f"{commands}:{os.environ['PATH']}",
        PYTHON=str(python),
        DATABASE=str(database),
        QUERIES=str(tmp_path),
        WORK=str(work),
        CARGO_TARGET_DIR=str(tmp_path / "target"),
        MODELS="deepseek",
        EFFORTS="none",
        PROVIDER="test-provider",
        DEEPSEEK_PROVIDER="",
        TERRA_PROVIDER="",
        OUTPUT_CAP="16384",
        FAIL_PREFLIGHT="",
        RUN_MODE=mode,
        COMPRESSED_ARM=compressed,
        CALL_LOG=str(log),
        OPENROUTER_API_KEY="local-test-only",
        CONFIRM="yes" if confirmed else "",
    )
    environment.update(overrides or {})
    result = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    calls = (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )
    return result, calls


@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash is required")
@pytest.mark.parametrize("mode", ["generation", "search", "full"])
@pytest.mark.parametrize("confirmed", [False, True])
@pytest.mark.parametrize("compressed", ["per-file", "batched"])
def test_runner_only_starts_selected_stages(tmp_path, mode, confirmed, compressed):
    """Generation/search modes never send judge or round-trip requests."""
    result, calls = run_launcher(tmp_path, mode, confirmed, compressed)
    assert result.returncode == 0, result.stderr
    paid = [
        call
        for call in calls
        if "--dry-run" not in call
        and "--validate-only" not in call
        and call[1].rsplit(".", 1)[-1]
        in {"arm_current", "arm_per_file", "arm_batched", "judge", "round_trip"}
    ]
    expected = (
        [] if not confirmed else ["arm_current", "arm_" + compressed.replace("-", "_")]
    )
    if confirmed and mode == "full":
        expected += ["judge", "round_trip"]
    assert [call[1].rsplit(".", 1)[-1] for call in paid] == expected
    for call in paid[:2]:
        assert call[call.index("--model") + 1] == "deepseek/deepseek-v4.1-flash"
        assert call[call.index("--reasoning-effort") + 1] == "none"
        assert call[call.index("--provider") + 1] == "test-provider"
        assert call[call.index("--output-cap") + 1] == "16384"
    validations = [call for call in calls if "--validate-only" in call]
    assert len(validations) == 2
    if paid:
        assert max(calls.index(call) for call in validations) < calls.index(paid[0])
    search = [call for call in calls if call[1].endswith("score_search")]
    assert bool(search) == (confirmed and mode != "generation")

    if confirmed and compressed == "batched":
        batched = paid[1]
        assert batched[batched.index("--batch-items") + 1] == "8"
        assert batched[batched.index("--tokenizer") + 1] == "Qwen/Qwen3-Embedding-0.6B"


@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash is required")
@pytest.mark.parametrize(
    "overrides",
    [
        {"PROVIDER": "", "DEEPSEEK_PROVIDER": ""},
        {"EFFORTS": "none highh"},
        {"OUTPUT_CAP": "0"},
        {"FAIL_PREFLIGHT": "1"},
    ],
)
def test_invalid_or_incompatible_run_fails_before_paid_stages(tmp_path, overrides):
    """A later arm's bad resume state cannot spend on the earlier arm."""
    result, calls = run_launcher(tmp_path, "generation", True, "batched", overrides)
    assert result.returncode != 0
    assert not [
        call
        for call in calls
        if call[1].rsplit(".", 1)[-1].startswith("arm_")
        and "--dry-run" not in call
        and "--validate-only" not in call
    ]


@pytest.mark.parametrize("version,size", [("v3", "4"), ("v3-text", "4")])
def test_v3_launcher_uses_same_profile_for_dry_preflight_and_generation(
    tmp_path, version, size
):
    """A paid invocation must match its dry-run profile and cache estimate."""
    result, calls = run_launcher(
        tmp_path, "generation", True, "batched", {"BATCH_PROMPT_VERSION": version}
    )
    assert result.returncode == 0, result.stderr
    batched = [c for c in calls if c[1].endswith("arm_batched")]
    assert len(batched) == 3
    for call in batched:
        assert call[call.index("--prompt-version") + 1] == version
        assert call[call.index("--batch-items") + 1] == size
    priced = next(c for c in calls if c[1].endswith("estimate_cost"))
    assert priced[priced.index("--batch-prompt-version") + 1] == version
