"""Exercise stage selection with local command substitutes and no network."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).parents[1] / "run.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash is required")
@pytest.mark.parametrize("mode", ["generation", "search", "full"])
@pytest.mark.parametrize("confirmed", [False, True])
def test_runner_only_starts_selected_stages(tmp_path, mode, confirmed):
    """Generation/search modes never send judge or round-trip requests."""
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
        RUN_MODE=mode,
        CALL_LOG=str(log),
        OPENROUTER_API_KEY="local-test-only",
        CONFIRM="yes" if confirmed else "",
    )
    result = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    paid = [
        call
        for call in calls
        if "--dry-run" not in call
        and call[1].rsplit(".", 1)[-1]
        in {"arm_current", "arm_per_file", "judge", "round_trip"}
    ]
    expected = [] if not confirmed else ["arm_current", "arm_per_file"]
    if confirmed and mode == "full":
        expected += ["judge", "round_trip"]
    assert [call[1].rsplit(".", 1)[-1] for call in paid] == expected
    for call in paid[:2]:
        assert call[call.index("--model") + 1] == "deepseek/deepseek-v4.1-flash"
        assert call[call.index("--reasoning-effort") + 1] == "none"
    search = [call for call in calls if call[1].endswith("score_search")]
    assert bool(search) == (confirmed and mode != "generation")
