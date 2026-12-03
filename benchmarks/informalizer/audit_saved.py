"""Audit the published evidence offline, or repeat its local Lean checks."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

from benchmarks.informalizer import judge, round_trip
from benchmarks.informalizer.inputs import load_descriptions, read_jsonl, write_jsonl
from benchmarks.informalizer.stratified_intervals import verify_intervals

logger = logging.getLogger(__name__)
DEFAULT_RESULTS = Path(__file__).parent / "results" / "2026-12-03"


def verify_files(directory: Path) -> None:
    """Check every evidence file against the published SHA-256 manifest."""
    manifest = json.loads((directory / "SHA256SUMS.json").read_text())
    for name, expected in manifest.items():
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Evidence hash mismatch: {name}")


def load_evidence(directory: Path) -> tuple[list, dict, dict]:
    """Load the frozen references, shared checklists, and sampled descriptions."""
    references = list(read_jsonl(directory / "references.jsonl"))
    names = json.loads((directory / "judge-names.json").read_text())
    if [row["name"] for row in references] != names or len(set(names)) != len(names):
        raise ValueError("Reference order or membership differs from the frozen sample")
    parts = judge.load_saved_parts(directory / "parts.jsonl", references)
    arms = {
        path.parent.name: load_descriptions(path)
        for path in sorted((directory / "descriptions").glob("*/descriptions.jsonl"))
    }
    if any(set(descriptions) != set(names) for descriptions in arms.values()):
        raise ValueError("An arm does not cover the frozen sample exactly")
    return references, parts, arms


def verify_votes(directory: Path, references: list, parts: dict, arms: dict) -> dict:
    """Match every saved vote to its exact prompt and expected checklist."""
    requests = judge.rating_requests(references, parts, arms, 3)
    expected = {request.key: request for request in requests}
    found = {}
    for vote in read_jsonl(directory / "votes.jsonl"):
        key = vote["key"]
        if key in found or key not in expected:
            raise ValueError(f"Duplicate or unexpected vote: {key}")
        digest = hashlib.sha256(expected[key].prompt.encode()).hexdigest()
        if vote["prompt_sha256"] != digest:
            raise ValueError(f"Prompt hash mismatch: {key}")
        name = key.split(":", 2)[2].rsplit(":", 1)[0]
        if set(vote["ratings"]) != {p["id"] for p in parts[name]} | {"unsupported"}:
            raise ValueError(f"Checklist mismatch: {key}")
        found[key] = vote["ratings"]
    if found.keys() != expected.keys():
        raise ValueError("Missing votes")
    return found


def verify_verdicts(directory: Path, votes: dict) -> list:
    """Recompute all majority verdicts and compare with the saved results."""
    results = list(read_jsonl(directory / "verdicts.jsonl"))
    seen = set()
    for row in results:
        key = (row["arm"], row["name"])
        if key in seen:
            raise ValueError(f"Duplicate verdict: {key}")
        seen.add(key)
        prefix = f"rate:{row['arm']}:{row['name']}"
        calculated = judge.aggregate([votes[f"{prefix}:{i}"] for i in range(3)])
        if any(row[field] != value for field, value in calculated.items()):
            raise ValueError(f"Verdict mismatch: {key}")
    if len(results) * 3 != len(votes):
        raise ValueError("Verdict coverage differs from vote coverage")
    return results


def verify_summary(directory: Path, results: list) -> None:
    """Check semantic counts and means without sending requests."""
    summary = json.loads((directory / "semantic-summary.json").read_text())
    groups = defaultdict(list)
    for result in results:
        groups[result["arm"]].append(result)
    for arm, rows in groups.items():
        saved = summary["arms"][arm]
        counts = {
            "judged": len(rows),
            "strictly_faithful_count": sum(r["faithful"] for r in rows),
            "no_major_count": sum(r["majors"] == 0 for r in rows),
            "major_count": sum(r["majors"] > 0 for r in rows),
        }
        if any(saved[key] != value for key, value in counts.items()):
            raise ValueError(f"Summary count mismatch: {arm}")
        score = sum(row["score"] for row in rows) / len(rows)
        if abs(saved["score"]["mean"] - score) > 1e-12:
            raise ValueError(f"Summary score mismatch: {arm}")


def verify_lean(directory: Path) -> None:
    """Recompute the saved Lean rates and intervals from individual outcomes."""
    results = list(read_jsonl(directory / "lean-results.jsonl"))
    candidates = list(read_jsonl(directory / "lean-candidates.jsonl"))
    saved = json.loads((directory / "lean-summary.json").read_text())
    names = json.loads((directory / "lean-names.json").read_text())
    expected = {round_trip._task_key(row) for row in candidates}
    actual = {round_trip._task_key(row) for row in results}
    if actual != expected or len(actual) != len(results):
        raise ValueError("Lean candidate/result coverage mismatch")
    if {row["name"] for row in results} != set(names):
        raise ValueError("Lean sample membership mismatch")
    for row in results:
        if "error" in row or not row["reference_typechecks"]:
            raise ValueError("Saved Lean reference or infrastructure failure")
        if row["reference_expression"] != round_trip.reference_theorem(row["name"]):
            raise ValueError("Lean reference expression mismatch")
    calculated = round_trip.summarize(results, len(names), list(saved["comparisons"]))
    if any(saved[key] != value for key, value in calculated.items()):
        raise ValueError("Lean summary mismatch")


def repeat_lean(arguments: argparse.Namespace) -> None:
    """Repeat only local Lean work; preserve the committed evidence."""
    if arguments.lean_out is None:
        raise ValueError("Pass --lean-out with --mathlib")
    arguments.out = arguments.lean_out
    arguments.out.mkdir(parents=True, exist_ok=True)
    tasks = list(read_jsonl(arguments.results / "lean-candidates.jsonl"))
    results = round_trip.check_all(tasks, arguments)
    write_jsonl(arguments.out / "results.jsonl", results)
    if any("error" in row or not row["reference_typechecks"] for row in results):
        raise RuntimeError(
            "Resolve Lean infrastructure/reference failures before scoring"
        )
    names = {row["name"] for row in results}
    summary = round_trip.summarize(results, len(names), ["v3_fixed:current"])
    (arguments.out / "round_trip.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("\n%s", round_trip.markdown(summary))


def main() -> None:
    """Validate frozen evidence and optionally rerun its Lean checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--mathlib", type=Path)
    parser.add_argument("--lean-out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=60)
    arguments = parser.parse_args()
    verify_files(arguments.results)
    references, parts, arms = load_evidence(arguments.results)
    votes = verify_votes(arguments.results, references, parts, arms)
    results = verify_verdicts(arguments.results, votes)
    verify_summary(arguments.results, results)
    verify_intervals(arguments.results, references, results)
    verify_lean(arguments.results)
    logger.info(
        "Verified %d prompts, %d verdicts, and all evidence hashes",
        len(votes),
        len(results),
    )
    if arguments.mathlib:
        repeat_lean(arguments)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
