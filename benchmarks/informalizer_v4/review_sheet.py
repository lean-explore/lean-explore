"""A human review sheet of the graders' verdicts, and the fold-back of its marks.

The sheet holds every description the graders finally judged wrong,
incomplete or unresolved, and a seeded random sample of those they judged
faithful. It is blind: rows are shuffled, and neither the arm nor any
verdict is shown. The key that links rows to items and verdicts is written
next to the sheet folder, not inside it.

The reviewer fills ``human_verdict`` in ``marks.csv`` with ``wrong``,
``incomplete`` or ``faithful``. The fold-back reports how often the graders'
wrong verdicts are confirmed (precision), how often a faithful verdict hides
an error (the miss rate, from the random sample), and the graders' recall
for wrong descriptions, with the faithful sample weighted up to all faithful
items.
"""

import csv
import html
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import read_json, read_jsonl, write_json
from benchmarks.informalizer_v4.config import PacketSettings
from benchmarks.informalizer_v4.grade import ITEMS_FILE, grading_directory
from benchmarks.informalizer_v4.reference import Export, build_packet
from benchmarks.informalizer_v4.stats import clopper_pearson
from benchmarks.informalizer_v4.verdicts import VERDICTS

SHEET_DIRECTORY = "review"
KEY_FILE = "review-key.json"
FOLD_FILE = "review-fold.json"
MARK_COLUMNS = ("row", "declaration", "human_verdict", "category", "note")


def select_rows(
    outcomes: Sequence[Mapping[str, Any]],
    gold_items: set[str],
    faithful_sample: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Choose the items to review, with their sampling weights."""
    model = [o for o in outcomes if o["item"] not in gold_items]
    flagged = [o for o in model if o["final"] != "faithful"]
    faithful = sorted(
        (o for o in model if o["final"] == "faithful"), key=lambda o: o["item"]
    )
    drawn = random.Random(f"{seed}:faithful").sample(
        faithful, min(faithful_sample, len(faithful))
    )
    weight = len(faithful) / len(drawn) if drawn else 0.0
    rows = [{"item": o["item"], "grader": o["final"], "weight": 1.0} for o in flagged]
    rows += [{"item": o["item"], "grader": "faithful", "weight": weight} for o in drawn]
    random.Random(f"{seed}:order").shuffle(rows)
    for index, row in enumerate(rows, start=1):
        row["row"] = f"R{index:04d}"
    return rows


def export_sheet(
    run_root: Path,
    export: Export,
    packet: PacketSettings,
    faithful_sample: int = 100,
    seed: int = 11,
) -> Path:
    """Write the blind sheet, the marks file and the key.

    Returns:
        The sheet folder.
    """
    directory = grading_directory(run_root)
    items = {row["item"]: row for row in read_jsonl(directory / ITEMS_FILE)}
    outcomes = list(read_jsonl(directory / "outcomes.jsonl"))
    gold_items = {
        row["item"]
        for row in read_jsonl(directory / "assignments.jsonl")
        if row.get("gold")
    }
    rows = select_rows(outcomes, gold_items, faithful_sample, seed)
    folder = run_root / SHEET_DIRECTORY
    folder.mkdir(parents=True, exist_ok=True)
    entries = [(row, items[row["item"]]) for row in rows]
    (folder / "sheet.html").write_text(_html(entries, export, packet), encoding="utf-8")
    with (folder / "marks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(MARK_COLUMNS)
        for row, item in entries:
            writer.writerow([row["row"], item["name"], "", "", ""])
    write_json(run_root / KEY_FILE, {"seed": seed, "rows": rows})
    return folder


def _html(
    entries: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    export: Export,
    packet: PacketSettings,
) -> str:
    """The sheet as one self-contained HTML page."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Review sheet</title>",
        "<style>body{font-family:sans-serif;max-width:60rem;margin:auto}"
        "pre{white-space:pre-wrap;background:#f4f4f4;padding:.5rem}"
        "section{border-top:1px solid #999;padding:1rem 0}</style></head><body>",
        "<h1>Review sheet</h1><p>For each row, judge the description against the "
        "Lean declaration and enter wrong, incomplete or faithful in marks.csv, "
        "using the definitions of the grading rubric.</p>",
    ]
    for row, item in entries:
        shown = (
            build_packet(item["name"], export, packet).text
            if item["name"] in export.constants
            else "(no reference entry)"
        )
        parts.append(
            f"<section><h2>{row['row']}: <code>{html.escape(item['name'])}</code></h2>"
            f"<pre>{html.escape(shown)}</pre><h3>Description</h3>"
            f"<pre>{html.escape(item['description'])}</pre></section>"
        )
    parts.append("</body></html>")
    return "\n".join(parts)


def read_marks(path: Path) -> dict[str, str]:
    """Human verdicts by row; blank or unknown entries are left out."""
    marks = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            verdict = (record.get("human_verdict") or "").strip().lower()
            if verdict in VERDICTS:
                marks[record["row"]] = verdict
    return marks


def _share(hits: int, total: int) -> dict[str, Any]:
    """A count, its share and its exact 95% interval."""
    if not total:
        return {"count": hits, "of": 0}
    return {
        "count": hits,
        "of": total,
        "share": hits / total,
        "interval": list(clopper_pearson(hits, total)),
    }


def fold_back(run_root: Path, marks_path: Path) -> dict[str, Any]:
    """Compare the human marks with the graders' verdicts and write the result."""
    key = read_json(run_root / KEY_FILE)
    marks = read_marks(marks_path)
    rows = [
        row | {"human": marks[row["row"]]} for row in key["rows"] if row["row"] in marks
    ]
    graded_wrong = [r for r in rows if r["grader"] == "wrong"]
    graded_not_faithful = [r for r in rows if r["grader"] in ("wrong", "incomplete")]
    sampled_faithful = [r for r in rows if r["grader"] == "faithful"]
    caught = sum(1 for r in graded_wrong if r["human"] == "wrong")
    missed = sum(1 for r in sampled_faithful if r["human"] == "wrong")
    weight = sampled_faithful[0]["weight"] if sampled_faithful else 0.0
    estimated_missed = missed * weight
    recall = caught / (caught + estimated_missed) if caught + estimated_missed else None
    result = {
        "marked": len(rows),
        "unmarked": len(key["rows"]) - len(rows),
        "wrong_precision": _share(caught, len(graded_wrong)),
        "not_faithful_precision": _share(
            sum(1 for r in graded_not_faithful if r["human"] != "faithful"),
            len(graded_not_faithful),
        ),
        "faithful_miss_rate": _share(missed, len(sampled_faithful)),
        "estimated_wrong_missed": estimated_missed,
        "estimated_wrong_recall": recall,
        "agreement": dict(Counter(f"{r['grader']}->{r['human']}" for r in rows)),
    }
    write_json(run_root / FOLD_FILE, result)
    return result
