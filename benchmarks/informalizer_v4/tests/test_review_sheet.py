"""The human review sheet is blind, and its marks fold back into grader quality."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.informalizer_v4.config import PacketSettings
from benchmarks.informalizer_v4.reference import load_export
from benchmarks.informalizer_v4.review_sheet import KEY_FILE, export_sheet, fold_back

FINALS = {
    "i1": "wrong",
    "i2": "incomplete",
    "i3": "unresolved",
    "i4": "faithful",
    "i5": "faithful",
    "i6": "faithful",
    "gold": "wrong",
}


def _assignment(item: str, name: str) -> dict[str, Any]:
    """One assignment row; the gold item carries its seed."""
    row: dict[str, Any] = {"arm": "arm-a", "name": name, "item": item}
    row["status"] = "graded"
    if item == "gold":
        row["gold"] = {
            "seed": "G01",
            "kind": "wrong",
            "error_type": "dropped_hypothesis",
        }
    return row


def write_grading(root: Path) -> None:
    """Grading files with one item of each final verdict and a gold item."""
    directory = root / "grading"
    directory.mkdir(parents=True)
    items, outcomes, assignments = [], [], []
    for index, (item, final) in enumerate(FINALS.items()):
        name = f"Demo.Order.lemma{index}"
        items.append(
            {
                "item": item,
                "name": name,
                "description": f"Text {item}.",
                "packet_sha256": "",
                "fixture": False,
            }
        )
        outcomes.append(
            {
                "item": item,
                "final": final,
                "flagged": final != "faithful",
                "audited": False,
                "first_pass": [{}],
                "review": [],
            }
        )
        assignments.append(_assignment(item, name))
    for file, rows in (
        ("items", items),
        ("outcomes", outcomes),
        ("assignments", assignments),
    ):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (directory / f"{file}.jsonl").write_text(text, encoding="utf-8")


def test_sheet_is_blind_and_marks_fold_back(tmp_path: Path, export: Path) -> None:
    """Flagged items are all shown, faithful ones sampled, the fold-back weighted."""
    root = tmp_path / "run"
    write_grading(root)
    folder = export_sheet(
        root, load_export(export), PacketSettings(), faithful_sample=2, seed=1
    )
    page = (folder / "sheet.html").read_text(encoding="utf-8")
    assert "arm-a" not in page and "unresolved" not in page
    assert "Text gold." not in page
    assert not (folder / KEY_FILE).exists() and (root / KEY_FILE).exists()
    key = {
        row["item"]: row for row in json.loads((root / KEY_FILE).read_text())["rows"]
    }
    assert {"i1", "i2", "i3"} <= set(key) and "gold" not in key
    sampled = sorted(item for item in key if FINALS[item] == "faithful")
    assert len(sampled) == 2 and key[sampled[0]]["weight"] == 1.5
    human = {
        "i1": "wrong",
        "i2": "faithful",
        "i3": "incomplete",
        sampled[0]: "wrong",
        sampled[1]: "faithful",
    }
    marks = folder / "marks.csv"
    with marks.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "declaration", "human_verdict", "category", "note"])
        for item, row in key.items():
            writer.writerow([row["row"], "", human[item], "", ""])
    result = fold_back(root, marks)
    assert (
        result["wrong_precision"]["count"] == 1 and result["wrong_precision"]["of"] == 1
    )
    assert result["not_faithful_precision"]["count"] == 1
    assert result["faithful_miss_rate"]["count"] == 1
    assert result["estimated_wrong_missed"] == pytest.approx(1.5)
    assert result["estimated_wrong_recall"] == pytest.approx(0.4)
