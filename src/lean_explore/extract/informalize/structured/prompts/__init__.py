"""The fixed texts of the rewriting prompts, and how a prompt is put together."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path

from lean_explore.extract.informalize.structured.entry import Entry
from lean_explore.extract.informalize.structured.material import Material
from lean_explore.extract.informalize.structured.rows import render_sheet


@cache
def _fixed(name: str) -> str:
    return (Path(__file__).parent / f"{name}.txt").read_text(encoding="utf-8").strip()


def _task(material: Material) -> str:
    return (
        f"{material.text}\n\nThe sheet (rows):\n{render_sheet(material.rows)}\n\n"
        f"Current description:\n{material.description}"
    )


def write_prompt(material: Material) -> str:
    """Ask for a description in the new form."""
    return (
        f"{_fixed('rules')}\n\n{_fixed('example')}\n\n# Your entry\n\n"
        f"{_task(material)}\n\nAnswer:"
    )


def check_prompt(material: Material, text: str) -> str:
    """Ask for every fault of a description against the Lean code."""
    return (
        f"{_fixed('check')}\n\n<entry>\n{material.text}\n\n<description>\n{text}\n"
        "</description>\n</entry>\n\nAnswer:"
    )


def compare_prompt(before: str, after: str) -> str:
    """Ask where the new description does not mean the same as the earlier one."""
    return (
        f"{_fixed('compare')}\n\n<pair 1>\nFIRST:\n{before}\n\nSECOND:\n{after}\n"
        "</pair>\n\nAnswer:"
    )


def _findings(found: Sequence[str]) -> str:
    return "\n".join(f"- {each}" for each in found) or "(none)"


def repair_prompt(
    material: Material,
    draft: Entry,
    sheet: str,
    against_code: Sequence[str],
    against_description: Sequence[str],
    earlier: Sequence[str],
) -> str:
    """Ask for each finding to be judged, and for the corrected description.

    Args:
        material: What is shown about the declaration.
        draft: The description that was checked.
        sheet: What the model wrote for each row before its first draft.
        against_code: What was found against the Lean code.
        against_description: What was found against the earlier description.
        earlier: What was found against the Lean code in rounds before.
    """
    before = ""
    if earlier:
        before = (
            "\n\nFound against the Lean code in earlier rounds (do not undo what was "
            "corrected for these, unless a new finding shows that the earlier one was "
            "mistaken; then decide by the code and the notes on reading it):\n"
            + _findings(earlier)
        )
    return (
        f"{_fixed('rules')}\n\n# Your entry\n\n{_task(material)}\n\n"
        f"# The filled sheet\n\n{sheet}\n\n# Draft\n\n{draft.as_answer()}\n\n"
        f"# Findings\n\nAgainst the Lean code:\n{_findings(against_code)}\n\n"
        "Against the current description:\n"
        f"{_findings(against_description)}{before}\n\n"
        f"# Your task\n\n{_fixed('repair')}"
    )
