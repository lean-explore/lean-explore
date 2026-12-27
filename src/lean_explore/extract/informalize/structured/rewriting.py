"""Rewrite one description: write it, have it checked, and repair it.

A draft is checked against the Lean code by a second request, and by rules
that cost nothing. The first draft is also compared with the description it
replaces. What is found goes back to the writer, which judges each finding,
since many are wrong, and answers with a corrected description. That one is
checked again. If the last check still finds something, the entry is left as
it was.
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum

from lean_explore.extract.informalize.structured.entry import Entry, read_entry
from lean_explore.extract.informalize.structured.findings import (
    check_by_rule,
    lost_qualifiers,
)
from lean_explore.extract.informalize.structured.material import Material
from lean_explore.extract.informalize.structured.prompts import (
    check_prompt,
    compare_prompt,
    repair_prompt,
    write_prompt,
)
from lean_explore.util.text_generation import (
    ProviderConfigurationError,
    TextGenerator,
)

logger = logging.getLogger(__name__)

_MAX_REPAIRS = 2
_MAX_TRIES = 3
"""Requests for one answer before the model counts as giving none."""

_FAULT = re.compile(r"\W*(WRONG|UNSHOWN|MISSING)\b.*\|")
_NO_FAULT = re.compile(r"nothing found|\| *[-—–] *\| *[-—–] *\| *[-—–]")
_DIFFERENCE = re.compile(r"\W*(LOST|CHANGED|ADDED|UNDEFINED|UNREADABLE)\b")
_NOT_CHECKED = "UNSHOWN | - | - | no answer from the checker"


class Outcome(str, Enum):
    """How the rewriting of one description ended."""

    REWRITTEN = "rewritten"
    KEPT = "kept"
    """The model found the present description good as it is."""

    UNSETTLED = "unsettled"
    """The last check still found a fault."""

    UNANSWERED = "unanswered"
    """The model gave no usable answer."""


@dataclass(frozen=True)
class Models:
    """The model of each kind of request."""

    writer: TextGenerator
    """Writes, checks against the code, and repairs."""

    comparer: TextGenerator
    """Compares with the earlier description, which needs less thought."""


@dataclass(frozen=True)
class _Findings:
    against_code: list[str]
    against_description: list[str]
    by_rule: list[str]

    def __bool__(self) -> bool:
        return bool(self.against_code or self.against_description or self.by_rule)


async def _ask(model: TextGenerator, prompt: str) -> str:
    """Return a model's answer, or nothing if it gives none."""
    for _ in range(_MAX_TRIES):
        try:
            answer = await model.generate(prompt)
        except ProviderConfigurationError:
            raise
        except Exception as error:  # Whatever it is, it is no answer.
            logger.warning("A rewriting request failed: %s", error)
            continue
        if answer and answer.strip():
            return answer
    return ""


async def _check(models: Models, material: Material, text: str) -> list[str]:
    """Return the faults that a reader of the Lean code finds."""
    answer = await _ask(models.writer, check_prompt(material, text))
    if not answer:
        return [_NOT_CHECKED]
    lines = [line.strip() for line in answer.split("\n")]
    return [line for line in lines if _FAULT.match(line) and not _NO_FAULT.search(line)]


async def _compare(models: Models, before: str, after: str) -> list[str]:
    """Return where the new description differs from the earlier one."""
    answer = await _ask(models.comparer, compare_prompt(before, after))
    answer = re.sub(r"</?(pair|block)[^>]*>", "", answer)
    differences = [
        line.strip() for line in answer.split("\n") if _DIFFERENCE.match(line)
    ]
    return differences + lost_qualifiers(before, after)


async def _review(
    models: Models, material: Material, draft: Entry, is_first: bool
) -> _Findings:
    text = material.description if draft.kept else draft.as_text()
    differences = []
    if is_first and not draft.kept:
        differences = await _compare(models, material.description, text)
    return _Findings(
        await _check(models, material, text),
        differences,
        check_by_rule(draft, text, material, is_first),
    )


async def _first_draft(models: Models, material: Material) -> Entry | None:
    for _ in range(_MAX_TRIES):
        answer = await _ask(models.writer, write_prompt(material))
        if draft := read_entry(answer, material.description):
            return draft
    return None


async def rewrite(models: Models, material: Material) -> tuple[Outcome, Entry | None]:
    """Rewrite one description.

    Args:
        models: The models to ask.
        material: The declaration and its present description.

    Returns:
        How it ended, and the new description if there is one.

    Raises:
        ProviderConfigurationError: If the provider rejects every request, or
            nothing is left to spend.
    """
    draft = await _first_draft(models, material)
    if draft is None:
        return Outcome.UNANSWERED, None
    sheet = draft.sheet
    earlier: list[str] = []
    for repairs in range(_MAX_REPAIRS + 1):
        found = await _review(models, material, draft, is_first=repairs == 0)
        if not found:
            break
        if repairs == _MAX_REPAIRS:
            if found.against_code:
                return Outcome.UNSETTLED, None
            break
        prompt = repair_prompt(
            material,
            draft,
            sheet,
            found.by_rule + found.against_code,
            found.against_description,
            earlier,
        )
        answer = await _ask(models.writer, prompt)
        earlier += found.against_code
        if not answer and found.against_code:
            return Outcome.UNSETTLED, None
        repaired = (
            read_entry(answer, material.description)
            if "<statement>" in answer
            else None
        )
        if repaired is None:  # It found every finding mistaken.
            break
        draft = repaired
    return (Outcome.KEPT, None) if draft.kept else (Outcome.REWRITTEN, draft)
