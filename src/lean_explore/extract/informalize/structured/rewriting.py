"""Rewrite one description: write it, have it checked, and repair it.

A draft is checked against the Lean code by a second request, and by rules
that cost nothing. The first draft is also compared with the description it
replaces. What is found goes back to the writer, which judges each finding,
since many are wrong, and answers with a corrected description. That one is
checked again. If the last check still finds something, the entry is left as
it was, and so it is if a request gets no answer in the form it asks for.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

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

_Read = TypeVar("_Read")

_MAX_REPAIRS = 2
_MAX_TRIES = 3
"""Requests for one answer that can be read before the entry is given up."""

_FAULT = re.compile(r"\W*(WRONG|UNSHOWN|MISSING)\b.*\|")
_NO_FAULT = re.compile(r"nothing found|\| *[-—–] *\| *[-—–] *\| *[-—–]")
_NO_FAULTS = re.compile(r"^\W*none\W*$|nothing found", re.I | re.M)
_DIFFERENCE = re.compile(r"\W*(LOST|CHANGED|ADDED|UNDEFINED|UNREADABLE)\b")
_SAME = re.compile(r"<same\s*/?>")
_NO_DIFFERENCES = re.compile(r"^\W*same\W*$", re.I | re.M)


class Outcome(str, Enum):
    """How the rewriting of one description ended."""

    REWRITTEN = "rewritten"
    KEPT = "kept"
    """The model found the present description good as it is."""

    UNSETTLED = "unsettled"
    """The last check still found a fault, or an answer could not be read."""

    UNANSWERED = "unanswered"
    """The model did not answer. Another run may ask again."""


class _GivenUpError(Exception):
    """An entry cannot be worked on any further."""

    def __init__(self, outcome: Outcome) -> None:
        """Remember how the entry ends."""
        super().__init__(outcome.value)
        self.outcome = outcome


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


async def _ask(
    model: TextGenerator, prompt: str, read: Callable[[str], _Read | None]
) -> _Read:
    """Ask until an answer can be read.

    Args:
        model: The model to ask. It repeats a request that fails by itself.
        prompt: The request.
        read: Reads an answer; None says that it is not in the form asked for.

    Raises:
        _GivenUpError: If no answer can be read.
        ProviderConfigurationError: If the provider ends the run.
    """
    outcome = Outcome.UNANSWERED
    for _ in range(_MAX_TRIES):
        try:
            answer = await model.generate(prompt)
        except ProviderConfigurationError:
            raise
        except Exception as error:  # Whatever it is, it is no answer.
            logger.warning("A rewriting request failed: %s", error)
            raise _GivenUpError(Outcome.UNANSWERED) from error
        if answer and answer.strip():
            outcome = Outcome.UNSETTLED
            if (found := read(answer)) is not None:
                return found
    raise _GivenUpError(outcome)


def _read_faults(answer: str) -> list[str] | None:
    """Read the faults that a check found; None if it does not say."""
    lines = [line.strip() for line in answer.split("\n")]
    rows = [line for line in lines if _FAULT.match(line)]
    if not rows and not _NO_FAULTS.search(answer):
        return None
    return [line for line in rows if not _NO_FAULT.search(line)]  # Not empty ones.


def _read_differences(answer: str) -> list[str] | None:
    """Read how two descriptions differ; None if the answer does not say."""
    answer = re.sub(r"</?(pair|block)[^>]*>", "", answer)
    differences = [
        line.strip() for line in answer.split("\n") if _DIFFERENCE.match(line)
    ]
    return differences if differences or _NO_DIFFERENCES.search(answer) else None


async def _review(
    models: Models, material: Material, draft: Entry, is_first: bool
) -> _Findings:
    before = material.description
    text = before if draft.kept else draft.as_text()
    differences = []
    if is_first and not draft.kept:
        prompt = compare_prompt(before, text)
        differences = await _ask(models.comparer, prompt, _read_differences)
        differences = differences + lost_qualifiers(before, text)
    return _Findings(
        await _ask(models.writer, check_prompt(material, text), _read_faults),
        differences,
        check_by_rule(draft, text, material, is_first),
    )


async def _repair(
    models: Models, material: Material, draft: Entry, sheet: str, *findings: list[str]
) -> Entry:
    """Return the corrected draft, or the same if every finding is mistaken."""

    def read(answer: str) -> Entry | None:
        if "<statement>" in answer:
            return read_entry(answer, material.description)
        return draft if _SAME.search(answer) else None

    return await _ask(
        models.writer, repair_prompt(material, draft, sheet, *findings), read
    )


async def _settle(models: Models, material: Material) -> Entry:
    """Write a draft and correct it until nothing is found against it."""
    draft = await _ask(
        models.writer,
        write_prompt(material),
        lambda answer: read_entry(answer, material.description),
    )
    sheet = draft.sheet
    earlier: list[str] = []
    for repairs in range(_MAX_REPAIRS + 1):
        found = await _review(models, material, draft, is_first=repairs == 0)
        if not found:
            break
        if repairs == _MAX_REPAIRS:
            if found.against_code:
                raise _GivenUpError(Outcome.UNSETTLED)
            break
        against_code = found.by_rule + found.against_code
        repaired = await _repair(
            models,
            material,
            draft,
            sheet,
            against_code,
            found.against_description,
            earlier,
        )
        if repaired is draft:
            break
        earlier += found.against_code
        draft = repaired
    return draft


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
    try:
        entry = await _settle(models, material)
    except _GivenUpError as error:
        return error.outcome, None
    return (Outcome.KEPT, None) if entry.kept else (Outcome.REWRITTEN, entry)
