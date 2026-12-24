"""Group declarations into requests and read grouped answers.

Asking for several declarations in one request shares the instructions and
the definitions of their terms, and with a command-line provider the tool's
own per-request overhead. Declarations of one module are grouped in file
order, since neighbours use the same terms. Two packages can each have a
module of one name; theirs are not grouped, so that nothing written in one
package is before the model when it describes another. A model can leave a
name out of a grouped answer or return something that is not the requested
JSON object, so an answer is read strictly and whatever is missing is asked
for again alone.
"""

import json
import re
from collections.abc import Sequence
from itertools import groupby
from typing import Protocol, TypeVar


class _InModule(Protocol):
    """A declaration with the module and the package it belongs to."""

    @property
    def module(self) -> str: ...

    @property
    def package(self) -> str | None: ...


ItemT = TypeVar("ItemT", bound=_InModule)

_CONTROL_CHARACTER = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")
"""What JSON makes of a LaTeX command whose backslash is not doubled.

``"\\bot"`` is a backspace and ``ot``. A line break is the only control
character that a description can hold.
"""


def plan_groups(declarations: Sequence[ItemT], group_size: int) -> list[list[ItemT]]:
    """Split declarations into the requests to send.

    Args:
        declarations: Declarations in file order within each module.
        group_size: Largest number of declarations in one request.

    Returns:
        Groups of consecutive declarations of one module of one package, at
        most ``group_size`` each.

    Raises:
        ValueError: If ``group_size`` is not positive.
    """
    if group_size < 1:
        raise ValueError("group_size must be at least 1")
    groups = []
    for _, in_module in groupby(
        declarations, key=lambda item: (item.module, item.package)
    ):
        members = list(in_module)
        for start in range(0, len(members), group_size):
            groups.append(members[start : start + group_size])
    return groups


def _json_object(answer: str) -> dict | None:
    """Find the JSON object in an answer, with or without text around it."""
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_group_answer(answer: str | None, names: Sequence[str]) -> dict[str, str]:
    """Read the descriptions in the answer to a grouped request.

    Args:
        answer: The model's answer, or None if it gave none.
        names: The declaration names the request asked for.

    Returns:
        The description of each requested name that the answer gives as a
        non-empty string. Names the request did not ask for are ignored, and
        an answer that is not a JSON object gives nothing. A description that
        lost part of a formula in JSON is left out: asked for alone, it comes
        as plain text.
    """
    if not answer:
        return {}
    described = _json_object(answer)
    if described is None:
        return {}
    texts = {
        name: described[name].strip()
        for name in names
        if isinstance(described.get(name), str)
    }
    return {
        name: text
        for name, text in texts.items()
        if text and not _CONTROL_CHARACTER.search(text)
    }
