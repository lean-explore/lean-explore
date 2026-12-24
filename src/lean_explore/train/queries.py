"""Judged queries: what the tree ranker is trained and scored on."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, ValidationError, field_validator

RELEVANT_GRADE = 2
"""The lowest grade that counts as an answer when a ranking is scored."""


Grade = Annotated[int, Field(ge=0, le=3)]


class JudgedQuery(BaseModel):
    """A query and the declarations judged for it."""

    id: str
    query: str = Field(min_length=1)
    judgments: dict[str, Grade]
    """Grade of each judged declaration by name: 0 (wrong) to 3 (the answer)."""
    split: str = "train"
    query_type: str = "query"
    """A label that scores are broken down by; "all" is the name of the total."""
    packages: list[str] | None = None
    """The search's package filter."""

    @field_validator("query_type")
    @classmethod
    def _is_not_the_total(cls, value: str) -> str:
        """Refuse the name that scores give to the total over every type."""
        if value == "all":
            raise ValueError("'all' is the name of the total")
        return value


def _parse(line: str) -> JudgedQuery | None:
    """The query of a line, or None if it holds none.

    The validation error is dropped, not chained: it quotes the line, and
    queries may be private.
    """
    try:
        return JudgedQuery.model_validate_json(line)
    except ValidationError:
        return None


def read_queries(path: Path) -> list[JudgedQuery]:
    """Read a JSON Lines file with one judged query per line.

    Raises:
        ValueError: If a line is not a judged query or an id appears twice.
    """
    queries = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            query = _parse(line)
            if query is None:
                raise ValueError(f"{path}:{number} is not a judged query")
            if query.id in seen:
                raise ValueError(f"{path}:{number} repeats an earlier id")
            seen.add(query.id)
            queries.append(query)
    return queries


def write_queries(queries: Iterable[JudgedQuery], path: Path) -> None:
    """Write judged queries as JSON Lines."""
    with path.open("w", encoding="utf-8") as output:
        for query in queries:
            record = query.model_dump(exclude_none=True)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
