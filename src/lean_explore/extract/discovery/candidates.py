"""The repository that the stages pass on, and the name of its package."""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

MAX_NAME_CHARACTERS = 100
_UNSAFE_NAME_CHARACTER = re.compile(r"[^a-z0-9._-]|^\.")


@dataclass
class Candidate:
    """A repository with the results of every stage it has passed."""

    record: dict[str, Any]
    probe: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Any] = field(default_factory=dict)


def package_name(full_name: str) -> str:
    """Name a package after its repository, as ``owner--repository``.

    GitHub owners cannot contain two hyphens in a row, so the first ``--``
    separates the owner from the repository. Any character GitHub does not
    allow in a name is replaced, so the name is always a safe directory name.
    A name longer than 100 characters is cut and ends with a hash.
    """
    owner, _, repository = full_name.lower().partition("/")
    name = _UNSAFE_NAME_CHARACTER.sub("-", f"{owner}--{repository}")
    if len(name) <= MAX_NAME_CHARACTERS:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{name[: MAX_NAME_CHARACTERS - 9]}-{digest}"
