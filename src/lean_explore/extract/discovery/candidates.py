"""The repositories that passed some filters, and the name of a package."""

import hashlib
import re
from dataclasses import dataclass

from lean_explore.extract.discovery.records import (
    ListedRepository,
    Probe,
    SourceSummary,
)

MAX_NAME_CHARACTERS = 100
_UNSAFE_NAME_CHARACTER = re.compile(r"[^a-z0-9._-]|^\.")


@dataclass(frozen=True)
class ProbedRepository:
    """A repository whose probe passed the filters, so that it has a commit."""

    repository: ListedRepository
    probe: Probe

    @property
    def commit(self) -> str:
        """The head commit; the filters let no probe without one pass."""
        assert self.probe.commit is not None
        return self.probe.commit


@dataclass(frozen=True)
class Candidate:
    """A repository that passed every free filter, with all its records."""

    repository: ListedRepository
    probe: Probe
    sources: SourceSummary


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
