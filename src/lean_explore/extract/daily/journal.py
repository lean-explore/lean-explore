"""Remember a publication across interruptions, and count its attempts.

Before a publish run touches anything it writes a journal: the version it
is publishing, the versions ``current`` and ``previous`` named, and the step
it has completed. The journal is rewritten, and flushed to disk, after each
step::

    intent -> staged -> indexed -> moved -> linked -> switched -> healthy

and removed when the publication is complete. A version is therefore
published exactly when it is in ``versions`` and no journal names it. A run
that finds a journal was preceded by one that died; it undoes whatever that
run had done, with the links put back as the journal recorded them.

Each attempt on a version is counted before it starts, so a run that is
killed every time, which can leave no other trace, still reaches the limit.
A version past the limit, and a manifest that cannot be read, get a marker
in ``failed``, which later runs leave alone.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from lean_explore.extract.daily.state import write_json_atomically
from lean_explore.extract.daily.versions import fsync_directory

JOURNAL_NAME = "publish-journal.json"
ATTEMPTS_NAME = "publish-attempts.json"
FAILED_DIRECTORY = "failed"
"""Directory of the index root that marks versions whose publication failed."""

STEPS = ("intent", "staged", "indexed", "moved", "linked", "switched", "healthy")
"""The steps of a publication, in order."""


@dataclass(frozen=True)
class Journal:
    """A publication in progress.

    Attributes:
        version: The version being published.
        before: The version ``current`` named when it started, if any.
        previous: The version ``previous`` named when it started, if any.
        step: The last step completed.
    """

    version: str
    before: str | None
    previous: str | None
    step: str = "intent"

    def reached(self, step: str) -> bool:
        """Tell whether the publication got at least as far as a step."""
        return STEPS.index(self.step) >= STEPS.index(step)


def read_journal(root: Path) -> Journal | None:
    """Return the journal of an unfinished publication, if there is one."""
    try:
        document = json.loads((root / JOURNAL_NAME).read_text(encoding="utf-8"))
        return Journal(**document)
    except FileNotFoundError:
        return None


def advance(root: Path, journal: Journal, step: str) -> Journal:
    """Record that a publication completed a step, durably.

    Returns:
        The journal as written.
    """
    journal = replace(journal, step=step)
    write_json_atomically(root / JOURNAL_NAME, asdict(journal))
    return journal


def clear_journal(root: Path) -> None:
    """Remove the journal: the publication is complete, or fully undone."""
    (root / JOURNAL_NAME).unlink(missing_ok=True)
    fsync_directory(root)


def _attempts(root: Path) -> dict[str, int]:
    try:
        return json.loads((root / ATTEMPTS_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def attempts_made(root: Path, version: str) -> int:
    """Return how many runs have started publishing a version."""
    return _attempts(root).get(version, 0)


def count_attempt(root: Path, version: str) -> int:
    """Count one more attempt on a version, forgetting other versions.

    Returns:
        The number of attempts made, this one included.
    """
    made = attempts_made(root, version) + 1
    write_json_atomically(root / ATTEMPTS_NAME, {version: made})
    return made


def forget_attempts(root: Path) -> None:
    """Start counting from nothing again."""
    (root / ATTEMPTS_NAME).unlink(missing_ok=True)


def failure_marker(root: Path, key: str) -> Path:
    """Return the file that marks a version, or a manifest, as failed."""
    return root / FAILED_DIRECTORY / key


def mark_failed(root: Path, key: str, reason: str) -> None:
    """Mark a version or a manifest as failed, with the reason."""
    marker = failure_marker(root, key)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{reason}\n", encoding="utf-8")
    fsync_directory(marker.parent)


def manifest_key(manifest_file: Path) -> str:
    """Name a manifest that cannot be read after its content."""
    digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    return f"manifest-{digest[:16]}"
