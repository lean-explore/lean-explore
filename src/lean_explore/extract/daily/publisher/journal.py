"""Remember, across interruptions, what is being done to the live version.

The journal file holds one of two things. While a version is published it
holds a ``Publication``, rewritten and flushed to disk after each step::

    intent -> staged -> indexed -> moved -> linked

and removed once the backend serves the version. Whatever else changes the
live version, which is going back, a rollback or an adoption, writes a
``Change`` first: the links wanted, and the version to give up, if any.
Carrying out a change a second time does no harm, so a change that was
interrupted is carried out again from the start.

Each attempt on a version is counted before it starts, so a run that is
killed every time, which can leave no other trace, still reaches the limit.
A version past the limit, and a manifest that cannot be read, get a marker
in ``failed``, which later runs leave alone.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from lean_explore.extract.daily.versions import (
    expect,
    expect_all,
    expect_optional,
    fsync_directory,
    write_json_atomically,
)

JOURNAL_NAME = "publish-journal.json"
ATTEMPTS_NAME = "publish-attempts.json"
FAILED_DIRECTORY = "failed"
"""Directory of the index root that marks versions whose publication failed."""

STEPS = ("intent", "staged", "indexed", "moved", "linked")
"""The steps of a publication, in order."""


@dataclass(frozen=True)
class Publication:
    """A version that is being published.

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


@dataclass(frozen=True)
class Change:
    """Links that are being set, for the backend to follow.

    Attributes:
        target: The version ``current`` must name.
        previous: The version ``previous`` must name, if any.
        reason: Why, for a person.
        discard: A version to mark as failed, and to delete once the backend
            is known to serve the target.
        switch: Whether to run the switch command.
    """

    target: str
    previous: str | None
    reason: str
    discard: str | None = None
    switch: bool = True


def read_journal(root: Path) -> Publication | Change | None:
    """Return what an earlier run did not finish, if there is anything.

    Raises:
        ValueError: If the journal is malformed.
    """
    try:
        document = json.loads((root / JOURNAL_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    fields = expect(dict, document, "The journal")
    try:
        entry = Change(**fields) if "target" in fields else Publication(**fields)
    except TypeError as error:
        raise ValueError(f"{root / JOURNAL_NAME} is malformed: {error}") from error
    names = [entry.previous]
    if isinstance(entry, Change):
        names += [expect(str, entry.target, "target"), entry.discard]
        expect(str, entry.reason, "reason")
        expect(bool, entry.switch, "switch")
    else:
        names += [expect(str, entry.version, "version"), entry.before]
        expect(str, entry.step, "step")
    for name in names:
        expect_optional(str, name, "A version in the journal")
    return entry


def write_journal(root: Path, entry: Publication | Change) -> None:
    """Replace the journal, durably."""
    write_json_atomically(root / JOURNAL_NAME, asdict(entry))


def advance(root: Path, publication: Publication, step: str) -> Publication:
    """Record that a publication completed a step, durably.

    Returns:
        The publication as written.
    """
    publication = replace(publication, step=step)
    write_journal(root, publication)
    return publication


def clear_journal(root: Path) -> None:
    """Remove the journal: nothing is left to finish or to undo."""
    (root / JOURNAL_NAME).unlink(missing_ok=True)
    fsync_directory(root)


def _attempts(root: Path) -> dict[str, int]:
    try:
        document = json.loads((root / ATTEMPTS_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return expect_all(int, document, ATTEMPTS_NAME)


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
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write(f"{reason}\n")
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(marker.parent)


def manifest_key(manifest_file: Path) -> str:
    """Name a manifest that cannot be read after its content."""
    digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    return f"manifest-{digest[:16]}"
