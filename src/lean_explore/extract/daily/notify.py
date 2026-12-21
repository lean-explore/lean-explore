"""Report the outcome of a scheduled run to a person, once for each condition.

The settings may name a command, such as a script that sends an e-mail or a
chat message. It gets the outcome in environment variables and must not block
for long. Whether it succeeded is returned, so that a run nobody was told about
can end with an exit status that says so.

A condition that lasts, such as a backend that is down, fails every run of a
timer. ``Notices`` remembers when a person was last told of it.

The commands that the settings name are run with a small environment of
their own, so that a key given to the run, such as a model provider's, is
not handed to them.
"""

import json
import logging
import os
import subprocess
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lean_explore.extract.daily.versions import write_json_atomically

logger = logging.getLogger(__name__)

NOTIFY_TIMEOUT_SECONDS = 60
"""Longest the notification command may run."""

NOTICES_NAME = "notices.json"
"""File of the index root, or work directory, that ``Notices`` keeps."""

_PASSED_ON = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TZ",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
)
"""Variables a configured command gets; the last two let it reach a user's
systemd."""


def command_environment(
    extra: Mapping[str, str] | None = None, passed_on: Sequence[str] = ()
) -> dict[str, str]:
    """Return the environment a command named in the settings is run with.

    Args:
        extra: Variables to add.
        passed_on: Names of further variables to pass on when they are set.
    """
    names = (*_PASSED_ON, *passed_on)
    environment = {name: os.environ[name] for name in names if name in os.environ}
    return {**environment, **(extra or {})}


def notify(
    command: Sequence[str] | None, stage: str, status: str, summary: str
) -> bool:
    """Tell a person how a run ended.

    Args:
        command: The command to run, or None to only log.
        stage: ``build``, ``publish`` or ``rollback``.
        status: ``success``, ``degraded``, ``held`` or ``failure``.
        summary: What happened; it is passed on as one line.

    Returns:
        Whether the command was run and succeeded.
    """
    summary = " ".join(summary.split())
    level = logging.INFO if status == "success" else logging.ERROR
    logger.log(level, "%s %s: %s", stage, status, summary)
    if not command:
        return False
    environment = command_environment(
        {
            "LEAN_EXPLORE_INDEX_STAGE": stage,
            "LEAN_EXPLORE_INDEX_STATUS": status,
            "LEAN_EXPLORE_INDEX_SUMMARY": summary,
        }
    )
    try:
        subprocess.run(
            list(command),
            env=environment,
            timeout=NOTIFY_TIMEOUT_SECONDS,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.error("Notification command failed: %s", error)
        return False
    return True


class Notices:
    """When a person was last told of each lasting condition."""

    def __init__(self, path: Path, now: datetime | None = None) -> None:
        """Read what was told before; an unreadable file counts as nothing."""
        self._path = path
        self._now = now or datetime.now(timezone.utc)
        self._told: dict[str, datetime] = {}
        try:
            recorded = json.loads(path.read_text(encoding="utf-8"))
            self._told = {
                key: datetime.fromisoformat(told) for key, told in recorded.items()
            }
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as error:
            logger.error("Could not read %s: %s", path, error)

    def due(self, condition: str, remind_after: timedelta = timedelta(days=1)) -> bool:
        """Tell whether a person should be told of a condition now."""
        told = self._told.get(condition)
        return told is None or not told <= self._now < told + remind_after

    def record(self, told: Collection[str], still: Collection[str] = ()) -> None:
        """Remember what was told now, and forget the conditions that are over.

        Args:
            told: Conditions a person was told of now.
            still: Conditions that last and that they were told of before.
        """
        kept = {key: self._told[key] for key in still if key in self._told}
        kept |= dict.fromkeys(told, self._now)
        if kept == self._told:
            return
        self._told = kept
        document = {key: moment.isoformat() for key, moment in kept.items()}
        try:
            write_json_atomically(self._path, document)
        except OSError as error:
            logger.error("Could not write %s: %s", self._path, error)
