"""Report the outcome of a scheduled run to a person.

The settings may name a command, such as a script that sends an e-mail or a
chat message. It gets the outcome in environment variables and must not block
for long. Without a command the outcome is only logged. A notification that
fails is logged and never changes the outcome of the run.

The commands that the settings name are run with a small environment of
their own, so that a key given to the run, such as a model provider's, is
not handed to them.
"""

import logging
import os
import subprocess
from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

NOTIFY_TIMEOUT_SECONDS = 60
"""Longest the notification command may run."""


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


def command_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment a command named in the settings is run with.

    Args:
        extra: Variables to add.
    """
    environment = {name: os.environ[name] for name in _PASSED_ON if name in os.environ}
    return {**environment, **(extra or {})}


def notify(
    command: Sequence[str] | None, stage: str, status: str, summary: str
) -> None:
    """Tell a person how a run ended.

    Args:
        command: The command to run, or None to only log.
        stage: ``build``, ``publish`` or ``rollback``.
        status: ``success``, ``held`` or ``failure``.
        summary: One line on what happened.
    """
    level = logging.INFO if status == "success" else logging.ERROR
    logger.log(level, "%s %s: %s", stage, status, summary)
    if not command:
        return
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
