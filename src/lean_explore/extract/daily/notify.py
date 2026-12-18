"""Report the outcome of a scheduled run to a person.

The settings may name a command, such as a script that sends an e-mail or a
chat message. It gets the outcome in environment variables and must not block
for long. Without a command the outcome is only logged. A notification that
fails is logged and never changes the outcome of the run.
"""

import logging
import os
import subprocess
from collections.abc import Sequence

logger = logging.getLogger(__name__)

NOTIFY_TIMEOUT_SECONDS = 60
"""Longest the notification command may run."""


def notify(
    command: Sequence[str] | None, stage: str, status: str, summary: str
) -> None:
    """Tell a person how a run ended.

    Args:
        command: The command to run, or None to only log.
        stage: ``build`` or ``publish``.
        status: ``success``, ``unchanged`` or ``failure``.
        summary: One line on what happened.
    """
    level = logging.ERROR if status == "failure" else logging.INFO
    logger.log(level, "%s %s: %s", stage, status, summary)
    if not command:
        return
    environment = {
        **os.environ,
        "LEAN_EXPLORE_INDEX_STAGE": stage,
        "LEAN_EXPLORE_INDEX_STATUS": status,
        "LEAN_EXPLORE_INDEX_SUMMARY": summary,
    }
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
