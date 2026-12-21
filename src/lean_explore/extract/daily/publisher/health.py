"""Ask the backend whether it serves, and which version.

The health URL must answer 200 while the backend can serve. To tell the
process that loaded a new version from the one that was running before, the
answer is also expected to be a JSON object with a field (``index_version``
unless the settings name another) holding the name of the version directory
the backend reads, or null when it could not load one.

While a backend replaces its workers, two processes answer on one port, so
one answer says little. A version counts as served only after a number of
answers in a row that all name it.

Setting the field to null accepts any 200. That cannot distinguish the old
process from the new one: with a switch command that returns before the
restart, the old process answers and the publication passes at once.
"""

import json
import time
import urllib.request

from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.settings import PublishSettings

REQUEST_TIMEOUT_SECONDS = 30
"""Longest one request to the health URL may take."""

POLL_SECONDS = 5.0
"""Pause before asking again after a wrong answer or none."""

CONFIRM_SECONDS = 0.25
"""Pause before asking again after a right answer."""

NOTHING_SERVED_SECONDS = 60.0
"""How long a backend may answer that it serves no version before waiting for
it is given up: a worker that failed to load an index does not load it later."""


class NothingServedError(PublishError):
    """The backend answers, and says that it serves no version."""


def served_version(url: str, field: str | None) -> str | None:
    """Ask the health URL once.

    Args:
        url: The health URL.
        field: The field of its JSON answer naming the served version, or
            None to accept any answer with status 200.

    Returns:
        The served version, or None when no field is asked for.

    Raises:
        NothingServedError: If the field is null.
        PublishError: If the URL does not answer 200, or a field is asked
            for and the answer is not a JSON object with that field.
    """
    try:
        with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status, body = response.status, response.read(1 << 20)
    except Exception as error:
        raise PublishError(f"{url} did not answer: {error}") from error
    if status != 200:
        raise PublishError(f"{url} answered {status}")
    if field is None:
        return None
    try:
        version = json.loads(body)[field]
    except (ValueError, KeyError, TypeError) as error:
        raise PublishError(
            f"{url} answered 200 without a JSON field {field!r} naming the "
            "served version"
        ) from error
    if version is None:
        raise NothingServedError(f"{url} reports that no version is served")
    return str(version)


def _ask(settings: PublishSettings, wanted: str | None) -> str | None:
    """Ask once and refuse a version other than the one wanted."""
    url, field = str(settings.health_url), settings.health_version_field
    served = served_version(url, field)
    if field is not None and wanted is not None and served != wanted:
        raise PublishError(f"{url} reports version {served}, not {wanted}")
    return served


def wait_for_version(
    settings: PublishSettings, version: str | None, timeout_seconds: float
) -> str | None:
    """Wait until the backend steadily serves a version.

    Args:
        settings: Publish settings, with a health URL.
        version: The version it must report, or None for any one version.
        timeout_seconds: How long to go on asking after a wrong answer; 0
            fails at the first one.

    Returns:
        The version served, or None if the settings ask for no field.

    Raises:
        NothingServedError: If the backend keeps answering that it serves no
            version.
        PublishError: If it does not serve the version within the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    nothing_since = None
    wanted, matches = version, 0
    while True:
        try:
            served = _ask(settings, wanted)
            matches += 1
            if matches >= settings.health_confirmations:
                return served
            wanted, nothing_since = served or version, None
            time.sleep(CONFIRM_SECONDS)
            continue
        except NothingServedError as error:
            nothing_since = nothing_since or time.monotonic()
            if time.monotonic() - nothing_since >= NOTHING_SERVED_SECONDS:
                raise
            last_error: PublishError = error
        except PublishError as error:
            last_error, nothing_since = error, None
        wanted, matches = version, 0
        if time.monotonic() + POLL_SECONDS > deadline:
            raise PublishError(
                f"Not healthy within {timeout_seconds:g} s: {last_error}"
            ) from last_error
        time.sleep(POLL_SECONDS)
