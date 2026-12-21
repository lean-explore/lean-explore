"""Ask the backend whether it serves, and which version.

The health URL must answer 200 while the backend can serve. To tell the
process that loaded a new version from the one that was running before, the
answer is also expected to be a JSON object with a field (``index_version``
unless the settings name another) holding the name of the version directory
the backend reads, which is the last component of its resolved data
directory. With that field a publication passes only when the backend
reports the version just made live.

Setting the field to null accepts any 200. That cannot distinguish the old
process from the new one: with a switch command that returns before the
restart, the old process answers and the publication passes at once.
"""

import json
import time
import urllib.request

from lean_explore.extract.daily.publisher.checks import PublishError

REQUEST_TIMEOUT_SECONDS = 30
"""Longest one request to the health URL may take."""

POLL_SECONDS = 5.0
"""Pause between two requests while waiting."""


def served_version(url: str, field: str | None) -> str | None:
    """Ask the health URL once.

    Args:
        url: The health URL.
        field: The field of its JSON answer naming the served version, or
            None to accept any answer with status 200.

    Returns:
        The served version, or None when no field is asked for.

    Raises:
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
    return str(version)


def check_serving(url: str, field: str | None, version: str | None) -> None:
    """Check once that the backend serves, and serves the version expected.

    Args:
        url: The health URL.
        field: The field naming the served version, or None.
        version: The version it must report, or None for any.

    Raises:
        PublishError: If it does not.
    """
    served = served_version(url, field)
    if field is not None and version is not None and served != version:
        raise PublishError(f"{url} reports version {served}, not {version}")


def wait_until_healthy(
    url: str,
    timeout_seconds: float,
    field: str | None = None,
    version: str | None = None,
) -> None:
    """Poll the health URL until the backend serves the version expected.

    Args:
        url: The health URL.
        timeout_seconds: How long to keep trying.
        field: The field naming the served version, or None.
        version: The version it must report, or None for any.

    Raises:
        PublishError: If it does not within the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            check_serving(url, field, version)
            return
        except PublishError as error:
            last_error = error
        if time.monotonic() + POLL_SECONDS > deadline:
            break
        time.sleep(POLL_SECONDS)
    raise PublishError(f"Not healthy within {timeout_seconds:g} s: {last_error}")
