"""Read the GitHub API through the authenticated ``gh`` command.

Every request runs ``gh api --include`` so that the status line and the rate
limit headers can be read. The client waits when a rate limit is exhausted and
retries server errors and secondary rate limits. It only sends GET requests and
GraphQL queries; it never writes to GitHub.
"""

import json
import logging
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

EXECUTABLE_ENVIRONMENT_VARIABLE = "LEAN_EXPLORE_GH"
_RETRY_STATUSES = {500, 502, 503, 504}
_DEFAULT_BACKOFF_SECONDS = 30.0


class GithubError(RuntimeError):
    """A request that failed for a reason other than rate limits."""

    def __init__(self, status: int, message: str):
        """Store the HTTP status with the message."""
        super().__init__(f"GitHub returned {status}: {message}")
        self.status = status


@dataclass
class GithubResponse:
    """Status, headers and decoded body of one response."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: Any = None

    def header_int(self, name: str) -> int | None:
        """Return a header as an integer, or None when it is absent."""
        value = self.headers.get(name.lower())
        return int(value) if value and value.strip().isdigit() else None


def parse_included_output(output: str) -> GithubResponse:
    """Split the output of ``gh api --include`` into status, headers and body.

    Args:
        output: Standard output of ``gh api --include``.

    Returns:
        The parsed response. A body that is not JSON is returned as text.

    Raises:
        GithubError: If the output has no HTTP status line.
    """
    head, _, body_text = output.replace("\r\n", "\n").partition("\n\n")
    lines = head.split("\n")
    if not lines or not lines[0].startswith("HTTP/"):
        raise GithubError(0, f"unexpected gh output: {output[:200]!r}")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    try:
        body = json.loads(body_text) if body_text.strip() else None
    except json.JSONDecodeError:
        body = body_text
    return GithubResponse(status=status, headers=headers, body=body)


class GithubClient:
    """Rate-limited reader of the GitHub REST and GraphQL APIs."""

    def __init__(
        self,
        executable: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        max_attempts: int = 6,
    ):
        """Configure the client.

        Args:
            executable: The ``gh`` command; defaults to ``LEAN_EXPLORE_GH`` or
                ``gh``. From WSL, ``gh.exe`` reaches a Windows installation.
            runner: Function with the signature of ``subprocess.run``.
            sleep: Function that waits a number of seconds.
            clock: Function that returns the current Unix time.
            max_attempts: Attempts per request before giving up.
        """
        self.executable = executable or os.getenv(EXECUTABLE_ENVIRONMENT_VARIABLE, "gh")
        self.runner = runner
        self.sleep = sleep
        self.clock = clock
        self.max_attempts = max_attempts
        self.request_count = 0

    def _run(self, arguments: list[str], stdin: str | None) -> GithubResponse:
        """Run one ``gh api`` command and parse what it printed."""
        completed = self.runner(
            [self.executable, "api", "--include", *arguments],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.request_count += 1
        if not completed.stdout.startswith("HTTP/"):
            raise GithubError(0, completed.stderr.strip() or "no output from gh")
        return parse_included_output(completed.stdout)

    def _wait_seconds(self, response: GithubResponse) -> float | None:
        """Return how long to wait before retrying, or None to stop retrying."""
        retry_after = response.header_int("retry-after")
        if retry_after is not None:
            return float(retry_after) + 1.0
        remaining = response.header_int("x-ratelimit-remaining")
        reset = response.header_int("x-ratelimit-reset")
        if response.status in (403, 429) and remaining == 0 and reset is not None:
            return max(reset - self.clock(), 0.0) + 2.0
        message = str(response.body).lower()
        if response.status in (403, 429) and "rate limit" in message:
            return _DEFAULT_BACKOFF_SECONDS
        if response.status in _RETRY_STATUSES:
            return 5.0
        return None

    def _pace(self, response: GithubResponse) -> None:
        """Wait for the reset when a response used the last request of a window."""
        remaining = response.header_int("x-ratelimit-remaining")
        reset = response.header_int("x-ratelimit-reset")
        if remaining == 0 and reset is not None:
            delay = max(reset - self.clock(), 0.0) + 2.0
            logger.info("Rate limit used up, waiting %.0f s", delay)
            self.sleep(delay)

    def request(self, arguments: list[str], stdin: str | None = None) -> GithubResponse:
        """Send one request, waiting out rate limits and retrying server errors.

        Args:
            arguments: Arguments after ``gh api --include``.
            stdin: Request body for ``--input -``.

        Returns:
            The response, with status 200 or 304.

        Raises:
            GithubError: If the request fails or keeps failing.
        """
        for attempt in range(1, self.max_attempts + 1):
            response = self._run(arguments, stdin)
            if response.status in (200, 304):
                self._pace(response)
                return response
            delay = self._wait_seconds(response)
            if delay is None or attempt == self.max_attempts:
                raise GithubError(response.status, str(response.body)[:300])
            logger.warning(
                "GitHub returned %s, retrying in %.0f s", response.status, delay
            )
            self.sleep(delay)
        raise GithubError(0, "no attempts made")

    def get(
        self, path: str, parameters: dict[str, str | int] | None = None
    ) -> GithubResponse:
        """Send a GET request to a REST path with query parameters."""
        arguments = ["--method", "GET", path]
        for name, value in (parameters or {}).items():
            arguments += ["-f", f"{name}={value}"]
        return self.request(arguments)

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        """Run a GraphQL query and return its ``data``.

        Errors about single nodes, such as a deleted repository, leave that
        node null and are only logged.

        Raises:
            GithubError: If the response carries errors and no data, or stays
                rate limited.
        """
        body = json.dumps({"query": query, "variables": variables})
        for _ in range(self.max_attempts):
            response = self.request(["graphql", "--input", "-"], stdin=body)
            payload = response.body if isinstance(response.body, dict) else {}
            errors = payload.get("errors") or []
            if not any(error.get("type") == "RATE_LIMITED" for error in errors):
                break
            reset = response.header_int("x-ratelimit-reset") or 0
            self.sleep(max(reset - self.clock(), 0.0) + _DEFAULT_BACKOFF_SECONDS)
        else:
            raise GithubError(403, "GraphQL rate limit exceeded")
        if errors and not payload.get("data"):
            raise GithubError(response.status, json.dumps(errors)[:300])
        for error in errors:
            logger.debug("GraphQL error: %s", error.get("message"))
        return payload.get("data") or {}
