"""Read the GitHub API through the authenticated ``gh`` command.

Every request runs ``gh api --include`` so that the status line and the rate
limit headers can be read. The client waits when a rate limit is exhausted and
retries server errors, secondary rate limits and commands that time out or
print nothing. It only sends GET requests and GraphQL queries; it never writes
to GitHub.
"""

import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

from lean_explore.extract.discovery import json_values

logger = logging.getLogger(__name__)

EXECUTABLE_ENVIRONMENT_VARIABLE = "LEAN_EXPLORE_GH"
_RETRY_STATUSES = {500, 502, 503, 504}
_DEFAULT_BACKOFF_SECONDS = 30.0
_COMMAND_TIMEOUT_SECONDS = 60.0
_NO_RESPONSE_BACKOFF_SECONDS = 5.0
_NO_RESPONSE_ATTEMPTS = 3
NO_RESPONSE = 0
"""Status of a request that got no HTTP response: ``gh`` is missing, timed out,
could not connect or is not signed in."""

_EXTERNAL_STATUSES = frozenset({NO_RESPONSE, 401, 403, 429, 503})
"""Statuses that concern the connection, the account or the service."""


class GithubError(RuntimeError):
    """A request that failed for a reason other than rate limits."""

    def __init__(self, status: int, message: str):
        """Store the HTTP status with the message."""
        super().__init__(f"GitHub returned {status}: {message}")
        self.status = status

    @property
    def external(self) -> bool:
        """Whether the cause cannot be the repository that was asked about."""
        return self.status in _EXTERNAL_STATUSES


@dataclass
class GithubResponse:
    """Status, headers and decoded body of one response."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: object = None

    def header_int(self, name: str) -> int | None:
        """Return a header as an integer, or None when it is absent."""
        value = self.headers.get(name.lower())
        return int(value) if value and value.strip().isdigit() else None


@dataclass(frozen=True)
class GraphqlError:
    """One entry of the ``errors`` of a GraphQL answer.

    Attributes:
        kind: GitHub's ``type`` of the error, such as ``NOT_FOUND``.
        path: Fields and list positions that lead to what is null for it.
    """

    kind: str | None
    path: tuple[object, ...]


@dataclass(frozen=True)
class GraphqlAnswer:
    """The ``data`` and the ``errors`` of a GraphQL answer."""

    data: Mapping[str, object]
    errors: tuple[GraphqlError, ...] = ()


class CommandRunner(Protocol):
    """The part of ``subprocess.run`` that the client uses."""

    def __call__(
        self,
        command: list[str],
        /,
        *,
        input: str | None,
        capture_output: bool,
        text: Literal[True],
        encoding: str,
        errors: str,
        check: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command to its end and return what it printed."""
        ...


def _graphql_error(value: object) -> GraphqlError:
    """Read one GraphQL error."""
    fields = json_values.fields(value)
    logger.debug("GraphQL error: %s", fields.get("message"))
    return GraphqlError(
        json_values.optional_text(fields.get("type")),
        tuple(json_values.items(fields.get("path"))),
    )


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
        runner: CommandRunner = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        max_attempts: int = 6,
        timeout_seconds: float = _COMMAND_TIMEOUT_SECONDS,
    ):
        """Configure the client.

        Args:
            executable: The ``gh`` command; defaults to ``LEAN_EXPLORE_GH`` or
                ``gh``.
            runner: Runs a command, as ``subprocess.run`` does.
            sleep: Function that waits a number of seconds.
            clock: Function that returns the current Unix time.
            max_attempts: Attempts per request before giving up.
            timeout_seconds: Time one ``gh`` command may take.
        """
        self.executable = executable or os.getenv(EXECUTABLE_ENVIRONMENT_VARIABLE, "gh")
        self.runner = runner
        self.sleep = sleep
        self.clock = clock
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds
        self.request_count = 0
        self._count_lock = threading.Lock()

    def _run(self, arguments: list[str], stdin: str | None) -> GithubResponse:
        """Run one ``gh api`` command and parse what it printed.

        Raises:
            GithubError: With status ``NO_RESPONSE`` if the command cannot be
                started, times out or prints no HTTP response.
        """
        with self._count_lock:
            self.request_count += 1
        try:
            completed = self.runner(
                [self.executable, "api", "--include", *arguments],
                input=stdin,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            raise GithubError(
                NO_RESPONSE, f"gh timed out after {self.timeout_seconds:.0f} s"
            ) from error
        except OSError as error:
            raise GithubError(NO_RESPONSE, f"gh did not start: {error}") from error
        if not completed.stdout.startswith("HTTP/"):
            message = completed.stderr.strip()[:300] or "no output from gh"
            raise GithubError(NO_RESPONSE, message)
        return parse_included_output(completed.stdout)

    def _run_with_retry(
        self, arguments: list[str], stdin: str | None
    ) -> GithubResponse:
        """Run a command, trying again a few times when it gets no response."""
        attempts = min(self.max_attempts, _NO_RESPONSE_ATTEMPTS)
        for attempt in range(1, attempts + 1):
            try:
                return self._run(arguments, stdin)
            except GithubError as error:
                if error.status != NO_RESPONSE or attempt == attempts:
                    raise
                delay = _NO_RESPONSE_BACKOFF_SECONDS * 2 ** (attempt - 1)
                logger.warning("%s; retrying in %.0f s", error, delay)
                self.sleep(delay)
        raise GithubError(NO_RESPONSE, "no attempts made")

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
            response = self._run_with_retry(arguments, stdin)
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
        raise GithubError(NO_RESPONSE, "no attempts made")

    def get(
        self, path: str, parameters: dict[str, str | int] | None = None
    ) -> GithubResponse:
        """Send a GET request to a REST path with query parameters."""
        arguments = ["--method", "GET", path]
        for name, value in (parameters or {}).items():
            arguments += ["-f", f"{name}={value}"]
        return self.request(arguments)

    def graphql(self, query: str, variables: Mapping[str, object]) -> GraphqlAnswer:
        """Run a GraphQL query.

        An error about a single node, such as a deleted repository, leaves
        that node or a field of it null; the caller reads the errors of the
        answer to tell why.

        Raises:
            GithubError: If the response carries errors and no data, or stays
                rate limited.
            ValueError: If the response is not a GraphQL answer.
        """
        body = json.dumps({"query": query, "variables": variables})
        for _ in range(self.max_attempts):
            response = self.request(["graphql", "--input", "-"], stdin=body)
            payload = response.body if isinstance(response.body, dict) else {}
            data = json_values.fields(payload.get("data"))
            errors = tuple(
                map(_graphql_error, json_values.items(payload.get("errors")))
            )
            if not any(error.kind == "RATE_LIMITED" for error in errors):
                break
            reset = response.header_int("x-ratelimit-reset") or 0
            self.sleep(max(reset - self.clock(), 0.0) + _DEFAULT_BACKOFF_SECONDS)
        else:
            raise GithubError(403, "GraphQL rate limit exceeded")
        if errors and not data:
            raise GithubError(response.status, json.dumps(payload["errors"])[:300])
        return GraphqlAnswer(data, errors)
