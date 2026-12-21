"""Tests for the gh-based GitHub client, with the gh command stubbed out."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from lean_explore.extract.discovery.github import (
    NO_RESPONSE,
    GithubClient,
    GithubError,
    GraphqlAnswer,
    GraphqlError,
    parse_included_output,
)


def _output(status: int, body: object = None, **headers: str | int) -> str:
    """Format what ``gh api --include`` prints for one response."""
    lines = [f"HTTP/2.0 {status} Status"]
    lines += [f"{name.replace('_', '-')}: {value}" for name, value in headers.items()]
    text = body if isinstance(body, str) else json.dumps(body)
    return "\r\n".join(lines) + "\r\n\r\n" + (text or "")


class FakeGh:
    """Replay queued outputs and record the commands and waits."""

    def __init__(self, outputs: list[str]):
        """Queue the outputs, one per call."""
        self.outputs = outputs
        self.commands: list[list[str]] = []
        self.sleeps: list[float] = []
        self.timeouts: list[float | None] = []

    def run(self, command, input=None, **kwargs):
        """Return the next output as a completed process, or raise it."""
        self.commands.append(command)
        self.timeouts.append(kwargs.get("timeout"))
        stdout = self.outputs.pop(0)
        if isinstance(stdout, Exception):
            raise stdout
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="error")

    def client(self) -> GithubClient:
        """Build a client around this fake, with a fixed clock."""
        return GithubClient(
            executable="gh",
            runner=self.run,
            sleep=self.sleeps.append,
            clock=lambda: 1000.0,
            max_attempts=3,
        )


class TestParseIncludedOutput:
    """Splitting status, headers and body."""

    def test_json_body(self):
        """Headers are lowercased and the body is decoded."""
        response = parse_included_output(_output(200, {"a": 1}, ETag='"x"'))
        assert response.status == 200
        assert response.headers["etag"] == '"x"'
        assert response.body == {"a": 1}

    def test_text_body_and_missing_header(self):
        """A body that is not JSON stays text."""
        response = parse_included_output(_output(502, "<html>bad gateway</html>"))
        assert response.body == "<html>bad gateway</html>"
        assert response.header_int("x-ratelimit-remaining") is None

    def test_not_http(self):
        """Output without a status line is an error."""
        with pytest.raises(GithubError):
            parse_included_output("gh: command failed")


class TestRequests:
    """Retries and rate limits."""

    def test_get_builds_arguments(self):
        """Query parameters become ``-f`` fields of a GET request."""
        fake = FakeGh([_output(200, {"total_count": 0})])
        response = fake.client().get("search/repositories", {"q": "language:Lean"})
        assert response.body == {"total_count": 0}
        assert fake.commands[0] == [
            "gh",
            "api",
            "--include",
            "--method",
            "GET",
            "search/repositories",
            "-f",
            "q=language:Lean",
        ]

    def test_server_error_is_retried(self):
        """A 502 is retried after a short wait."""
        fake = FakeGh([_output(502, "bad"), _output(200, {})])
        assert fake.client().get("x").status == 200
        assert fake.sleeps == [5.0]

    def test_exhausted_limit_waits_for_reset(self):
        """A 403 with no requests left waits until the reset time."""
        limited = _output(
            403,
            {"message": "API rate limit exceeded"},
            X_RateLimit_Remaining=0,
            X_RateLimit_Reset=1060,
        )
        fake = FakeGh([limited, _output(200, {})])
        fake.client().get("x")
        assert fake.sleeps == [62.0]

    def test_retry_after(self):
        """A secondary rate limit with Retry-After waits that long."""
        limited = _output(429, {"message": "secondary rate limit"}, Retry_After=7)
        fake = FakeGh([limited, _output(200, {})])
        fake.client().get("x")
        assert fake.sleeps == [8.0]

    def test_secondary_limit_without_headers(self):
        """A rate limit message without headers waits a fixed time."""
        limited = _output(403, {"message": "You have exceeded a secondary rate limit"})
        fake = FakeGh([limited, _output(200, {})])
        fake.client().get("x")
        assert fake.sleeps == [30.0]

    def test_last_request_of_window_paces(self):
        """A success that used the last request waits for the reset."""
        last = _output(200, {}, X_RateLimit_Remaining=0, X_RateLimit_Reset=1010)
        fake = FakeGh([last])
        fake.client().get("x")
        assert fake.sleeps == [12.0]

    def test_not_found_is_not_retried(self):
        """A 404 raises at once."""
        fake = FakeGh([_output(404, {"message": "Not Found"})])
        with pytest.raises(GithubError) as raised:
            fake.client().get("x")
        assert raised.value.status == 404

    def test_gives_up(self):
        """Persistent server errors raise after the last attempt."""
        fake = FakeGh([_output(502, "bad")] * 3)
        with pytest.raises(GithubError):
            fake.client().get("x")

    def test_no_output_is_retried_then_raised(self):
        """A gh failure without HTTP output is tried again, then raises status 0."""
        fake = FakeGh(["", "", ""])
        with pytest.raises(GithubError, match="error") as raised:
            fake.client().get("x")
        assert raised.value.status == NO_RESPONSE
        assert len(fake.commands) == 3
        assert fake.sleeps == [5.0, 10.0]

    def test_no_output_then_success(self):
        """A passing failure of gh does not fail the request."""
        fake = FakeGh(["", _output(200, {"ok": True})])
        assert fake.client().get("x").body == {"ok": True}

    def test_every_command_has_a_timeout(self):
        """A gh command that hangs is cut off and counts as no response."""
        expired = subprocess.TimeoutExpired("gh", 60)
        fake = FakeGh([expired, _output(200, {"ok": True})])
        client = fake.client()
        assert client.get("x").body == {"ok": True}
        assert fake.timeouts == [60.0, 60.0]
        assert client.request_count == 2

    def test_request_count_is_safe_across_threads(self):
        """Requests from several threads are all counted."""
        client = GithubClient(
            runner=lambda command, **kwargs: subprocess.CompletedProcess(
                command, 0, stdout=_output(200, {}), stderr=""
            ),
            sleep=lambda seconds: None,
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: client.get("x"), range(400)))
        assert client.request_count == 400


class TestGraphql:
    """GraphQL data, errors and rate limits."""

    def test_data_and_node_errors(self):
        """Errors about single nodes leave the data usable."""
        error = {"type": "NOT_FOUND", "path": ["nodes", 0], "message": "not found"}
        body = {"data": {"nodes": [None]}, "errors": [error]}
        fake = FakeGh([_output(200, body)])
        assert fake.client().graphql("query", {"ids": ["x"]}) == GraphqlAnswer(
            {"nodes": [None]}, (GraphqlError("NOT_FOUND", ("nodes", 0)),)
        )
        assert fake.commands[0][-3:] == ["graphql", "--input", "-"]

    def test_errors_without_data(self):
        """Errors with no data raise."""
        fake = FakeGh([_output(200, {"errors": [{"message": "syntax"}]})])
        with pytest.raises(GithubError, match="syntax"):
            fake.client().graphql("query", {})

    def test_rate_limited_is_retried(self):
        """A RATE_LIMITED error waits for the reset and retries."""
        limited = _output(
            200, {"errors": [{"type": "RATE_LIMITED"}]}, X_RateLimit_Reset=1100
        )
        fake = FakeGh([limited, _output(200, {"data": {"ok": True}})])
        assert fake.client().graphql("query", {}) == GraphqlAnswer({"ok": True})
        assert fake.sleeps == [130.0]

    def test_rate_limited_gives_up(self):
        """A query that stays rate limited raises."""
        limited = _output(200, {"errors": [{"type": "RATE_LIMITED"}]})
        fake = FakeGh([limited] * 3)
        with pytest.raises(GithubError, match="rate limit"):
            fake.client().graphql("query", {})


def test_missing_gh_is_not_a_repository_failure():
    """A machine without ``gh`` gets no response, for any repository."""

    def missing(*arguments, **options):
        raise FileNotFoundError("gh")

    client = GithubClient(runner=missing, sleep=lambda seconds: None)
    with pytest.raises(GithubError, match="gh did not start") as raised:
        client.graphql("query", {})
    assert raised.value.external
