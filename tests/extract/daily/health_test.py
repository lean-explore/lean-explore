"""Tests for asking a backend, over HTTP, which version it serves."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lean_explore.extract.daily import health
from lean_explore.extract.daily.checks import PublishError
from lean_explore.extract.daily.health import (
    check_serving,
    served_version,
    wait_until_healthy,
)

OLD, NEW = "20261201_030000", "20261202_030000"


@pytest.fixture
def backend(monkeypatch):
    """A local HTTP server whose answers a test sets, one per request."""
    answers: list[tuple[int, bytes]] = []
    state = {"requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            index = min(state["requests"], len(answers)) - 1
            status, body = answers[index]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(health, "POLL_SECONDS", 0.02)
    state["url"] = f"http://127.0.0.1:{server.server_port}/health"
    state["answers"] = answers
    yield state
    server.shutdown()
    server.server_close()


def serving(version: str) -> tuple[int, bytes]:
    """The answer of a backend that reports a version."""
    return 200, json.dumps({"status": "ok", "index_version": version}).encode()


def test_backend_reporting_the_version_is_healthy(backend):
    """The answer's field names the version the backend reads."""
    backend["answers"].append(serving(NEW))

    assert served_version(backend["url"], "index_version") == NEW
    wait_until_healthy(backend["url"], 5, "index_version", NEW)
    check_serving(backend["url"], "index_version", None)


def test_old_process_answering_does_not_pass_for_the_new_version(backend):
    """A switch command that returns early cannot make a publication pass."""
    backend["answers"].extend([serving(OLD), (503, b""), serving(OLD), serving(NEW)])

    wait_until_healthy(backend["url"], 5, "index_version", NEW)

    assert backend["requests"] == 4


def test_backend_that_stays_on_the_old_version_times_out(backend):
    """The error says what the backend reports."""
    backend["answers"].append(serving(OLD))

    with pytest.raises(PublishError, match=f"reports version {OLD}, not {NEW}"):
        wait_until_healthy(backend["url"], 0.2, "index_version", NEW)

    assert backend["requests"] > 1


@pytest.mark.parametrize(
    "answer", [(200, b"ok"), (200, b"[]"), (200, b'{"status": "ok"}')]
)
def test_answer_without_the_field_is_not_healthy(backend, answer):
    """A health URL that does not follow the contract is said to be so."""
    backend["answers"].append(answer)

    with pytest.raises(PublishError, match="without a JSON field 'index_version'"):
        check_serving(backend["url"], "index_version", NEW)


def test_any_answer_with_status_200_passes_when_no_field_is_asked_for(backend):
    """Without the field the old process and the new are not told apart."""
    backend["answers"].append((200, b"ok"))

    wait_until_healthy(backend["url"], 5, None, NEW)

    assert served_version(backend["url"], None) is None


def test_error_status_and_no_server_are_not_healthy(backend):
    """A backend that answers 503, or not at all, fails within the timeout."""
    backend["answers"].append((503, b"starting"))
    with pytest.raises(PublishError, match="Not healthy within 0.1 s"):
        wait_until_healthy(backend["url"], 0.1, None, None)

    with pytest.raises(PublishError, match="did not answer"):
        check_serving("http://127.0.0.1:9/health", None, None)
