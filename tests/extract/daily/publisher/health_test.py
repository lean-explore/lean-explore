"""Tests for asking a backend, over HTTP, which version it serves."""

from dataclasses import replace

import pytest

from lean_explore.extract.daily.publisher import PublishError
from lean_explore.extract.daily.publisher.health import (
    NothingServedError,
    served_version,
    wait_for_version,
)

OLD, NEW = "20261201_030000", "20261202_030000"


def test_backend_reporting_the_version_is_healthy(settings, backend):
    """The answer's field names the version the backend reads."""
    backend.load(NEW)

    assert served_version(backend.url, "index_version") == NEW
    assert wait_for_version(settings, NEW, 0) == NEW
    assert wait_for_version(settings, None, 0) == NEW


def test_lucky_answers_of_one_of_two_workers_do_not_pass(settings, backend):
    """Only an unbroken row of right answers counts."""
    backend.load(OLD)
    backend.answers = [NEW, NEW, OLD, NEW, OLD, NEW, NEW, NEW]

    assert wait_for_version(settings, NEW, 5) == NEW
    assert backend.requests == 8

    backend.answers = [NEW, NEW]
    with pytest.raises(PublishError, match=f"reports version {OLD}, not {NEW}"):
        wait_for_version(settings, NEW, 0)


def test_two_versions_in_turn_are_not_one_version(settings, backend):
    """Asked which version is served, a mixed pool gives no answer."""
    backend.load(OLD)
    backend.answers = [NEW, OLD] * 2000

    with pytest.raises(PublishError, match="Not healthy within 0.2 s"):
        wait_for_version(settings, None, 0.2)


def test_backend_that_stays_on_the_old_version_times_out(settings, backend):
    """The error says what the backend reports."""
    backend.load(OLD)

    with pytest.raises(PublishError, match=f"reports version {OLD}, not {NEW}"):
        wait_for_version(settings, NEW, 0.2)

    assert backend.requests > 1


def test_backend_without_a_search_engine_is_given_up_on_early(settings, backend):
    """A worker that loaded nothing does not load it while one waits."""
    backend.load(NEW)
    backend.broken.add(NEW)

    with pytest.raises(NothingServedError, match="no version is served"):
        wait_for_version(settings, NEW, 3600)


@pytest.mark.parametrize("body", [b"ok", b"[]", b'{"status": "ok"}'])
def test_answer_without_the_field_is_not_healthy(settings, backend, monkeypatch, body):
    """A health URL that does not follow the contract is said to be so."""
    monkeypatch.setattr(backend, "answer", lambda: (200, body))

    with pytest.raises(PublishError, match="without a JSON field 'index_version'"):
        wait_for_version(settings, NEW, 0)


def test_any_answer_with_status_200_passes_when_no_field_is_asked_for(
    settings, backend, monkeypatch
):
    """Without the field the old process and the new are not told apart."""
    monkeypatch.setattr(backend, "answer", lambda: (200, b"ok"))
    settings = replace(settings, health_version_field=None)

    assert wait_for_version(settings, NEW, 0) is None
    assert not settings.can_verify


def test_error_status_and_no_server_are_not_healthy(settings, backend):
    """A backend that answers 503, or not at all, fails within the timeout."""
    backend.down = True
    with pytest.raises(PublishError, match="503"):
        wait_for_version(settings, NEW, 0.1)

    nowhere = replace(settings, health_url="http://127.0.0.1:9/health")
    with pytest.raises(PublishError, match="did not answer"):
        wait_for_version(nowhere, NEW, 0)
