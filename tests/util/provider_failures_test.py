"""Tests for telling a provider failure that will repeat from one that may pass."""

import json
import sys

import pytest

from lean_explore.util.text_generation import (
    ProviderConfigurationError,
    check_permanent_failure,
    parse_claude_result,
    parse_codex_events,
    run_command,
)


class TestPermanentFailures:
    """Tests for telling a failure that will repeat from one that may pass."""

    @pytest.mark.parametrize(
        "message",
        [
            "401 Unauthorized",
            "Not logged in. Please run /login",
            "Invalid API key",
            "Authentication required · Sign in again to continue",
            '{"type":"invalid_request_error","message":"..."}',
            "Unsupported value: 'minimal' is not supported with this model",
            "The model `gpt-9` does not exist or you do not have access to it",
            "unknown model: foo",
        ],
    )
    def test_rejections_are_configuration_errors(self, message):
        """A rejected credential, model or request ends the run."""
        with pytest.raises(ProviderConfigurationError, match="codex rejected"):
            check_permanent_failure("codex", message)

    @pytest.mark.parametrize(
        "message", ["", "stream disconnected", "rate limit reached", "timeout"]
    )
    def test_other_failures_are_not(self, message):
        """A failure that may pass on another try raises nothing."""
        check_permanent_failure("codex", message)

    def test_passing_failure_that_mentions_a_credential(self):
        """A server error is passing whatever service it names."""
        check_permanent_failure(
            "codex", "HTTP 503, authentication service temporarily unavailable"
        )

    def test_recovered_error_before_an_answer(self):
        """An error the tool recovered from does not hide the answer."""
        events = [
            {"type": "error", "message": "401 Unauthorized"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Ok."},
            },
        ]

        assert parse_codex_events("\n".join(map(json.dumps, events))) == "Ok."

    async def test_rejection_on_one_stream_and_noise_on_the_other(self):
        """A line on standard error does not hide a rejection on standard output."""
        script = (
            "import sys; sys.stderr.write('Reading prompt from stdin...'); "
            'sys.stdout.write(\'{"type":"error","message":"401 Unauthorized"}\'); '
            "sys.exit(1)"
        )

        with pytest.raises(ProviderConfigurationError, match="401 Unauthorized"):
            await run_command([sys.executable, "-c", script], "")

    def test_last_telling_line_decides(self):
        """Retries reported before the final error do not excuse it."""
        with pytest.raises(ProviderConfigurationError, match="401"):
            check_permanent_failure("codex", "Reconnecting... 5/5\n401 Unauthorized")
        check_permanent_failure("codex", "401 Unauthorized\nReconnecting... 1/5")
        with pytest.raises(ProviderConfigurationError):
            check_permanent_failure("claude", "Credit balance too low")

    def test_server_failure_on_another_line(self):
        """A server error is passing whatever the lines after it mention."""
        check_permanent_failure(
            "codex",
            "HTTP 503 Service Unavailable\nAuthentication service gave no response.",
        )

    def test_server_failure_before_the_final_rejection(self):
        """A 503 in an earlier retry line does not excuse the last line."""
        message = (
            "Reconnecting... 1/5 (HTTP 503 Service Unavailable)\n"
            "Reconnecting... 5/5\n401 Unauthorized"
        )

        with pytest.raises(ProviderConfigurationError, match="401"):
            check_permanent_failure("codex", message)

    def test_expired_sign_in_and_a_server_failure_with_details(self):
        """An expired token is permanent; a 503's explanation is not."""
        expired = (
            'API Error: 401 {"type":"error","error":{"type":"authentication_error",'
            '"message":"OAuth token has expired."}}'
        )
        with pytest.raises(ProviderConfigurationError):
            check_permanent_failure("claude", expired)
        check_permanent_failure(
            "codex",
            "HTTP 503 Service Unavailable\n"
            "Authentication error: upstream identity service did not respond.",
        )

    def test_claude_model_diagnostic(self):
        """Claude's message about a model it cannot use is permanent."""
        message = (
            "There's an issue with the selected model (x). It may not exist or "
            "you may not have access to it."
        )

        with pytest.raises(ProviderConfigurationError):
            check_permanent_failure("claude", message)

    async def test_command_that_fails_with_a_rejection(self):
        """A tool that exits with a rejection on either stream is permanent."""
        for stream in ("stderr", "stdout"):
            script = f"import sys; sys.{stream}.write('Not logged in'); sys.exit(1)"

            with pytest.raises(ProviderConfigurationError, match="Not logged in"):
                await run_command([sys.executable, "-c", script], "")

    def test_codex_error_event(self):
        """A rejection reported in the event stream is permanent."""
        output = json.dumps(
            {"type": "error", "message": "Unsupported value: 'minimal'"}
        )

        with pytest.raises(ProviderConfigurationError, match="Unsupported value"):
            parse_codex_events(output)
        assert (
            parse_codex_events('{"type":"turn.failed","error":{"message":"x"}}') is None
        )

    def test_claude_error_result(self):
        """A Claude run that reports a missing sign-in is permanent."""
        output = json.dumps({"is_error": True, "result": "Please run /login"})

        with pytest.raises(ProviderConfigurationError, match="/login"):
            parse_claude_result(output)
