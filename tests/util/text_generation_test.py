"""Tests for the model providers behind TextGenerator."""

import asyncio
import json
import os
import sys

import httpx
import openai
import pytest
from tenacity import RetryError, retry, stop_after_attempt

from lean_explore.util import text_generation
from lean_explore.util.text_generation import (
    DEFAULT_MODELS,
    SYSTEM_INSTRUCTIONS,
    ClaudeGenerator,
    CodexGenerator,
    OpenRouterGenerator,
    ProviderConfigurationError,
    check_permanent_failure,
    create_text_generator,
    parse_claude_result,
    parse_codex_events,
    run_command,
)
from tests.extract.builders import llm_response


class FakeOpenRouterClient:
    """Records requests and answers with fixed content."""

    def __init__(self, content: str | None = "  Answer.  ", choices: bool = True):
        """Remember what to answer."""
        self.content = content
        self.choices = choices
        self.requests: list[dict] = []

    async def generate(self, **request):
        """Record the request and answer it."""
        self.requests.append(request)
        response = llm_response(self.content)
        if not self.choices:
            response.choices = []
        return response


@pytest.fixture
def installed(monkeypatch):
    """Pretend the command-line tools are installed."""
    monkeypatch.setattr(text_generation.shutil, "which", lambda program: program)


class TestOpenRouterGenerator:
    """Tests for the OpenRouter provider."""

    async def test_sends_one_user_message(self):
        """The prompt is the only message, and the answer is trimmed."""
        client = FakeOpenRouterClient()
        generator = OpenRouterGenerator("some/model", client=client)

        assert await generator.generate("Prompt.") == "Answer."
        assert client.requests == [
            {
                "model": "some/model",
                "messages": [{"role": "user", "content": "Prompt."}],
                "temperature": 0.3,
            }
        ]

    async def test_reasoning_effort_is_requested(self):
        """A reasoning effort goes into the request body."""
        client = FakeOpenRouterClient()
        generator = OpenRouterGenerator("m", reasoning_effort="low", client=client)

        await generator.generate("Prompt.")

        assert client.requests[0]["extra_body"] == {"reasoning": {"effort": "low"}}

    @pytest.mark.parametrize(
        "client",
        [
            FakeOpenRouterClient(content=None),
            FakeOpenRouterClient(content=""),
            FakeOpenRouterClient(choices=False),
        ],
    )
    async def test_no_answer(self, client):
        """An empty or missing answer is None."""
        assert await OpenRouterGenerator("m", client=client).generate("Prompt.") is None

    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_rejected_credential_is_a_configuration_error(self, wrapped):
        """A bad key or unknown model is permanent, also after the client's retries."""
        response = httpx.Response(401, request=httpx.Request("POST", "https://x"))
        rejected = openai.AuthenticationError("bad key", response=response, body=None)

        class RejectingClient:
            async def generate(self, **request):
                if not wrapped:
                    raise rejected

                @retry(stop=stop_after_attempt(1))
                async def attempt():
                    raise rejected

                await attempt()

        generator = OpenRouterGenerator("some/model", client=RejectingClient())

        with pytest.raises(ProviderConfigurationError, match="some/model"):
            await generator.generate("Prompt.")

    async def test_other_errors_are_passed_on(self):
        """A failure that may pass on another try keeps its own type."""

        class FlakyClient:
            async def generate(self, **request):
                @retry(stop=stop_after_attempt(1))
                async def attempt():
                    raise TimeoutError("slow")

                await attempt()

        with pytest.raises(RetryError):
            await OpenRouterGenerator("m", client=FlakyClient()).generate("Prompt.")

    def test_default_client_reads_the_api_key(self, monkeypatch):
        """Without a client one is created from the environment."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "key")

        assert OpenRouterGenerator("m").client.client.api_key == "key"


class TestRunCommand:
    """Tests for running a command-line tool."""

    async def test_prompt_goes_to_standard_input(self):
        """The program reads the prompt and its output is returned."""
        script = "import sys; print(sys.stdin.read().upper())"

        assert await run_command([sys.executable, "-c", script], "héllo") == "HÉLLO\n"

    async def test_runs_in_an_empty_directory(self, tmp_path, monkeypatch):
        """The program does not see the caller's working directory."""
        monkeypatch.chdir(tmp_path)
        script = "import os; print(os.listdir('.'), os.getcwd())"

        output = await run_command([sys.executable, "-c", script], "")

        assert output.startswith("[] ")
        assert str(tmp_path) not in output

    async def test_failure_is_logged(self, caplog):
        """A failing program gives None and its error text is logged."""
        caplog.set_level("WARNING")
        script = "import sys; sys.stderr.write('boom'); sys.exit(3)"

        assert await run_command([sys.executable, "-c", script], "") is None
        assert "exited with 3: boom" in caplog.text

    async def test_timeout_kills_the_program(self, monkeypatch, caplog):
        """A program that does not finish in time is stopped."""
        caplog.set_level("WARNING")
        monkeypatch.setattr(text_generation, "_REQUEST_TIMEOUT_SECONDS", 0.05)
        script = "import time; time.sleep(30)"

        assert await run_command([sys.executable, "-c", script], "") is None
        assert "timed out" in caplog.text


class TestPermanentFailures:
    """Tests for telling a failure that will repeat from one that may pass."""

    @pytest.mark.parametrize(
        "message",
        [
            "401 Unauthorized",
            "Not logged in. Please run /login",
            "Invalid API key",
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


async def test_cancelling_a_request_stops_the_program(tmp_path):
    """A cancelled request does not leave the tool running."""
    marker = tmp_path / "pid"
    script = (
        "import os, sys, time; "
        f"open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    task = asyncio.create_task(run_command([sys.executable, "-c", script], ""))
    while not marker.exists() or not marker.read_text():
        await asyncio.sleep(0.01)
    process_id = int(marker.read_text())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    with pytest.raises(ProcessLookupError):
        os.kill(process_id, 0)


class TestCodexGenerator:
    """Tests for the Codex provider."""

    def test_command(self, installed):
        """The run is text-only: own instructions, no tools, no user config."""
        command = CodexGenerator("gpt-6.1-terra").command()

        assert command[:4] == ["codex", "exec", "--model", "gpt-6.1-terra"]
        assert 'model_reasoning_effort="none"' in command
        assert f"instructions={json.dumps(SYSTEM_INSTRUCTIONS)}" in command
        assert {"--ignore-user-config", "--ephemeral", "--json"} <= set(command)
        assert command[command.index("--disable") + 1] == "apps"
        assert command[-1] == "-"

    def test_reasoning_effort(self, installed):
        """A requested effort replaces the default."""
        command = CodexGenerator("m", "low").command()

        assert 'model_reasoning_effort="low"' in command

    async def test_generate_reads_the_agent_message(self, installed, monkeypatch):
        """The answer is the agent message of the event stream."""
        seen = {}

        async def run(command, prompt):
            seen["prompt"] = prompt
            return (
                '{"type":"item.completed","item":{"type":"agent_message","text":"Hi."}}'
            )

        monkeypatch.setattr(text_generation, "run_command", run)

        assert await CodexGenerator("m").generate("Prompt.") == "Hi."
        assert seen["prompt"] == "Prompt."

    async def test_generate_without_output(self, installed, monkeypatch):
        """A failed run gives None."""

        async def run(command, prompt):
            return None

        monkeypatch.setattr(text_generation, "run_command", run)

        assert await CodexGenerator("m").generate("Prompt.") is None

    def test_missing_program(self, monkeypatch):
        """Without the codex command the provider cannot be created."""
        monkeypatch.setattr(text_generation.shutil, "which", lambda program: None)

        with pytest.raises(RuntimeError, match="`codex` command on PATH"):
            CodexGenerator("m")


def test_parse_codex_events():
    """The last agent message wins; other lines are ignored."""
    output = "\n".join(
        [
            "2026-12-05 WARN something",
            "{not json",
            '{"type":"thread.started"}',
            '{"type":"item.completed","item":{"type":"reasoning","text":"thinking"}}',
            '{"type":"item.completed","item":{"type":"agent_message","text":"first"}}',
            '{"type":"item.completed","item":{"type":"agent_message","text":" last "}}',
            '{"type":"turn.completed","usage":{}}',
        ]
    )

    assert parse_codex_events(output) == "last"
    assert parse_codex_events('{"type":"turn.failed"}') is None
    assert (
        parse_codex_events(
            '{"type":"item.completed","item":{"type":"agent_message","text":"  "}}'
        )
        is None
    )


class TestClaudeGenerator:
    """Tests for the Claude provider."""

    def test_command(self, installed):
        """The run is text-only: own system prompt, no tools, no settings."""
        command = ClaudeGenerator("claude-haiku-5-5").command()

        assert command[:4] == ["claude", "--print", "--model", "claude-haiku-5-5"]
        assert command[command.index("--system-prompt") + 1] == SYSTEM_INSTRUCTIONS
        assert command[command.index("--tools") + 1] == ""
        assert command[command.index("--setting-sources") + 1] == ""
        assert "--effort" not in command

    def test_reasoning_effort(self, installed):
        """A requested effort is passed to the tool."""
        command = ClaudeGenerator("m", "low").command()

        assert command[-2:] == ["--effort", "low"]

    async def test_generate_reads_the_result(self, installed, monkeypatch):
        """The answer is the result field of the printed object."""

        async def run(command, prompt):
            return json.dumps({"is_error": False, "result": " Hi. "})

        monkeypatch.setattr(text_generation, "run_command", run)

        assert await ClaudeGenerator("m").generate("Prompt.") == "Hi."

    async def test_generate_without_output(self, installed, monkeypatch):
        """A failed run gives None."""

        async def run(command, prompt):
            return None

        monkeypatch.setattr(text_generation, "run_command", run)

        assert await ClaudeGenerator("m").generate("Prompt.") is None


@pytest.mark.parametrize(
    "output",
    ["not json", "[1]", '{"is_error": true, "result": "x"}', '{"result": ""}', "{}"],
)
def test_parse_claude_result_without_an_answer(output):
    """Errors and anything but a result text give None."""
    assert parse_claude_result(output) is None


class TestCreateTextGenerator:
    """Tests for selecting a provider."""

    def test_openrouter(self, monkeypatch):
        """OpenRouter is created with its default model."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "key")

        generator = create_text_generator("openrouter")

        assert isinstance(generator, OpenRouterGenerator)
        assert generator.model == DEFAULT_MODELS["openrouter"]

    def test_command_line_providers(self, installed):
        """Codex and Claude take the given model and effort."""
        codex = create_text_generator("codex", "gpt-6.1-terra", "low")
        claude = create_text_generator("claude")

        assert isinstance(codex, CodexGenerator)
        assert (codex.model, codex.reasoning_effort) == ("gpt-6.1-terra", "low")
        assert isinstance(claude, ClaudeGenerator)
        assert claude.model == DEFAULT_MODELS["claude"]

    def test_unknown_provider(self):
        """A provider outside the list is rejected."""
        with pytest.raises(ValueError, match="Unknown provider 'other'"):
            create_text_generator("other")


async def test_every_provider_answers_through_the_same_call(installed, monkeypatch):
    """Each provider returns the model's text from ``generate(prompt)``."""
    outputs = {
        "codex": json.dumps(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Hi."}}
        ),
        "claude": json.dumps({"result": "Hi."}),
    }

    async def run(command, prompt):
        assert prompt == "Prompt."
        return outputs[command[0]]

    monkeypatch.setattr(text_generation, "run_command", run)
    generators = [
        OpenRouterGenerator("m", client=FakeOpenRouterClient(content="Hi.")),
        CodexGenerator("m"),
        ClaudeGenerator("m"),
    ]

    assert [await generator.generate("Prompt.") for generator in generators] == [
        "Hi.",
        "Hi.",
        "Hi.",
    ]
