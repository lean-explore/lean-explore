"""Generate text from a prompt with one of several model providers.

Informalization only needs one operation from a language model: send a
prompt, get text back. ``TextGenerator`` is that operation, and each provider
below implements it, so the pipeline does not depend on which one is used:

- ``openrouter``: the OpenRouter API (any hosted model, such as DeepSeek),
  billed per token through ``OPENROUTER_API_KEY``.
- ``codex``: the Codex command-line tool, which runs OpenAI models on the
  signed-in ChatGPT plan or an API key.
- ``claude``: the Claude Code command-line tool, which runs Claude models on
  the signed-in Claude plan or an API key.

The two command-line providers start one process per request, with the
tool's own instructions replaced and its tools switched off, so that the
model only answers the prompt.
"""

import asyncio
import json
import logging
import shutil
import tempfile
from collections.abc import Sequence
from typing import Any, Protocol

import openai
from tenacity import RetryError

from lean_explore.util.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)

PROVIDERS = ("openrouter", "codex", "claude")
"""Names accepted by ``create_text_generator``."""

DEFAULT_MODELS = {
    "openrouter": "google/gemini-3-flash-preview",
    "codex": "gpt-6.1-terra",
    "claude": "claude-haiku-5-5",
}
"""Model used for a provider when none is named."""

SYSTEM_INSTRUCTIONS = (
    "You translate Lean 4 declarations into precise mathematical English. "
    "Answer with text only; never use tools."
)
"""Replaces a command-line tool's own agent instructions."""

_CODEX_DISABLED_FEATURES = (
    "apps",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "shell_tool",
    "unified_exec",
    "multi_agent",
    "plugins",
    "remote_plugin",
    "image_generation",
    "goals",
    "view_image",
    "sleep_tool",
    "tool_suggest",
    "in_app_browser",
)
"""Codex tool features that a text-only request does not need.

Each adds tool definitions to every request; switching them off roughly
halves the tokens Codex sends on top of the prompt.
"""

_REQUEST_TIMEOUT_SECONDS = 600

_PERMANENT_API_ERRORS = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError,
)
"""API errors that sending the request again cannot fix: a bad or missing
credential, an account that may not use the model, a model that does not
exist."""


class ProviderConfigurationError(RuntimeError):
    """The provider rejected a request for a reason no retry can fix."""


class TextGenerator(Protocol):
    """A language model that answers one prompt with text."""

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt.

        Args:
            prompt: The whole request.

        Returns:
            The model's answer, or None if it gave none.
        """
        ...


class OpenRouterGenerator:
    """Answer prompts through the OpenRouter API."""

    def __init__(
        self,
        model: str,
        reasoning_effort: str | None = None,
        temperature: float = 0.3,
        client: OpenRouterClient | None = None,
    ) -> None:
        """Create the generator.

        Args:
            model: OpenRouter model identifier.
            reasoning_effort: Reasoning effort to request, such as ``none`` or
                ``low``; None leaves the model's default.
            temperature: Sampling temperature.
            client: Client to send requests with; a new one reads
                ``OPENROUTER_API_KEY``.
        """
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.client = client or OpenRouterClient()

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt with one chat completion.

        Raises:
            ProviderConfigurationError: If OpenRouter rejects the credential
                or the model.
        """
        options: dict[str, Any] = {}
        if self.reasoning_effort is not None:
            options["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}
        try:
            response = await self.client.generate(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                **options,
            )
        except (RetryError, *_PERMANENT_API_ERRORS) as error:
            cause = (
                error.last_attempt.exception()
                if isinstance(error, RetryError)
                else error
            )
            if isinstance(cause, _PERMANENT_API_ERRORS):
                raise ProviderConfigurationError(
                    f"OpenRouter rejected the request for {self.model}: {cause}"
                ) from cause
            raise
        if response.choices and response.choices[0].message.content:
            return response.choices[0].message.content.strip()
        return None


async def run_command(command: Sequence[str], prompt: str) -> str | None:
    """Run a command-line tool with the prompt on its standard input.

    The tool runs in an empty temporary directory, so that it finds no
    project files or project configuration.

    Args:
        command: The program and its arguments.
        prompt: Text written to the program's standard input.

    Returns:
        What the program wrote to standard output, or None if it failed or
        ran out of time.
    """
    with tempfile.TemporaryDirectory() as directory:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=directory,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            output, errors = await asyncio.wait_for(
                process.communicate(prompt.encode("utf-8")),
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("%s timed out", command[0])
            return None
        finally:
            # Also reached when the request is cancelled, as on Ctrl-C: the
            # tool must not outlive the run.
            if process.returncode is None:
                process.kill()
                await process.wait()
    if process.returncode != 0:
        tail = errors.decode("utf-8", "replace").strip()[-300:]
        logger.warning("%s exited with %s: %s", command[0], process.returncode, tail)
        return None
    return output.decode("utf-8", "replace")


def _require_program(program: str, provider: str) -> None:
    """Fail when a provider's command-line tool is not installed."""
    if shutil.which(program) is None:
        raise RuntimeError(
            f"The {provider} provider needs the `{program}` command on PATH"
        )


class CodexGenerator:
    """Answer prompts with the Codex command-line tool."""

    def __init__(self, model: str, reasoning_effort: str | None = None) -> None:
        """Create the generator.

        Args:
            model: OpenAI model name, such as ``gpt-6.1-terra``.
            reasoning_effort: Reasoning effort; None means ``none``, since
                the models this is meant for describe a statement without
                reasoning and Codex would otherwise use its own default.

        Raises:
            RuntimeError: If the ``codex`` command is not installed.
        """
        _require_program("codex", "codex")
        self.model = model
        self.reasoning_effort = reasoning_effort or "none"

    def command(self) -> list[str]:
        """Build the ``codex exec`` invocation for one request."""
        command = [
            "codex",
            "exec",
            "--model",
            self.model,
            "--config",
            f'model_reasoning_effort="{self.reasoning_effort}"',
            "--config",
            f"instructions={json.dumps(SYSTEM_INSTRUCTIONS)}",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--ignore-user-config",
            "--ephemeral",
            "--json",
        ]
        for feature in _CODEX_DISABLED_FEATURES:
            command += ["--disable", feature]
        return [*command, "-"]

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt with one ``codex exec`` run."""
        output = await run_command(self.command(), prompt)
        return parse_codex_events(output) if output else None


def parse_codex_events(output: str) -> str | None:
    """Read the model's answer from ``codex exec --json`` output.

    Args:
        output: The event stream, one JSON object per line.

    Returns:
        The text of the last agent message, or None if there is none.
    """
    answer = None
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") or {}
        if (
            event.get("type") == "item.completed"
            and item.get("type") == "agent_message"
        ):
            answer = item.get("text")
    return answer.strip() if isinstance(answer, str) and answer.strip() else None


class ClaudeGenerator:
    """Answer prompts with the Claude Code command-line tool."""

    def __init__(self, model: str, reasoning_effort: str | None = None) -> None:
        """Create the generator.

        Args:
            model: Claude model name or alias, such as ``claude-haiku-5-5``.
            reasoning_effort: Effort level; None leaves the tool's default.

        Raises:
            RuntimeError: If the ``claude`` command is not installed.
        """
        _require_program("claude", "claude")
        self.model = model
        self.reasoning_effort = reasoning_effort

    def command(self) -> list[str]:
        """Build the ``claude --print`` invocation for one request."""
        command = [
            "claude",
            "--print",
            "--model",
            self.model,
            "--output-format",
            "json",
            "--system-prompt",
            SYSTEM_INSTRUCTIONS,
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if self.reasoning_effort is not None:
            command += ["--effort", self.reasoning_effort]
        return command

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt with one ``claude --print`` run."""
        output = await run_command(self.command(), prompt)
        return parse_claude_result(output) if output else None


def parse_claude_result(output: str) -> str | None:
    """Read the model's answer from ``claude --print --output-format json``.

    Args:
        output: The JSON object the tool prints.

    Returns:
        The ``result`` text, or None if the run reported an error or printed
        something else.
    """
    try:
        result = json.loads(output)
    except json.JSONDecodeError:
        return None
    if not isinstance(result, dict) or result.get("is_error"):
        return None
    answer = result.get("result")
    return answer.strip() if isinstance(answer, str) and answer.strip() else None


def create_text_generator(
    provider: str, model: str | None = None, reasoning_effort: str | None = None
) -> TextGenerator:
    """Create the generator of a provider.

    Args:
        provider: One of ``PROVIDERS``.
        model: Model to use; None selects the provider's default.
        reasoning_effort: Reasoning effort to request; None selects the
            provider's default.

    Returns:
        A generator that answers prompts with that provider.

    Raises:
        ValueError: If the provider is not known, or OpenRouter is selected
            without ``OPENROUTER_API_KEY``.
        RuntimeError: If the provider's command-line tool is not installed.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; expected one of {PROVIDERS}")
    model = model or DEFAULT_MODELS[provider]
    if provider == "codex":
        return CodexGenerator(model, reasoning_effort)
    if provider == "claude":
        return ClaudeGenerator(model, reasoning_effort)
    return OpenRouterGenerator(model, reasoning_effort)
