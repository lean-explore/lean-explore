"""Generate text from a prompt with one of several model providers.

Informalization only needs one operation from a language model: send a
prompt, get text back. ``TextGenerator`` is that operation, and each provider
below implements it, so the pipeline does not depend on which one is used:

- ``openrouter``: the OpenRouter API (any hosted model, such as DeepSeek),
  billed per token through ``OPENROUTER_API_KEY``.
- ``codex``: the Codex command-line tool, which runs OpenAI models on the
  signed-in ChatGPT plan or an API key, one ``codex exec`` process per
  request.
- ``codex-server``: the same, through one long-running ``codex app-server``
  process (see ``codex_app_server``).
- ``claude``: the Claude Code command-line tool, which runs Claude models on
  the signed-in Claude plan or an API key.

The two command-line providers start one process per request, with the
tool's own instructions replaced and its tools switched off, so that the
model only answers the prompt. They are supported on macOS and Linux, where
a cancelled request stops the tool and every program it started; on Windows
only the tool itself is stopped.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import tempfile
from collections.abc import Sequence
from typing import Any, Protocol

from tenacity import RetryError

from lean_explore.util.openrouter_client import (
    OpenRouterClient,
    is_rejection,
    rejects_every_request,
)
from lean_explore.util.openrouter_spending import (
    Spending,
    SpendingLimitReached,
    request_body,
)

logger = logging.getLogger(__name__)

PROVIDERS = ("openrouter", "codex", "codex-server", "claude")
"""Names accepted by ``create_text_generator``."""

DEFAULT_MODELS = {
    "openrouter": "google/gemini-3-flash-preview",
    "codex": "gpt-6.1-terra",
    "codex-server": "gpt-6.1-terra",
    "claude": "claude-haiku-5-5",
}
"""Model used for a provider when none is named."""

SYSTEM_INSTRUCTIONS = (
    "You translate Lean 4 declarations into precise mathematical English. "
    "Answer with text only; never use tools."
)
"""Replaces a command-line tool's own agent instructions."""

CODEX_DISABLED_FEATURES = (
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

REQUEST_TIMEOUT_SECONDS = 600

_PERMANENT_FAILURE = re.compile(
    r"unauthori[sz]ed|\b401\b|authentication_error|authentication failed"
    r"|authentication required"
    r"|token has expired|unauthenticated|not authenticated|not logged in"
    r"|log ?in required|/login|api key"
    r"|invalid_request_error|unsupported value|permission denied|forbidden"
    r"|model\b.{0,80}\b(?:not found|not supported|does not exist|unknown)"
    r"|(?:unknown|invalid|unsupported) model|issue with the selected model"
    r"|may not exist or you may not have access|credit balance",
    re.IGNORECASE,
)
"""What a command-line tool says when it rejects the credential, the model or
the request itself, which no retry can fix."""

_SERVER_FAILURE = re.compile(
    r"\b5\d\d\b|temporar|unavailable|time[d ]? ?out|rate.?limit|overloaded",
    re.IGNORECASE,
)
"""What marks a failure as passing, whatever else the message mentions: a
server error, a timeout, a rate limit."""

_RETRY_NOTICE = re.compile(r"reconnect|try again|retry", re.IGNORECASE)
"""What a tool prints while it is still trying."""


class ProviderConfigurationError(RuntimeError):
    """The provider rejected a request for a reason no retry can fix."""


def check_permanent_failure(provider: str, message: str) -> None:
    """Raise when a tool's error message describes a failure that will repeat.

    Args:
        provider: Name of the provider, for the error.
        message: What the tool reported.

    Raises:
        ProviderConfigurationError: If the message names a rejected
            credential, model or request.
    """
    # The last line that says anything decides: a tool reports its retries
    # before the error it gives up on.
    patterns = (_SERVER_FAILURE, _RETRY_NOTICE, _PERMANENT_FAILURE)
    telling = [
        line
        for line in message.splitlines()
        if any(pattern.search(line) for pattern in patterns)
    ]
    passing = telling and (
        _SERVER_FAILURE.search(telling[-1]) or _RETRY_NOTICE.search(telling[-1])
    )
    if telling and not passing:
        raise ProviderConfigurationError(
            f"{provider} rejected the request: {message.strip()[-300:]}"
        )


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
        self.spending = Spending()

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt with one chat completion.

        Returns:
            The answer, or None if there is none or OpenRouter refused this
            prompt, as a guardrail does.

        Raises:
            ProviderConfigurationError: If OpenRouter rejects the credential,
                the account's credits or the model, or the spending limit
                is reached.
        """
        body = request_body(self.reasoning_effort)
        options: dict[str, Any] = {"extra_body": body} if body else {}
        try:
            self.spending.check()
            response = await self.client.generate(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                **options,
            )
        except SpendingLimitReached as error:
            raise ProviderConfigurationError(str(error)) from error
        except Exception as error:
            cause = (
                error.last_attempt.exception()
                if isinstance(error, RetryError)
                else error
            )
            if cause is not None and rejects_every_request(cause):
                raise ProviderConfigurationError(
                    f"OpenRouter rejected the request for {self.model}: {cause}"
                ) from cause
            if cause is not None and is_rejection(cause):
                logger.warning("OpenRouter refused one request: %s", cause)
                return None
            raise
        self.spending.add(response)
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

    Raises:
        ProviderConfigurationError: If the program fails with a message that
            names a rejected credential, model or request.
    """
    with tempfile.TemporaryDirectory() as directory:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=directory,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # Its own process group, so that the programs it starts, which
            # hold the same pipes, can be stopped with it.
            start_new_session=os.name == "posix",
        )
        try:
            output, errors = await asyncio.wait_for(
                process.communicate(prompt.encode("utf-8")),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("%s timed out", command[0])
            return None
        finally:
            # Also reached when the request is cancelled, as on Ctrl-C: the
            # tool must not outlive the run.
            await _stop(process)
    text = output.decode("utf-8", "replace")
    if process.returncode != 0:
        # Codex reports a rejected request on standard output, as events,
        # while standard error may hold an unrelated line.
        tails = [errors.decode("utf-8", "replace").strip()[-600:], text.strip()[-600:]]
        for tail in tails:
            check_permanent_failure(command[0], tail)
        logger.warning(
            "%s exited with %s: %s",
            command[0],
            process.returncode,
            tails[0] or tails[1],
        )
        return None
    return text


async def _stop(process: asyncio.subprocess.Process) -> None:
    """Stop a tool and every program it started, then collect it."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.returncode is None:  # pragma: no cover - not POSIX
        process.kill()
    await process.wait()


def require_program(program: str, provider: str) -> None:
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
        require_program("codex", "codex")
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
        for feature in CODEX_DISABLED_FEATURES:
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

    Raises:
        ProviderConfigurationError: If the stream reports that the request
            was rejected for a reason that will repeat.
    """
    answer = None
    failures = []
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") or {}
        if event.get("type") in ("error", "turn.failed"):
            failures.append(event.get("message") or event.get("error") or "")
        if (
            event.get("type") == "item.completed"
            and item.get("type") == "agent_message"
        ):
            answer = item.get("text")
    if isinstance(answer, str) and answer.strip():
        # An error the tool recovered from, such as a reconnect, is no failure.
        return answer.strip()
    for failure in failures:
        check_permanent_failure("codex", json.dumps(failure))
    return None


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
        require_program("claude", "claude")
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

    Raises:
        ProviderConfigurationError: If the run reports an error that will
            repeat, such as a missing sign-in.
    """
    try:
        result = json.loads(output)
    except json.JSONDecodeError:
        return None
    if not isinstance(result, dict):
        return None
    if result.get("is_error"):
        check_permanent_failure("claude", str(result.get("result") or ""))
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
    if provider == "codex-server":
        from lean_explore.util.codex_app_server import CodexAppServerGenerator

        return CodexAppServerGenerator(model, reasoning_effort)
    if provider == "claude":
        return ClaudeGenerator(model, reasoning_effort)
    return OpenRouterGenerator(model, reasoning_effort)
