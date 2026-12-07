"""Answer prompts with one long-running Codex app server.

``codex exec`` starts a process for every request, each of about a hundred
megabytes. ``codex app-server`` is the mode behind the Codex desktop app and
editor extensions: one process that stays up and answers requests sent to it
as JSON-RPC messages, one per line, on its standard input and output. It
uses the same sign-in and the same plan as ``codex exec``.

Each prompt gets a thread of its own, so that no request sees another's
text, and one turn in that thread:

1. ``thread/start`` with the model and the instructions that replace Codex's
   own; the answer carries the thread's identifier.
2. ``turn/start`` with the prompt.
3. The server sends notifications for that thread. ``item/completed`` with an
   ``agentMessage`` item holds the model's answer, and ``turn/completed``
   ends the turn.

Codex marks this mode experimental, so the messages may change between
versions of the tool.
"""

import asyncio
import contextlib
import itertools
import json
import logging
import os
import signal
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lean_explore.util.text_generation import (
    CODEX_DISABLED_FEATURES,
    REQUEST_TIMEOUT_SECONDS,
    SYSTEM_INSTRUCTIONS,
    check_permanent_failure,
    require_program,
)

logger = logging.getLogger(__name__)

_RELEASE_SECONDS = 10
"""How long telling the server to drop a thread may take."""

_LINE_LIMIT_BYTES = 64 * 1024 * 1024
"""Longest message read from the server; one message holds a whole answer."""


def _environment(directory: Path) -> dict[str, str]:
    """Build the server's environment, with a Codex home of its own.

    The server reads the user's Codex configuration and starts every MCP
    server listed there for each thread, which costs memory, time and
    context. It has no flag to skip that, so it is pointed at a home that
    holds nothing but a link to the user's sign-in.

    Args:
        directory: A directory that lasts as long as the server.

    Returns:
        The environment to start the server with. The user's own home is
        kept when there is no stored sign-in, as when an API key is used,
        and when the link cannot be made, as on Windows without the right
        to create links.
    """
    environment = dict(os.environ)
    # Absolute, because the server runs in another directory. The path is
    # not resolved: a sign-in that is itself a link is followed when read.
    user_home = Path(
        os.path.abspath(environment.get("CODEX_HOME") or Path.home() / ".codex")
    )
    if "CODEX_HOME" in environment:
        environment["CODEX_HOME"] = str(user_home)
    sign_in = user_home / "auth.json"
    if not sign_in.is_file():
        return environment
    home = directory / "codex-home"
    home.mkdir()
    try:
        (home / "auth.json").symlink_to(sign_in)
    except OSError as error:
        logger.warning("Using the user's Codex home: cannot link sign-in: %s", error)
        return environment
    environment["CODEX_HOME"] = str(home)
    return environment


def _reason(error: Any) -> str:
    """Give an error's own words, with its line breaks.

    The lines of a failure are read one by one to tell a passing failure
    from a lasting one, so they must not be flattened into one line of JSON.
    """
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        details = error.get("additionalDetails")
        extra = f"\n{details}" if isinstance(details, str) else ""
        return error["message"] + extra
    return json.dumps(error)


class CodexServerError(RuntimeError):
    """The app server refused a request or stopped."""


@dataclass
class _Turn:
    """What the server has reported about one request."""

    done: asyncio.Event = field(default_factory=asyncio.Event)
    text: str | None = None
    failure: str = ""
    identifier: str | None = None


class CodexAppServerGenerator:
    """Answer prompts through one ``codex app-server`` process.

    The server is started on the first request, and again if it stops. Call
    ``close`` when no more requests will be sent.
    """

    def __init__(self, model: str, reasoning_effort: str | None = None) -> None:
        """Create the generator.

        Args:
            model: OpenAI model name, such as ``gpt-6.1-terra``.
            reasoning_effort: Reasoning effort; None means ``none``, as for
                the ``codex`` provider.

        Raises:
            RuntimeError: If the ``codex`` command is not installed.
        """
        require_program("codex", "codex-server")
        self.model = model
        self.reasoning_effort = reasoning_effort or "none"
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._identifiers = itertools.count(1)
        self._answers: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._turns: dict[str, _Turn] = {}
        self._releases: set[asyncio.Task[None]] = set()
        self._starting = asyncio.Lock()
        self._writing = asyncio.Lock()

    def command(self) -> list[str]:
        """Build the ``codex app-server`` invocation."""
        command = ["codex", "app-server"]
        for feature in CODEX_DISABLED_FEATURES:
            command += ["--disable", feature]
        return command

    async def _ensure_started(self) -> None:
        """Start the server if it is not running."""
        async with self._starting:
            # The reader ends when the server closes its output, which can
            # be before the process itself is seen to have exited.
            running = self._reader is not None and not self._reader.done()
            if running and self._process is not None:
                return
            await self._stop()
            self._directory = tempfile.TemporaryDirectory()
            self._process = await asyncio.create_subprocess_exec(
                *self.command(),
                # An empty directory, so that the server finds no project.
                cwd=self._directory.name,
                env=_environment(Path(self._directory.name)),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=_LINE_LIMIT_BYTES,
                start_new_session=os.name == "posix",
            )
            self._reader = asyncio.create_task(self._read(self._process))
            client = {"name": "lean-explore", "version": "1"}
            try:
                await self._request("initialize", {"clientInfo": client})
                await self._send({"method": "initialized"})
            except BaseException:
                # A server that was never greeted answers nothing, so it
                # must not be taken for a running one by the next request.
                await self._stop()
                raise

    async def _send(self, message: dict[str, Any]) -> None:
        """Write one message to the server."""
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise CodexServerError("the Codex app server is not running")
        async with self._writing:
            process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            await process.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a request and wait for its answer.

        Raises:
            CodexServerError: If the server answers with an error or stops.
        """
        identifier = next(self._identifiers)
        answer: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._answers[identifier] = answer
        try:
            if self._reader is None or self._reader.done():
                # The reader has already failed everything that was waiting,
                # so nothing would ever settle this answer.
                raise CodexServerError("the Codex app server stopped")
            await self._send({"id": identifier, "method": method, "params": params})
            return await answer
        finally:
            self._answers.pop(identifier, None)

    async def _read(self, process: asyncio.subprocess.Process) -> None:
        """Hand the server's messages to whoever waits for them."""
        assert process.stdout is not None
        try:
            while line := await process.stdout.readline():
                with contextlib.suppress(json.JSONDecodeError):
                    self._dispatch(json.loads(line))
        finally:
            # The server stopped: nothing that is waiting will be answered.
            stopped = CodexServerError("the Codex app server stopped")
            for answer in self._answers.values():
                if not answer.done():
                    answer.set_exception(stopped)
            for turn in self._turns.values():
                # A turn that has finished keeps its outcome.
                if not turn.done.is_set():
                    turn.failure = turn.failure or str(stopped)
                    turn.done.set()

    def _dispatch(self, message: dict[str, Any]) -> None:
        """Route one message: an answer, a request, or a notification."""
        identifier = message.get("id")
        if identifier is not None and "method" not in message:
            answer = self._answers.get(identifier)
            if answer is None or answer.done():
                return
            if "error" in message:
                answer.set_exception(CodexServerError(_reason(message["error"])))
            else:
                answer.set_result(message.get("result") or {})
            return
        params = message.get("params") or {}
        turn = self._turns.get(params.get("threadId", ""))
        if identifier is not None or turn is None:
            # A request from the server, such as asking to approve a tool, or
            # news about a thread nobody waits for: nothing here uses either.
            return
        self._notify(turn, message.get("method", ""), params)

    @staticmethod
    def _notify(turn: _Turn, method: str, params: dict[str, Any]) -> None:
        """Record a notification about a request in progress."""
        item = params.get("item") or {}
        if method == "item/completed" and item.get("type") == "agentMessage":
            # Commentary is the model talking before it answers.
            if item.get("phase") != "commentary":
                turn.text = item.get("text")
        elif method == "turn/started":
            # Known from here even if the answer to ``turn/start`` is late.
            turn.identifier = (params.get("turn") or {}).get("id") or turn.identifier
        elif method == "error" and not params.get("willRetry"):
            turn.failure = _reason(params.get("error") or {})
        elif method == "turn/completed":
            outcome = params.get("turn") or {}
            if outcome.get("error"):
                turn.failure = _reason(outcome["error"])
            elif outcome.get("status") in ("failed", "interrupted"):
                turn.failure = turn.failure or f"the turn was {outcome['status']}"
            turn.done.set()

    async def _answer(self, prompt: str) -> _Turn:
        """Run one prompt in a thread of its own."""
        assert self._directory is not None
        started = await self._request(
            "thread/start",
            {
                "model": self.model,
                "baseInstructions": SYSTEM_INSTRUCTIONS,
                "ephemeral": True,
                "cwd": self._directory.name,
                "sandbox": "read-only",
                "approvalPolicy": "never",
            },
        )
        thread = started["thread"]["id"]
        turn = self._turns[thread] = _Turn()
        try:
            begun = await self._request(
                "turn/start",
                {
                    "threadId": thread,
                    "effort": self.reasoning_effort,
                    "input": [{"type": "text", "text": prompt}],
                },
            )
            turn.identifier = (begun.get("turn") or {}).get("id") or turn.identifier
            await turn.done.wait()
        finally:
            self._turns.pop(thread, None)
            # In the background and with a limit of its own, so that a
            # server that takes no input cannot hold up the caller.
            release = asyncio.create_task(
                asyncio.wait_for(self._release(thread, turn), _RELEASE_SECONDS)
            )
            self._releases.add(release)
            release.add_done_callback(self._released)
        return turn

    def _released(self, release: "asyncio.Task[None]") -> None:
        """Forget a finished release; running out of time is no error."""
        self._releases.discard(release)
        if not release.cancelled():
            release.exception()

    async def _release(self, thread: str, turn: _Turn) -> None:
        """Tell the server that a thread is no longer wanted.

        The server keeps a thread loaded while anyone is subscribed to it,
        and keeps working on a turn that its caller has given up on.
        """
        messages = [("thread/unsubscribe", {"threadId": thread})]
        if not turn.done.is_set() and turn.identifier:
            interrupt = {"threadId": thread, "turnId": turn.identifier}
            messages.insert(0, ("turn/interrupt", interrupt))
        with contextlib.suppress(CodexServerError, OSError):
            for method, params in messages:
                # The answers are of no use, so nobody waits for them.
                identifier = next(self._identifiers)
                await self._send({"id": identifier, "method": method, "params": params})

    async def _run(self, prompt: str) -> _Turn:
        """Start the server if needed, then run one prompt."""
        await self._ensure_started()
        return await self._answer(prompt)

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt.

        Returns:
            The model's answer, or None if the request failed or ran out of
            time.

        Raises:
            ProviderConfigurationError: If the server rejects the request for
                a reason that will repeat, such as a missing sign-in.
        """
        try:
            # One limit for the whole request: a server that hangs while
            # starting or opening a thread must not hold a worker for ever.
            turn = await asyncio.wait_for(self._run(prompt), REQUEST_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("Codex app server request timed out")
            return None
        except (CodexServerError, OSError, KeyError) as error:
            check_permanent_failure("codex", str(error))
            logger.warning("Codex app server request failed: %s", error)
            return None
        # A turn that failed gives no answer, whatever the model said first.
        check_permanent_failure("codex", turn.failure)
        if turn.failure:
            logger.warning("Codex app server gave no answer: %s", turn.failure)
            return None
        if isinstance(turn.text, str) and turn.text.strip():
            return turn.text.strip()
        return None

    async def close(self) -> None:
        """Stop the server and every program it started."""
        # Stopping the process first ends a start that hangs on it. The rest
        # waits for the start lock: a start that had not yet stored its
        # process would otherwise finish after this returned.
        self._kill(self._process)
        async with self._starting:
            await self._stop()

    @staticmethod
    def _kill(process: asyncio.subprocess.Process | None) -> None:
        """Stop the server's process and every program it started."""
        if process is None:
            return
        if os.name == "posix":
            # Also when the server has exited: its programs may live on.
            # A group with nothing left to stop is reported as missing or,
            # on macOS, as not permitted.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        elif process.returncode is None:  # pragma: no cover - not POSIX
            process.kill()

    async def _stop(self) -> None:
        """Stop the server; the caller holds the start lock."""
        releases = list(self._releases)
        for release in releases:
            release.cancel()
        # Waited for, so that none is left pending when the loop closes.
        await asyncio.gather(*releases, return_exceptions=True)
        process, self._process = self._process, None
        if process is not None:
            self._kill(process)
            await process.wait()
        reader, self._reader = self._reader, None
        if reader is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await reader
        directory, self._directory = self._directory, None
        if directory is not None:
            directory.cleanup()
