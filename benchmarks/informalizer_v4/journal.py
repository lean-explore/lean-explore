"""Journal every model call and hold spending under hard caps.

Each role (a generation arm, a grader stage) keeps an append-only journal of
calls. A call is written twice: when it starts, with the dollars reserved for
it, and when it ends, with the answer, the raw response, the token usage and
the cost. A call that started and never ended (the process died) keeps its
reservation as its cost, so an interrupted run is never counted as free.

The ledger sums every journal under a run root before the first call and
refuses a reservation that would take an account or the whole run over its
cap. Its exception is a ``ProviderConfigurationError``, which the production
informalization step treats as fatal: the run stops, keeps what it has, and
can be resumed with a higher cap.
"""

import json
import os
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from lean_explore.util.text_generation import ProviderConfigurationError

JOURNAL_FILE = "journal.jsonl"
PROMPTS_FILE = "prompts.jsonl"


class SpendCapReached(ProviderConfigurationError):
    """A reservation would exceed an account's cap or the run's cap."""


class PromptChanged(RuntimeError):
    """A journaled key was asked again with a different prompt."""


def _load_lines(path: Path) -> tuple[list[dict[str, Any]], bytes | None]:
    """Read a JSON Lines journal, setting aside an interrupted last line.

    Returns:
        The complete records and, if the last line was cut off mid-write,
        its bytes. A malformed line anywhere else is an error.
    """
    if not path.exists():
        return [], None
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                return records, line
            raise
    return records, None


class CallJournal:
    """The calls of one role, with the prompts they sent."""

    def __init__(self, directory: Path) -> None:
        """Open, or start, the journal in ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / JOURNAL_FILE
        self.prompts_path = directory / PROMPTS_FILE
        records, self._partial = _load_lines(self.path)
        self.started: dict[str, dict[str, Any]] = {}
        self.finished: dict[str, dict[str, Any]] = {}
        self._calls_by_key: dict[str, list[str]] = {}
        for record in records:
            self._index(record)
        prompts, partial_prompts = _load_lines(self.prompts_path)
        self._prompts = {p["sha256"]: p["prompt"] for p in prompts}
        self._partial_prompts = partial_prompts

    def _index(self, record: dict[str, Any]) -> None:
        """Add one record to the in-memory indexes."""
        call = record["call"]
        if record["type"] == "start":
            self.started[call] = record
            self._calls_by_key.setdefault(record["key"], []).append(call)
        else:
            self.finished[call] = record

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        """Append one record durably, first setting aside a cut-off line."""
        partial = self._partial if path == self.path else self._partial_prompts
        if partial is not None:
            data = path.read_bytes()
            path.with_name(
                f"{path.name}.interrupted-{time.time_ns()}.part"
            ).write_bytes(partial)
            path.write_bytes(data[: len(data) - len(partial)])
            if path == self.path:
                self._partial = None
            else:
                self._partial_prompts = None
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def prompt(self, sha256: str) -> str:
        """Return a stored prompt by its digest."""
        return self._prompts[sha256]

    def has_prompt(self, sha256: str) -> bool:
        """Whether a prompt is stored."""
        return sha256 in self._prompts

    def answer(
        self,
        key: str,
        prompt_sha256: str,
        valid: Callable[[str], bool] | None = None,
    ) -> str | None:
        """Return the last usable answer journaled for ``key``.

        Args:
            key: The request key.
            prompt_sha256: Digest of the prompt the key is asked with now.
            valid: Further test an answer must pass to be usable, such as
                parsing as a grader verdict; any non-empty text passes
                without one.

        Raises:
            PromptChanged: If ``key`` was journaled with another prompt.
        """
        answer = None
        for call in self._calls_by_key.get(key, []):
            if self.started[call]["prompt_sha256"] != prompt_sha256:
                raise PromptChanged(f"{key} was sent with another prompt")
            finished = self.finished.get(call)
            text = finished.get("text") if finished else None
            if (
                isinstance(text, str)
                and text.strip()
                and (valid is None or valid(text))
            ):
                answer = text
        return answer

    def attempts(self, key: str) -> int:
        """Number of calls started for ``key`` in every run so far."""
        return len(self._calls_by_key.get(key, []))

    def counted_attempts(self, key: str) -> int:
        """Calls for ``key`` that count against its limit across runs.

        A call that failed transiently (a rate limit, a server error, a
        timeout) or never finished says nothing about the prompt, so a
        resumed run tries the prompt again; every other finished call counts.
        """
        return sum(
            1
            for call in self._calls_by_key.get(key, [])
            if call in self.finished and not self.finished[call].get("transient")
        )

    def start(self, key: str, prompt: str, prompt_sha256: str, reserved: float) -> str:
        """Record that a call is about to be sent and return its identifier."""
        if prompt_sha256 not in self._prompts:
            self._append(self.prompts_path, {"sha256": prompt_sha256, "prompt": prompt})
            self._prompts[prompt_sha256] = prompt
        call = uuid.uuid4().hex
        record = {
            "type": "start",
            "call": call,
            "key": key,
            "prompt_sha256": prompt_sha256,
            "attempt": self.attempts(key) + 1,
            "reserved_usd": reserved,
            "time": time.time(),
        }
        self._append(self.path, record)
        self._index(record)
        return call

    def finish(self, call: str, fields: Mapping[str, Any]) -> None:
        """Record how a call ended."""
        start = self.started[call]
        record = {
            "type": "finish",
            "call": call,
            "key": start["key"],
            "prompt_sha256": start["prompt_sha256"],
            **fields,
        }
        self._append(self.path, record)
        self._index(record)

    def calls(self) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
        """Yield each call's start record and its finish record, if any."""
        for call, start in self.started.items():
            yield start, self.finished.get(call)

    def charged(self) -> float:
        """Dollars charged: costs of ended calls, reservations of the others."""
        total = 0.0
        for start, finish in self.calls():
            total += (
                float(finish["cost_usd"]) if finish else float(start["reserved_usd"])
            )
        return total


class Ledger:
    """Spending by account, held under per-account and overall caps."""

    def __init__(self, caps: Mapping[str, float], overall_cap: float) -> None:
        """Create a ledger; ``caps`` names every account that may spend."""
        self.caps = dict(caps)
        self.overall_cap = overall_cap
        self.committed: dict[str, float] = dict.fromkeys(self.caps, 0.0)
        self.outstanding: dict[str, float] = dict.fromkeys(self.caps, 0.0)

    def load(self, journals: Iterable[tuple[str, CallJournal]]) -> None:
        """Count what earlier runs charged to each account."""
        for account, journal in journals:
            self.committed[account] = (
                self.committed.get(account, 0.0) + journal.charged()
            )

    def total(self) -> float:
        """Dollars committed and reserved across accounts."""
        return sum(self.committed.values()) + sum(self.outstanding.values())

    def reserve(self, account: str, amount: float) -> None:
        """Hold ``amount`` for a call, or refuse when a cap would be exceeded.

        Raises:
            SpendCapReached: If the account has no cap, or the account or the
                run would go over its cap.
        """
        if account not in self.caps:
            raise SpendCapReached(f"no spending cap is set for {account}")
        used = self.committed[account] + self.outstanding[account]
        if used + amount > self.caps[account]:
            raise SpendCapReached(
                f"{account}: ${used:.4f} used, ${amount:.4f} more would pass "
                f"its cap of ${self.caps[account]:.2f}"
            )
        if self.total() + amount > self.overall_cap:
            raise SpendCapReached(
                f"run: ${self.total():.4f} used, ${amount:.4f} more would pass "
                f"the overall cap of ${self.overall_cap:.2f}"
            )
        self.outstanding[account] += amount

    def settle(self, account: str, reserved: float, cost: float) -> None:
        """Replace a reservation by the call's cost."""
        self.outstanding[account] -= reserved
        self.committed[account] += cost


@contextmanager
def run_lock(run_root: Path) -> Iterator[None]:
    """Allow one paid process per run root, so the ledger sees every call.

    Raises:
        RuntimeError: If another process holds the lock. Remove the lock file
            only after checking that no benchmark process is running.
    """
    path = run_root / ".paid-run.lock"
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(
            f"{path} exists: another run may be in progress. Remove it only "
            "after checking that no benchmark process is running."
        ) from error
    try:
        os.write(handle, str(os.getpid()).encode())
        os.close(handle)
        yield
    finally:
        path.unlink(missing_ok=True)
