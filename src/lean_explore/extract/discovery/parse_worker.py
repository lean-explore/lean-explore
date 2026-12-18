"""Parse a repository's Lean files in a process of its own.

The build-free parser is native code built to abort on a panic, so an input it
cannot handle would end the process that called it. Each repository is
therefore parsed by a child process, ``python -m
lean_explore.extract.discovery.parse_worker``, and the parent turns a crash, a
timeout or a malformed answer into a ``ParseFailure`` for that repository
alone. The child gets a small environment without the parent's credentials.

The child reads NUL-separated relative paths from standard input and writes
one JSON object, ``{"summary": {...}, "unreadable_files": n}``, to standard
output.
"""

import importlib
import json
import os
import signal
import stat
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

from lean_explore.extract.discovery.declarations import DeclarationSummary

MAX_CHUNK_FILES = 100
MAX_CHUNK_BYTES = 4_000_000
MISSING_PARSER_STATUS = 3
_INHERITED_VARIABLES = ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "TMPDIR", "SYSTEMROOT")
"""The only variables of the calling process that the child sees."""

_STDERR_CHARACTERS = 300


class ParseFailure(RuntimeError):
    """A parse that crashed, ran out of time or answered nonsense.

    Attributes:
        reason: Short identifier counted in the funnel.
    """

    def __init__(self, reason: str, message: str):
        """Store the reason with the message."""
        super().__init__(message)
        self.reason = reason


def default_worker_command() -> list[str]:
    """Return the command that starts the parse worker."""
    return [sys.executable, "-m", "lean_explore.extract.discovery.parse_worker"]


def _load_parser() -> ModuleType:
    """Import ``lean_source_parser``, which is built separately with maturin.

    Raises:
        RuntimeError: If the module is not installed.
    """
    try:
        return importlib.import_module("lean_source_parser")
    except ImportError as error:
        raise RuntimeError(
            "Discovery needs the lean_source_parser module; build it with maturin "
            "from src/lean_explore/parser/crates/lean-source-py."
        ) from error


def _parse_chunk(
    parser: ModuleType, paths: list[Path], root: Path, summary: DeclarationSummary
) -> int:
    """Parse files together, or one by one when one of them cannot be read.

    Returns:
        The number of files that could not be read.
    """
    try:
        per_file = parser.parse_files(paths, root=root, text=True)
    except ValueError:
        per_file = []
        failures = 0
        for path in paths:
            try:
                per_file.append(parser.parse_files([path], root=root, text=True)[0])
            except ValueError:
                failures += 1
    else:
        failures = 0
    for items in per_file:
        for item in items:
            summary.add(item)
    return failures


def _chunks(paths: list[Path], max_files: int, max_bytes: int) -> Iterator[list[Path]]:
    """Group files into chunks of at most ``max_files`` files and ``max_bytes`` bytes.

    A file larger than ``max_bytes`` forms a chunk of its own.
    """
    chunk: list[Path] = []
    size = 0
    for path in paths:
        file_size = path.stat().st_size
        if chunk and (len(chunk) >= max_files or size + file_size > max_bytes):
            yield chunk
            chunk, size = [], 0
        chunk.append(path)
        size += file_size
    if chunk:
        yield chunk


def contained_files(root: Path, relative_paths: list[str]) -> list[Path]:
    """Return the listed paths that are regular files inside ``root``.

    A path is kept only if it is itself a regular file, not a link, and its
    resolved location lies below the resolved root. Everything else is left
    out, so the parser never opens a file outside the directory it was given.
    """
    resolved_root = root.resolve()
    kept = []
    for relative in relative_paths:
        path = root / relative
        try:
            is_regular = stat.S_ISREG(path.lstat().st_mode)
            inside = path.resolve().is_relative_to(resolved_root)
        except OSError:
            continue
        if is_regular and inside:
            kept.append(path)
    return sorted(kept)


def parse_lean_files(
    root: Path,
    relative_paths: list[str],
    summary: DeclarationSummary,
    max_files: int = MAX_CHUNK_FILES,
    max_bytes: int = MAX_CHUNK_BYTES,
) -> int:
    """Parse the listed files into a summary, a chunk at a time.

    Parsed declarations carry their full text, so chunks are bounded in bytes as
    well as in files to keep memory small on repositories with huge files.

    Returns:
        The number of files that could not be read, counting the listed paths
        that are not regular files inside ``root``.
    """
    parser = _load_parser()
    paths = contained_files(root, relative_paths)
    skipped = len(relative_paths) - len(paths)
    return skipped + sum(
        _parse_chunk(parser, chunk, root, summary)
        for chunk in _chunks(paths, max_files, max_bytes)
    )


def main(arguments: list[str] | None = None) -> int:
    """Run the worker: parse the paths on standard input, print the summary.

    Args:
        arguments: Root directory, number of statement samples and length of
            each sample; defaults to the command line.

    Returns:
        The exit status: 0, or ``MISSING_PARSER_STATUS`` when the parser
        module is not installed.
    """
    root, samples, characters = arguments if arguments is not None else sys.argv[1:]
    listed = sys.stdin.buffer.read().decode("utf-8")
    summary = DeclarationSummary(int(samples), int(characters))
    try:
        unreadable = parse_lean_files(
            Path(root), [path for path in listed.split("\0") if path], summary
        )
    except RuntimeError as error:
        sys.stderr.write(f"{error}\n")
        return MISSING_PARSER_STATUS
    json.dump({"summary": summary.result(), "unreadable_files": unreadable}, sys.stdout)
    return 0


def _worker_environment() -> dict[str, str]:
    """Build the child's environment: a few variables, no credentials."""
    return {
        name: os.environ[name] for name in _INHERITED_VARIABLES if name in os.environ
    }


def _kill(process: subprocess.Popen) -> None:
    """Kill a running child and everything it started."""
    if process.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass


def _run_worker(
    command: list[str], listed: bytes, timeout_seconds: float
) -> tuple[int, bytes, bytes]:
    """Run the worker command and return its status, output and errors.

    Raises:
        ParseFailure: If the worker runs out of time.
    """
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_worker_environment(),
        start_new_session=True,
    )
    try:
        output, errors = process.communicate(listed, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as error:
        _kill(process)
        process.communicate()
        raise ParseFailure(
            "parse-timeout", f"parsing took more than {timeout_seconds:.0f} s"
        ) from error
    return process.returncode, output, errors


def parse_in_child(
    root: Path,
    relative_paths: list[str],
    samples: int,
    sample_characters: int,
    timeout_seconds: float,
    worker_command: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Parse a repository's files in a child process.

    Args:
        root: Directory that holds the files.
        relative_paths: Paths of the files below ``root``.
        samples: Number of statements to sample.
        sample_characters: Length limit of each sampled statement.
        timeout_seconds: Time the child may take.
        worker_command: Command that starts the worker; the arguments are
            appended. Defaults to this module run by the current interpreter.

    Returns:
        The declaration summary and the number of files that could not be
        read.

    Raises:
        ParseFailure: If the child crashes, runs out of time, exits with an
            error or prints something else than a summary.
    """
    command = [
        *(worker_command or default_worker_command()),
        str(root),
        str(samples),
        str(sample_characters),
    ]
    listed = "\0".join(relative_paths).encode("utf-8")
    status, output, errors = _run_worker(command, listed, timeout_seconds)
    message = errors.decode("utf-8", "replace").strip()[-_STDERR_CHARACTERS:]
    if status < 0:
        raise ParseFailure("parse-crashed", f"the parser died of signal {-status}")
    if status == MISSING_PARSER_STATUS:
        raise ParseFailure("parser-missing", message)
    if status != 0:
        raise ParseFailure("parse-failed", f"exit status {status}: {message}")
    try:
        answer = json.loads(output)
        return dict(answer["summary"]), int(answer["unreadable_files"])
    except (ValueError, KeyError, TypeError) as error:
        raise ParseFailure("parse-failed", f"unreadable answer: {error}") from error


if __name__ == "__main__":
    sys.exit(main())
