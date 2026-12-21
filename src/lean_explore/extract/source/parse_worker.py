"""Parse a package that nobody has read in a process of its own.

Such a package can hold anything: a file that the parser takes hours for or
aborts on, or one that fills the memory. It is therefore parsed by a child
process, which runs ``main`` through ``python -m`` on this module, under the
limits of ``PARSE_SETTINGS``. The parent turns a crash, a passed limit or a
malformed answer into a ``ParseFailure`` for that package alone. The child
gets a small environment without the parent's credentials.

The parent writes a pickled ``_Request`` to a file for the child, and the
child writes its answer to another as JSON. The parent never unpickles
anything from the child.
"""

import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.docgen.projection_filter import (
    filter_auto_generated_projections,
)
from lean_explore.extract.informalize.statement import statement_text
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.source.child_processes import child_process
from lean_explore.extract.source.declaration_cap import limit_declarations
from lean_explore.extract.source.reader import extract_source_package, load_parser
from lean_explore.extract.types import Declaration

MISSING_PARSER_STATUS = 3
MAX_STATEMENT_CHARACTERS = 20_000
"""A declaration whose statement with its scope, or whose docstring, is longer
is left out. The longest found among 307,000 declarations of Mathlib and
twelve other projects are 8,300 and 11,500 characters."""

MAX_SOURCE_CHARACTERS = 200_000
"""A declaration whose source, with its proof, is longer is left out. The
longest found in the same projects is 112,000 characters."""

MAX_PACKAGE_CHARACTERS = 50_000_000
"""Most characters of source, statements and docstrings taken from a package,
all of which this process holds until the update is written. The same
projects have 600 to 3,300 characters a declaration, so 10,000 declarations
stay below 35 million."""

_MAX_ANSWER_BYTES = 512 * 1024 * 1024
_POLL_SECONDS = 0.1
"""How often a running child's time and memory are looked at."""

_STDERR_CHARACTERS = 300
_INHERITED_VARIABLES = (
    "PATH",
    "VIRTUAL_ENV",
    "TMPDIR",
    "SYSTEMROOT",
    "HOME",
    "ELAN_HOME",
)
"""The variables of the calling process that the child sees."""


@dataclass
class ParseSettings:
    """Limits on a package that nobody curated; the command line sets them.

    Attributes:
        timeout_seconds: How long parsing one package may take.
        max_megabytes: Memory that parsing one package may use.
        max_declarations: Declarations taken from a package whose registry
            entry sets no ``max_declarations``.
    """

    timeout_seconds: float = 900.0
    max_megabytes: int = 8192
    max_declarations: int = 10_000


PARSE_SETTINGS = ParseSettings()
"""The settings in effect, changed in place for the rest of the process."""


class ParseFailure(RuntimeError):
    """A parse that crashed, passed a limit or answered nonsense.

    Attributes:
        reason: Short identifier of what went wrong.
    """

    def __init__(self, reason: str, message: str):
        """Store the reason with the message."""
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ParsedPackage:
    """What was read from a package.

    Attributes:
        declarations: The declarations to store.
        over_cap: How many more the package has than its caps, on their number and
            on their size in all, allow.
        too_long: How many were left out for their length.
    """

    declarations: list[Declaration]
    over_cap: int = 0
    too_long: int = 0


@dataclass(frozen=True)
class _Request:
    """What the child is asked to parse."""

    lean_root: Path
    package: PackageConfig
    registry: dict[str, PackageConfig]
    known_names: tuple[str, ...]
    max_declarations: int
    timeout_seconds: float


def default_worker_command() -> list[str]:
    """Return the command that starts the parse worker."""
    return [sys.executable, "-m", "lean_explore.extract.source.parse_worker"]


def _is_short(declaration: Declaration) -> bool:
    """Whether a declaration is of a length somebody could have written."""
    sent = (declaration.statement_context, declaration.docstring)
    return len(declaration.source_text) <= MAX_SOURCE_CHARACTERS and all(
        len(text or "") <= MAX_STATEMENT_CHARACTERS for text in sent
    )


def _parse(request: _Request) -> ParsedPackage:
    """Read the package's declarations, in the child."""
    declarations = extract_source_package(
        request.lean_root, request.package, request.known_names
    )
    declarations, _ = filter_auto_generated_projections(declarations)
    for declaration in declarations:
        # Later steps parse the source of a declaration without a context to
        # find its statement, and they run in the parent.
        if declaration.statement_context is None and _is_short(declaration):
            declaration.statement_context = statement_text(declaration.source_text)
    short = [declaration for declaration in declarations if _is_short(declaration)]
    kept, over_cap = limit_declarations(
        short, request.max_declarations, MAX_PACKAGE_CHARACTERS
    )
    return ParsedPackage(kept, over_cap, len(declarations) - len(short))


def main(arguments: list[str] | None = None) -> int:
    """Run the worker: parse the package of a request and write the answer.

    Args:
        arguments: Paths of the request and of the answer to write; defaults
            to the command line.

    Returns:
        The exit status: 0, or ``MISSING_PARSER_STATUS`` when the parser
        module is not installed.
    """
    request_path, answer_path = arguments if arguments is not None else sys.argv[1:]
    request: _Request = pickle.loads(Path(request_path).read_bytes())
    if hasattr(signal, "alarm"):
        # The parent keeps the time. Should it be killed, nobody else would
        # end this process, which holds the lock on the sources.
        signal.alarm(int(request.timeout_seconds) + 60)
    try:
        load_parser()
    except RuntimeError as error:
        sys.stderr.write(f"{error}\n")
        return MISSING_PARSER_STATUS
    PACKAGE_REGISTRY.clear()
    PACKAGE_REGISTRY.update(request.registry)
    parsed = _parse(request)
    answer = {
        "declarations": [row.model_dump() for row in parsed.declarations],
        "over_cap": parsed.over_cap,
        "too_long": parsed.too_long,
    }
    Path(answer_path).write_text(json.dumps(answer), encoding="utf-8")
    return 0


def _worker_environment() -> dict[str, str]:
    """Build the child's environment: a few variables, no credentials.

    The child looks for modules where this process does, also when that was
    given relative to a directory that is no longer the current one.
    """
    environment = {
        name: os.environ[name] for name in _INHERITED_VARIABLES if name in os.environ
    }
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, sys.path))
    return environment


def _resident_bytes(process_id: int) -> int:
    """Return the memory a process has in use, or 0 if that is unknown."""
    try:
        if sys.platform == "linux":
            fields = Path(f"/proc/{process_id}/statm").read_text().split()
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        listing = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(process_id)],
            capture_output=True,
            text=True,
            check=False,
        )
        return int(listing.stdout) * 1024
    except (OSError, ValueError, IndexError):
        return 0  # It has just ended.


def _wait(process: subprocess.Popen, settings: ParseSettings) -> int:
    """Wait for the child and return its exit status.

    Raises:
        ParseFailure: If the child passes a limit.
    """
    deadline = time.monotonic() + settings.timeout_seconds
    while True:
        try:
            return process.wait(_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() > deadline:
            raise ParseFailure(
                "parse-timeout",
                f"parsing took more than {settings.timeout_seconds:.0f} s",
            )
        if _resident_bytes(process.pid) > settings.max_megabytes * 1024 * 1024:
            raise ParseFailure(
                "parse-memory", f"parsing took more than {settings.max_megabytes} MB"
            )


def _run_worker(command: list[str], errors: Path, settings: ParseSettings) -> None:
    """Run the worker command to its end.

    Raises:
        ParseFailure: If the worker passes a limit, crashes or fails.
        RuntimeError: If the parser is not installed, which is no fault of
            the package.
    """
    with (
        errors.open("wb") as stream,
        child_process(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stream,
            env=_worker_environment(),
        ) as process,
    ):
        status = _wait(process, settings)
    with errors.open("rb") as written:
        written.seek(max(0, errors.stat().st_size - _STDERR_CHARACTERS))
        message = written.read().decode("utf-8", "replace").strip()
    if status < 0:
        raise ParseFailure("parse-crashed", f"the parser died of signal {-status}")
    if status == MISSING_PARSER_STATUS:
        raise RuntimeError(message)
    if status != 0:
        last_line = message.rpartition("\n")[2]
        raise ParseFailure("parse-failed", f"exit status {status}: {last_line}")


def _read_answer(path: Path) -> ParsedPackage:
    """Read what the worker wrote.

    Raises:
        ParseFailure: If it is too large or is not an answer.
    """
    try:
        if path.stat().st_size > _MAX_ANSWER_BYTES:
            raise ParseFailure("parse-memory", "its declarations are too large")
        answer = json.loads(path.read_text(encoding="utf-8"))
        return ParsedPackage(
            [Declaration(**row) for row in answer["declarations"]],
            int(answer["over_cap"]),
            int(answer["too_long"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ParseFailure("parse-failed", f"unreadable answer: {error}") from error


def parse_in_child(
    lean_root: Path,
    package: PackageConfig,
    known_names: Collection[str] = (),
    worker_command: list[str] | None = None,
) -> ParsedPackage:
    """Parse a fetched package in a child process.

    Args:
        lean_root: Root directory containing the package workspaces.
        package: Configuration of the package.
        known_names: Names of declarations of other packages that this
            package's signatures can refer to.
        worker_command: Command that starts the worker; the arguments are
            appended. Defaults to this module run by the current interpreter.

    Returns:
        The package's declarations without generated projections, no more of
        them than its cap allows.

    Raises:
        ParseFailure: If the child crashes, passes a limit, exits with an
            error or writes something else than an answer.
        RuntimeError: If the parser is not installed.
    """
    request = _Request(
        lean_root.absolute(),
        package,
        dict(PACKAGE_REGISTRY),
        tuple(known_names),
        package.max_declarations or PARSE_SETTINGS.max_declarations,
        PARSE_SETTINGS.timeout_seconds,
    )
    with tempfile.TemporaryDirectory(prefix="lean-explore-parse-") as directory:
        paths = [Path(directory, name) for name in ("request", "answer", "errors")]
        paths[0].write_bytes(pickle.dumps(request))
        command = [*(worker_command or default_worker_command()), *map(str, paths[:2])]
        _run_worker(command, paths[2], PARSE_SETTINGS)
        return _read_answer(paths[1])


if __name__ == "__main__":
    sys.exit(main())
