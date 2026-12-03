"""Read the frozen inputs written by ``export_inputs`` and the run outputs."""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield the JSON value of every non-empty line."""
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


@contextmanager
def _atomic_text_stream(path: Path):
    """Publish a complete file while preserving the previous one on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    """Publish UTF-8 text without truncating the previous complete artifact."""
    with _atomic_text_stream(path) as stream:
        stream.write(text)


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    """Atomically write JSON Lines and return how many were written."""
    count = 0
    with _atomic_text_stream(path) as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_targets(inputs: Path) -> list[dict]:
    """Return the target declarations, in export order."""
    return list(read_jsonl(inputs / "targets.jsonl"))


def published_descriptions(inputs: Path) -> dict[str, str]:
    """Return the published description of every dependency that has one."""
    return {
        entry["name"]: entry["description"]
        for entry in read_jsonl(inputs / "context.jsonl")
        if entry["description"] is not None
    }


def load_descriptions(path: Path) -> dict[str, str]:
    """Return the descriptions of a run, by name."""
    return {record["name"]: record["description"] for record in read_jsonl(path)}
