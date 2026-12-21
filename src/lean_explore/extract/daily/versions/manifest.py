"""Describe a built index version so another machine can check what it received.

Each version directory holds a ``manifest.json`` with the version name, the
commit of every package, the counts of the build and the size and SHA-256 of
every file. It is written last, so a directory with a manifest is complete,
and a receiver recomputes every checksum before using the files.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lean_explore.extract.daily.versions.directories import VERSION_PATTERN
from lean_explore.extract.daily.versions.files import write_json_atomically

MANIFEST_NAME = "manifest.json"
"""File name of the manifest inside a version directory."""

DATABASE_NAME = "lean_explore.db"
"""File name of the working database and of a version's database."""

MANIFEST_FORMAT_VERSION = 1
"""Value of the manifest's ``format`` field that this module writes and reads."""

_CHUNK_BYTES = 1 << 20


@dataclass
class Manifest:
    """What a version directory holds and how it was made.

    Attributes:
        version: Version name, ``YYYYMMDD_HHMMSS`` in UTC.
        previous_version: The version this one was built against, if any.
        created_at: ISO 8601 time the build finished.
        packages: For each package: name, repo, ref, commit and licence.
        counts: Declaration counts of the build: ``declarations``,
            ``described`` and ``undescribed`` in all; ``added``, ``changed``,
            ``removed`` and ``newly_described`` against the previous
            version; ``sent``, the declarations the model was asked to
            describe, and ``given_up``, those it is no longer asked for.
            Publication adds ``vectors`` and ``names``.
        files: Size and SHA-256 of each file, by path relative to the
            directory.
        stage: ``built`` after the build, ``published`` once embeddings and
            indices were added.
        details: Anything else worth keeping: the prompt version, the
            packages that could not be fetched, were left out or had more
            declarations than were taken, why the
            model described nothing, and, once published, the embedding
            model and dimension.
        format: Manifest format version.
    """

    version: str
    previous_version: str | None
    created_at: str
    packages: list[dict[str, Any]]
    counts: dict[str, int]
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage: str = "built"
    details: dict[str, Any] = field(default_factory=dict)
    format: int = MANIFEST_FORMAT_VERSION


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def describe_files(directory: Path) -> dict[str, dict[str, Any]]:
    """Record the size and checksum of every file below a directory.

    Args:
        directory: The version directory.

    Returns:
        ``{relative path: {"size": bytes, "sha256": hex}}``, without the
        manifest itself.
    """
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_file() and relative != MANIFEST_NAME:
            files[relative] = {"size": path.stat().st_size, "sha256": file_digest(path)}
    return files


def write_manifest(directory: Path, manifest: Manifest) -> None:
    """Record the directory's files in the manifest and write it last.

    Args:
        directory: The version directory.
        manifest: The manifest; its ``files`` are replaced.
    """
    manifest.files = describe_files(directory)
    write_json_atomically(directory / MANIFEST_NAME, asdict(manifest))


def _unsafe_path(relative: object) -> bool:
    """Tell whether a manifest's file path could leave the version directory."""
    return (
        not isinstance(relative, str)
        or not relative
        or relative.startswith("/")
        or "\\" in relative
        or ".." in relative.split("/")
    )


def read_manifest(directory: Path) -> Manifest:
    """Read a version directory's manifest.

    The manifest arrives from another machine and its version and file names
    become paths here, so both are checked.

    Raises:
        FileNotFoundError: If the directory has no manifest.
        ValueError: If the manifest has another format, its version is not a
            version name, or a file path could leave the directory.
    """
    document = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("The manifest is not a JSON object")
    if document.get("format") != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"Unknown manifest format {document.get('format')!r}")
    try:
        manifest = Manifest(**document)
    except TypeError as error:
        raise ValueError(f"Malformed manifest: {error}") from error
    version = manifest.version
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"The manifest names no version: {version!r}")
    if not isinstance(manifest.files, dict):
        raise ValueError("The manifest does not list its files by path")
    unsafe = [path for path in manifest.files if _unsafe_path(path)]
    if unsafe:
        raise ValueError(f"The manifest lists files outside the version: {unsafe}")
    return manifest


def verify_files(directory: Path, manifest: Manifest) -> list[str]:
    """Check every file the manifest lists against its size and checksum.

    Args:
        directory: The version directory.
        manifest: Its manifest.

    Returns:
        One message per missing or different file; empty when all match.
    """
    problems = []
    for relative, expected in manifest.files.items():
        path = directory / relative
        if not path.is_file():
            problems.append(f"{relative} is missing")
        elif path.stat().st_size != expected["size"]:
            problems.append(
                f"{relative} has {path.stat().st_size} bytes, not {expected['size']}"
            )
        elif file_digest(path) != expected["sha256"]:
            problems.append(f"{relative} does not match its checksum")
    return problems
