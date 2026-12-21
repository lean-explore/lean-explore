"""Describe a built index version so another machine can check what it received.

Each version directory holds a ``manifest.json`` with the version name, the
commit of every package, the counts of the build and the size and SHA-256 of
every file. It is written last, so a directory with a manifest is complete,
and a receiver recomputes every checksum before using the files.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from lean_explore.extract.daily.versions.directories import VERSION_PATTERN
from lean_explore.extract.daily.versions.files import write_json_atomically
from lean_explore.extract.daily.versions.records import (
    Counts,
    Details,
    FileRecord,
    PackageRecord,
    expect,
    expect_optional,
    parse_counts,
    parse_details,
    parse_files,
    parse_packages,
)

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
        packages: The packages it was made from.
        counts: What was counted, by the build and by publication.
        files: The files by path relative to the directory.
        stage: ``built`` after the build, ``published`` once embeddings and
            indices were added.
        details: What went wrong in the build, and how the embeddings were
            made.
        format: Manifest format version.
    """

    version: str
    previous_version: str | None
    created_at: str
    packages: list[PackageRecord]
    counts: Counts
    files: dict[str, FileRecord] = field(default_factory=dict)
    stage: str = "built"
    details: Details = field(default_factory=Details)
    format: int = MANIFEST_FORMAT_VERSION


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def describe_files(directory: Path) -> dict[str, FileRecord]:
    """Record the size and checksum of every file below a directory.

    Args:
        directory: The version directory.

    Returns:
        A record of each file by its relative path, without the manifest.
    """
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_file() and relative != MANIFEST_NAME:
            files[relative] = FileRecord(path.stat().st_size, file_digest(path))
    return files


def write_manifest(directory: Path, manifest: Manifest) -> None:
    """Record the directory's files in the manifest and write it last.

    Args:
        directory: The version directory.
        manifest: The manifest; its ``files`` are replaced.
    """
    manifest.files = describe_files(directory)
    write_json_atomically(directory / MANIFEST_NAME, asdict(manifest))


def _unsafe_path(relative: str) -> bool:
    """Tell whether a manifest's file path could leave the version directory."""
    return (
        not relative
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
        ValueError: If the manifest has another format, a field is missing,
            unknown or of the wrong type, its version is not a version name,
            or a file path could leave the directory.
    """
    document = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("The manifest is not a JSON object")
    if document.get("format") != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"Unknown manifest format {document.get('format')!r}")
    unknown = sorted(document.keys() - {item.name for item in fields(Manifest)})
    if unknown:
        raise ValueError(f"The manifest has unknown fields: {', '.join(unknown)}")
    version = expect(str, document.get("version"), "version")
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"The manifest names no version: {version!r}")
    files = parse_files(document.get("files", {}))
    unsafe = [path for path in files if _unsafe_path(path)]
    if unsafe:
        raise ValueError(f"The manifest lists files outside the version: {unsafe}")
    return Manifest(
        version=version,
        previous_version=expect_optional(
            str, document.get("previous_version"), "previous_version"
        ),
        created_at=expect(str, document.get("created_at"), "created_at"),
        packages=parse_packages(document.get("packages")),
        counts=parse_counts(document.get("counts")),
        files=files,
        stage=expect(str, document.get("stage", "built"), "stage"),
        details=parse_details(document.get("details", {})),
    )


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
        elif path.stat().st_size != expected.size:
            problems.append(
                f"{relative} has {path.stat().st_size} bytes, not {expected.size}"
            )
        elif file_digest(path) != expected.sha256:
            problems.append(f"{relative} does not match its checksum")
    return problems
