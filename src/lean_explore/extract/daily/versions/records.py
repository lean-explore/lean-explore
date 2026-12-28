"""The types of what a manifest holds, and the check of what one says.

A manifest arrives from another machine as JSON. ``parse_*`` turn its parts
into these types and refuse what does not fit them, so that nothing past
``read_manifest`` handles unchecked JSON. ``Counts``, ``PackageRecord`` and
``Details`` stay dictionaries: which of their keys are there says something.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict, TypeVar, cast

ValueT = TypeVar("ValueT")


@dataclass(frozen=True)
class FileRecord:
    """A file of a version.

    Attributes:
        size: Its size in bytes.
        sha256: Its SHA-256, in hexadecimal digits.
    """

    size: int
    sha256: str


@dataclass(frozen=True)
class EmbeddingRecord:
    """How the embeddings of a published version were made.

    Attributes:
        model: The embedding model.
        max_seq_length: Longest text, in tokens.
        dimension: Length of each vector, or None without any.
        text_version: The ``EMBEDDED_TEXT_VERSION`` of the texts; the first
            for a version that does not record it.
    """

    model: str
    max_seq_length: int
    dimension: int | None
    text_version: int = 1


class _PackageSource(TypedDict):
    """The fields that every package of a manifest has."""

    name: str
    repo: str


class PackageRecord(_PackageSource, total=False):
    """A package of a version: where it is and what was read.

    ``commit`` is missing for a package that was not read, and ``ref`` and
    ``licence`` for one of the built-in list.
    """

    commit: str
    ref: str
    licence: str


class Counts(TypedDict, total=False):
    """What was counted in a version.

    - Of its database: ``declarations``, ``described`` and ``undescribed``.
    - Against the version before it: ``added`` and ``removed`` names,
      ``changed`` declarations, with another module, docstring, source or
      dependencies, and ``newly_described`` ones, with a description that
      version did not have.
    - Of its build: ``sent``, the declarations the model was asked to
      describe, ``given_up``, those it is no longer asked for, and
      ``rewritten``, the long descriptions it put in the structured form.
    - Of its indices, once published: ``vectors``, ``names`` and, with an
      additional embedding view, ``view_vectors``.
    """

    declarations: int
    described: int
    undescribed: int
    added: int
    changed: int
    removed: int
    newly_described: int
    sent: int
    given_up: int
    rewritten: int
    vectors: int
    names: int
    view_vectors: int


class Details(TypedDict, total=False):
    """What else a manifest records.

    A build writes the first five, publication adds ``embedding``, and an
    adopted version has ``adopted`` and ``embedding`` alone. ``not_fetched``,
    ``left_out`` and ``limited`` give a reason for each package, by name, and
    ``description_failure`` why the model stopped answering, if it did.
    """

    prompt_version: str | None
    description_failure: str | None
    not_fetched: dict[str, str]
    left_out: dict[str, str]
    limited: dict[str, str]
    embedding: EmbeddingRecord
    adopted: bool


def expect(kind: type[ValueT], value: object, name: str) -> ValueT:
    """Return a value of a JSON document if it has the type it must have.

    Raises:
        ValueError: If it has another.
    """
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(f"{name} must be of type {kind.__name__}, not {value!r}")
    return value


def expect_optional(kind: type[ValueT], value: object, name: str) -> ValueT | None:
    """Return a value like ``expect``, or None if it is null or missing."""
    return None if value is None else expect(kind, value, name)


def expect_all(kind: type[ValueT], value: object, name: str) -> dict[str, ValueT]:
    """Return a JSON object whose values all have one type.

    Raises:
        ValueError: If it is no object, or a value has another type.
    """
    entries: Mapping[str, object] = expect(dict, value, name)
    return {key: expect(kind, entry, f"{name}.{key}") for key, entry in entries.items()}


def parse_files(value: object) -> dict[str, FileRecord]:
    """Read the ``files`` of a manifest."""
    return {
        path: FileRecord(
            size=expect(int, entry.get("size"), f"The size of {path}"),
            sha256=expect(str, entry.get("sha256"), f"The checksum of {path}"),
        )
        for path, entry in expect_all(dict, value, "files").items()
    }


def parse_packages(value: object) -> list[PackageRecord]:
    """Read the ``packages`` of a manifest."""
    records = []
    for entry in expect(list, value, "packages"):
        fields = expect_all(str, entry, "packages")
        record = PackageRecord(
            name=expect(str, fields.get("name"), "The name of a package"),
            repo=expect(str, fields.get("repo"), "The repository of a package"),
        )
        if "commit" in fields:
            record["commit"] = fields["commit"]
        if "ref" in fields:
            record["ref"] = fields["ref"]
        if "licence" in fields:
            record["licence"] = fields["licence"]
        records.append(record)
    return records


def parse_counts(value: object) -> Counts:
    """Read the ``counts`` of a manifest; one that is not known is left out."""
    counts = expect_all(int, value, "counts")
    known = {
        key: count for key, count in counts.items() if key in Counts.__annotations__
    }
    return cast(Counts, known)


def parse_details(value: object) -> Details:
    """Read the ``details`` of a manifest; one that is not known is left out."""
    found = expect(dict, value, "details")
    details = Details()
    if "prompt_version" in found:
        version = found["prompt_version"]
        details["prompt_version"] = expect_optional(str, version, "prompt_version")
    if "description_failure" in found:
        failure = found["description_failure"]
        details["description_failure"] = expect_optional(
            str, failure, "description_failure"
        )
    if "not_fetched" in found:
        details["not_fetched"] = expect_all(str, found["not_fetched"], "not_fetched")
    if "left_out" in found:
        details["left_out"] = expect_all(str, found["left_out"], "left_out")
    if "limited" in found:
        details["limited"] = expect_all(str, found["limited"], "limited")
    if found.get("embedding"):
        embedding = expect(dict, found["embedding"], "embedding")
        details["embedding"] = EmbeddingRecord(
            model=expect(str, embedding.get("model"), "embedding.model"),
            max_seq_length=expect(
                int, embedding.get("max_seq_length"), "embedding.max_seq_length"
            ),
            dimension=expect_optional(
                int, embedding.get("dimension"), "embedding.dimension"
            ),
            text_version=expect(
                int, embedding.get("text_version", 1), "embedding.text_version"
            ),
        )
    if "adopted" in found:
        details["adopted"] = expect(bool, found["adopted"], "adopted")
    return details
