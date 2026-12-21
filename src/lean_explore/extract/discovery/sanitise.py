"""Validate the values a repository controls before they are used.

A repository's authors choose its toolchain file, its dependency revisions,
its branch and directory names, its description and its topics. These values
reach the classification prompt and the registry, so each is either matched in
full against a strict pattern or stripped of control characters and cut to a
length. A value that does not match is dropped, never repaired.
"""

import re
import unicodedata

MAX_DESCRIPTION_CHARACTERS = 300
MAX_TOPICS = 20
MAX_TOPIC_CHARACTERS = 50

_TOOLCHAIN = re.compile(
    r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,62}/[A-Za-z0-9][A-Za-z0-9_.-]{0,62}:)?"
    r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,62}"
)
_REVISION = re.compile(r"[\w./-]{1,64}", re.ASCII)
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_CLONE_URL = re.compile(
    r"https://github\.com/[A-Za-z0-9][A-Za-z0-9_.-]{0,99}/[A-Za-z0-9_.-]{1,104}"
)
"""A repository name has at most 100 characters; the address may add ``.git``."""

_SOURCE_ENTRY = re.compile(r"[\w.+][\w.+-]{0,99}", re.ASCII)
_TOPIC = re.compile(r"[a-z0-9][a-z0-9-]*")
_LICENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]{0,59}")


def clean_toolchain(value: object) -> str | None:
    """Return a toolchain of a known form, or None.

    The known forms are ``<origin>/<name>:<release>`` and a bare release, as
    ``elan`` reads them: one line, no spaces.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if _TOOLCHAIN.fullmatch(text) else None


def clean_revision(value: object) -> str | None:
    """Return a branch, tag or commit name of plain characters, or None."""
    if isinstance(value, str) and _REVISION.fullmatch(value) and ".." not in value:
        return value
    return None


def clean_commit(value: object) -> str | None:
    """Return a full commit identifier in lowercase hexadecimal, or None."""
    if isinstance(value, str) and _COMMIT.fullmatch(value):
        return value
    return None


def clean_clone_url(value: object) -> str | None:
    """Return an HTTPS address of a GitHub repository, or None."""
    if isinstance(value, str) and _CLONE_URL.fullmatch(value):
        return value
    return None


def clean_licence(value: object) -> str | None:
    """Return an SPDX identifier of plain characters, or None."""
    if isinstance(value, str) and _LICENCE.fullmatch(value):
        return value
    return None


def clean_source_entry(value: object) -> str | None:
    """Return a top-level file or directory name safe to use in a glob, or None."""
    if (
        isinstance(value, str)
        and _SOURCE_ENTRY.fullmatch(value)
        and value not in (".", "..")
    ):
        return value
    return None


def _without_controls(text: str, keep_newlines: bool) -> str:
    """Drop control, format and other invisible characters from a text."""
    kept = []
    for character in text:
        if character == "\n" and keep_newlines:
            kept.append(character)
        elif character in "\t\n\r":
            kept.append(" ")
        elif unicodedata.category(character)[0] != "C":
            kept.append(character)
    return "".join(kept)


def clean_line(value: object, limit: int) -> str:
    """Return a text as one line without control characters, cut to ``limit``."""
    if not isinstance(value, str):
        return ""
    return " ".join(_without_controls(value, keep_newlines=False).split())[:limit]


def clean_block(value: object, limit: int) -> str:
    """Return a text without control characters, newlines kept, cut to ``limit``."""
    if not isinstance(value, str):
        return ""
    return _without_controls(value, keep_newlines=True).strip()[:limit]


def clean_topics(value: object) -> tuple[str, ...]:
    """Keep the topics that look like GitHub topics: lowercase words and hyphens."""
    if not isinstance(value, (list, tuple)):
        return ()
    topics = [
        topic
        for topic in value
        if isinstance(topic, str)
        and len(topic) <= MAX_TOPIC_CHARACTERS
        and _TOPIC.fullmatch(topic)
    ]
    return tuple(topics[:MAX_TOPICS])


def clean_count(value: object) -> int:
    """Return a non-negative integer, or 0 for anything else."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)
