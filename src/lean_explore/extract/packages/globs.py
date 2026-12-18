"""Match repository paths against the path globs of a package registry entry.

A glob is relative to the repository root and uses ``/`` as separator:

- ``*`` matches any characters within one path component, and ``?`` one.
- ``[abc]`` and ``[a-z]`` match one character of a set, ``[!abc]`` and
  ``[^abc]`` one character outside it. No class matches ``/``.
- A component that is exactly ``**`` matches any number of whole components,
  none included, so ``Mathlib/**`` selects every file below ``Mathlib`` and
  ``**/*.lean`` every Lean file.

A path below a directory that holds no sources (``IGNORED_DIRECTORIES``) is
matched by no glob.

A glob can come from a repository nobody has read, so matching takes time
in proportion to the length of the glob times the length of the path,
whatever the glob. It is not translated to a regular expression, which for
a glob such as ``*a*a*a*a*b`` tries every way to split the path.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

IGNORED_DIRECTORIES = frozenset({".git", ".lake", "lake-packages"})
"""Directories of a checkout whose files are never a package's sources."""

MAX_GLOB_LENGTH = 256
"""Characters a glob may have."""

MAX_GLOB_WILDCARDS = 16
"""``*``, ``?`` and character classes a glob may have, ``**`` counted once."""

MAX_GLOBS = 64
"""Globs a package may list."""


class GlobError(ValueError):
    """A glob is malformed or larger than the limits allow."""


@dataclass(frozen=True)
class _CharacterClass:
    """One ``[...]`` of a glob: the characters it holds, or leaves out."""

    singles: frozenset[str]
    ranges: tuple[tuple[str, str], ...]
    negated: bool

    def matches(self, character: str) -> bool:
        """Whether the class matches a character of a path component."""
        inside = character in self.singles or any(
            low <= character <= high for low, high in self.ranges
        )
        return inside != self.negated


_ANY_RUN = "*"
_ANY_ONE = "?"
_Token = str | _CharacterClass
"""A literal character, ``_ANY_RUN``, ``_ANY_ONE`` or a character class.

A literal ``*`` or ``?`` cannot be written, so the two markers are free.
"""


def _parse_class(body: str, glob: str) -> _CharacterClass:
    """Read the inside of a ``[...]``.

    Raises:
        GlobError: If the class is empty or a range runs backwards.
    """
    negated = body[:1] in ("!", "^")
    members = body[1:] if negated else body
    if not members:
        raise GlobError(f"glob {glob!r} has an empty character class")
    singles: set[str] = set()
    ranges: list[tuple[str, str]] = []
    index = 0
    while index < len(members):
        if index + 2 < len(members) and members[index + 1] == "-":
            low, high = members[index], members[index + 2]
            if low > high:
                raise GlobError(f"glob {glob!r} has the range {low}-{high} backwards")
            ranges.append((low, high))
            index += 3
        else:
            singles.add(members[index])
            index += 1
    return _CharacterClass(frozenset(singles), tuple(ranges), negated)


def _parse_component(component: str, glob: str) -> tuple[_Token, ...]:
    """Split one component of a glob into tokens; a run of ``*`` is one."""
    tokens: list[_Token] = []
    index = 0
    while index < len(component):
        character = component[index]
        end = component.find("]", index + 2) if character == "[" else -1
        if end > 0:
            tokens.append(_parse_class(component[index + 1 : end], glob))
            index = end + 1
            continue
        if character == "*":
            if not tokens or tokens[-1] != _ANY_RUN:
                tokens.append(_ANY_RUN)
        else:
            tokens.append(_ANY_ONE if character == "?" else character)
        index += 1
    return tuple(tokens)


@cache
def parse_glob(glob: str) -> tuple[tuple[_Token, ...] | None, ...]:
    """Parse a path glob, refusing one that is malformed or too large.

    Args:
        glob: Path glob relative to the repository root.

    Returns:
        One entry per component: its tokens, or None for ``**``.

    Raises:
        GlobError: If the glob is empty, longer than ``MAX_GLOB_LENGTH``,
            has more than ``MAX_GLOB_WILDCARDS`` wildcards, or has a
            malformed character class.
    """
    if not glob or len(glob) > MAX_GLOB_LENGTH:
        raise GlobError(f"a glob must have 1 to {MAX_GLOB_LENGTH} characters")
    components: list[tuple[_Token, ...] | None] = []
    for component in glob.split("/"):
        if component == "**":
            if not components or components[-1] is not None:
                components.append(None)
            continue
        components.append(_parse_component(component, glob))
    wildcards = sum(
        1 if tokens is None else sum(not _is_literal(token) for token in tokens)
        for tokens in components
    )
    if wildcards > MAX_GLOB_WILDCARDS:
        raise GlobError(f"glob {glob!r} has more than {MAX_GLOB_WILDCARDS} wildcards")
    return tuple(components)


def _is_literal(token: _Token) -> bool:
    """Whether a token matches exactly one given character."""
    return isinstance(token, str) and token not in (_ANY_RUN, _ANY_ONE)


def _token_matches(token: _Token, character: str) -> bool:
    """Whether a token other than ``_ANY_RUN`` matches one character."""
    if isinstance(token, _CharacterClass):
        return token.matches(character)
    return token == _ANY_ONE or token == character


def _component_matches(tokens: tuple[_Token, ...], text: str) -> bool:
    """Match one path component against the tokens of a glob component.

    The tokens are followed greedily; on a mismatch the most recent ``*``
    takes one more character. Only that ``*`` ever needs to give way, so the
    work is at most the number of tokens times the length of the text.
    """
    token_index = text_index = 0
    star_token = star_text = -1
    while text_index < len(text):
        token = tokens[token_index] if token_index < len(tokens) else None
        if token == _ANY_RUN:
            star_token, star_text = token_index, text_index
            token_index += 1
        elif token is not None and _token_matches(token, text[text_index]):
            token_index += 1
            text_index += 1
        elif star_token >= 0:
            star_text += 1
            token_index, text_index = star_token + 1, star_text
        else:
            return False
    return all(token == _ANY_RUN for token in tokens[token_index:])


def _matches(
    components: tuple[tuple[_Token, ...] | None, ...], parts: Sequence[str]
) -> bool:
    """Match the components of a path against those of a parsed glob.

    The same greedy walk as within a component, one level up: ``**`` is the
    run, and a component of the glob matches one component of the path.
    """
    glob_index = part_index = 0
    star_glob = star_part = -1
    while part_index < len(parts):
        tokens = components[glob_index] if glob_index < len(components) else ()
        if glob_index < len(components) and tokens is None:
            star_glob, star_part = glob_index, part_index
            glob_index += 1
        elif (
            glob_index < len(components)
            and tokens is not None
            and _component_matches(tokens, parts[part_index])
        ):
            glob_index += 1
            part_index += 1
        elif star_glob >= 0:
            star_part += 1
            glob_index, part_index = star_glob + 1, star_part
        else:
            return False
    return all(tokens is None for tokens in components[glob_index:])


def matches_any(path: str, globs: Sequence[str]) -> bool:
    """Tell whether a repository path matches one of the globs.

    Args:
        path: Path relative to the repository root, with ``/`` separators.
        globs: Path globs relative to the repository root.

    Returns:
        True if some glob matches the whole path and no component of the
        path is one of ``IGNORED_DIRECTORIES``.

    Raises:
        GlobError: If a glob is malformed or too large.
    """
    parts = path.split("/")
    if IGNORED_DIRECTORIES.intersection(parts):
        return False
    return any(_matches(parse_glob(glob), parts) for glob in globs)
