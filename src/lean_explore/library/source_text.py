"""Reading the kind and position of a declaration from what the index stores."""

import re

# What may stand between the start of a declaration's source and the keyword
# that names its kind, besides comments and attributes: modifiers, and
# commands such as 'open Classical in' that apply to the declaration alone.
_PREFIX_PATTERN = re.compile(r"(?:open|set_option|variable|omit|include|universe)\b")
_MODIFIER_PATTERN = re.compile(
    r"(?:private|protected|public|noncomputable|unsafe|partial|nonrec|meta"
    r"|scoped|local)\s+"
)
_KEYWORD_PATTERN = re.compile(
    r"(theorem|lemma|def|abbrev|structure|class|instance|inductive|opaque|axiom)\b"
)
_WORD_PATTERN = re.compile(r"[^\W\d][\w.'!?]*")
_LINE_PATTERN = re.compile(r"#L(\d+)")
_NO_LINE = 10**9


def _skip_block_comment(source: str, position: int) -> int:
    """Finds the end of the block comment that opens at a position.

    Lean's block comments nest, so their ends are counted rather than
    searched for.

    Args:
        source: The Lean source of a declaration.
        position: Where a '/-' opens.

    Returns:
        The position just past the comment, or the end of the source if the
        comment is never closed.
    """
    depth = 0
    while position < len(source):
        if source.startswith("/-", position):
            depth += 1
            position += 2
        elif source.startswith("-/", position):
            depth -= 1
            position += 2
            if depth == 0:
                break
        else:
            position += 1
    return position


def _skip_comments(source: str, position: int) -> int:
    """Passes over the comments and blank space at a position.

    Args:
        source: The Lean source of a declaration.
        position: Where to start.

    Returns:
        The position of the next character that is not in a comment.
    """
    while True:
        while position < len(source) and source[position].isspace():
            position += 1
        if source.startswith("--", position):
            end = source.find("\n", position)
            position = len(source) if end < 0 else end + 1
        elif source.startswith("/-", position):
            position = _skip_block_comment(source, position)
        else:
            return position


def _skip_quoted(source: str, position: int, close: str) -> int:
    """Finds the end of a string or a quoted name that opens at a position.

    Args:
        source: The Lean source of a declaration.
        position: Where the opening quote stands.
        close: The character that closes it: '"' for a string, in which a
            backslash escapes the next character, or '»' for a name.

    Returns:
        The position just past the closing quote, or the end of the source
        if it is never closed.
    """
    position += 1
    while position < len(source):
        if close == '"' and source[position] == "\\":
            position += 2
        elif source[position] == close:
            return position + 1
        else:
            position += 1
    return len(source)


def _skip_unread(source: str, position: int) -> int:
    """Passes over text at a position that must not be read as code.

    Args:
        source: The Lean source of a declaration.
        position: Where to look.

    Returns:
        The position past a comment, string or quoted name that opens
        there, or the same position if none does.
    """
    if source.startswith("--", position):
        end = source.find("\n", position)
        return len(source) if end < 0 else end + 1
    if source.startswith("/-", position):
        return _skip_block_comment(source, position)
    if source[position] == '"':
        return _skip_quoted(source, position, '"')
    if source[position] == "«":
        return _skip_quoted(source, position, "»")
    return position


def _skip_attributes(source: str, position: int) -> int:
    """Finds the end of the '@[...]' that opens at a position.

    An attribute list may hold brackets of its own, and comments and
    strings whose brackets do not count, as in
    '@[to_additive /-- The additive [version]. -/]'.

    Args:
        source: The Lean source of a declaration.
        position: Where an '@[' opens.

    Returns:
        The position just past the closing bracket, or the end of the source
        if the list is never closed.
    """
    depth = 0
    position += 1
    while position < len(source):
        after = _skip_unread(source, position)
        if after != position:
            position = after
            continue
        if source[position] == "[":
            depth += 1
        elif source[position] == "]":
            depth -= 1
            if depth == 0:
                return position + 1
        position += 1
    return position


def _skip_prefix(source: str, position: int) -> int:
    """Finds the end of a command such as 'open Classical in' at a position.

    The word 'in' that ends it is looked for outside comments and strings.
    A command with no 'in' stands alone, and ends where the next
    declaration begins.

    Args:
        source: The Lean source of a declaration.
        position: Just past the word that opens the command.

    Returns:
        The position just past the closing 'in', or of the modifier or
        keyword that follows a command without one, or the end of the source.
    """
    while position < len(source):
        after = _skip_unread(source, position)
        if after != position:
            position = after
            continue
        if source.startswith("@[", position):
            return position
        word = _WORD_PATTERN.match(source, position)
        if not word:
            position += 1
        elif word.group() == "in":
            return word.end()
        elif _MODIFIER_PATTERN.match(source, position) or _KEYWORD_PATTERN.match(
            source, position
        ):
            return position
        else:
            position = word.end()
    return position


def declaration_keyword(source_text: str | None) -> str | None:
    """Read the keyword that says what kind of declaration a source states.

    Comments, attributes, and modifiers before the keyword are passed over.
    A keyword inside a doc comment's example is therefore not taken for the
    declaration's own.

    Args:
        source_text: The Lean source of the declaration.

    Returns:
        A keyword such as 'theorem', 'def', or 'instance', or None when no
        known keyword opens the source.
    """
    source = source_text or ""
    position = 0
    while True:
        position = _skip_comments(source, position)
        if source.startswith("@[", position):
            position = _skip_attributes(source, position)
            continue
        prefix = _PREFIX_PATTERN.match(source, position)
        if prefix:
            position = _skip_prefix(source, prefix.end())
            continue
        modifier = _MODIFIER_PATTERN.match(source, position)
        if modifier:
            position = modifier.end()
            continue
        keyword = _KEYWORD_PATTERN.match(source, position)
        return keyword.group(1) if keyword else None


def starting_line(source_link: str | None) -> int:
    """Read the line a declaration starts on from the link to its source.

    Args:
        source_link: A link ending in a line range such as '#L10-L20'.

    Returns:
        The starting line, or a large number when the link names none, so
        that such declarations sort last.
    """
    match = _LINE_PATTERN.search(source_link or "")
    return int(match.group(1)) if match else _NO_LINE
