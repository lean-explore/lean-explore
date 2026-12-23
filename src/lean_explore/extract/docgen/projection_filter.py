"""Filter auto-generated structure projections out of extracted declarations.

When a Lean structure extends another, doc-gen4 reports the generated parent
projection (e.g. ``Scheme.toLocallyRingedSpace``) with the same source range as
the structure itself. These duplicates are detected by comparing source text
with comments stripped.
"""

import re
from collections import Counter

from lean_explore.extract.source.comments import block_comment_end
from lean_explore.extract.types import Declaration

_COMMENT_OPENING = re.compile(r"/-|--")


def strip_lean_comments(source_text: str) -> str:
    """Strip Lean comments from source text for comparison.

    Removes:
    - Line comments: -- to end of line
    - Block comments: /- ... -/ (including nested)
    - Doc comments: /-- ... -/ (just a special form of block comments)

    Args:
        source_text: Lean source text.

    Returns:
        The text without comments and with whitespace collapsed to single
        spaces, for reliable comparison.
    """
    if "--" not in source_text and "/-" not in source_text:
        return " ".join(source_text.split())
    kept = []
    position = 0
    while opening := _COMMENT_OPENING.search(source_text, position):
        kept.append(source_text[position : opening.start()])
        if opening[0] == "--":
            end = source_text.find("\n", opening.end())
            position = len(source_text) if end < 0 else end
        else:
            position = block_comment_end(source_text, opening.start())
    kept.append(source_text[position:])
    return " ".join("".join(kept).split())


def filter_auto_generated_projections(
    declarations: list[Declaration],
) -> tuple[list[Declaration], int]:
    """Filter out auto-generated 'to*' projections that share source text with parent.

    When a Lean structure extends another, it automatically generates projections
    like `Scheme.toLocallyRingedSpace` that point to the same source location as
    the parent `Scheme` structure. These should be filtered out.

    However, legitimate definitions like `IsOpenImmersion.toScheme` have their
    own unique source text and should be kept.

    Args:
        declarations: List of all extracted declarations.

    Returns:
        Tuple of (filtered declarations, count of removed projections).
    """
    # Count the declarations that share each stripped source text
    stripped_sources = [strip_lean_comments(row.source_text) for row in declarations]
    declared_with = Counter(stripped_sources)

    filtered = []
    removed_count = 0

    for declaration, stripped in zip(declarations, stripped_sources, strict=True):
        short_name = declaration.name.rsplit(".", 1)[-1]

        # Check if this looks like a 'toFoo' projection (to + uppercase letter)
        is_to_projection = (
            len(short_name) > 2
            and short_name.startswith("to")
            and short_name[2].isupper()
        )

        if is_to_projection:
            # If other declarations share this source text, this is auto-generated
            if declared_with[stripped] > 1:
                removed_count += 1
                continue

        filtered.append(declaration)

    return filtered, removed_count
