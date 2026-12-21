"""Read values of decoded JSON whose shape nobody guarantees.

An absent value or null reads as empty. A value of another type raises
``ValueError``, so that an answer of unexpected form is a failure and is never
taken for a missing value.
"""


def text(value: object) -> str:
    """Return a string."""
    if not isinstance(value, str):
        raise ValueError(f"expected text, not {type(value).__name__}")
    return value


def optional_text(value: object) -> str | None:
    """Return a string, or None for null."""
    return None if value is None else text(value)


def fields(value: object) -> dict[str, object]:
    """Return the fields of an object; null has none."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"expected an object, not {type(value).__name__}")
    return value


def items(value: object) -> list[object]:
    """Return the items of a list; null has none."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"expected a list, not {type(value).__name__}")
    return value
