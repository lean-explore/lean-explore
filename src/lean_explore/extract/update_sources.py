"""Decide which packages an in-place update may read and speak for.

An update makes the stored rows of a package match what was read from its
checkout, so a checkout that is plainly not what it should be must not be
read as if it were. What happens then depends on who chose the package:

- A curated package, of the built-in list or the first registry file, stops
  the update with ``UpdateRefusedError`` and nothing is written. Somebody is
  expected to look.
- A package that a discovery tool found is left out of the update on its
  own: its stored rows stay as they are, the other packages are updated,
  and the summary says which packages were left out and why. One repository
  that nobody has read cannot hold up the rest.
"""

from collections.abc import Collection, Mapping, Sequence

from lean_explore.extract.packages.config import ExtractionMethod
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.workspace import get_extraction_order


class UpdateRefusedError(RuntimeError):
    """The fetched sources cannot be what the database should be made to match."""


def _curated(names: Collection[str]) -> list[str]:
    """Return the curated packages among the names, sorted."""
    return sorted(name for name in names if PACKAGE_REGISTRY[name].curated)


def refuse_incomplete(incomplete: Sequence[str]) -> dict[str, str]:
    """Refuse the packages whose checkout is not the whole of its commit.

    Args:
        incomplete: Registry names of the packages with such a checkout.

    Returns:
        Why each of them that nobody curated is left out, by name.

    Raises:
        UpdateRefusedError: If one of them is curated.
    """
    curated = _curated(incomplete)
    if curated:
        raise UpdateRefusedError(
            f"The checkout of {', '.join(curated)} is sparse or has missing "
            "or modified files, so it is not what its commit holds; fetch it again"
        )
    reason = "its checkout is sparse or has missing or modified files"
    return {name: reason for name in incomplete}


def refuse_without_dependencies(
    fetched: Collection[str], refused: dict[str, str]
) -> None:
    """Leave out the uncurated packages that would be read without a dependency.

    Such a package's references to the dependency could not be resolved. A
    package that depends on one left out here is left out too.

    Args:
        fetched: Registry names of the packages whose sources are fetched.
        refused: Why each package left out so far is, by name; added to.
    """
    readable = {name for name in fetched if name not in refused}
    readable.update(
        name
        for name, configuration in PACKAGE_REGISTRY.items()
        if configuration.extraction is not ExtractionMethod.SOURCE
    )
    for name in get_extraction_order():
        configuration = PACKAGE_REGISTRY[name]
        if configuration.curated or name not in readable:
            continue
        missing = [
            dependency
            for dependency in configuration.depends_on
            if dependency in PACKAGE_REGISTRY and dependency not in readable
        ]
        if missing:
            refused[name] = (
                f"the sources of {', '.join(missing)}, which it depends on, "
                "are not there to read"
            )
            readable.discard(name)


def check_dependencies(present: Collection[str]) -> None:
    """Refuse an update that read a curated package without a dependency.

    Args:
        present: Registry names of the packages the update speaks for.

    Raises:
        UpdateRefusedError: If a curated package was read without a curated
            package that it depends on, so that its references to that
            package could not be resolved.
    """
    for name in _curated(present):
        missing = [
            dependency
            for dependency in PACKAGE_REGISTRY[name].depends_on
            if dependency in PACKAGE_REGISTRY
            and dependency not in present
            and PACKAGE_REGISTRY[dependency].curated
        ]
        if missing:
            raise UpdateRefusedError(
                f"The sources of {', '.join(missing)}, which {name} depends on, "
                "are not fetched; fetch them before updating"
            )


def refuse_empty(
    present: Collection[str],
    stored_in: Collection[str | None],
    read_from: Mapping[str | None, int],
) -> dict[str, str]:
    """Refuse the packages that have stored declarations and were read to none.

    A checkout with its source directory missing reads to nothing. Deleting
    a package's every row is not something to do on that evidence. What was
    read is counted before a name that two packages declare is given to one
    of them, so a package whose every name another package has is not
    mistaken for an empty one.

    Args:
        present: Registry names of the packages that were read.
        stored_in: The packages that have stored declarations.
        read_from: How many declarations were read from each package.

    Returns:
        Why each such package that nobody curated is left out, by name.

    Raises:
        UpdateRefusedError: If one of them is curated.
    """
    empty = [name for name in present if name in stored_in and not read_from.get(name)]
    curated = _curated(empty)
    if curated:
        raise UpdateRefusedError(
            f"No declarations were read from {', '.join(curated)}, which the "
            "database has declarations of; check that the checkout is complete"
        )
    reason = "no declarations were read from it, and the database has some"
    return {name: reason for name in sorted(empty)}
