"""Know which package each stored declaration was read from.

An update deletes a stored declaration only when the package it belongs to
was read again and no longer has it, so it has to know that package. It is
recorded by name in the ``declaration_packages`` table when a declaration is
stored. The address in a source link is not used for this: a repository can
move, and an address can be written so that it reads as another's.

A row stored before packages were recorded has no entry in the table. Its
package is then the first one in the registry that has a module prefix of
its module, which is how every row was told apart before; a row that no
prefix covers belongs to no package and is never deleted.

A name that two packages declare is stored once. The package that has it
keeps it for as long as it declares it, wherever the registry lists the two;
only a name that nobody has yet goes to the package extracted first.
"""

from collections.abc import Callable, Iterable
from functools import cache
from typing import Any, cast

from sqlalchemy import Table, bindparam, delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract._cache import chunked
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.types import Declaration
from lean_explore.models import DeclarationPackage, create_table_if_missing

_OWNERS = cast(Table, DeclarationPackage.__table__)


def package_by_prefix() -> Callable[[str], str | None]:
    """Make a function that finds a module's package by the module prefixes.

    Returns:
        A function from a module name to the registry name of the first
        package with a prefix of it, or None if no package has one. It
        reads the registry as it is when this function is called.
    """

    @cache
    def lookup(module_name: str) -> str | None:
        for name, configuration in PACKAGE_REGISTRY.items():
            if configuration.has_module_prefix(module_name):
                return name
        return None

    return lookup


def package_of(
    declaration: Declaration, by_prefix: Callable[[str], str | None]
) -> str | None:
    """Return the package a parsed declaration was read from.

    Args:
        declaration: A declaration as extraction returns it.
        by_prefix: The lookup of ``package_by_prefix``, for a declaration
            that does not say which package it was read from.
    """
    return declaration.package or by_prefix(declaration.module)


async def load_owners(session: AsyncSession) -> dict[str, str]:
    """Load the recorded package of every declaration that has one.

    The table is created first in a database made before it existed.

    Args:
        session: Async database session, inside the caller's transaction.

    Returns:
        Registry name of the package, by declaration name.
    """
    connection = await session.connection()
    await connection.run_sync(create_table_if_missing, DeclarationPackage)
    result = await session.execute(
        select(DeclarationPackage.name, DeclarationPackage.package)
    )
    return {name: package for name, package in result}


def choose_declarations(
    declarations: Iterable[Declaration], owners: dict[str, str]
) -> dict[str, Declaration]:
    """Key the parsed declarations by name, one per name.

    Args:
        declarations: The parsed declarations of every package, in
            extraction order.
        owners: The recorded package of each stored declaration, by name.

    Returns:
        For each name, the declaration of the package recorded for it if
        that package still declares it, and otherwise the first one.
    """
    chosen: dict[str, Declaration] = {}
    for declaration in declarations:
        current = chosen.get(declaration.name)
        if current is None:
            chosen[declaration.name] = declaration
            continue
        owner = owners.get(declaration.name)
        if owner is not None and declaration.package == owner != current.package:
            chosen[declaration.name] = declaration
    return chosen


async def _execute_many(
    session: AsyncSession, statement: Any, rows: list[dict[str, Any]]
) -> None:
    """Run a statement once per row, a batch at a time."""
    for batch in chunked(rows, 1000):
        await session.execute(statement, list(batch))


async def record_owners(
    session: AsyncSession,
    recorded: dict[str, str],
    parsed: dict[str, Declaration],
    removed: Iterable[str],
) -> None:
    """Make the recorded packages match what an update stored.

    Args:
        session: Async database session, inside the caller's transaction.
        recorded: The packages recorded before the update, by name.
        parsed: The declarations the update stored, by name.
        removed: Names of the declarations the update deleted.
    """
    by_prefix = package_by_prefix()
    changed = []
    for name, declaration in parsed.items():
        package = package_of(declaration, by_prefix)
        if package is not None and recorded.get(name) != package:
            changed.append({"name": name, "package": package})
    upsert = sqlite_insert(_OWNERS)
    await _execute_many(
        session,
        upsert.on_conflict_do_update(
            index_elements=["name"], set_={"package": upsert.excluded.package}
        ),
        changed,
    )
    await _execute_many(
        session,
        delete(_OWNERS).where(_OWNERS.c.name == bindparam("gone")),
        [{"gone": name} for name in removed if name in recorded],
    )


def unregistered(owners: dict[str, str], parsed: dict[str, Any]) -> list[str]:
    """List the stored declarations of packages that left the registry.

    Args:
        owners: The recorded package of each stored declaration, by name.
        parsed: The declarations parsed now, by name. A name that a
            registered package declares now is its own and is not listed.

    Returns:
        The names, sorted.
    """
    return sorted(
        name
        for name, package in owners.items()
        if package not in PACKAGE_REGISTRY and name not in parsed
    )
