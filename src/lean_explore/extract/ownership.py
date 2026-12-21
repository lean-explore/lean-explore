"""Know which package each stored declaration was read from.

An update deletes a stored declaration only when the package it belongs to
was read again and no longer has it, so it has to know that package. It is
recorded by name in the ``declaration_packages`` table when a declaration is
stored. The address in a source link is not used for this: a repository can
move, and an address can be written so that it reads as another's.

A row stored before packages were recorded has no entry in the table. Its
package is then the first curated one in the registry that has a module
prefix of its module, which is how every row was told apart before; a row
that no prefix covers belongs to no package and is never deleted.

A name that two packages declare is stored once. A curated package has it
before one that a discovery tool found, and among curated packages the one
extracted first. Among found packages the one that has the name keeps it for
as long as it declares it, wherever the registry lists the two. A found
package gets a name that another package has stored only when that package
was read and no longer declares it, or has left the registry.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from functools import cache
from typing import cast

from sqlalchemy import Table, bindparam, delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.packages.registry import (
    BUILT_IN_PACKAGES,
    PACKAGE_REGISTRY,
)
from lean_explore.extract.types import Declaration
from lean_explore.extract.update_rows import execute_many
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import DeclarationPackage, create_table_if_missing

_OWNERS = cast(Table, DeclarationPackage.__table__)


def is_found(package: str | None) -> bool:
    """Whether a package is one that a discovery tool found.

    Args:
        package: Registry name of a package, or None for a declaration that
            has none recorded.

    Returns:
        True for a registered package that is not curated, and for one that
        is no longer registered unless the built-in list has it.
    """
    if package is None:
        return False
    configuration = PACKAGE_REGISTRY.get(package)
    if configuration is None:
        return package not in BUILT_IN_PACKAGES
    return not configuration.curated


def package_by_prefix() -> Callable[[str], str | None]:
    """Make a function that finds a module's package by the module prefixes.

    Returns:
        A function from a module name to the registry name of the first
        curated package with a prefix of it, or None if none has one. The
        rows of a found package are always recorded, so a row without a
        record is never one's own.
    """

    @cache
    def lookup(module_name: str) -> str | None:
        for name, configuration in PACKAGE_REGISTRY.items():
            if configuration.curated and configuration.has_module_prefix(module_name):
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


async def packages_of_rows(
    session: AsyncSession, recorded: Mapping[str, str]
) -> dict[str, str | None]:
    """Find the package of every stored declaration.

    Args:
        session: Async database session.
        recorded: The recorded packages, from ``load_owners``.

    Returns:
        Registry name of the package, by declaration name: the recorded one,
        or else the one with a prefix of its module, or None.
    """
    by_prefix = package_by_prefix()
    unrecorded = select(DBDeclaration.name, DBDeclaration.module).where(
        DBDeclaration.name.notin_(select(DeclarationPackage.name))
    )
    result = await session.execute(unrecorded)
    owners: dict[str, str | None] = {name: by_prefix(module) for name, module in result}
    return owners | dict(recorded)


def _is_free(owner: str | None, present: Collection[str]) -> bool:
    """Whether a found package may have a stored name that ``owner`` has.

    It may if the owner was read, and so would be chosen if it still
    declared the name, or if it has left the registry. The name of an owner
    that was not read this time, or is not known, is not free.
    """
    return owner in present or (owner not in PACKAGE_REGISTRY and is_found(owner))


def choose_declarations(
    declarations: Iterable[Declaration],
    owners: Mapping[str, str | None],
    present: Collection[str],
) -> dict[str, Declaration]:
    """Key the parsed declarations by name, one per name.

    Args:
        declarations: The parsed declarations of every package, in
            extraction order.
        owners: The package of each stored declaration, by name.
        present: Registry names of the packages that were read.

    Returns:
        For each name, the declaration of the package that is to have it;
        see the module's description. A name that a package which was not
        read keeps from a found one is left out.
    """
    chosen: dict[str, Declaration] = {}
    found = []
    for declaration in declarations:
        if is_found(declaration.package):
            found.append(declaration)
        else:
            chosen.setdefault(declaration.name, declaration)
    curated_names = frozenset(chosen)
    for declaration in found:
        name = declaration.name
        if name in curated_names:
            continue
        if name in owners and owners[name] == declaration.package:
            chosen[name] = declaration
        elif name not in owners or _is_free(owners[name], present):
            chosen.setdefault(name, declaration)
    return chosen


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
    await execute_many(
        session,
        upsert.on_conflict_do_update(
            index_elements=["name"], set_={"package": upsert.excluded.package}
        ),
        changed,
    )
    await execute_many(
        session,
        delete(_OWNERS).where(_OWNERS.c.name == bindparam("gone")),
        [{"gone": name} for name in removed if name in recorded],
    )


def unregistered(owners: Mapping[str, str], parsed: Collection[str]) -> list[str]:
    """List the stored declarations of packages that left the registry.

    Args:
        owners: The recorded package of each stored declaration, by name.
        parsed: Names of the declarations parsed now. A name that a
            registered package declares now is its own and is not listed.

    Returns:
        The names, sorted.
    """
    return sorted(
        name
        for name, package in owners.items()
        if package not in PACKAGE_REGISTRY and name not in parsed
    )
