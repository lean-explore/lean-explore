"""Package filters: old package names also match the names in the index.

A declaration's package is the first component of its module. Some packages
were renamed or never existed under the name clients send: PhysLean and its
predecessor HepLean are now Physlib, and "lean4" means Lean's own libraries.
A filter keeps each name it was given and gains the current names, so it works
on a dataset from before a rename as well as on a current one. A filter that
names only packages the index lacks still returns nothing.
"""

PACKAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "PhysLean": ("Physlib",),
    "HepLean": ("Physlib",),
    "lean4": ("Init", "Std", "Lean"),
}


def resolve_packages(packages: list[str] | None) -> list[str] | None:
    """Add the current names of old package names, dropping repeats.

    Every name given is kept, so a dataset that still uses an old name keeps
    matching it.

    Args:
        packages: A package filter, or None.

    Returns:
        The filter with current names added, or None for no filter.
    """
    if not packages:
        return None
    resolved: list[str] = []
    for package in packages:
        for name in (package, *PACKAGE_ALIASES.get(package, ())):
            if name not in resolved:
                resolved.append(name)
    return resolved
