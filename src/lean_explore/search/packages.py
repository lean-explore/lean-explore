"""Package filters: old package names mapped to the names in the index.

A declaration's package is the first component of its module. Some packages
were renamed or never existed under the name clients send: PhysLean and its
predecessor HepLean are now Physlib, and "lean4" means Lean's own libraries.
Names not listed here are kept as they are, so a filter that names only
packages the index lacks still returns nothing.
"""

PACKAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "PhysLean": ("Physlib",),
    "HepLean": ("Physlib",),
    "lean4": ("Init", "Std", "Lean"),
}


def resolve_packages(packages: list[str] | None) -> list[str] | None:
    """Map old package names to current ones, keeping order and dropping repeats.

    Args:
        packages: A package filter, or None.

    Returns:
        The filter in the index's package names, or None for no filter.
    """
    if not packages:
        return None
    resolved: list[str] = []
    for package in packages:
        for name in PACKAGE_ALIASES.get(package, (package,)):
            if name not in resolved:
                resolved.append(name)
    return resolved
