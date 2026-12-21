"""Find the source files that give a source package its context.

The build-free parser resolves a notation (``+``, ``ℝ``, ``⥤``) to the
constants it stands for by reading the command that declares it, and it follows
a field access through the declaration of the field. For names and notations
that come from outside the package it needs the source files that declare
them: those of Lean itself and of the package's dependencies. Nothing is built
for this; the files are read where they already are.

What names a directory here can come from a repository nobody has read: the
toolchain file of a checkout, and the dependencies and module directory of a
registry entry. Each directory is therefore walked without following links
and confined to the checkout or toolchain it belongs to (see
:mod:`lean_explore.extract.source.files`).
"""

import os
import re
from pathlib import Path

from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.source.fetch import source_directory
from lean_explore.extract.source.files import is_inside, lean_files

_TOOLCHAIN_FILE = "lean-toolchain"
_TOOLCHAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}")


def toolchain_source_directory(package_directory: Path) -> Path | None:
    """Return the directory with the sources of a package's Lean toolchain.

    elan keeps the sources of an installed toolchain under
    ``<elan home>/toolchains/<toolchain>/src/lean``.

    Args:
        package_directory: Directory with the package's ``lean-toolchain`` file.

    Returns:
        The source directory, or None if the package names no toolchain,
        the name is not one a toolchain can have, or the toolchain is not
        installed.
    """
    toolchain_file = package_directory / _TOOLCHAIN_FILE
    if not toolchain_file.is_file() or toolchain_file.is_symlink():
        return None
    toolchain = toolchain_file.read_text(encoding="utf-8", errors="replace").strip()
    if not _TOOLCHAIN_NAME.fullmatch(toolchain) or ".." in toolchain:
        return None
    toolchains = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan")) / "toolchains"
    # elan writes `leanprover/lean4:v4.36.0` as `leanprover--lean4---v4.36.0`.
    directory_name = toolchain.replace("/", "--").replace(":", "---")
    directory = toolchains / directory_name / "src" / "lean"
    if not directory.is_dir() or not is_inside(directory, toolchains.resolve()):
        return None
    return directory


def _dependency_directories(package_config: PackageConfig) -> list[tuple[str, str]]:
    """List the packages a package depends on, directly or through another.

    Returns:
        Each dependency's name with the subdirectory that holds its modules.
        A dependency that is not registered has no further dependencies. For
        a curated package, one that a discovery tool found is left out: what
        its files declare would change what the package is read as.
    """
    from lean_explore.extract.packages.registry import PACKAGE_REGISTRY

    found: dict[str, str] = {}
    waiting = list(package_config.depends_on)
    while waiting:
        name = waiting.pop(0)
        if name in found:
            continue
        dependency = PACKAGE_REGISTRY.get(name)
        if package_config.curated and dependency and not dependency.curated:
            continue
        found[name] = dependency.source_subdirectory.strip("/") if dependency else ""
        waiting.extend(dependency.depends_on if dependency else [])
    return list(found.items())


def context_source_files(lean_root: Path, package_config: PackageConfig) -> list[Path]:
    """List the Lean files outside a source package that it can refer to.

    These are the sources of the package's Lean toolchain, if elan has it
    installed, and of every package it depends on, directly or through another
    package: the Lake packages of a dependency that was built for doc-gen4
    (``lean/<dependency>/.lake/packages``) and the modules of a dependency
    that is itself a source package.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_config: Configuration of the source package.

    Returns:
        The files that exist, sorted within each directory. A file that a
        link leads to outside the directory it was found in is left out.
        The list is empty if neither the toolchain nor a dependency's
        sources are present.
    """
    files: list[Path] = []
    toolchain = toolchain_source_directory(
        source_directory(lean_root, package_config.name)
    )
    if toolchain is not None:
        files.extend(lean_files(toolchain, toolchain))
    for name, subdirectory in _dependency_directories(package_config):
        lake_packages = lean_root / name / ".lake" / "packages"
        files.extend(lean_files(lake_packages, lake_packages))
        checkout = source_directory(lean_root, name)
        files.extend(lean_files(checkout / subdirectory, checkout))
    return files
