"""Package registry for Lean extraction.

This module contains the registry of Lean packages available for extraction.
Every package is extracted from its sources: its repository is cloned and
read by the build-free parser, so no package is built.

The built-in list can be replaced for a run by registry files; see
:mod:`lean_explore.extract.packages.registry_file`.
"""

from lean_explore.extract.packages.config import (
    ExtractionMethod,
    PackageConfig,
    VersionStrategy,
)

PACKAGE_REGISTRY: dict[str, PackageConfig] = {
    "lean": PackageConfig(
        name="lean",
        git_url="https://github.com/leanprover/lean4",
        module_prefixes=["Init", "Std", "Lean"],
        version_strategy=VersionStrategy.TAGGED,
        depends_on=[],
        extraction=ExtractionMethod.SOURCE,
        source_subdirectory="src",
    ),
    "batteries": PackageConfig(
        name="batteries",
        git_url="https://github.com/leanprover-community/batteries",
        module_prefixes=["Batteries"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["lean"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "mathlib": PackageConfig(
        name="mathlib",
        git_url="https://github.com/leanprover-community/mathlib4",
        module_prefixes=["Mathlib"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["lean", "batteries"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "physlean": PackageConfig(
        name="physlean",
        git_url="https://github.com/leanprover-community/physlib",
        module_prefixes=["Physlib", "PhyslibAlpha", "QuantumInfo"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "flt": PackageConfig(
        name="flt",
        git_url="https://github.com/ImperialCollegeLondon/FLT",
        module_prefixes=["FLT"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "formal-conjectures": PackageConfig(
        name="formal-conjectures",
        git_url="https://github.com/google-deepmind/formal-conjectures",
        module_prefixes=["FormalConjectures", "FormalConjecturesForMathlib"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "tauceti": PackageConfig(
        name="tauceti",
        git_url="https://github.com/TauCetiProject/TauCeti",
        module_prefixes=["TauCeti"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "riemann-hypothesis": PackageConfig(
        name="riemann-hypothesis",
        git_url="https://github.com/leanprover-community/riemann-hypothesis",
        module_prefixes=["Lib", "New", "Statements", "Main"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib", "tauceti"],
        extraction=ExtractionMethod.SOURCE,
        source_subdirectory="src",
    ),
    "cslib": PackageConfig(
        name="cslib",
        git_url="https://github.com/leanprover/cslib",
        module_prefixes=["Cslib"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "aesop": PackageConfig(
        name="aesop",
        git_url="https://github.com/leanprover-community/aesop",
        module_prefixes=["Aesop"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["batteries"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "qq": PackageConfig(
        name="qq",
        git_url="https://github.com/leanprover-community/quote4",
        module_prefixes=["Qq"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["lean"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "plausible": PackageConfig(
        name="plausible",
        git_url="https://github.com/leanprover-community/plausible",
        module_prefixes=["Plausible"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["lean"],
        extraction=ExtractionMethod.SOURCE,
    ),
    # The repository holds several Lake projects; Iris itself is in Iris/.
    "iris": PackageConfig(
        name="iris",
        git_url="https://github.com/leanprover-community/iris-lean",
        module_prefixes=["Iris"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["qq", "batteries"],
        extraction=ExtractionMethod.SOURCE,
        source_subdirectory="Iris",
    ),
    "foundation": PackageConfig(
        name="foundation",
        git_url="https://github.com/FormalizedFormalLogic/Foundation",
        module_prefixes=["Foundation"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "qeclean": PackageConfig(
        name="qeclean",
        git_url="https://github.com/QECLean/QECLean",
        module_prefixes=["QEC"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "comppoly": PackageConfig(
        name="comppoly",
        git_url="https://github.com/Verified-zkEVM/CompPoly",
        module_prefixes=["CompPoly"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    # Its libraries for lattice and hash-based schemes, and its additions to
    # Mathlib, are separate module roots. PolyFun and QuantumFoundations,
    # which it also requires, are not registered.
    "vcvio": PackageConfig(
        name="vcvio",
        git_url="https://github.com/Verified-zkEVM/VCVio",
        module_prefixes=["VCVio", "HashSig", "LatticeCrypto", "ToMathlib"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib"],
        extraction=ExtractionMethod.SOURCE,
    ),
    "arklib": PackageConfig(
        name="arklib",
        git_url="https://github.com/Verified-zkEVM/ArkLib",
        module_prefixes=["ArkLib"],
        version_strategy=VersionStrategy.LATEST,
        depends_on=["mathlib", "vcvio", "comppoly"],
        extraction=ExtractionMethod.SOURCE,
    ),
}


BUILT_IN_PACKAGES: dict[str, PackageConfig] = dict(PACKAGE_REGISTRY)
"""The built-in list as it is in this file, whatever a run installs later."""

UNREAD_REGISTRY_FILES: list[str] = []
"""Registry files named for this run that were missing or could not be read.

While there are any, the registry may lack packages that are still wanted,
so nothing is removed on the evidence that a package is not in it.
"""


def package_of_module(module_name: str) -> str | None:
    """Find the registered package that a module belongs to.

    Args:
        module_name: Fully qualified module name (e.g., 'Mathlib.Data.List').

    Returns:
        Registry name of the first package that includes the module, or None
        if no registered package does.
    """
    for name, configuration in PACKAGE_REGISTRY.items():
        if configuration.should_include_module(module_name):
            return name
    return None
