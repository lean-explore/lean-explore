"""Builders for exported constants and parser declarations.

``package/`` holds a one-module package, ``Pkg/Basic.lean``, and
``export.jsonl``, which ``lean/ExportStatements.lean`` wrote from a build of it
with Lean v4.32.0:

    lean Pkg/Basic.lean -o out/Pkg/Basic.olean
    export LEAN_PATH=out
    lean --run lean/ExportStatements.lean export.jsonl Pkg --import Pkg.Basic
"""

import json
from pathlib import Path
from typing import Any

from lean_explore.extract.environment.export import ExportedConstant

PACKAGE = Path(__file__).parent / "package"
"""Root of the fixture package."""

EXPORT = PACKAGE / "export.jsonl"
"""The fixture package's export."""


def include_pkg(module: str) -> bool:
    """Select the fixture package's modules."""
    return module == "Pkg" or module.startswith("Pkg.")


def constant(name: str, **fields: Any) -> ExportedConstant:
    """Build an exported constant of module ``M`` that is indexed by default."""
    defaults: dict[str, Any] = {
        "module": "M",
        "kind": "theorem",
        "info": "theorem",
        "range": (1, 0, 1, 10),
        "selection": (1, 8, 1, 9),
        "signature": f"{name} : True",
    }
    defaults.update(fields)
    return ExportedConstant(name=name, **defaults)


def write_export(
    path: Path, constants: list[dict[str, Any]], modules: list[str]
) -> Path:
    """Write an export file with a header and the given constant records."""
    header = {"schema": "lean-explore-statements", "version": 1, "modules": modules}
    lines = [json.dumps(header)] + [json.dumps(record) for record in constants]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
