"""The command-line option that gives a source package its statement export."""

from pathlib import Path

import click


def _statement_exports(
    context: click.Context, parameter: click.Parameter, values: tuple[str, ...]
) -> dict[str, Path]:
    """Read ``PACKAGE=FILE`` values into the export file of each package.

    Raises:
        click.BadParameter: If a value is not ``PACKAGE=FILE``, names a
            package that is not registered, or names a file that does not
            exist.
    """
    from lean_explore.extract.packages.registry import PACKAGE_REGISTRY

    exports: dict[str, Path] = {}
    for value in values:
        package, _, file = value.partition("=")
        if not package or not file:
            raise click.BadParameter(f"expected PACKAGE=FILE, got {value!r}")
        if package not in PACKAGE_REGISTRY:
            raise click.BadParameter(f"unknown package {package!r}")
        if not Path(file).is_file():
            raise click.BadParameter(f"no such file: {file}")
        exports[package] = Path(file)
    return exports


statement_export_option = click.option(
    "--statement-export",
    "statement_exports",
    multiple=True,
    metavar="PACKAGE=FILE",
    callback=_statement_exports,
    help=(
        "Exact statements of a source package, written by "
        "lean/ExportStatements.lean from a build at the same commit; repeatable"
    ),
)
"""``--statement-export``: the value is ``{package: export file}``."""
