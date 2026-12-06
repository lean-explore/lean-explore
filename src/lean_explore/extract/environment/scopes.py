"""Write the scopes that let the exporter print scoped notation.

Lean prints notation declared ``scoped``, such as ``≫`` in category theory or
``π`` for ``Real.pi``, only where its namespace is open; otherwise an export
prints it as the constant it stands for. Given ``--scopes FILE``,
``lean/ExportStatements.lean`` runs the ``namespace`` and ``open`` commands
that the source declares each constant under before printing it. This module
writes that file from the parser's statement contexts::

    python -m lean_explore.extract.environment.scopes SOURCE_DIR OUT.jsonl PREFIX...

Each line is ``{"name": ..., "namespace": ..., "opens": [...]}`` for one named
declaration of a module that is a PREFIX or lies below one. An ``open ... in``
that applies to the declaration alone is written as a plain ``open``.
"""

import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from lean_explore.extract.source.reader import load_parser, package_files
from lean_explore.extract.source.statement_context import statement_contexts

CHUNK = 500
"""Files parsed at a time, which bounds the parser's memory."""


def _command(line: str) -> str:
    """Return an ``open`` command as written, applying to what follows it."""
    return " ".join(line.split()).removesuffix(" in")


def scopes(source_root: Path, paths: Sequence[Path]) -> Iterator[dict[str, object]]:
    """Yield the scope of every named declaration of some files.

    Args:
        source_root: Root of the package's checkout.
        paths: The files to read.

    Yields:
        The declaration's name, its namespace and the ``open`` commands in
        effect at it.
    """
    parser = load_parser()
    for start in range(0, len(paths), CHUNK):
        chunk = list(paths[start : start + CHUNK])
        parsed = parser.parse_files(
            [str(path) for path in chunk], root=str(source_root), references=True
        )
        contexts = statement_contexts(parser, chunk, parsed)
        for declarations, file_contexts in zip(parsed, contexts, strict=True):
            for declaration in declarations:
                context = file_contexts.get(declaration["index"])
                if declaration["name"] and context is not None:
                    yield {
                        "name": declaration["name"],
                        "namespace": context.namespace,
                        "opens": [_command(line) for line in context.opens],
                    }


def write_scopes(source_root: Path, prefixes: Sequence[str], out: Path) -> int:
    """Write the scopes file of a package's modules.

    Args:
        source_root: Root of the package's checkout.
        prefixes: Module prefixes of the package, such as ``Mathlib``.
        out: The file to write.

    Returns:
        The number of declarations written.
    """

    def include(module: str) -> bool:
        return any(module == p or module.startswith(f"{p}.") for p in prefixes)

    count = 0
    with out.open("w", encoding="utf-8") as handle:
        for record in scopes(source_root, package_files(source_root, include)):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    """Write a scopes file from the command line."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) < 3:
        print(
            "usage: python -m lean_explore.extract.environment.scopes "
            "SOURCE_DIR OUT.jsonl PREFIX...",
            file=sys.stderr,
        )
        return 2
    source, out, *prefixes = arguments
    count = write_scopes(Path(source), prefixes, Path(out))
    print(f"Wrote the scopes of {count} declarations to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
