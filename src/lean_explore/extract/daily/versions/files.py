"""Write small JSON files so that a reader never sees half of one."""

import json
import os
from pathlib import Path

from lean_explore.extract.daily.versions.directories import fsync_directory


def write_json_atomically(path: Path, document: object) -> None:
    """Write a JSON file so that readers see the old or the new file, never half.

    Args:
        path: Destination file.
        document: JSON-serializable value.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_directory(path.parent)
