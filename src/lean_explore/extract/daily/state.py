"""Remember what the last build run made, across runs.

The state file records the last version that was built, what its packages
were read as, and the last version the serving server received. It is
written only after a version is complete, by renaming a finished file over
the old one, so a run that fails leaves the previous state in place.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class BuildState:
    """What the last completed build was made from.

    Attributes:
        version: Name of the last version built, or None before the first.
        sources: What each package was read as in that version, by registry
            name, and the prompt version its descriptions were checked
            against, as ``lean_explore.extract.versions`` reports them.
        sent_version: The last version sent to the serving server.
    """

    version: str | None = None
    sources: dict[str, str] = field(default_factory=dict)
    sent_version: str | None = None


def load_state(path: Path) -> BuildState:
    """Read the state file, or return an empty state if there is none."""
    if not path.exists():
        return BuildState()
    return BuildState(**json.loads(path.read_text(encoding="utf-8")))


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


def save_state(path: Path, state: BuildState) -> None:
    """Replace the state file with ``state``."""
    write_json_atomically(path, asdict(state))
