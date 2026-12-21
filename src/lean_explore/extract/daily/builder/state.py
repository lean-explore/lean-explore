"""Remember what the last build run made, across runs.

The state file records the last version that was built, what its packages
were read as, the last version the serving server received, and what the
last parse could not read in full. It is
written by renaming a finished file over the old one, so a run that fails
leaves the previous state in place.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lean_explore.extract.daily.versions import write_json_atomically


@dataclass
class BuildState:
    """What the last completed build was made from.

    Attributes:
        version: Name of the last version built, or None before the first.
        sources: What each package was read as in that version, by registry
            name, and the prompt version its descriptions were checked
            against, as ``lean_explore.extract.versions`` reports them.
        sent_version: The last version sent to the serving server.
        left_out: Why each package that the last parse left out was, by name.
        limited: Of which packages the last parse did not take every
            declaration, and how many it left out.
    """

    version: str | None = None
    sources: dict[str, str] = field(default_factory=dict)
    sent_version: str | None = None
    left_out: dict[str, str] = field(default_factory=dict)
    limited: dict[str, str] = field(default_factory=dict)


def load_state(path: Path) -> BuildState:
    """Read the state file, or return an empty state if there is none."""
    if not path.exists():
        return BuildState()
    return BuildState(**json.loads(path.read_text(encoding="utf-8")))


def save_state(path: Path, state: BuildState) -> None:
    """Replace the state file with ``state``."""
    write_json_atomically(path, asdict(state))
