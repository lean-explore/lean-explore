"""Remember what the last build run made, across runs.

The state file records the last version that was built, what its packages
were read as, and the last version the serving server received. It is
written by renaming a finished file over the old one, so a run that fails
leaves the previous state in place. It also keeps how many declarations the
runs of the last days sent to the model, which is what a limit over several
days is checked against.
"""

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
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
        generated: How many declarations each recent run sent to the model,
            as ``[day, count]`` pairs with the day in ISO form.
    """

    version: str | None = None
    sources: dict[str, str] = field(default_factory=dict)
    sent_version: str | None = None
    generated: list[list] = field(default_factory=list)


def load_state(path: Path) -> BuildState:
    """Read the state file, or return an empty state if there is none."""
    if not path.exists():
        return BuildState()
    return BuildState(**json.loads(path.read_text(encoding="utf-8")))


def generated_since(state: BuildState, first_day: date) -> int:
    """Add up what the runs on or after a day sent to the model."""
    return sum(
        count for day, count in state.generated if date.fromisoformat(day) >= first_day
    )


def with_generated(
    state: BuildState, day: date, count: int, keep_days: int
) -> BuildState:
    """Return the state with one run's count added and old days dropped."""
    oldest = day - timedelta(days=keep_days)
    kept = [
        [recorded, sent]
        for recorded, sent in state.generated
        if date.fromisoformat(recorded) > oldest
    ]
    return replace(state, generated=[*kept, [day.isoformat(), count]])


def save_state(path: Path, state: BuildState) -> None:
    """Replace the state file with ``state``."""
    write_json_atomically(path, asdict(state))
