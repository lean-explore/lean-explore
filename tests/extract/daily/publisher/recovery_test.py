"""Tests that end the publish command line at every step and run it again.

Each test first counts the operations of a run that nothing interrupts, then
repeats the run from the same start once for every operation, ends it there,
by SIGKILL or with a full disk, and lets the timer's ``publish`` go on. At no
point may the version that the backend serves be incomplete.
"""

import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from lean_explore.extract.daily.publisher.journal import (
    Change,
    Publication,
    failure_marker,
    read_journal,
    write_journal,
)
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
    read_manifest,
    set_links,
    verify_files,
    version_directory,
)
from tests.extract.daily.publisher.backend import Backend
from tests.extract.daily.publisher.interrupted import Runner
from tests.extract.daily.publisher.publishing import FIRST, SECOND, THIRD, receive

ENDS = ("kill", "full")


@pytest.fixture(scope="module")
def runner(tmp_path_factory) -> Iterator[Runner]:
    """The command line, ready to be interrupted."""
    program = Runner(tmp_path_factory.mktemp("runner"))
    yield program
    program.close()


class Server:
    """One serving server: an index root, its backend and its settings file."""

    def __init__(self, directory: Path, runner: Runner, backend: Backend):
        """Write the settings of an index root in a directory."""
        self.root, self.backend, self._runner = backend.root, backend, runner
        self.settings, self.told = directory / "publish.json", directory / "told"
        notify = f"open({str(self.told)!r}, 'a').write(__import__('os').environ"
        notify += "['LEAN_EXPLORE_INDEX_SUMMARY'] + chr(10))"
        document = {**backend.settings(), "index_root": str(self.root)}
        document |= {"max_live_age_days": None}
        document["notify_command"] = [sys.executable, "-c", notify]
        self.settings.write_text(json.dumps(document))

    def run(self, command: str, *arguments: object, **options) -> tuple[int, int]:
        """Run a command of the command line."""
        return self._runner.run(
            self.root, command, self.settings, *arguments, **options
        )

    def settle(self) -> None:
        """Run ``publish`` as the timer does until it has nothing to do."""
        for _ in range(6):
            status, _ = self.run("publish")
            assert self.backend.missing() == []
            if status == 0 and read_journal(self.root) is None:
                if self.run("publish")[0] == 0:
                    return
        raise AssertionError("publish does not settle")

    def links(self) -> tuple[str | None, str | None]:
        """Return the live and the previous version."""
        return current_version(self.root), previous_version(self.root)


Start = Callable[[Server], None]


@pytest.fixture
def servers(tmp_path, runner):
    """Return a function that sets up a new server each time it is called."""
    running = []

    def set_up(start: Start) -> Server:
        directory = tmp_path / str(len(running))
        directory.mkdir()
        backend = Backend(directory / "index")
        backend.__enter__()
        running.append(backend)
        server = Server(directory, runner, backend)
        start(server)
        return server

    yield set_up
    for backend in running:
        backend.__exit__()


def interruptions(servers, start: Start, *command: object, how: str = "kill"):
    """Yield a server for each operation of a command, interrupted there."""
    whole = servers(start)
    _, steps = whole.run(*command)
    assert steps > 3
    for step in range(1, steps + 1):
        server = servers(start)
        status, _ = server.run(*command, stop_at=step, how=how)
        assert status == -9 or how == "full"
        assert server.backend.missing() == [], f"after step {step}"
        yield step, server


def _two_published(server: Server) -> None:
    """Two versions are published and the backend serves the second."""
    for version in (FIRST, SECOND):
        receive(server.root / "incoming", version, ["A", "B"])
        assert server.run("publish")[0] == 0
        server.backend.load(version)


def _third_received(server: Server) -> None:
    _two_published(server)
    receive(server.root / "incoming", THIRD, ["A", "B", "C"])


def _third_is_broken(server: Server) -> None:
    _third_received(server)
    server.backend.broken.add(THIRD)


@pytest.mark.parametrize("how", ENDS)
def test_publication_ended_at_any_step_is_finished_or_undone(servers, how):
    """The new version goes live, or is given up with the old one served."""
    withdrawn = 0
    for step, server in interruptions(servers, _third_received, "publish", how=how):
        passed = server.backend.served == THIRD
        server.settle()

        root = server.root
        if failure_marker(root, THIRD).exists():
            withdrawn += 1
            assert not passed, f"withdrawn after it was served, at step {step}"
            assert server.links() == (SECOND, FIRST)
            assert list_versions(root) == [FIRST, SECOND]
            assert THIRD in server.told.read_text()
        else:
            assert server.links() == (THIRD, SECOND), f"at step {step}"
        assert server.backend.served == current_version(root)
    # Only between the move of the link and the backend's switch.
    assert withdrawn < 6


@pytest.mark.parametrize("how", ENDS)
def test_going_back_ended_at_any_step_is_finished(servers, how):
    """A version that cannot be served is never left live, nor half deleted."""
    for step, server in interruptions(servers, _third_is_broken, "publish", how=how):
        server.settle()

        assert server.links() == (SECOND, FIRST), f"at step {step}"
        assert server.backend.served == SECOND
        assert failure_marker(server.root, THIRD).exists()
        left = {path.name for path in (server.root / "versions").iterdir()}
        # A disk error can keep it from being deleted; it is then still whole.
        kept = version_directory(server.root, THIRD)
        assert left == {FIRST, SECOND} or (how == "full" and _whole(kept))


def _third_interrupted(step: str) -> Start:
    """Start from a publication that died after a step."""

    def start(server: Server) -> None:
        _third_received(server)
        root = server.root
        if step == "linked":
            shutil.copytree(
                version_directory(root, SECOND), version_directory(root, THIRD)
            )
            set_links(root, THIRD, SECOND)
        write_journal(root, Publication(THIRD, SECOND, FIRST, step))

    return start


@pytest.mark.parametrize("how", ENDS)
@pytest.mark.parametrize("left", ["nothing", "staged", "linked"])
def test_rollback_ended_at_any_step_is_finished_and_not_undone(servers, left, how):
    """What the operator chose stays live, whatever was going on before."""
    start = _two_published if left == "nothing" else _third_interrupted(left)
    chosen = 0
    for step, server in interruptions(
        servers, start, "rollback", "--to", FIRST, how=how
    ):
        change = read_journal(server.root)
        decided = isinstance(change, Change) and change.target == FIRST
        decided = decided or current_version(server.root) == FIRST
        (server.root / "incoming" / THIRD / "manifest.json").unlink(missing_ok=True)
        server.settle()

        assert server.backend.served == current_version(server.root)
        if decided:
            chosen += 1
            assert server.links() == (FIRST, SECOND), f"at step {step}"
    assert chosen > 3


def test_plain_rollback_after_an_interruption_goes_back_one_version(servers):
    """The version live before the publication is next, whichever links moved."""
    half_moved = 0
    for step, server in interruptions(servers, _third_received, "publish"):
        live, previous = server.links()
        half_moved += (live, previous) == (THIRD, FIRST)

        assert server.run("rollback")[0] == 0

        expected = SECOND if live == THIRD else FIRST
        assert current_version(server.root) == expected, f"at step {step}"
    assert half_moved


def test_rollback_beside_an_interrupted_publication_is_not_undone(servers):
    """The next runs publish or withdraw the interrupted version, no more."""
    for left in ("staged", "linked"):
        server = servers(_third_interrupted(left))

        assert server.run("rollback", "--to", FIRST)[0] == 0
        assert server.links() == (FIRST, SECOND) and server.backend.served == FIRST
        assert read_journal(server.root) is None
        if left == "linked":
            assert failure_marker(server.root, THIRD).exists()
            assert list_versions(server.root) == [FIRST, SECOND]
            server.settle()
            assert server.links() == (FIRST, SECOND)


def test_rollback_without_a_switch_says_so_and_the_next_run_notices(servers):
    """The backend is left where it was, and publishing refuses to go on."""
    server = servers(_third_received)

    assert server.run("rollback", "--no-switch")[0] == 0
    assert server.links() == (FIRST, SECOND) and server.backend.served == SECOND
    assert "the switch command was not run" in server.told.read_text()

    assert [server.run("publish")[0] for _ in range(3)] == [5, 4, 4]
    told = server.told.read_text().splitlines()
    assert "not healthy on the live version" in told[-1]
    assert "not healthy" not in told[-2]


def _index_beside(server: Server) -> None:
    """An index that no version directory holds yet."""
    receive(server.root.parent, FIRST, ["A", "B"])
    (server.root.parent / FIRST).rename(server.root.parent / "only")


def _whole(directory: Path) -> bool:
    """Tell whether a directory holds every file of its manifest."""
    if not (directory / "lean_explore.db").is_file():
        return False
    return verify_files(directory, read_manifest(directory)) == []


@pytest.mark.parametrize("how", ENDS)
@pytest.mark.parametrize("copy", [(), ("--copy",)])
def test_adoption_ended_at_any_step_loses_nothing(servers, copy, how):
    """The index is whole in one place, and adopting can be finished."""
    for step, server in _adoptions(servers, copy, how):
        source, adopted = server.root.parent / "only", server.root / "versions" / FIRST
        assert _whole(source) or _whole(adopted), f"at step {step}"
        assert source.exists() or not copy
        status, _ = server.run("adopt", source, "--as", FIRST, *copy)
        if status:
            # The interrupted run had finished; a disk error can be repeated.
            assert read_journal(server.root) is None, f"at step {step}"
        assert server.links() == (FIRST, None) and _whole(adopted)
        assert read_journal(server.root) is None


@pytest.mark.parametrize("how", ENDS)
@pytest.mark.parametrize("copy", [(), ("--copy",)])
def test_version_received_during_an_adoption_does_not_become_the_first(
    servers, copy, how
):
    """Publishing finishes the adoption or waits for it to be repeated."""
    waited = 0
    for step, server in _adoptions(servers, copy, how):
        root, source = server.root, server.root.parent / "only"
        if read_journal(root) is None:
            continue
        receive(root / "incoming", SECOND, ["A", "B"])
        in_place = version_directory(root, FIRST).is_dir()

        server.run("publish")

        if not in_place:
            waited += 1
            assert server.links() == (None, None), f"at step {step}"
            assert "Run adopt again" in server.told.read_text()
            wrong = server.run("adopt", root / "nowhere", "--as", FIRST, *copy)
            assert wrong[0] != 0 and read_journal(root) is not None
            assert server.run("adopt", source, "--as", FIRST, *copy)[0] == 0
        assert server.links() == (FIRST, None), f"at step {step}"
        server.backend.load(FIRST)
        server.settle()
        assert server.links() == (SECOND, FIRST), f"at step {step}"
        assert server.backend.served == SECOND
    assert waited or how == "full"


def _adoptions(servers, copy, how):
    """Interrupt an adoption at each step; its directory differs by server."""
    whole = servers(_index_beside)
    source = whole.root.parent / "only"
    status, steps = whole.run("adopt", source, "--as", FIRST, *copy)
    assert status == 0 and steps > 3
    for step in range(1, steps + 1):
        server = servers(_index_beside)
        arguments = [server.root.parent / "only", "--as", FIRST, *copy]
        server.run("adopt", *arguments, stop_at=step, how=how)
        yield step, server


def test_adoption_beside_an_interrupted_first_publication(servers):
    """What the publication left is cleared, and does not come back."""
    server = servers(_index_beside)
    receive(server.root / "incoming", SECOND, ["A", "B"])
    write_journal(server.root, Publication(SECOND, None, None, "staged"))
    (server.root / "staging" / SECOND).mkdir(parents=True)

    status, _ = server.run("adopt", server.root.parent / "only", "--as", FIRST)

    assert status == 0 and server.links() == (FIRST, None)
    # Which text its vectors were made from is not known.
    manifest = read_manifest(version_directory(server.root, FIRST))
    assert manifest.details["embedding"].text_version == 1
    server.backend.load(FIRST)
    server.settle()
    assert server.links() == (SECOND, FIRST) and server.backend.served == SECOND


def test_run_killed_every_time_is_given_up_on_and_reported_once(servers):
    """A run that leaves no result is still counted."""
    server = servers(_third_received)
    for _ in range(3):
        assert server.run("publish", stop_at=9)[0] == -9
        assert read_journal(server.root).step != "linked"

    assert server.run("publish")[0] == 5
    assert "not published in 3 attempts" in server.told.read_text()
    assert server.run("publish")[0] == 0
    assert server.links() == (SECOND, FIRST)


def test_link_that_somebody_moved_is_followed(servers):
    """A link set by hand while a publication was interrupted is respected."""
    server = servers(_third_interrupted("linked"))
    set_links(server.root, FIRST, SECOND)

    server.settle()

    assert current_version(server.root) == FIRST == server.backend.served
    assert failure_marker(server.root, THIRD).exists()
