"""End-to-end tests for informalize_declarations.

Each test runs the real pipeline against SQLite database files with a fake
model, and checks what ends up stored in the database.
"""

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine

from lean_explore.extract.informalize import pipeline
from lean_explore.extract.informalize.pipeline import informalize_declarations
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    describe,
    load_by_name,
    make_context,
    make_declaration,
    sqlite_url,
    write_database,
)


@pytest.fixture
def model() -> FakeTextGenerator:
    """A fake model that describes whatever it is asked for."""
    return FakeTextGenerator()


@pytest.fixture
def no_model(monkeypatch):
    """Fail the test if a model is created."""

    def fail(*arguments):
        raise AssertionError("no model should be created")

    monkeypatch.setattr(pipeline, "create_text_generator", fail)


async def _informalize(tmp_path, rows, generator=None, **kwargs) -> dict:
    """Run informalize_declarations on a fresh database; return stored rows."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", rows)
    await informalize_declarations(engine, generator=generator, **kwargs)
    stored = await load_by_name(engine)
    await engine.dispose()
    return stored


def _chain() -> list:
    return [
        make_declaration("Base"),
        make_declaration("Mid", dependencies=["Base"]),
        make_declaration("Top", dependencies=["Mid", "Base"]),
    ]


class TestInformalizeDeclarations:
    """Tests for the informalization pipeline."""

    async def test_groups_a_module_into_one_request(
        self, tmp_path, previous_runs, model
    ):
        """Declarations of a module are asked for together, in file order."""
        stored = await _informalize(tmp_path, _chain(), model)

        assert model.requests == [("Base", "Mid", "Top")]
        assert {n: d.informalization for n, d in stored.items()} == {
            n: describe(n) for n in ["Top", "Mid", "Base"]
        }

    async def test_group_size_and_modules_split_requests(
        self, tmp_path, previous_runs, model
    ):
        """A request holds at most group_size declarations of one module."""
        rows = [make_declaration(f"A{i}", module="A") for i in range(3)]
        rows.append(make_declaration("B0", module="B"))

        await _informalize(tmp_path, rows, model, group_size=2)

        assert sorted(model.requests) == [("A0", "A1"), ("A2",), ("B0",)]

    async def test_terms_are_defined_from_stored_source(
        self, tmp_path, previous_runs, model
    ):
        """A dependency's Lean source is quoted, not its description."""
        rows = [
            make_declaration("Base", informalization="Existing base."),
            make_declaration("Mid", dependencies=["Base"]),
        ]

        stored = await _informalize(tmp_path, rows, model)

        assert model.order == ["Mid"]
        assert "-- Base\ndef Base := 0" in model.prompts["Mid"]
        assert "Existing base." not in model.prompts["Mid"]
        assert stored["Base"].informalization == "Existing base."

    async def test_statement_context_replaces_the_source(
        self, tmp_path, previous_runs, model
    ):
        """A recorded context and note are what the model is shown."""
        rows = [
            make_declaration("Foo", source_text="theorem Foo : a = a := rfl"),
            make_context("Foo", "variable (a : Nat)\ntheorem Foo : a = a", "Note."),
        ]

        await _informalize(tmp_path, rows, model)

        assert "variable (a : Nat)\ntheorem Foo : a = a\n```" in model.prompts["Foo"]
        assert "Requested declaration: Note." in model.prompts["Foo"]

    async def test_reuses_matching_informalizations_from_previous_runs(
        self, tmp_path, previous_runs, model
    ):
        """Previous results are reused only when name and statement match."""
        data_directory, cache_directory = previous_runs
        write_database(
            data_directory / "v1" / "lean_explore.db",
            [
                make_declaration("Base", informalization="Cached base."),
                make_declaration(
                    "Mid", source_text="def Mid := old", informalization="Stale."
                ),
            ],
        )
        write_database(
            cache_directory / "v0" / "lean_explore.db",
            [make_declaration("Base", informalization="Older cached base.")],
        )

        stored = await _informalize(tmp_path, _chain(), model)

        assert model.order == ["Mid", "Top"]
        assert stored["Base"].informalization == "Cached base."
        assert stored["Mid"].informalization == describe("Mid")

    async def test_changed_scope_is_not_served_from_the_cache(
        self, tmp_path, previous_runs, model
    ):
        """The same source under a different variable line is described again."""
        data_directory, _ = previous_runs
        source = "theorem Foo : a = a := rfl"
        write_database(
            data_directory / "lean_explore.db",
            [
                make_declaration("Foo", source_text=source, informalization="Old."),
                make_context("Foo", "variable (a : Nat)\ntheorem Foo : a = a"),
                make_declaration("Bar", source_text=source, informalization="Kept."),
                make_context("Bar", "variable (a : Int)\ntheorem Bar : a = a"),
            ],
        )
        rows = [
            make_declaration("Foo", source_text=source),
            make_context("Foo", "variable (a : Int)\ntheorem Foo : a = a"),
            make_declaration("Bar", source_text=source),
            make_context("Bar", "variable (a : Int)\ntheorem Bar : a = a"),
        ]

        stored = await _informalize(tmp_path, rows, model)

        assert model.order == ["Foo"]
        assert stored["Foo"].informalization == describe("Foo")
        assert stored["Bar"].informalization == "Kept."

    async def test_database_without_the_context_table(
        self, tmp_path, previous_runs, model
    ):
        """An older database, without statement contexts, is still read."""
        data_directory, _ = previous_runs
        for directory in (data_directory, tmp_path / "run"):
            path = write_database(
                directory / "lean_explore.db",
                [make_declaration("Base", informalization="Cached base.")]
                if directory == data_directory
                else [make_declaration("Base"), make_declaration("New")],
            )
            engine = create_engine(sqlite_url(path, async_driver=False))
            with engine.begin() as connection:
                connection.execute(text("DROP TABLE statement_contexts"))
            engine.dispose()
        engine = create_async_engine(sqlite_url(tmp_path / "run" / "lean_explore.db"))

        await informalize_declarations(engine, generator=model)

        stored = await load_by_name(engine)
        await engine.dispose()
        assert stored["Base"].informalization == "Cached base."
        assert stored["New"].informalization == describe("New")

    async def test_unreadable_previous_database_is_skipped(
        self, tmp_path, previous_runs, model
    ):
        """A corrupt cache database does not stop the run."""
        data_directory, _ = previous_runs
        (data_directory / "lean_explore.db").write_text("not a database")

        stored = await _informalize(tmp_path, [make_declaration("Base")], model)

        assert stored["Base"].informalization == describe("Base")

    async def test_all_cached_creates_no_model(self, tmp_path, previous_runs, no_model):
        """When every declaration is cached no model is created."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("Base", informalization="Cached base.")],
        )

        stored = await _informalize(
            tmp_path, [make_declaration("Base")], commit_batch_size=1
        )

        assert stored["Base"].informalization == "Cached base."

    async def test_nothing_to_do(self, tmp_path, previous_runs, no_model):
        """A fully informalized database is left alone."""
        stored = await _informalize(
            tmp_path, [make_declaration("Base", informalization="Done.")]
        )

        assert stored["Base"].informalization == "Done."

    async def test_limit_caps_declarations_processed(
        self, tmp_path, previous_runs, model
    ):
        """Only `limit` declarations are informalized."""
        declarations = [make_declaration(f"D{i}") for i in range(5)]

        stored = await _informalize(tmp_path, declarations, model, limit=2)

        assert len(model.order) == 2
        assert sum(d.informalization is not None for d in stored.values()) == 2

    async def test_small_commit_batches_store_everything(
        self, tmp_path, previous_runs, model
    ):
        """Results are stored whatever the commit batch size."""
        stored = await _informalize(tmp_path, _chain(), model, commit_batch_size=1)

        assert all(d.informalization == describe(n) for n, d in stored.items())

    async def test_undescribed_declarations_are_left_unset(
        self, tmp_path, previous_runs, model
    ):
        """A declaration the model never describes stays without description."""
        model.empty_for = {"Mid"}

        stored = await _informalize(tmp_path, _chain(), model)

        assert stored["Mid"].informalization is None
        assert stored["Top"].informalization == describe("Top")

    async def test_provider_settings_create_the_model(
        self, tmp_path, previous_runs, model, monkeypatch
    ):
        """Without a given model, provider settings select one."""
        created = []

        def create(provider, model_name, reasoning_effort):
            created.append((provider, model_name, reasoning_effort))
            return model

        monkeypatch.setattr(pipeline, "create_text_generator", create)

        stored = await _informalize(
            tmp_path,
            [make_declaration("Base")],
            provider="codex",
            model="gpt-6.1-terra",
            reasoning_effort="none",
        )

        assert created == [("codex", "gpt-6.1-terra", "none")]
        assert stored["Base"].informalization == describe("Base")

    async def test_provider_that_never_answers_fails_the_run(
        self, tmp_path, previous_runs
    ):
        """A run in which every request fails raises instead of finishing."""

        class FailingGenerator:
            async def generate(self, prompt):
                raise RuntimeError("rate limited")

        with pytest.raises(RuntimeError, match="described none"):
            await _informalize(tmp_path, [make_declaration("Base")], FailingGenerator())
