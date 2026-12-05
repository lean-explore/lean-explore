"""End-to-end tests for informalize_declarations.

Each test runs the real pipeline against SQLite database files with a fake
model, and checks what ends up stored in the database.
"""

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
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

    async def _earlier_run(self, directory, rows, model) -> None:
        """Informalize rows into a database that later runs find as a cache."""
        engine = await create_database(directory / "lean_explore.db", rows)
        await informalize_declarations(engine, generator=model)
        await engine.dispose()

    async def test_reuses_descriptions_made_from_the_same_inputs(
        self, tmp_path, previous_runs, model
    ):
        """An earlier description is reused when nothing shown has changed."""
        data_directory, _ = previous_runs
        earlier = FakeTextGenerator()
        await self._earlier_run(
            data_directory / "v1",
            [
                make_declaration("Base", source_text="def Base := 1"),
                make_declaration("Mid", source_text="def Mid := old"),
                make_declaration("Top", dependencies=["Base"]),
            ],
            earlier,
        )
        rows = [
            make_declaration("Base", source_text="def Base := 1"),
            make_declaration("Mid", source_text="def Mid := new"),
            make_declaration("Top", dependencies=["Base"]),
        ]

        stored = await _informalize(tmp_path, rows, model)

        assert model.order == ["Mid"]
        assert all(d.informalization == describe(n) for n, d in stored.items())

    async def test_changed_term_definition_regenerates_its_users(
        self, tmp_path, previous_runs, model
    ):
        """A statement is described again when a definition it quotes changes."""
        data_directory, _ = previous_runs
        await self._earlier_run(
            data_directory / "v1",
            [
                make_declaration("Pred", source_text="def Pred (n : Nat) := n > 0"),
                make_declaration("Uses", dependencies=["Pred"]),
                make_declaration("Other"),
            ],
            FakeTextGenerator(),
        )
        rows = [
            make_declaration("Pred", source_text="def Pred (n : Nat) := n > 1"),
            make_declaration("Uses", dependencies=["Pred"]),
            make_declaration("Other"),
        ]

        await _informalize(tmp_path, rows, model)

        assert model.order == ["Pred", "Uses"]

    async def test_changed_scope_is_not_served_from_the_cache(
        self, tmp_path, previous_runs, model
    ):
        """The same source under a different variable line is described again."""
        data_directory, _ = previous_runs
        source = "theorem Foo : a = a := rfl"
        await self._earlier_run(
            data_directory / "v1",
            [
                make_declaration("Foo", source_text=source),
                make_context("Foo", "variable (a : Nat)\ntheorem Foo : a = a"),
                make_declaration("Bar", source_text=source),
                make_context("Bar", "variable (a : Int)\ntheorem Bar : a = a"),
            ],
            FakeTextGenerator(),
        )
        rows = [
            make_declaration("Foo", source_text=source),
            make_context("Foo", "variable (a : Int)\ntheorem Foo : a = a"),
            make_declaration("Bar", source_text=source),
            make_context("Bar", "variable (a : Int)\ntheorem Bar : a = a"),
        ]

        await _informalize(tmp_path, rows, model)

        assert model.order == ["Foo"]

    async def test_descriptions_without_a_fingerprint_are_not_reused(
        self, tmp_path, previous_runs, model
    ):
        """An earlier version's description has no record of what it was made from."""
        data_directory, cache_directory = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("Base", informalization="Legacy base.")],
        )
        legacy = write_database(
            cache_directory / "lean_explore.db",
            [make_declaration("Base", informalization="Older legacy base.")],
        )
        engine = create_engine(sqlite_url(legacy, async_driver=False))
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE informalization_inputs"))
        engine.dispose()

        stored = await _informalize(tmp_path, [make_declaration("Base")], model)

        assert stored["Base"].informalization == describe("Base")

    async def test_run_database_made_before_the_new_tables(
        self, tmp_path, previous_runs, model
    ):
        """A database without the context and fingerprint tables is informalized."""
        path = write_database(
            tmp_path / "run" / "lean_explore.db",
            [
                make_declaration("Base", informalization="Done."),
                make_declaration("New"),
            ],
        )
        engine = create_engine(sqlite_url(path, async_driver=False))
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE statement_contexts"))
            connection.execute(text("DROP TABLE informalization_inputs"))
        engine.dispose()
        engine = create_async_engine(sqlite_url(path))

        await informalize_declarations(engine, generator=model)

        stored = await load_by_name(engine)
        await engine.dispose()
        assert stored["Base"].informalization == "Done."
        assert stored["New"].informalization == describe("New")

    async def test_stored_docstring_is_shown_when_the_source_lacks_it(
        self, tmp_path, previous_runs, model
    ):
        """A docstring kept apart from the source still reaches the model."""
        rows = [
            make_declaration("Apart", docstring="Inherited words."),
            make_declaration(
                "Inline",
                source_text="/-- Written here. -/\ndef Inline := 0",
                docstring="Written here.",
            ),
        ]

        await _informalize(tmp_path, rows, model, group_size=1)

        assert "/-- Inherited words. -/\ndef Apart := 0" in model.prompts["Apart"]
        assert model.prompts["Inline"].count("Written here.") == 1

    async def test_docstring_that_also_occurs_in_the_code_is_still_shown(
        self, tmp_path, previous_runs, model
    ):
        """Only a doc comment counts as the docstring being present."""
        rows = [
            make_declaration(
                "zero", source_text="def zero : Nat := 0", docstring="zero"
            )
        ]

        await _informalize(tmp_path, rows, model)

        assert "/-- zero -/\ndef zero : Nat := 0" in model.prompts["zero"]

    async def test_doc_comment_inside_a_string_is_not_one(
        self, tmp_path, previous_runs, model
    ):
        """A string that looks like a doc comment does not hide the docstring."""
        source = 'def message : String := "/-- Stored words. -/"'
        rows = [
            make_declaration("message", source_text=source, docstring="Stored words.")
        ]

        await _informalize(tmp_path, rows, model)

        assert f"/-- Stored words. -/\n{source}" in model.prompts["message"]

    async def test_doc_comment_after_an_attribute_with_a_string(
        self, tmp_path, previous_runs, model
    ):
        """A quote in an attribute before the doc comment changes nothing."""
        source = (
            '@[deprecated (since := "2026-01-01")]\n/-- Stored words. -/\ndef x := 0'
        )
        rows = [make_declaration("x", source_text=source, docstring="Stored words.")]

        await _informalize(tmp_path, rows, model)

        assert model.prompts["x"].count("Stored words.") == 1

    @pytest.mark.parametrize(
        ("source", "copies"),
        [
            ("/- Formerly a theorem. -/ /-- Stored words. -/ def x : Nat := 0", 1),
            (
                "@[simp, ext (a := b) [x]] /-- Stored words. -/ def x := 0",
                1,
            ),
            ('initialize x : IO.Ref String ← IO.mkRef "/-- Stored words. -/"', 2),
            ("def x := 0 /-- Stored words. -/ def y := 1", 2),
            ("open Nat in /-- Stored words. -/\ndef x : Nat := 0", 1),
        ],
    )
    async def test_which_doc_comment_is_the_declarations(
        self, tmp_path, previous_runs, model, source, copies
    ):
        """Comments and attributes may come first; code may not."""
        rows = [make_declaration("x", source_text=source, docstring="Stored words.")]

        await _informalize(tmp_path, rows, model)

        assert model.prompts["x"].count("Stored words.") == copies

    async def test_doc_comment_inside_an_interpolated_string(
        self, tmp_path, previous_runs, model
    ):
        """Nested quotes do not expose a doc comment either."""
        source = 'def m : String := s!"{"/-- Stored words. -/"}"'
        rows = [make_declaration("m", source_text=source, docstring="Stored words.")]

        await _informalize(tmp_path, rows, model)

        assert f"/-- Stored words. -/\n{source}" in model.prompts["m"]

    async def test_group_mates_do_not_change_a_fingerprint(
        self, tmp_path, previous_runs, model
    ):
        """A declaration is reused whatever else shares its request."""
        data_directory, _ = previous_runs
        await self._earlier_run(
            data_directory / "v1",
            [
                make_declaration("UserTerm", source_text="def UserTerm := 1"),
                make_declaration("A"),
                make_declaration("B", dependencies=["UserTerm"]),
            ],
            FakeTextGenerator(),
        )
        rows = [
            make_declaration("UserTerm", source_text="def UserTerm := 2"),
            make_declaration("A"),
            make_declaration("B", dependencies=["UserTerm"]),
        ]

        await _informalize(tmp_path, rows, model)

        assert model.order == ["UserTerm", "B"]
        assert "Terms it uses: UserTerm" in model.prompts["B"]

    async def test_embeddings_are_not_loaded(self, tmp_path, previous_runs, model):
        """Neither the run nor the cache scan reads the embedding column."""
        data_directory, _ = previous_runs
        await self._earlier_run(
            data_directory / "v1",
            [make_declaration("Base", embedding=[0.0] * 4)],
            FakeTextGenerator(),
        )
        statements = []

        def record(connection, cursor, statement, *rest):
            statements.append(statement)

        engine = await create_database(
            tmp_path / "run" / "lean_explore.db",
            [make_declaration("Base"), make_declaration("New")],
        )
        event.listen(Engine, "before_cursor_execute", record)
        try:
            await informalize_declarations(engine, generator=model)
        finally:
            event.remove(Engine, "before_cursor_execute", record)
            await engine.dispose()

        selects = [s for s in statements if s.lstrip().upper().startswith("SELECT")]
        assert selects
        assert not any("informalization_embedding" in s for s in selects)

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
        await self._earlier_run(
            data_directory / "v1",
            [make_declaration("Base"), make_declaration("Other")],
            FakeTextGenerator(),
        )

        stored = await _informalize(
            tmp_path,
            [make_declaration("Base"), make_declaration("Other")],
            commit_batch_size=1,
        )

        assert stored["Base"].informalization == describe("Base")
        assert stored["Other"].informalization == describe("Other")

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
