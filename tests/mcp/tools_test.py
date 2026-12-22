"""Tests for the MCP tools, exercised through a real in-memory MCP session."""

import pytest

from tests.mcp.conftest import FakeBackend, connect, make_result

FIELD_TOOLS = {
    "get_source_code": "source_text",
    "get_source_link": "source_link",
    "get_docstring": "docstring",
    "get_description": "informalization",
    "get_module": "module",
    "get_dependencies": "dependencies",
}


class TestToolRegistration:
    """Tests for the tool list that clients discover."""

    async def test_all_tools_are_registered(self, backend: FakeBackend):
        """Clients see one search tool and all per-field tools."""
        async with connect(backend) as client:
            tools = (await client.list_tools()).tools

            assert {tool.name for tool in tools} == {
                "search_summary",
                *FIELD_TOOLS,
            }

    async def test_all_tools_are_annotated_as_read_only(self, backend: FakeBackend):
        """Expose accurate safety hints required by plugin directories."""
        async with connect(backend) as client:
            for tool in (await client.list_tools()).tools:
                assert tool.title
                assert tool.annotations is not None
                assert tool.annotations.readOnlyHint is True
                assert tool.annotations.destructiveHint is False
                assert tool.annotations.idempotentHint is True
                assert tool.annotations.openWorldHint is False

    async def test_search_summary_parameters(self, backend: FakeBackend):
        """Clients choose what to search for, not how the server ranks it."""
        async with connect(backend) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

            assert set(tools["search_summary"].inputSchema["properties"]) == {
                "query",
                "limit",
                "packages",
                "include_weak_matches",
            }

    async def test_tools_publish_output_schemas(self, backend: FakeBackend):
        """Every tool returns structured content described by a schema."""
        async with connect(backend) as client:
            for tool in (await client.list_tools()).tools:
                assert tool.outputSchema is not None, tool.name


class TestSearchSummaryTool:
    """Tests for the recommended search_summary tool."""

    async def test_forwards_default_arguments(self, backend: FakeBackend):
        """Omitted arguments use the documented defaults."""
        async with connect(backend) as client:
            await client.call_tool("search_summary", {"query": "prime"})

            assert backend.search_calls == [
                {"query": "prime", "limit": 10, "packages": None}
            ]

    async def test_forwards_explicit_arguments(self, backend: FakeBackend):
        """An explicit limit and packages reach the backend unchanged."""
        async with connect(backend) as client:
            await client.call_tool(
                "search_summary",
                {"query": "q", "limit": 3, "packages": ["Mathlib"]},
            )

            assert backend.search_calls == [
                {"query": "q", "limit": 3, "packages": ["Mathlib"]}
            ]

    async def test_returns_slim_results(self, backend: FakeBackend):
        """Results carry only id, name, and the bold description."""
        async with connect(backend) as client:
            result = await client.call_tool("search_summary", {"query": "q"})

            assert not result.isError
            assert result.structuredContent == {
                "query": "q",
                "count": 2,
                "omitted_weak_matches": None,
                "note": None,
                "processing_time_ms": 7,
                "feedback_token": None,
                "results": [
                    {"id": 1, "name": "Test.decl1", "description": "Test Title."},
                    {"id": 2, "name": "Test.decl2"},
                ],
            }


class TestWeakMatches:
    """Tests for leaving out results the decision model rated irrelevant."""

    @staticmethod
    async def _search(scores: list[float | None], **arguments: object) -> dict:
        """Search a backend whose results have these relevance scores."""
        backend = FakeBackend(
            [make_result(i, relevance=s) for i, s in enumerate(scores, start=1)]
        )
        async with connect(backend) as client:
            result = await client.call_tool(
                "search_summary", {"query": "q"} | arguments
            )
            assert not result.isError
            return result.structuredContent

    async def test_weak_matches_are_left_out_and_counted(self):
        """Only results at or above the cutoff follow the first three."""
        found = await self._search([0.9, 0.3, 0.05, 0.12, 0.11, 0.02])

        assert [r["id"] for r in found["results"]] == [1, 2, 3, 4]
        assert found["count"] == 4 and found["omitted_weak_matches"] == 2
        assert found["note"] is None
        assert "relevance" not in found["results"][0]

    async def test_weak_matches_can_be_requested(self):
        """An agent can ask for the whole list."""
        found = await self._search([0.9, 0.1, 0.1, 0.1], include_weak_matches=True)

        assert found["count"] == 4 and found["omitted_weak_matches"] is None

    async def test_no_confident_match_is_said(self):
        """A search with only poor results says so and still shows the closest."""
        found = await self._search([0.39, 0.1, 0.1, 0.1])

        assert found["count"] == 3
        assert found["note"].startswith("No confident match")

    async def test_results_without_scores_are_all_kept(self):
        """A failed decision model, or a style without one, hides nothing."""
        found = await self._search([None] * 6)

        assert found["count"] == 6
        assert found["omitted_weak_matches"] is None and found["note"] is None

    async def test_setting_changes_the_cutoff(self, monkeypatch):
        """The cutoff is read from the environment."""
        monkeypatch.setenv("LEAN_EXPLORE_MCP_MIN_RELEVANCE", "0.5")
        assert (await self._search([0.9, 0.8, 0.7, 0.6, 0.4]))["count"] == 4


class TestFieldTools:
    """Tests for the per-field retrieval tools."""

    @pytest.mark.parametrize(("tool_name", "field"), FIELD_TOOLS.items())
    async def test_returns_id_name_and_field(
        self, backend: FakeBackend, tool_name: str, field: str
    ):
        """Each tool returns the declaration id, name, and its one field."""
        async with connect(backend) as client:
            result = await client.call_tool(tool_name, {"declaration_id": 1})

            assert not result.isError
            content = result.structuredContent["result"]
            assert set(content) == {"id", "name", field}
            assert content["id"] == 1
            assert content["name"] == "Test.decl1"

    async def test_null_field_is_returned_as_null(self, backend: FakeBackend):
        """A missing docstring is reported explicitly rather than omitted."""
        async with connect(backend) as client:
            result = await client.call_tool("get_docstring", {"declaration_id": 2})

            assert result.structuredContent == {
                "result": {"id": 2, "name": "Test.decl2", "docstring": None}
            }

    @pytest.mark.parametrize("tool_name", FIELD_TOOLS)
    async def test_unknown_id_returns_null(self, backend: FakeBackend, tool_name):
        """An id that does not exist yields a null result, not an error."""
        async with connect(backend) as client:
            result = await client.call_tool(tool_name, {"declaration_id": 999})

            assert not result.isError
            assert result.structuredContent == {"result": None}


class TestBackendFailures:
    """Tests for errors raised by the backend."""

    async def test_backend_error_is_reported_as_tool_error(self, backend: FakeBackend):
        """Backend exceptions become MCP tool errors instead of crashing."""
        async with connect(backend) as client:

            async def failing_search(**_: object):
                raise RuntimeError("index unavailable")

            backend.search = failing_search
            result = await client.call_tool("search_summary", {"query": "q"})

            assert result.isError
            assert "index unavailable" in result.content[0].text


async def test_hosted_feedback_token_survives_tool_serialization(backend, monkeypatch):
    """Search summaries preserve an optional hosted feedback capability."""
    original = backend.search

    async def search(**kwargs):
        response = await original(**kwargs)
        response.feedback_token = "a" * 43
        return response

    monkeypatch.setattr(backend, "search", search)
    async with connect(backend) as client:
        result = await client.call_tool("search_summary", {"query": "prime"})
        assert not result.isError
        assert result.structuredContent["feedback_token"] == "a" * 43
