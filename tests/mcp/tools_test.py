"""Tests for the MCP tools, exercised through a real in-memory MCP session."""

import json

import pytest
from sqlalchemy.exc import OperationalError

from lean_explore.api import ApiClient
from lean_explore.mcp.backend import SummaryBackend
from lean_explore.models import SearchResultSummary, SearchSummaryResponse
from tests.mcp.conftest import FakeBackend, connect, make_result

FIELD_TOOLS = {
    "get_source_code": "source_text",
    "get_source_link": "source_link",
    "get_docstring": "docstring",
    "get_description": "informalization",
    "get_dependencies": "dependencies",
}

BROWSE_TOOLS = ("search_packages", "list_files", "get_file_contents")


class TestToolRegistration:
    """Tests for the tool list that clients discover."""

    async def test_descriptions_do_not_steer_to_other_tools(self, backend: FakeBackend):
        """Plugin directories refuse descriptions that instruct about tools."""
        async with connect(backend) as client:
            tools = (await client.list_tools()).tools

        names = {tool.name for tool in tools} - {"search"}
        for tool in tools:
            text = f"{tool.description} {json.dumps(tool.inputSchema)}"
            assert not [n for n in names - {tool.name} if n in text], tool.name
            assert "use this" not in text.lower(), tool.name
            assert "start here" not in text.lower(), tool.name

    async def test_all_tools_are_registered(self, backend: FakeBackend):
        """Clients see search, the browsing tools, and all per-field tools."""
        async with connect(backend) as client:
            tools = (await client.list_tools()).tools

            assert {tool.name for tool in tools} == {
                "search",
                *BROWSE_TOOLS,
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

    async def test_search_parameters(self, backend: FakeBackend):
        """Clients choose what to search for, not how the server ranks it."""
        async with connect(backend) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

            assert set(tools["search"].inputSchema["properties"]) == {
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


class TestSearchTool:
    """Tests for the search tool."""

    async def test_forwards_default_arguments(self, backend: FakeBackend):
        """Omitted arguments use the documented defaults."""
        async with connect(backend) as client:
            await client.call_tool("search", {"query": "prime"})

            assert backend.search_calls == [
                {"query": "prime", "limit": 10, "packages": None}
            ]

    async def test_forwards_explicit_arguments(self, backend: FakeBackend):
        """An explicit limit and packages reach the backend unchanged."""
        async with connect(backend) as client:
            await client.call_tool(
                "search",
                {"query": "q", "limit": 3, "packages": ["Mathlib"]},
            )

            assert backend.search_calls == [
                {"query": "q", "limit": 3, "packages": ["Mathlib"]}
            ]

    async def test_returns_slim_results(self, backend: FakeBackend):
        """Results carry only id, name, module, and the bold description."""
        async with connect(backend) as client:
            result = await client.call_tool("search", {"query": "q"})

            assert not result.isError
            assert result.structuredContent == {
                "query": "q",
                "count": 2,
                "omitted_weak_matches": None,
                "note": None,
                "feedback_token": None,
                "results": [
                    {
                        "id": 1,
                        "name": "Test.decl1",
                        "module": "Test.Module",
                        "description": "Test Title.",
                    },
                    {"id": 2, "name": "Test.decl2", "module": "Test.Other"},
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
            result = await client.call_tool("search", {"query": "q"} | arguments)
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


class SummarizingBackend(FakeBackend):
    """A backend like the API client, whose server leaves out weak matches."""

    def __init__(self, count: int):
        """Store how many results a search finds."""
        super().__init__([])
        self.count = count
        self.summary_calls: list[dict[str, object]] = []

    async def search_summary(self, **arguments: object) -> SearchSummaryResponse:
        """Record the call and answer as the server would."""
        self.summary_calls.append(arguments)
        results = [
            SearchResultSummary(id=i, name="n", module="M") for i in range(self.count)
        ]
        return SearchSummaryResponse(
            query="q",
            results=results,
            count=self.count,
            omitted_weak_matches=4,
            note="From the server.",
            processing_time_ms=9,
        )


class TestSummarizingBackend:
    """Tests for a backend that summarizes a search itself."""

    def test_the_api_client_is_one(self):
        """The backend of --backend api leaves out weak matches."""
        assert isinstance(ApiClient(), SummaryBackend)

    async def test_the_server_answers(self):
        """The request goes on as it is, and so does the answer."""
        backend = SummarizingBackend(1)
        arguments = {
            "query": "q",
            "limit": 5,
            "packages": ["Lean core"],
            "include_weak_matches": True,
        }
        async with connect(backend) as client:
            result = await client.call_tool("search", arguments)

        found = result.structuredContent
        assert backend.summary_calls == [arguments] and not backend.search_calls
        assert found["count"] == 1 and found["omitted_weak_matches"] == 4
        assert found["note"] == "From the server."
        assert "processing_time_ms" not in json.loads(result.content[0].text)

    async def test_nothing_found_names_the_tool(self):
        """The advice is about the tools here, not the API's endpoints."""
        async with connect(SummarizingBackend(0)) as client:
            result = await client.call_tool("search", {"query": "q", "packages": ["X"]})
        assert "search_packages" in result.structuredContent["note"]


class TestPackageFilter:
    """Tests for the packages argument of the search tool."""

    async def test_package_names_become_their_libraries(self, backend: FakeBackend):
        """The names that search_packages gives work as a filter."""
        async with connect(backend) as client:
            await client.call_tool(
                "search", {"query": "q", "packages": ["Lean core", "Mathlib"]}
            )

        assert backend.search_calls[0]["packages"] == ["Init", "Std", "Lean", "Mathlib"]

    async def test_nothing_in_the_packages_is_explained(self):
        """An empty filtered search says how to check the names."""
        async with connect(FakeBackend([])) as client:
            result = await client.call_tool("search", {"query": "q", "packages": ["X"]})

        assert "search_packages" in result.structuredContent["note"]


class TestBrowseTools:
    """Tests for the tools that browse packages, folders, and files."""

    async def test_search_packages(self, backend: FakeBackend):
        """Packages come with their sizes and without empty fields."""
        async with connect(backend) as client:
            result = await client.call_tool("search_packages", {})

        assert not result.isError
        assert backend.browse_calls == [{"query": None, "limit": 20}]
        assert json.loads(result.content[0].text) == {
            "packages": [
                {"name": "Test", "libraries": ["Test"], "files": 1, "declarations": 2}
            ],
            "total": 1,
        }

    async def test_no_package_is_explained(self, backend: FakeBackend):
        """A query that fits no package says what to do instead."""
        async with connect(backend) as client:
            result = await client.call_tool("search_packages", {"query": "nothing"})

        assert result.structuredContent["packages"] == []
        assert result.structuredContent["note"].startswith("No package matches")

    async def test_list_files(self, backend: FakeBackend):
        """A folder lists its folders and files with their sizes."""
        async with connect(backend) as client:
            result = await client.call_tool("list_files", {"path": "Test"})

        assert backend.browse_calls == [{"path": "Test", "limit": 200, "offset": 0}]
        assert json.loads(result.content[0].text) == {
            "path": "Test",
            "folders": [{"name": "Inner", "files": 3}],
            "files": [{"name": "Module", "declarations": 2}],
            "total": 2,
        }

    async def test_unknown_path_is_a_tool_error_with_suggestions(
        self, backend: FakeBackend
    ):
        """The model reads what the path may have meant."""
        async with connect(backend) as client:
            result = await client.call_tool("list_files", {"path": "Tset"})

        assert result.isError
        assert "Did you mean: Test?" in result.content[0].text

    async def test_get_file_contents(self, backend: FakeBackend):
        """A file lists search-like entries and says where it goes on."""
        async with connect(backend) as client:
            result = await client.call_tool(
                "get_file_contents", {"path": "Test/Module", "limit": 1}
            )

        assert backend.browse_calls == [
            {"path": "Test/Module", "limit": 1, "offset": 0}
        ]
        assert json.loads(result.content[0].text) == {
            "path": "Test/Module",
            "module": "Test.Module",
            "results": [{"id": 1, "name": "Test.decl1", "kind": "theorem"}],
            "total": 2,
            "next_offset": 1,
        }


class TestFieldTools:
    """Tests for the per-field retrieval tools."""

    @pytest.mark.parametrize(("tool_name", "field"), FIELD_TOOLS.items())
    async def test_returns_id_name_and_field_of_each(
        self, backend: FakeBackend, tool_name: str, field: str
    ):
        """Each tool returns the id, name, and its one field, in order."""
        async with connect(backend) as client:
            result = await client.call_tool(tool_name, {"declaration_ids": [2, 1]})

            assert not result.isError
            results = result.structuredContent["results"]
            assert [found["id"] for found in results] == [2, 1]
            assert set(results[0]) == {"id", "name", field}
            assert "not_found" not in json.loads(result.content[0].text)

    async def test_null_field_is_returned_as_null(self, backend: FakeBackend):
        """A missing docstring is reported explicitly rather than omitted."""
        async with connect(backend) as client:
            result = await client.call_tool("get_docstring", {"declaration_ids": [2]})

            assert result.structuredContent["results"] == [
                {"id": 2, "name": "Test.decl2", "docstring": None}
            ]

    async def test_dependencies_are_a_list(self):
        """Dependencies are names, not a JSON string; none is an empty list."""
        backend = FakeBackend([make_result(1), make_result(2, dependencies=None)])
        async with connect(backend) as client:
            result = await client.call_tool(
                "get_dependencies", {"declaration_ids": [1, 2]}
            )

        found = [r["dependencies"] for r in result.structuredContent["results"]]
        assert found == [["Nat.add"], []]

    @pytest.mark.parametrize("tool_name", FIELD_TOOLS)
    async def test_unknown_ids_are_named(self, backend: FakeBackend, tool_name):
        """Ids that do not exist are listed beside the results of the others."""
        async with connect(backend) as client:
            result = await client.call_tool(
                tool_name, {"declaration_ids": [999, 1, 999]}
            )

            assert not result.isError
            assert [r["id"] for r in result.structuredContent["results"]] == [1]
            assert result.structuredContent["not_found"] == [999]

    @pytest.mark.parametrize("ids", [[], list(range(21))])
    async def test_number_of_ids_is_limited(self, backend: FakeBackend, ids):
        """A call names at least one id and at most twenty."""
        async with connect(backend) as client:
            result = await client.call_tool("get_docstring", {"declaration_ids": ids})

            assert result.isError


class TestBackendFailures:
    """Tests for errors raised by the backend."""

    async def test_backend_error_is_reported_as_tool_error(self, backend: FakeBackend):
        """Backend exceptions become MCP tool errors instead of crashing."""
        async with connect(backend) as client:

            async def failing_search(**_: object):
                raise RuntimeError("index unavailable")

            backend.search = failing_search
            result = await client.call_tool("search", {"query": "q"})

            assert result.isError
            assert "index unavailable" in result.content[0].text


@pytest.mark.parametrize(
    ("tool", "method", "arguments"),
    [
        ("search", "search", {"query": "q"}),
        ("search_packages", "search_packages", {}),
        ("list_files", "list_files", {"path": "Test"}),
        ("get_file_contents", "get_file_contents", {"path": "Test"}),
        ("get_docstring", "get_by_ids", {"declaration_ids": [1]}),
    ],
)
async def test_database_errors_do_not_show_the_statement(
    backend: FakeBackend, tool: str, method: str, arguments: dict
):
    """What the index is asked, and with which values, stays on the server."""

    async def fail(*_args, **_options):
        raise OperationalError("SELECT secret", {"id": 1}, Exception("no such table"))

    setattr(backend, method, fail)
    async with connect(backend) as client:
        result = await client.call_tool(tool, arguments)

    assert result.isError
    assert "could not be read" in result.content[0].text
    assert "secret" not in result.content[0].text


async def test_hosted_feedback_token_survives_tool_serialization(backend, monkeypatch):
    """Search summaries preserve an optional hosted feedback capability."""
    original = backend.search

    async def search(**kwargs):
        response = await original(**kwargs)
        response.feedback_token = "a" * 43
        return response

    monkeypatch.setattr(backend, "search", search)
    async with connect(backend) as client:
        result = await client.call_tool("search", {"query": "prime"})
        assert not result.isError
        assert result.structuredContent["feedback_token"] == "a" * 43
