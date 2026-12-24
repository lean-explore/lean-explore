"""Tests that the plugin's manifests for the different apps agree."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PLUGIN = ROOT / "plugins" / "lean-explore"
SERVER_URL = "https://www.leanexplore.com/mcp"

MANIFESTS = [
    PLUGIN / "plugin.json",
    PLUGIN / ".claude-plugin" / "plugin.json",
    PLUGIN / ".codex-plugin" / "plugin.json",
    PLUGIN / ".cursor-plugin" / "plugin.json",
    PLUGIN / ".antigravity-plugin" / "plugin.json",
    ROOT / "gemini-extension.json",
    ROOT / "server.json",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_manifests_describe_the_same_version(path: Path):
    """A release raises the version everywhere."""
    expected, manifest = _read(MANIFESTS[0]), _read(path)

    assert manifest["version"] == expected["version"]
    assert manifest["description"] == expected["description"]
    assert manifest["name"].endswith("lean-explore")
    if logo := manifest.get("logo"):
        assert (PLUGIN / logo).is_file()


def test_every_app_connects_to_the_same_server():
    """Each app spells the address in its own way."""
    name = "lean-explore"
    addresses = [
        _read(PLUGIN / ".mcp.json")["mcpServers"][name]["url"],
        _read(PLUGIN / "mcp.json")["mcpServers"][name]["url"],
        _read(PLUGIN / "mcp_config.json")["mcpServers"][name]["url"],
        _read(ROOT / "gemini-extension.json")["mcpServers"][name]["httpUrl"],
        _read(ROOT / "server.json")["remotes"][0]["url"],
    ]
    assert set(addresses) == {SERVER_URL}


def test_texts_fit_the_directories():
    """The limits of the MCP registry and of the ChatGPT and Codex directory."""
    interface = _read(PLUGIN / ".codex-plugin" / "plugin.json")["interface"]

    assert len(_read(ROOT / "server.json")["description"]) <= 100
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert (PLUGIN / interface["logo"]).is_file()
    assert (PLUGIN / interface["composerIcon"]).is_file()


async def test_the_skill_and_readme_name_only_real_tools():
    """A tool that is renamed or removed is not left behind in the texts."""
    from lean_explore.mcp import tools  # noqa: F401
    from lean_explore.mcp.app import mcp_app

    names = {tool.name for tool in await mcp_app.list_tools()}
    for path in (PLUGIN / "README.md", *PLUGIN.glob("skills/*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        mentioned = set(re.findall(r"`((?:search|get|list)_\w+)`", text))
        assert mentioned and mentioned <= names, path


@pytest.mark.parametrize("name", ["plugin.json", "mcp.json"])
def test_the_shared_format_is_one_that_codex_reads(name: str):
    """Codex 0.179 refuses to install a plugin that declares version 1.1.0."""
    assert "/schemas/1.0.0/" in _read(PLUGIN / name)["$schema"]
