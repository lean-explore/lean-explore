# LeanExplore plugin

Find and read Lean 4 theorems and definitions in Mathlib, Lean core, and other
packages from your AI assistant. The plugin connects to LeanExplore's hosted
MCP server, `https://www.leanexplore.com/mcp`, and adds a skill that teaches
the assistant how to use it. It needs no account, API key, or local search index.

## Install

**Claude Code**

```text
/plugin marketplace add lean-explore/lean-explore
/plugin install lean-explore@lean-explore
/reload-plugins
```

**Codex**

```bash
codex plugin marketplace add https://github.com/lean-explore/lean-explore
codex plugin add lean-explore@lean-explore
```

Start a new session afterward, so that the tools are loaded.

**Gemini CLI**

```bash
gemini extensions install https://github.com/lean-explore/lean-explore
```

**Any other app that supports remote MCP servers**, such as Claude, ChatGPT,
Gemini, Grok, or Cursor: add a custom connector with the address
`https://www.leanexplore.com/mcp` and no authentication.

## What it can do

- `search` finds declarations by what they say or by name. Results that
  probably do not fit are left out.
- `search_packages`, `list_files`, and `get_file_contents` browse the indexed
  packages, their folders, and their files.
- `get_source_code`, `get_source_link`, `get_docstring`, `get_description`, and
  `get_dependencies` return the details of declarations.

All tools are read-only. They read LeanExplore's index and cannot change Lean
packages or other systems.

Try asking:

- "Find a Mathlib theorem saying that a continuous function on a compact set
  attains its maximum, and show me its source."
- "Which Lean packages cover cryptography?"
- "What does `Mathlib.Topology.Order.Compact` contain?"

## Limits and privacy

The hosted server allows 300 requests a minute from one address. Connecting and
listing the tools count too. Past that, it answers with HTTP 429 and a
`Retry-After` header.

See the [Privacy Policy](https://www.leanexplore.com/privacy-policy) and
[Terms of Service](https://www.leanexplore.com/terms-of-service). For help,
[open an issue](https://github.com/lean-explore/lean-explore/issues).

## For maintainers

Each app reads its own manifest: `.claude-plugin/`, `.codex-plugin/`,
`.cursor-plugin/`, `.antigravity-plugin/`, and, for apps that follow the
[Agent Plugins](https://agent-plugins.org) standard, `plugin.json`. The Gemini
CLI extension and the MCP registry entry are `gemini-extension.json` and
`server.json` at the root of the repository. `tests/plugins_test.py` checks
that they agree. Raise the version in all of them for a release.
