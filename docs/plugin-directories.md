# Plugin directories

What the listings of LeanExplore in the plugin directories say, and how each is
updated. The plugin itself is in [`plugins/lean-explore`](../plugins/lean-explore).

| Directory | What it takes | Where |
|---|---|---|
| Claude | The server's address, and separately the plugin's folder | claude.ai/directory/manage |
| ChatGPT and Codex | A ZIP of `plugins/lean-explore` | platform.openai.com/plugins |
| Cursor and Grok Build | This repository | cursor.com/marketplace/publish |
| Gemini CLI | The GitHub topic `gemini-cli-extension` and a tagged release | Found automatically |
| MCP registry | `server.json` | `mcp-publisher publish` |

To build the ZIP for ChatGPT and Codex, without the files of the other apps:

```sh
cd plugins/lean-explore
zip -r ../../lean-explore-openai.zip plugin.json mcp.json .mcp.json \
  .codex-plugin assets skills README.md
```

Each upload needs a new `version`. The recording that shows the test cases is
not in the ZIP: its address goes into **Review details** on the website.

## Listing

- **Name:** LeanExplore
- **One line:** Search and browse Lean 4 theorems and definitions in Mathlib and
  other packages.
- **Description:** Find theorems and definitions in Mathlib, Lean core, and other
  Lean 4 packages, by what they say or by name. Browse packages, folders, and
  files, and read the source, documentation, and plain-English description of
  any declaration. No account or API key is needed.
- **Server:** `https://www.leanexplore.com/mcp`, Streamable HTTP, no
  authentication, read-only
- **Documentation:** https://www.leanexplore.com/docs/mcp
- **Privacy policy:** https://www.leanexplore.com/privacy-policy
- **Terms:** https://www.leanexplore.com/terms-of-service
- **Support:** support@leanexplore.com
- **Icon:** `plugins/lean-explore/assets/icon.png`

## Test cases

The ChatGPT and Codex directory asks for five requests that should use the
plugin and three that should not. It reads them from
`plugins/lean-explore/.codex-plugin/plugin.json`, so change them there as well.

| Request | Tools | Expected |
|---|---|---|
| Find a Mathlib theorem saying that a continuous function on a compact set attains its maximum, and show its source. | `search`, `get_source_code` | Names `IsCompact.exists_isMaxOn` and shows its statement. |
| Which Lean packages cover cryptography? | `search_packages` | Names VCVio and ArkLib. |
| What does the file Mathlib/Topology/Order/Compact contain? | `get_file_contents` | Lists its declarations, such as `CompactIccSpace`. |
| Show me the folders directly inside Mathlib/Topology. | `list_files` | Lists folders such as Algebra, Category, and Order. |
| What does the Lean theorem IsCompact.exists_isMaxOn depend on? | `search`, `get_dependencies` | Lists names such as `IsCompact` and `ContinuousOn`. |

| Request | Why the plugin should not act |
|---|---|
| What is the weather in Paris tomorrow? | It has nothing to do with Lean. |
| Open a pull request that adds my lemma to Mathlib. | The tools only read; the assistant should say that the plugin cannot change Lean packages. |
| Explain lean manufacturing to me. | "Lean" here is not the programming language. |
