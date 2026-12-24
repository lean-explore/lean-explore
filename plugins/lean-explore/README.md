# LeanExplore plugin

Search Lean 4 declarations from Claude Code or Codex through LeanExplore's
hosted public MCP server. There is no sign-in, browser authorization, or API
key to create, copy, or store, and the plugin does not download the local
search index.

The MCP endpoint is `https://www.leanexplore.com/mcp`.

Agents use `search` to find declarations, then retrieve only the fields they
need. Results that probably do not fit the query are left out. To see what
exists around a subject, they can browse instead: `search_packages` finds
packages, `list_files` lists a package or folder, and `get_file_contents`
lists the declarations of a file.

All tools are read-only. They search or retrieve records from LeanExplore's
indexed corpus and cannot modify Lean packages or external systems.

The hosted endpoint allows 30 POST requests per client IP in any 60-second
window. MCP initialization and tool-discovery requests count toward the same
limit, and clients sharing a public IP share the budget. Limited requests
receive HTTP 429 with a `Retry-After` header.

The Codex marketplace schema requires an authentication timing policy, so the
marketplace entry uses `ON_INSTALL`. This is lifecycle metadata only: the
plugin declares no credentials, and the server sends no authentication
challenge.
