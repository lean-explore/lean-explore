"""A stand-in backend: an HTTP server that keeps the version it loaded.

Like the real one it does not follow the ``current`` link by itself. It serves
the version that the switch command made it load, and it cannot serve a
version whose directory is gone, which it records.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from lean_explore.extract.daily.versions import (
    read_manifest,
    verify_files,
    version_directory,
)

SWITCH = """
basename "$(readlink "$1/current")" > "$1.loading" && mv "$1.loading" "$1.served"
echo "$LEAN_EXPLORE_INDEX_VERSION" >> "$1.switches"
"""
"""Loads the version ``current`` names, as a restart of the backend does."""


class Backend:
    """The backend of one index root, answering on a local port.

    Attributes:
        broken: Versions that it loads without a search engine.
        down: Whether it answers 503.
        answers: Served versions to answer next, before the one loaded.
    """

    _running: dict[Path, "Backend"] = {}

    def __init__(self, root: Path):
        """Serve what the root's switch command loads; nothing at first."""
        self.root = root
        self.broken: set[str] = set()
        self.down = False
        self.answers: list[str | None] = []
        self.requests = 0
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                status, body = backend.answer()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *arguments):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/health"

    def __enter__(self) -> "Backend":
        """Start to answer."""
        Backend._running[self.root] = self
        serve = self._server.serve_forever
        threading.Thread(target=serve, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *exception) -> None:
        """Stop answering."""
        del Backend._running[self.root]
        self._server.shutdown()
        self._server.server_close()

    @classmethod
    def of(cls, settings) -> "Backend":
        """Return the backend of a root."""
        return cls._running[settings.index_root]

    def settings(self) -> dict[str, Any]:
        """Return publish settings that use this backend."""
        return {
            "index_root": self.root,
            "embedding_model": "model-a",
            "switch_command": ["/bin/sh", "-c", SWITCH, "switch", str(self.root)],
            "switch_timeout_seconds": 30,
            "health_url": self.url,
            "health_timeout_seconds": 1,
            "health_confirmations": 3,
            "min_free_gigabytes": 0.0,
        }

    def answer(self) -> tuple[int, bytes]:
        """Answer one request."""
        self.requests += 1
        if self.down:
            return 503, b"starting"
        version = self.answers.pop(0) if self.answers else self.served
        if version in self.broken:
            version = None
        return 200, json.dumps({"index_version": version}).encode()

    @property
    def served(self) -> str | None:
        """The version loaded."""
        loaded = Path(f"{self.root}.served")
        return loaded.read_text().strip() if loaded.exists() else None

    def load(self, version: str) -> None:
        """Load a version, as a restart does."""
        Path(f"{self.root}.served").write_text(version)

    @property
    def switches(self) -> list[str]:
        """The version each run of the switch command was told, in order."""
        log = Path(f"{self.root}.switches")
        return log.read_text().split() if log.exists() else []

    def missing(self) -> list[str]:
        """Say what the served version lacks; empty while it is whole."""
        if self.served is None:
            return []
        directory = version_directory(self.root, self.served)
        if not directory.is_dir():
            return [f"{self.served} is deleted"]
        return verify_files(directory, read_manifest(directory))
