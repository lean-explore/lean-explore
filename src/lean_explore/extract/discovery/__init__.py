"""Discover Lean 4 repositories on GitHub and select the ones worth indexing.

The stages run in order and cache their results in one SQLite file, so a rerun
repeats work only for repositories that changed. ``github`` searches GitHub and
reads each repository's Lake files and README, ``sources`` fetches the Lean
files of the head commit and parses them without building anything,
``selection`` filters the repositories, ``classify`` asks a language model for
a verdict on that commit, and ``report`` applies the cost limits and writes the
selected packages. ``storage`` holds the cache and the record of failures.

Repositories are untrusted. Git runs only through ``sources.git_runner``, the parser
runs in a child process, and text from a repository is cleaned by ``sanitise``
before it reaches a prompt or the registry.
"""

from lean_explore.extract.discovery.classify import build_prompts, classify_prompts
from lean_explore.extract.discovery.github import list_repositories, probe_repositories
from lean_explore.extract.discovery.report import write_report
from lean_explore.extract.discovery.selection import evaluate
from lean_explore.extract.discovery.settings import DiscoverySettings, load_settings
from lean_explore.extract.discovery.sources import run_sources
from lean_explore.extract.discovery.storage import DiscoveryStore

__all__ = [
    "DiscoverySettings",
    "DiscoveryStore",
    "build_prompts",
    "classify_prompts",
    "evaluate",
    "list_repositories",
    "load_settings",
    "probe_repositories",
    "run_sources",
    "write_report",
]
