"""Discover Lean 4 repositories on GitHub and select the ones worth indexing.

The stages run in order and cache their results in one SQLite file, so a rerun
repeats work only for repositories that changed. ``listing`` searches GitHub,
``probe`` reads each repository's Lake files and README, ``sources`` fetches
the Lean files of the head commit and parses them without building anything,
``classify`` asks a language model for a verdict on that commit, and ``report``
writes the selected packages within the cost limits.

Repositories are untrusted. Git runs only through ``git_runner``, the parser
runs in a child process, and text from a repository is cleaned by ``sanitise``
before it reaches a prompt or the registry.
"""
