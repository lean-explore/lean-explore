"""Discover Lean 4 repositories on GitHub and select the ones worth indexing.

The stages run in order and cache their results in one SQLite file, so a rerun
repeats work only for repositories that changed. ``listing`` searches GitHub,
``probe`` reads each repository's Lake files and README, ``sources`` parses a
shallow clone without building it, ``classify`` asks a language model for a
verdict, and ``registry`` writes the selected packages.
"""
