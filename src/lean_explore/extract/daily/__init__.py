"""Scheduled build and publication of the search index.

``builder`` runs on the build server: it brings the working database up to date,
describes what changed and sends a new version. ``publisher`` runs on the serving
server: it completes a received version, makes it live and goes back when the
backend does not serve it. Both use ``versions``, which lays out the version
directories and describes their contents. ``__main__`` is the command line.
"""

from lean_explore.extract.daily.builder import BuildOptions, BuildResult, run_build
from lean_explore.extract.daily.publisher import (
    PublishOptions,
    PublishResult,
    adopt,
    run_publish,
)
from lean_explore.extract.daily.settings import (
    BuildSettings,
    PublishSettings,
    load_build_settings,
    load_publish_settings,
)

__all__ = [
    "BuildOptions",
    "BuildResult",
    "BuildSettings",
    "PublishOptions",
    "PublishResult",
    "PublishSettings",
    "adopt",
    "load_build_settings",
    "load_publish_settings",
    "run_build",
    "run_publish",
]
