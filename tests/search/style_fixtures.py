"""Fixtures that apply to every search style test of a module that imports them."""

import pytest

from tests.search.style_helpers import ENVIRONMENT, tree_files_model


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """No style, path or key settings leak in from the environment."""
    for variable in ENVIRONMENT:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture(autouse=True)
def _tree_model_source(request):
    """Let tree_files_model find the session's model when a test uses it."""
    if "tree_files" in request.fixturenames or request.node.get_closest_marker(
        "needs_tree_files"
    ):
        tree_files_model.source = request.getfixturevalue("tree_files")
