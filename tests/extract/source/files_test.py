"""Tests for listing the Lean files of a directory without leaving it."""

import os

from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.source.context import (
    context_source_files,
    toolchain_source_directory,
)
from lean_explore.extract.source.files import lean_files
from lean_explore.extract.source.reader import package_files


def _write(root, *paths):
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("def x := 1\n")


def test_files_are_listed_sorted_without_ignored_directories(tmp_path):
    """Git's and Lake's directories are not entered; other files are skipped."""
    _write(tmp_path, "B.lean", "A/C.lean", ".git/G.lean", "A/.lake/L.lean", "A/D.txt")
    (tmp_path / "Folder.lean").mkdir()

    assert lean_files(tmp_path) == [tmp_path / "A" / "C.lean", tmp_path / "B.lean"]
    assert lean_files(tmp_path / "missing") == []


def test_links_out_of_the_checkout_are_not_followed(tmp_path):
    """Neither a linked directory nor a linked file outside is read."""
    outside = tmp_path / "outside"
    checkout = tmp_path / "checkout"
    _write(outside, "Secret/Keys.lean", "One.lean")
    _write(checkout, "Pkg/A.lean", "Pkg/Inner.lean")
    os.symlink(outside, checkout / "Pkg" / "deps")
    os.symlink(outside / "One.lean", checkout / "Pkg" / "One.lean")
    os.symlink(checkout / "Pkg" / "Inner.lean", checkout / "Pkg" / "Alias.lean")
    os.symlink(checkout, checkout / "Pkg" / "loop")

    found = lean_files(checkout, checkout)

    assert [path.relative_to(checkout).as_posix() for path in found] == [
        "Pkg/A.lean",
        "Pkg/Alias.lean",
        "Pkg/Inner.lean",
    ]


def test_walk_does_not_start_from_a_root_that_leads_outside(tmp_path):
    """A module directory that is a link to elsewhere yields nothing."""
    outside = tmp_path / "outside"
    checkout = tmp_path / "checkout"
    _write(outside, "Secret/Keys.lean")
    checkout.mkdir()
    os.symlink(outside, checkout / "src")

    assert lean_files(checkout / "src", checkout) == []
    assert package_files(checkout / "src", lambda module, path: True, checkout) == []
    assert lean_files(checkout / "src") == [checkout / "src" / "Secret" / "Keys.lean"]


def test_context_files_stay_inside_the_dependency_checkout(tmp_path, registry):
    """A dependency whose module directory is a link gives no context."""
    private = tmp_path / "private"
    _write(private, "Secret/Keys.lean")
    lean_root = tmp_path / "lean"
    helper = lean_root / "helper" / "source"
    _write(helper, "Real/Module.lean")
    os.symlink(private, helper / "deps")
    os.symlink(private / "Secret" / "Keys.lean", helper / "Real" / "Keys.lean")
    registry["helper"] = PackageConfig(
        name="helper", git_url="u", module_prefixes=[], source_subdirectory="deps"
    )
    registry["honest"] = PackageConfig(name="honest", git_url="u", module_prefixes=[])
    for name in ("helper", "honest"):
        registry[name + "-user"] = PackageConfig(
            name=name + "-user", git_url="u", module_prefixes=[], depends_on=[name]
        )
    (lean_root / "honest").symlink_to(lean_root / "helper")

    assert context_source_files(lean_root, registry["helper-user"]) == []
    assert context_source_files(lean_root, registry["honest-user"]) == [
        lean_root / "honest" / "source" / "Real" / "Module.lean"
    ]


def test_toolchain_name_cannot_lead_out_of_the_toolchains(tmp_path, monkeypatch):
    """The toolchain file of a checkout only ever names an installed toolchain."""
    elan = tmp_path / "elan"
    (elan / "src" / "lean").mkdir(parents=True)
    (elan / "toolchains" / "leanprover--lean4---v4.0.0" / "src" / "lean").mkdir(
        parents=True
    )
    monkeypatch.setenv("ELAN_HOME", str(elan))
    package = tmp_path / "package"
    package.mkdir()

    for toolchain in ("..", "a b", "../x", "x" * 300):
        (package / "lean-toolchain").write_text(toolchain)
        assert toolchain_source_directory(package) is None
    (package / "lean-toolchain").write_text("leanprover/lean4:v4.0.0\n")
    assert toolchain_source_directory(package) is not None
    (package / "lean-toolchain").unlink()
    os.symlink("/etc/hosts", package / "lean-toolchain")
    assert toolchain_source_directory(package) is None
