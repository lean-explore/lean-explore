"""Tests for reading, merging and installing registry files."""

import json
from pathlib import Path

import pytest

from lean_explore.extract.packages.config import ExtractionMethod, VersionStrategy
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_file import (
    RegistryError,
    install_registry,
    install_registry_files,
    load_registry,
    merge_packages,
    parse_document,
    parse_package,
    registry_digest,
    to_package_config,
)

CURATED = Path(__file__).parents[3] / "registry" / "packages.json"


def entry(**fields) -> dict:
    """Return a valid registry entry with some fields replaced."""
    return {
        "name": "demo",
        "repo": "https://github.com/example/demo",
        "ref": "HEAD",
        "licence": "MIT",
        **fields,
    }


def document(*entries: dict) -> dict:
    """Wrap entries in a registry document."""
    return {"version": 1, "packages": list(entries)}


class TestParsing:
    """Validation of single entries and documents."""

    def test_minimal_entry_gets_defaults(self):
        """Optional fields default to a package without filters."""
        package = parse_package(entry())
        assert package.trusted is False
        assert package.include == () and package.depends_on == ()
        assert package.module_root == ""

    def test_unknown_fields_are_kept(self):
        """Fields the registry does not know are kept aside."""
        package = parse_package(entry(description="Graph theory", topics=["graphs"]))
        assert package.extra == {"description": "Graph theory", "topics": ["graphs"]}

    @pytest.mark.parametrize(
        "fields",
        [
            {"name": "Has Space"},
            {"name": "../escape"},
            {"repo": "git@github.com:example/demo.git"},
            {"repo": "ext::sh -c touch% /tmp/x"},
            {"repo": "http://github.com/example/demo"},
            {"repo": "--upload-pack=touch"},
            {"repo": "https://github.com/example/demo --upload-pack=x"},
            {"repo": "file:///srv/mirror/demo"},
            {"ref": "--upload-pack=touch"},
            {"ref": "-b"},
            {"ref": "main branch"},
            {"ref": ""},
            {"licence": " "},
            {"trusted": "yes"},
            {"include": ["../outside/**"]},
            {"include": ["/etc/**"]},
            {"include": ["Demo/[z-a].lean"]},
            {"include": [""]},
            {"module_root": "/etc"},
            {"module_root": "a/../../b"},
            {"module_root": "--work-tree"},
            {"module_prefixes": ["Demo/Sub"]},
            {"module_prefixes": ["Demo."]},
            {"depends_on": ["../mathlib"]},
            {"depends_on": "mathlib"},
            {"stars": True},
        ],
    )
    def test_malformed_fields_are_refused(self, fields):
        """A malformed or unsafe field is refused."""
        with pytest.raises(RegistryError):
            parse_package(entry(**fields))

    def test_missing_repository_is_refused(self):
        """Every entry names its repository, also one of a built-in package."""
        with pytest.raises(RegistryError, match="repo must be"):
            parse_package({"name": "mathlib", "ref": "HEAD", "licence": "MIT"})

    def test_file_repository_needs_permission(self):
        """A local repository is read only when the caller allows it."""
        local = entry(repo="file:///srv/mirror/demo")
        with pytest.raises(RegistryError, match="https://"):
            parse_document(document(local))
        packages = parse_document(document(local), allow_file_urls=True)
        assert packages[0].repo == "file:///srv/mirror/demo"

    def test_document_reports_every_bad_entry(self):
        """Every malformed entry of a document is reported at once."""
        bad = document(entry(name="Bad One"), entry(name="ok"), entry(ref=""))
        with pytest.raises(RegistryError) as raised:
            parse_document(bad)
        assert "Bad One" in str(raised.value) and "ref must be" in str(raised.value)

    @pytest.mark.parametrize(
        "bad", [{"version": 2, "packages": []}, [], {"version": 1}]
    )
    def test_document_needs_known_shape_and_version(self, bad):
        """A document of another shape or format version is refused."""
        with pytest.raises(RegistryError):
            parse_document(bad)

    def test_entry_must_be_an_object(self):
        """A package that is not an object is refused."""
        with pytest.raises(RegistryError, match="must be an object"):
            parse_document(document("mathlib"))


class TestMerging:
    """Merging a curated registry with a discovered one."""

    def test_first_name_and_repository_win(self):
        """An earlier registry wins on both name and repository."""
        curated = parse_document(document(entry(name="a", repo="https://x.org/r")))
        discovered = parse_document(
            document(
                entry(name="a", repo="https://x.org/other"),
                entry(name="b", repo="https://X.org/r.git"),
                entry(name="c", repo="https://x.org/c"),
            )
        )
        merged = merge_packages([curated, discovered])
        assert [(p.name, p.repo) for p in merged] == [
            ("a", "https://x.org/r"),
            ("c", "https://x.org/c"),
        ]

    def test_unusable_licences_are_left_out(self):
        """A package without a usable licence is left out."""
        packages = parse_document(document(entry(licence="NOASSERTION")))
        assert merge_packages([packages]) == []

    def test_missing_discovery_file_is_skipped(self, tmp_path):
        """A missing registry file after the first is skipped."""
        curated = tmp_path / "packages.json"
        curated.write_text(json.dumps(document(entry())))
        packages = load_registry([curated, tmp_path / "discovered.json"])
        assert [p.name for p in packages] == ["demo"]

    def test_missing_first_file_fails(self, tmp_path):
        """A missing first registry file fails the run."""
        with pytest.raises(FileNotFoundError):
            load_registry([tmp_path / "packages.json"])

    def test_file_that_is_not_json_is_refused(self, tmp_path):
        """A file that cannot be decoded is a malformed registry."""
        path = tmp_path / "packages.json"
        path.write_text("{")
        with pytest.raises(RegistryError, match="not JSON"):
            load_registry([path])

    def test_digest_follows_the_ref(self):
        """The digest changes with the ref and only then."""
        first = [parse_package(entry())]
        second = [parse_package(entry(ref="v1.0.0"))]
        assert registry_digest(first) != registry_digest(second)
        assert registry_digest(first) == registry_digest([parse_package(entry())])


class TestPackageConfig:
    """Conversion to the extraction pipeline's configuration."""

    def test_curated_registry_is_the_built_in_registry(self):
        """The curated file and the built-in list cannot drift apart."""
        packages = load_registry([CURATED])
        configurations = {p.name: to_package_config(p) for p in packages}
        assert list(configurations) == list(PACKAGE_REGISTRY)
        assert configurations == PACKAGE_REGISTRY

    @pytest.mark.parametrize(
        ("ref", "strategy", "pinned"),
        [
            ("HEAD", VersionStrategy.LATEST, None),
            ("latest-tag", VersionStrategy.TAGGED, None),
            ("release/v2", VersionStrategy.LATEST, "release/v2"),
            ("0" * 40, VersionStrategy.LATEST, "0" * 40),
        ],
    )
    def test_ref_chooses_the_version(self, ref, strategy, pinned):
        """HEAD and latest-tag follow the repository; anything else is pinned."""
        configuration = to_package_config(parse_package(entry(ref=ref)))
        assert configuration.version_strategy is strategy
        assert configuration.git_ref == pinned

    def test_no_entry_makes_a_package_that_is_built(self):
        """A trusted entry is read from its sources like any other."""
        configuration = to_package_config(parse_package(entry(trusted=True)))
        assert configuration.extraction is ExtractionMethod.SOURCE

    def test_package_without_prefixes_indexes_every_file(self):
        """A package without prefixes or globs indexes every Lean file."""
        configuration = to_package_config(parse_package(entry()))
        assert configuration.include == ["**/*.lean"]
        assert configuration.should_include_module("Demo.Basic")
        assert configuration.should_include_module("Main")
        assert not configuration.should_include_module("lakefile")
        assert not configuration.has_module_prefix("Demo.Basic")

    def test_globs_are_matched_from_the_repository_root(self):
        """Globs see the module root as part of the path."""
        package = parse_package(
            entry(module_root="src/", include=["src/Demo/**", "src/Demo.lean"])
        )
        configuration = to_package_config(package)
        assert configuration.source_subdirectory == "src"
        assert configuration.should_include_module("Demo")
        assert configuration.should_include_module("Demo.Graph.Basic")
        assert not configuration.should_include_module("Test.Demo")

    def test_globs_and_prefixes_both_apply(self):
        """With globs and prefixes, a module must match both."""
        configuration = to_package_config(
            parse_package(entry(module_prefixes=["Demo"], include=["**/Core/**"]))
        )
        assert configuration.should_include_module("Demo.Core.Basic")
        assert not configuration.should_include_module("Demo.Extra")
        assert not configuration.should_include_module("Other.Core.Basic")


class TestInstalling:
    """Replacing the package list of the pipeline."""

    def test_install_replaces_the_registry_in_place(self, registry):
        """Installing keeps the dictionary object and replaces its contents."""
        install_registry([parse_package(entry(depends_on=["base"]))])
        assert PACKAGE_REGISTRY is registry
        assert list(registry) == ["demo"]
        assert registry["demo"].depends_on == ["base"]

    def test_empty_registry_is_refused(self, registry):
        """A registry without a usable package replaces nothing."""
        with pytest.raises(RegistryError, match="no package"):
            install_registry([])
        assert "mathlib" in registry

    def test_no_files_keep_the_built_in_list(self, registry):
        """Without registry files the built-in packages stay."""
        built_in = dict(registry)
        assert install_registry_files([]) == []
        assert registry == built_in

    def test_files_are_merged_and_installed(self, registry, tmp_path):
        """The first file wins, and a later file adds its other packages."""
        curated = tmp_path / "packages.json"
        curated.write_text(json.dumps(document(entry(ref="v1"))))
        discovered = tmp_path / "discovered.json"
        discovered.write_text(
            json.dumps(document(entry(), entry(name="found", repo="https://x.org/f")))
        )
        packages = install_registry_files([curated, discovered])
        assert [p.name for p in packages] == ["demo", "found"]
        assert registry["demo"].git_ref == "v1"
        assert registry["found"].include == ["**/*.lean"]
