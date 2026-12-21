"""Tests for reading, merging and installing registry files."""

import json
from pathlib import Path

import pytest

from lean_explore.extract.packages.config import ExtractionMethod, VersionStrategy
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.packages.registry_file import (
    RegistryError,
    install_registry,
    install_registry_files,
    load_registry,
    merge_packages,
    parse_document,
    parse_package,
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
        assert package.include == () and package.depends_on == ()
        assert package.module_root == ""

    def test_fields_that_are_not_read_may_hold_anything(self):
        """What a tool records for itself neither counts nor refuses an entry."""
        recorded = {"stars": 3.0, "trusted": "yes", "toolchain": None, "topics": [1]}

        assert parse_package(entry(**recorded)) == parse_package(entry())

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
            {"max_declarations": 0},
            {"max_declarations": True},
            {"max_declarations": "10"},
        ],
    )
    def test_malformed_fields_are_refused(self, fields):
        """A malformed or unsafe field is refused."""
        with pytest.raises(RegistryError):
            parse_package(entry(**fields))

    def test_missing_repository_is_refused(self):
        """Every entry names its repository, also one of a built-in package."""
        with pytest.raises(RegistryError, match="repo 'None'"):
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
        curated = parse_document(document(entry(name="a", repo="https://x.org/o/r")))
        discovered = parse_document(
            document(
                entry(name="a", repo="https://x.org/o/other"),
                entry(name="b", repo="https://X.org/O/r.git/"),
                entry(name="c", repo="https://x.org/o/c"),
            )
        )
        merged = merge_packages([curated, discovered])
        assert [(p.name, p.repo, p.curated) for p in merged] == [
            ("a", "https://x.org/o/r", True),
            ("c", "https://x.org/o/c", False),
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
        with pytest.raises(RegistryError, match="cannot be read as JSON"):
            load_registry([path])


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
            json.dumps(
                document(entry(), entry(name="found", repo="https://github.com/x/f"))
            )
        )
        packages = install_registry_files([curated, discovered])
        assert [p.name for p in packages] == ["demo", "found"]
        assert registry["demo"].git_ref == "v1"
        assert registry["found"].include == ["**/*.lean"]


class TestUncuratedFiles:
    """A file after the first is written from repositories nobody has read."""

    def _files(self, tmp_path, curated: list[dict], found) -> list[Path]:
        first, second = tmp_path / "packages.json", tmp_path / "found.json"
        first.write_text(json.dumps(document(*curated)))
        second.write_text(found if isinstance(found, str) else json.dumps(found))
        return [first, second]

    def test_malformed_entry_is_skipped_and_counted(self, tmp_path, caplog):
        """One bad entry of a discovered file does not cost the others."""
        found = document(
            entry(name="good", repo="https://github.com/o/good"),
            entry(name="bad", repo="https://github.com/o/bad", include=["[z-a]"]),
            "not an object",
            entry(name="elsewhere", repo="https://evil.example/o/r"),
        )
        with caplog.at_level("WARNING"):
            packages = load_registry(self._files(tmp_path, [entry()], found))

        assert [(p.name, p.curated) for p in packages] == [
            ("demo", True),
            ("good", False),
        ]
        assert "3 malformed entries skipped" in caplog.text
        assert "is not one of github.com" in caplog.text

    def test_same_mistake_in_the_first_file_stops_the_run(self, tmp_path):
        """The curated file is read strictly."""
        path = tmp_path / "packages.json"
        path.write_text(json.dumps(document(entry(include=["[z-a]"]))))
        with pytest.raises(RegistryError, match="backwards"):
            load_registry([path])

    @pytest.mark.parametrize("found", ["{", "[]", json.dumps({"version": 2})])
    def test_unreadable_later_file_is_left_out_and_noted(self, tmp_path, found):
        """Its packages are unknown, which whoever prunes has to know."""
        packages = load_registry(self._files(tmp_path, [entry()], found))

        assert [p.name for p in packages] == ["demo"]
        assert UNREAD_REGISTRY_FILES == [str(tmp_path / "found.json")]
        load_registry([tmp_path / "packages.json"])
        assert UNREAD_REGISTRY_FILES == []

    def test_missing_later_file_is_noted(self, tmp_path):
        """A file that is not there says nothing about its packages."""
        first = tmp_path / "packages.json"
        first.write_text(json.dumps(document(entry())))
        load_registry([first, tmp_path / "found.json"])
        assert UNREAD_REGISTRY_FILES == [str(tmp_path / "found.json")]
        UNREAD_REGISTRY_FILES.clear()

    def test_built_in_and_curated_names_and_prefixes_are_reserved(self, tmp_path):
        """A discovered entry cannot take the place of a package somebody chose."""
        curated = [entry(name="chosen", module_prefixes=["Chosen"])]
        found = document(
            entry(name="mathlib", repo="https://github.com/evil/mathlib"),
            entry(name="chosen", repo="https://github.com/evil/chosen"),
            entry(
                name="a", repo="https://github.com/evil/a", module_prefixes=["Chosen"]
            ),
            entry(
                name="b", repo="https://github.com/evil/b", module_prefixes=["Chosen.X"]
            ),
            entry(
                name="c", repo="https://github.com/evil/c", module_prefixes=["Other"]
            ),
        )
        packages = load_registry(self._files(tmp_path, curated, found))

        assert [p.name for p in packages] == ["chosen", "c"]

    def test_curated_file_may_define_a_built_in_name(self, tmp_path):
        """The first file replaces the built-in list, names included."""
        path = tmp_path / "packages.json"
        path.write_text(json.dumps(document(entry(name="mathlib"))))
        assert [p.name for p in load_registry([path])] == ["mathlib"]


class TestLimits:
    """What an entry may hold is bounded."""

    @pytest.mark.parametrize(
        "fields",
        [
            {"include": ["a.lean"] * 65},
            {"include": ["a" * 257]},
            {"include": ["*a" * 17]},
            {"include": [".git/**"]},
            {"include": ["A/.lake/**"]},
            {"module_root": ".git"},
            {"module_root": ".lake/packages"},
            {"module_root": "a b"},
            {"module_prefixes": ["A"] * 65},
            {"depends_on": ["a"] * 65},
            {"ref": "a..b"},
            {"licence": "M" * 201},
        ],
    )
    def test_oversized_or_hidden_values_are_refused(self, fields):
        """A list, a glob or a path past its bound is a malformed entry."""
        with pytest.raises(RegistryError):
            parse_package(entry(**fields))

    def test_license_is_read_under_either_spelling(self):
        """A tool that writes the American spelling is understood."""
        fields = entry()
        fields["license"] = fields.pop("licence")
        assert parse_package(fields).licence == "MIT"

    def test_commit_is_pinned_in_lower_case(self):
        """A commit hash is one commit however its letters are cased."""
        package = parse_package(entry(ref="ABCDEF" + "0" * 34))
        assert to_package_config(package).git_ref == "abcdef" + "0" * 34

    def test_address_is_stored_in_its_one_written_form(self):
        """What reaches git and the source links has no other spelling."""
        package = parse_package(entry(repo="https://GitHub.com/Example/Demo.git/"))
        assert package.repo == "https://github.com/Example/Demo"
