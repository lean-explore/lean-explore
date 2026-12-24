"""Tests for browsing an index by package, folder, and file."""

import pytest

from lean_explore.library import LibraryReader, PathNotFoundError


def _names(entries) -> list[str]:
    return [entry.name for entry in entries]


class TestSearchPackages:
    """Tests for finding packages."""

    def test_lists_the_packages_the_index_holds(self, reader: LibraryReader):
        """Without a query: the catalog's order, then libraries it lacks."""
        found = reader.search_packages()

        assert _names(found.packages) == [
            "Mathlib",
            "Lean core",
            "Riemann Hypothesis",
            "VCVio",
            "Unlisted",
        ]
        assert found.total == 5

    def test_a_package_counts_all_its_libraries(self, reader: LibraryReader):
        """Sizes add up, and libraries the index lacks are not named."""
        core = reader.search_packages("lean core").packages[0]

        assert core.libraries == ["Init", "Std"]
        assert (core.files, core.declarations) == (2, 2)

    def test_limit_does_not_change_the_total(self, reader: LibraryReader):
        """A caller can see that there are more."""
        found = reader.search_packages(limit=1)

        assert _names(found.packages) == ["Mathlib"] and found.total == 5

    @pytest.mark.parametrize("limit", [0, 501])
    def test_limit_is_checked(self, reader: LibraryReader, limit: int):
        """A page must have a sensible size."""
        with pytest.raises(ValueError, match="limit"):
            reader.search_packages(limit=limit)


class TestListFiles:
    """Tests for listing folders."""

    @pytest.mark.parametrize(
        "path",
        [
            "Mathlib/Topology",
            "Mathlib.Topology",
            " /Mathlib/Topology/ ",
            "mathlib/topology",
        ],
    )
    def test_lists_one_level(self, reader: LibraryReader, path: str):
        """A folder shows what is directly in it, however it is written."""
        listing = reader.list_files(path)

        assert listing.path == "Mathlib/Topology"
        assert [(f.name, f.files) for f in listing.folders] == [("Order", 1)]
        assert [(f.name, f.declarations) for f in listing.files] == [("Basic", 3)]
        assert listing.total == 2
        assert listing.next_offset is None and listing.note is None

    def test_a_name_can_be_a_folder_and_a_file(self, reader: LibraryReader):
        """Mathlib/Algebra has a file Group.lean beside a folder Group."""
        listing = reader.list_files("Mathlib/Algebra")
        assert _names(listing.folders) == _names(listing.files) == ["Group"]

        assert _names(reader.list_files("Mathlib/Algebra/Group").files) == ["Basic"]
        contents = reader.get_file_contents("Mathlib/Algebra/Group")
        assert _names(contents.results) == ["Group"]

    @pytest.mark.parametrize("path", ["Lean core", "lean-core", "leanprover/lean4"])
    def test_a_package_lists_its_libraries(self, reader: LibraryReader, path: str):
        """A package without a folder of its own name shows its libraries."""
        listing = reader.list_files(path)

        assert listing.path == ""
        assert _names(listing.folders) == ["Init", "Std"]
        assert "Lean core" in listing.note

    def test_a_library_can_be_a_single_file(self, reader: LibraryReader):
        """The Riemann Hypothesis package has a top-level file Main."""
        listing = reader.list_files("Riemann Hypothesis")

        assert _names(listing.folders) == ["Lib"] and _names(listing.files) == ["Main"]

    def test_a_package_named_as_its_library_mentions_the_others(self, reader):
        """VCVio lists that library, and says which others it has."""
        listing = reader.list_files("VCVio")

        assert listing.path == "VCVio" and _names(listing.files) == ["Oracle"]
        assert listing.note == "VCVio also has: HashSig."

    @pytest.mark.parametrize("path", ["Lean core/Init", "VCVio/HashSig"])
    def test_a_path_may_start_with_a_package(self, reader: LibraryReader, path: str):
        """The name of the package is dropped."""
        assert reader.list_files(path).path == path.split("/")[1]

    def test_pages_run_from_folders_into_files(self, reader: LibraryReader):
        """Following next_offset visits every entry once."""
        first = reader.list_files("Mathlib/Topology", limit=1)
        assert _names(first.folders) == ["Order"] and not first.files
        assert (first.next_offset, first.total) == (1, 2)

        second = reader.list_files("Mathlib/Topology", limit=1, offset=1)
        assert not second.folders and _names(second.files) == ["Basic"]
        assert second.next_offset is None

    @pytest.mark.parametrize(
        ("path", "suggestion"),
        [
            ("Topology/Order", "Mathlib/Topology/Order"),
            ("Mathlib/Topolgy", "Mathlib/Topology"),
            ("Mathlib/Topology/Basics", "Mathlib/Topology/Basic"),
        ],
    )
    def test_a_wrong_path_suggests_close_ones(self, reader, path, suggestion):
        """The error names what the path may have meant."""
        with pytest.raises(PathNotFoundError) as error:
            reader.list_files(path)
        assert suggestion in str(error.value).split("Did you mean: ")[1]

    @pytest.mark.parametrize("path", ["", "/", "zzzzzz"])
    def test_a_path_like_nothing_points_to_the_packages(self, reader, path):
        """Without anything close, the error says where to start."""
        with pytest.raises(PathNotFoundError, match="search_packages"):
            reader.list_files(path)

    def test_a_file_is_not_a_folder(self, reader: LibraryReader):
        """Listing a file says which tool reads it."""
        with pytest.raises(PathNotFoundError, match="get_file_contents"):
            reader.list_files("Mathlib/Topology/Basic.lean")

    def test_offset_is_checked(self, reader: LibraryReader):
        """An offset cannot be negative."""
        with pytest.raises(ValueError, match="offset"):
            reader.list_files("Mathlib", offset=-1)


class TestGetFileContents:
    """Tests for listing the declarations of a file."""

    def test_declarations_come_in_file_order(self, reader: LibraryReader):
        """Each has its id, name, kind, and short description."""
        contents = reader.get_file_contents("Mathlib/Topology/Basic.lean")

        assert contents.path == "Mathlib/Topology/Basic"
        assert contents.module == "Mathlib.Topology.Basic"
        found = [(d.id, d.name, d.kind, d.description) for d in contents.results]
        assert found == [
            (3, "Topo", "class", None),
            (1, "IsOpen", "def", "Open set."),
            (2, "isOpen_univ", "theorem", None),
        ]

    def test_pages(self, reader: LibraryReader):
        """A long file is read in parts."""
        first = reader.get_file_contents("Mathlib.Topology.Basic", limit=2)
        assert _names(first.results) == ["Topo", "IsOpen"]
        assert (first.total, first.next_offset) == (3, 2)

        rest = reader.get_file_contents("Mathlib.Topology.Basic", limit=2, offset=2)
        assert _names(rest.results) == ["isOpen_univ"] and rest.next_offset is None

    @pytest.mark.parametrize("path", ["Mathlib/Topology", "Lean core"])
    def test_a_folder_is_not_a_file(self, reader: LibraryReader, path: str):
        """Reading a folder says which tool lists it."""
        with pytest.raises(PathNotFoundError, match="list_files"):
            reader.get_file_contents(path)


class TestGetByIds:
    """Tests for retrieving several declarations."""

    def test_order_repeats_and_unknown_ids(self, reader: LibraryReader):
        """Results follow the request, once each, without unknown ids."""
        found = reader.get_by_ids([4, 999, 1, 4])

        assert _names(found) == ["Comp", "IsOpen"]
        assert found[0].source_text == "lemma Comp"

    def test_number_is_limited(self, reader: LibraryReader):
        """One request cannot ask for the whole index."""
        with pytest.raises(ValueError, match="at most 50"):
            reader.get_by_ids(list(range(51)))
