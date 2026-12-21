"""Tests for checking a repository address and writing it one way."""

import pytest

from lean_explore.extract.packages.repository_url import (
    RepositoryAddressError,
    canonical_repository,
)


@pytest.mark.parametrize(
    "address",
    [
        "https://github.com/owner/repo",
        "https://GitHub.com/owner/repo/",
        "https://github.com/owner/repo.git",
        "HTTPS://github.com/owner/repo.git/",
    ],
)
def test_spellings_of_one_repository_have_one_written_form(address):
    """Case of the host, a trailing slash and ``.git`` do not tell two apart."""
    assert canonical_repository(address) == "https://github.com/owner/repo"


@pytest.mark.parametrize(
    "address",
    [
        "https://user:token@github.com/o/r",
        "https://x@github.com/o/r",
        "https://github.com:443/o/r",
        "https://github.com/o/r?x=1",
        "https://github.com/o/r#frag",
        "https://github.com//o/r",
        "https://github.com/o/r/.",
        "https://github.com/o/..",
        "https://github.com/o/r/blob/x",
        "https://github.com/o",
        "https://localhost/o/r",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/o/r",
        "https://-oProxyCommand=x/o/r",
        "https://github.com/o/r\u00a0",
        "https://github.com/o/r x",
        "http://github.com/o/r",
        "ssh://git@github.com/o/r",
        "ext::sh -c id",
        "file:///etc",
        "--upload-pack=x",
        "",
        "https://github.com/o/" + "r" * 300,
        None,
        7,
    ],
)
def test_any_other_shape_is_refused(address):
    """An address is ``https://<host>/<owner>/<repository>`` and nothing more."""
    with pytest.raises(RepositoryAddressError):
        canonical_repository(address)


def test_host_must_be_on_the_list_when_there_is_one():
    """A package that nobody curated is fetched from the hosts named."""
    allowed = ("github.com",)
    assert canonical_repository("https://github.com/o/r", allowed_hosts=allowed)
    with pytest.raises(RepositoryAddressError, match="is not one of github.com"):
        canonical_repository("https://www.github.com/o/r", allowed_hosts=allowed)
    assert canonical_repository("https://git.example.org/o/r", allowed_hosts=None)


def test_file_address_needs_permission_and_a_plain_path():
    """A directory of this machine is read only when the caller allows it."""
    assert (
        canonical_repository("file:///srv/mirror/demo/", allow_file_urls=True)
        == "file:///srv/mirror/demo"
    )
    for address in ("file:///srv/../etc", "file://elsewhere/srv/x", "file:///a//b"):
        with pytest.raises(RepositoryAddressError):
            canonical_repository(address, allow_file_urls=True)
