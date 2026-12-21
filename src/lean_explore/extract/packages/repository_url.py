"""Check the address of a repository and write it one way.

A registry entry's address reaches git, and is copied into the source link
of every declaration read from the repository. It can come from a tool that
read it off a page nobody has looked at, so it is taken apart with
``urllib.parse`` and put together again from the parts that are wanted:
``https://<host>/<owner>/<repository>`` and nothing else. An address with a
user name or a password, a port, a query or a fragment is refused, and so is
a host that is a bare name or an IP address, which would have the machine
that fetches ask a server of its own network.

Two spellings of one repository have one written form, which is what
duplicates are found by.
"""

import re
from collections.abc import Collection
from urllib.parse import urlsplit

MAX_ADDRESS_LENGTH = 300
"""Characters an address may have."""

_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_HOST = re.compile(rf"{_LABEL}(\.{_LABEL})+")
_SEGMENT = re.compile(r"[A-Za-z0-9._-]{1,100}")


class RepositoryAddressError(ValueError):
    """An address is not one a repository may be fetched from."""


def _file_address(path: str, host: str) -> str:
    """Check a ``file://`` address and return it without a trailing slash."""
    stripped = path.rstrip("/")
    segments = stripped.split("/")[1:]
    if host not in ("", "localhost") or not stripped.startswith("/"):
        raise RepositoryAddressError("a file:// address must name an absolute path")
    if not all(segments) or any(segment in (".", "..") for segment in segments):
        raise RepositoryAddressError("a file:// address must be a plain path")
    return "file://" + stripped


def _https_address(host: str, path: str, allowed_hosts: Collection[str] | None) -> str:
    """Check the host and path of an ``https://`` address and rewrite them."""
    host = host.lower()
    if not _HOST.fullmatch(host) or host.rsplit(".", 1)[-1].isdigit():
        raise RepositoryAddressError(f"{host!r} is not a host name")
    if allowed_hosts is not None and host not in allowed_hosts:
        raise RepositoryAddressError(
            f"host {host} is not one of {', '.join(sorted(allowed_hosts))}"
        )
    segments = path.removesuffix("/").removesuffix(".git").split("/")[1:]
    if len(segments) != 2 or not all(
        _SEGMENT.fullmatch(segment) and segment.strip(".") for segment in segments
    ):
        raise RepositoryAddressError("the path must be /<owner>/<repository>")
    return f"https://{host}/{segments[0]}/{segments[1]}"


def canonical_repository(
    address: object,
    allow_file_urls: bool = False,
    allowed_hosts: Collection[str] | None = None,
) -> str:
    """Check a repository address and return its one written form.

    Args:
        address: The address as a registry entry gives it.
        allow_file_urls: Accept ``file://<absolute path>``, a repository of
            the machine that extracts.
        allowed_hosts: The hosts an ``https://`` address may name, lower
            case; None for any host.

    Returns:
        ``https://<host>/<owner>/<repository>``, with the host in lower case
        and without a trailing ``/`` or ``.git``; or ``file://<path>``.

    Raises:
        RepositoryAddressError: If the address has any other shape.
    """
    if not isinstance(address, str) or not 0 < len(address) <= MAX_ADDRESS_LENGTH:
        raise RepositoryAddressError("the address must be a short string")
    if any(not "!" <= character <= "~" for character in address):
        raise RepositoryAddressError("the address has a space or an unusual character")
    try:
        parts = urlsplit(address)
    except ValueError as error:
        raise RepositoryAddressError(str(error)) from error
    if "?" in address or "#" in address or "\\" in address:
        raise RepositoryAddressError("the address has a query or a fragment")
    if parts.scheme == "file" and allow_file_urls:
        return _file_address(parts.path, parts.netloc)
    if parts.scheme != "https":
        raise RepositoryAddressError("the address must begin with https://")
    if "@" in parts.netloc or ":" in parts.netloc:
        raise RepositoryAddressError("the address has a user name, password or port")
    return _https_address(parts.netloc, parts.path, allowed_hosts)
