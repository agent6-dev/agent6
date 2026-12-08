# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Which hosts agent6 reaches: the host list, and public addresses only."""

from __future__ import annotations

import ipaddress
import pathlib
import socket
import subprocess
import sys

import pytest

from agent6 import net_safety


def _answers(*addresses: str) -> net_safety.Resolver:
    """Return a resolver that answers every lookup with these addresses."""

    def _resolve(_host: str, _port: int) -> list[str]:
        return list(addresses)

    return _resolve


def test_every_public_answer_comes_back_in_order() -> None:
    resolve = _answers("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946")
    assert net_safety.resolve_public("example.com", 443, resolve) == (
        "93.184.216.34",
        "2606:2800:220:1:248:1893:25c8:1946",
    )


@pytest.mark.parametrize("private", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "fd00::1"])
def test_one_private_answer_among_public_ones_refuses_the_host(private: str) -> None:
    """A client may dial any answer, so one private answer refuses the host."""
    with pytest.raises(net_safety.AddressRefusedError, match="not a public address"):
        net_safety.resolve_public("example.com", 443, _answers("93.184.216.34", private))


def test_no_answer_and_a_failed_lookup_are_lookup_failures() -> None:
    """A caller tells a host it cannot reach from one it refused by its error class alone."""
    with pytest.raises(net_safety.LookupFailedError, match="resolves to nothing"):
        net_safety.resolve_public("example.com", 443, _answers())

    def _fails(_host: str, _port: int) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    with pytest.raises(net_safety.LookupFailedError, match="does not resolve"):
        net_safety.resolve_public("nowhere.invalid", 443, _fails)


def test_a_private_answer_is_a_refusal_and_no_lookup_failure() -> None:
    with pytest.raises(net_safety.AddressRefusedError) as refused:
        net_safety.resolve_public("example.com", 443, _answers("10.0.0.5"))
    assert not isinstance(refused.value, net_safety.LookupFailedError)


def test_the_default_resolver_asks_the_system_for_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """`lookup` reads `socket.getaddrinfo` when called, so a test patches it in one place."""
    asked: list[tuple[object, ...]] = []

    def _getaddrinfo(
        host: str, port: int, **kwargs: object
    ) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        asked.append((host, port, kwargs))
        return [(0, 0, 0, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
    assert net_safety.resolve_public("example.com", 443) == ("93.184.216.34",)
    assert asked == [("example.com", 443, {"proto": socket.IPPROTO_TCP})]


def _carrying(form: str, v4: str) -> ipaddress.IPv6Address:
    """Return the form's IPv6 address carrying `v4`; Teredo's other IPv4 is public."""
    n = int(ipaddress.IPv4Address(v4))
    public = int(ipaddress.IPv4Address("8.8.8.8"))
    built = {
        "mapped": (0xFFFF << 32) | n,
        "compatible": n,
        "nat64": (0x64FF9B << 96) | n,
        "nat64-local": (0x64FF9B0001 << 80) | n,
        "6to4": (0x2002 << 112) | (n << 80) | 1,
        # Teredo: the server's IPv4, then the client's with every bit flipped.
        "teredo-server": (0x20010000 << 96) | (n << 64) | (public ^ 0xFFFFFFFF),
        "teredo-client": (0x20010000 << 96) | (public << 64) | (n ^ 0xFFFFFFFF),
    }
    return ipaddress.IPv6Address(built[form])


_FORMS = ("mapped", "compatible", "nat64", "nat64-local", "6to4", "teredo-server", "teredo-client")


@pytest.mark.parametrize("v4", ["169.254.169.254", "127.0.0.1", "10.0.0.1"])
@pytest.mark.parametrize("form", _FORMS)
def test_an_ipv6_form_carrying_a_private_ipv4_is_refused(form: str, v4: str) -> None:
    """A translator delivers `64:ff9b::a9fe:a9fe` to 169.254.169.254, though `is_global` is true."""
    address = _carrying(form, v4)
    assert not net_safety.is_public(address)
    with pytest.raises(net_safety.AddressRefusedError, match="not a public address"):
        net_safety.resolve_public("example.com", 443, _answers(str(address)))


@pytest.mark.parametrize("form", ["mapped", "compatible", "nat64"])
def test_an_ipv6_form_carrying_a_public_ipv4_passes(form: str) -> None:
    """On an IPv6-only network every IPv4-only site resolves to a NAT64 address."""
    assert net_safety.is_public(_carrying(form, "8.8.8.8"))


@pytest.mark.parametrize("form", ["nat64-local", "6to4", "teredo-server", "teredo-client"])
def test_a_prefix_the_standard_library_calls_not_global_stays_refused(form: str) -> None:
    """`ipaddress` refuses these prefixes whatever IPv4 they carry; the rule loosens nothing."""
    assert not net_safety.is_public(_carrying(form, "8.8.8.8"))


def test_a_translated_private_answer_among_public_ones_refuses_the_host() -> None:
    resolve = _answers("93.184.216.34", "2606:4700::1111", "64:ff9b::a9fe:a9fe")
    with pytest.raises(net_safety.AddressRefusedError, match="64:ff9b::a9fe:a9fe"):
        net_safety.resolve_public("example.com", 443, resolve)


@pytest.mark.parametrize(
    ("host", "entries", "expected"),
    [
        ("docs.python.org", ("docs.python.org",), True),
        ("DOCS.python.ORG", ("docs.python.org",), True),  # case-folded
        ("docs.python.org.", ("docs.python.org",), True),  # a trailing dot is the same host
        ("evil.com", ("docs.python.org",), False),
        ("x.readthedocs.io", (".readthedocs.io",), True),  # a leading dot allows subdomains
        ("readthedocs.io", (".readthedocs.io",), True),
        ("notreadthedocs.io", (".readthedocs.io",), False),  # ...and only subdomains
        ("anything.example", ("*",), True),
        ("anything.example", (), False),  # empty means NONE, never everything
    ],
)
def test_the_host_list_matches_hosts_not_prefixes(
    host: str, entries: tuple[str, ...], expected: bool
) -> None:
    """A URL-prefix match would let `evil.com/docs.python.org` through."""
    assert net_safety.is_listed(host, entries) is expected


@pytest.mark.parametrize(
    "entry",
    [
        "*",
        "pypi.org",
        "PyPI.org",  # case is ignored by the match
        "pypi.org.",  # the fully qualified form
        ".readthedocs.io",
        "xn--bcher-kva.de",
        "localhost",
        "a-b.example",
        "a" * 63 + ".example",
    ],
)
def test_an_entry_is_a_host_name(entry: str) -> None:
    assert net_safety.is_entry(entry)


@pytest.mark.parametrize(
    "entry",
    [
        "https://pypi.org",  # a URL matches no host
        "pypi.org:443",  # nor does a port
        "pypi.org/simple",
        "*.example.com",  # the domain form is ".example.com"
        "",
        ".",
        "..example.com",
        "pypi.org..",
        "a..b",
        "-a.example",
        "a-.example",
        "a_b.example",
        "bücher.de",  # its `xn--` form is the entry
        " pypi.org",
        "2606:4700::1111",
        "a" * 64 + ".example",
        ("a" * 63 + ".") * 4,  # 255 characters
    ],
)
def test_text_that_is_not_a_host_is_not_an_entry(entry: str) -> None:
    assert not net_safety.is_entry(entry)


@pytest.mark.parametrize("host", ["a" * 64 + ".example", "a..example"])
def test_a_name_the_resolver_cannot_encode_does_not_resolve(host: str) -> None:
    """`getaddrinfo` raises `UnicodeError` for a label it cannot encode, before any lookup."""
    with pytest.raises(net_safety.AddressRefusedError, match="does not resolve"):
        net_safety.resolve_public(host, 443)


def test_the_config_model_loads_without_the_http_client(tmp_path: pathlib.Path) -> None:
    """A module-level httpx2 import here put the HTTP client into every start."""
    script = "import sys\nimport agent6.config.model\nassert 'httpx2' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)
