"""ACP server lists are snapshots, not config or launch instructions."""

from __future__ import annotations

from typing import Any

import pytest

from agent6 import kinds
from agent6.app.session import mcp_roster
from agent6.ui.acp import mcp_servers, rpc


@pytest.mark.parametrize("version", [1, 2])
def test_server_list_copies_only_transport_fields_in_request_order(version: int) -> None:
    local: dict[str, Any] = {
        "name": "_notes",
        "command": "/bin/notes",
        "args": ["--label", "two words", ""],
        "env": [
            {"name": "LANG", "value": "old"},
            {"name": "ZONE", "value": "", "_meta": {"other": True}},
            {"name": "LANG", "value": "new", "extra": []},
        ],
        "_meta": {"private": [1]},
        "extra": {"enabled": True},
    }
    if version == 2:
        local["type"] = "stdio"
    remote: dict[str, Any] = {
        "type": "http",
        "name": "search",
        "url": "https://EXAMPLE.invalid",
        "headers": [
            {"name": "X-Tag", "value": "first", "_meta": None},
            {"name": "X-Tag", "value": "second", "future": 1},
        ],
        "future": True,
    }
    request = [local, remote]
    servers = mcp_servers.read(request, version)
    local["args"].clear()
    local["env"][2]["value"] = "changed"
    remote["headers"][0].clear()
    remote.clear()
    request.clear()
    assert servers == (
        kinds.AcpMcpServer(
            name="_notes",
            transport="stdio",
            command="/bin/notes",
            args=("--label", "two words", ""),
            env=(("LANG", "new"), ("ZONE", "")),
        ),
        kinds.AcpMcpServer(
            name="search",
            transport="http",
            url="https://EXAMPLE.invalid",
            headers=(("X-Tag", "first"), ("X-Tag", "second")),
        ),
    )


@pytest.mark.parametrize("version", [1, 2])
def test_empty_or_null_arrays_mean_no_entries(version: int) -> None:
    assert mcp_servers.read(None, version) == ()
    assert mcp_servers.read([], version) == ()
    tag = {"type": "stdio"} if version == 2 else {}
    servers = [
        {**tag, "name": "a", "command": "/a", "args": None, "env": None},
        {"type": "http", "name": "b", "url": "https://example.invalid", "headers": None},
    ]
    assert mcp_servers.read(servers, version) == (
        kinds.AcpMcpServer(name="a", transport="stdio", command="/a"),
        kinds.AcpMcpServer(name="b", transport="http", url="https://example.invalid"),
    )


def test_v2_allows_omitted_arrays() -> None:
    servers = [
        {"type": "stdio", "name": "a", "command": "/a"},
        {"type": "http", "name": "b", "url": "https://example.invalid"},
    ]
    assert mcp_servers.read(servers, 2) == (
        kinds.AcpMcpServer(name="a", transport="stdio", command="/a"),
        kinds.AcpMcpServer(name="b", transport="http", url="https://example.invalid"),
    )


_LOCAL: dict[str, Any] = {
    "name": "private-local",
    "command": "/private-command",
    "args": [],
    "env": [],
}
_REMOTE: dict[str, Any] = {
    "type": "http",
    "name": "private-remote",
    "url": "https://private.invalid",
    "headers": [],
}


@pytest.mark.parametrize(
    ("version", "entry", "field"),
    [
        (1, {"name": "private", "command": "/private", "env": []}, ".args"),
        (1, {"name": "private", "command": "/private", "args": []}, ".env"),
        (1, {"type": "http", "name": "private", "url": "https://private.invalid"}, ".headers"),
        (2, _LOCAL, ".type"),
        (2, {**_LOCAL, "type": None}, ".type"),
        (2, {**_LOCAL, "type": ""}, ".type"),
        (2, {"type": "stdio", "command": "/private"}, ".name"),
        (2, {**_REMOTE, "name": ["private"]}, ".name"),
        (2, {"type": "stdio", "name": "private"}, ".command"),
        (1, {**_LOCAL, "command": ["private"]}, ".command"),
        (1, {**_LOCAL, "args": "private"}, ".args"),
        (1, {**_LOCAL, "args": ["private", False]}, ".args[1]"),
        (1, {**_LOCAL, "env": {"private": "private"}}, ".env"),
        (1, {**_LOCAL, "env": [["private", "private"]]}, ".env[0]"),
        (2, {**_LOCAL, "type": "stdio", "env": [{"name": "private"}]}, ".env[0].value"),
        (2, {**_REMOTE, "url": 12}, ".url"),
        (2, {**_REMOTE, "url": "private"}, ".url"),
        (1, {**_REMOTE, "url": "http://private@host"}, ".url"),
        (2, {**_REMOTE, "url": "https://:private@host"}, ".url"),
        (2, {**_REMOTE, "url": "https://@private"}, ".url"),
        (2, {**_REMOTE, "url": "ftp://private"}, ".url"),
        (2, {**_REMOTE, "url": "http:///private"}, ".url"),
        (2, {**_REMOTE, "url": "http://private:0/mcp"}, ".url"),
        (2, {**_REMOTE, "url": "http://private:65536/mcp"}, ".url"),
        (2, {**_REMOTE, "url": "http://private:abc/mcp"}, ".url"),
        (2, {**_REMOTE, "url": "http://private:/mcp"}, ".url"),
        (2, {**_REMOTE, "url": "https://host/#private"}, ".url"),
        (2, {**_REMOTE, "headers": "private"}, ".headers"),
        (1, {**_REMOTE, "headers": [{"value": "private"}]}, ".headers[0].name"),
        (
            2,
            {**_REMOTE, "headers": [{"name": "private", "value": ["private"]}]},
            ".headers[0].value",
        ),
    ],
)
def test_invalid_server_names_the_field_not_its_input(
    version: int, entry: object, field: str
) -> None:
    with pytest.raises(rpc.RpcError) as exc:
        mcp_servers.read([{**_REMOTE, "name": "first"}, entry], version)
    assert exc.value.code == rpc.INVALID_PARAMS
    assert f"mcpServers[1]{field}" in exc.value.message
    assert "private" not in repr(exc.value)
    assert exc.value.data is None
    assert exc.value.__context__ is None


@pytest.mark.parametrize(
    ("raw", "field"), [({"private": 1}, "mcpServers"), (["private"], "mcpServers[0]")]
)
def test_servers_must_be_an_array_of_objects(raw: object, field: str) -> None:
    with pytest.raises(rpc.RpcError) as exc:
        mcp_servers.read(raw, 2)
    assert exc.value.code == rpc.INVALID_PARAMS
    assert field in exc.value.message and "private" not in exc.value.message


@pytest.mark.parametrize(
    ("name", "value", "field"),
    [
        ("", "private", "name"),
        ("private name", "", "name"),
        ("private:other", "", "name"),
        ("private\r\nX", "", "name"),
        ("privaté", "", "name"),
        ("X", "private\x00", "value"),
        ("X", "private\x7f", "value"),
        ("X", "private\r\nOther: x", "value"),
        ("X", "private\tkey", "value"),
        ("X", "privaté", "value"),
        ("X", " private", "value"),
        ("X", "private ", "value"),
    ],
)
def test_bad_header_rejects_the_request_without_echoing_it(
    name: str, value: str, field: str
) -> None:
    headers = [{"name": "X-Ok", "value": ""}, {"name": name, "value": value}]
    for version in (1, 2):
        with pytest.raises(rpc.RpcError) as exc:
            mcp_servers.read([{**_REMOTE, "headers": headers}], version)
        assert exc.value.code == rpc.INVALID_PARAMS
        assert f"mcpServers[0].headers[1].{field}" in exc.value.message
        assert "privat" not in repr(exc.value) and exc.value.__context__ is None


def test_unsupported_transport_never_falls_back_to_stdio() -> None:
    for transport in ("sse", "_private", "future-private"):
        raw = [{**_LOCAL, "type": transport}]
        (skip,) = mcp_servers.read(raw, 1)
        assert isinstance(skip, mcp_roster.Skipped) and "private" not in repr(skip)
        with pytest.raises(rpc.RpcError) as exc:
            mcp_servers.read(raw, 2)
        assert exc.value.code == rpc.INVALID_PARAMS
        assert "mcpServers[0].type" in exc.value.message
        assert transport not in exc.value.message


def test_wire_errors_take_priority_over_local_name_rules() -> None:
    local = {**_LOCAL, "type": "stdio", "name": "private__name"}
    with pytest.raises(rpc.RpcError, match=r"mcpServers\[1\]\.name.*duplicate") as duplicate:
        mcp_servers.read([local, {**_REMOTE, "name": "private__name"}], 2)
    with pytest.raises(rpc.RpcError, match=r"mcpServers\[0\]\.command.*absolute") as relative:
        mcp_servers.read([{**local, "command": "private-executable"}], 2)
    for error in (duplicate.value, relative.value):
        assert error.code == rpc.INVALID_PARAMS
        assert "private" not in error.message


@pytest.mark.parametrize("name", ["private name", "private__name", "private_"])
def test_local_name_refusal_is_not_a_wire_error(name: str) -> None:
    entries = mcp_servers.read([_REMOTE, {**_LOCAL, "name": name}], 1)
    assert len(entries) == 2
