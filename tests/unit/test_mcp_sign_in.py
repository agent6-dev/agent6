# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A `url` MCP server's sign-in in `secrets.toml`: stored whole, private, and loud when damaged."""

from __future__ import annotations

import dataclasses
import pathlib
import stat
import threading
import tomllib
from typing import Any

import pytest

from agent6.config import mcp_sign_in, secret_store

_ACCESS = "access-token-do-not-print"
_REFRESH = "refresh-token-do-not-print"
_CLIENT_SECRET = "client-secret-do-not-print"


@pytest.fixture
def gcfg(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    return tmp_path / "g"


def _sign_in(**fields: Any) -> mcp_sign_in.SignIn:
    base = mcp_sign_in.SignIn(
        binding="b1",
        issuer="https://auth.example.com",
        token_endpoint="https://auth.example.com/token",
        revocation_endpoint="https://auth.example.com/revoke",
        iss_supported=True,
        resource="https://mcp.example.com/mcp",
        client_id="client-1",
        client_secret=_CLIENT_SECRET,
        client_auth="basic",
        access_token=_ACCESS,
        refresh_token=_REFRESH,
        issued_at=1_000.5,
        expires_at=4_600.25,
        scope="issues:read",
        scope_wanted="issues:read issues:write",
    )
    return dataclasses.replace(base, **fields)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {
            "client_secret": "",
            "client_auth": "none",
            "refresh_token": "",
            "expires_at": None,
            "revocation_endpoint": "",
            "iss_supported": False,
            "scope": "",
            "scope_wanted": "",
        },
    ],
    ids=["confidential", "public"],
)
def test_a_sign_in_round_trips_at_0600_under_its_record_names(
    gcfg: pathlib.Path, changes: dict[str, Any]
) -> None:
    """Every field comes back as saved, and the table's keys are the record's field names."""
    sign_in = _sign_in(**changes)
    path = mcp_sign_in.save("tracker", sign_in)
    assert mcp_sign_in.load("tracker") == sign_in
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    stored = tomllib.loads(path.read_text(encoding="utf-8"))["mcp"]["servers"]["tracker"]
    names = {field.name for field in dataclasses.fields(mcp_sign_in.SignIn)}
    assert set(stored) == names - ({"expires_at"} if sign_in.expires_at is None else set())
    assert stored["iss_supported"] is sign_in.iss_supported


def test_a_server_without_a_sign_in_loads_none(gcfg: pathlib.Path) -> None:
    secret_store.save_secret("anthropic", "sk-1")
    assert mcp_sign_in.load("tracker") is None


def test_sign_in_updates_and_logout_leave_a_stdio_environment_alone(gcfg: pathlib.Path) -> None:
    """A sign-in update must not discard stored keys when a server changes transport."""
    path = secret_store.save_secret("anthropic", "sk-1")
    path.write_text(path.read_text() + '[mcp.servers.tracker.env]\nKEY = "keep"\n')
    mcp_sign_in.save("tracker", _sign_in())
    assert mcp_sign_in.load("tracker") == _sign_in()
    assert mcp_sign_in.delete("tracker")
    assert mcp_sign_in.load("tracker") is None
    assert secret_store.load_secrets()["mcp"]["servers"] == {"tracker": {"env": {"KEY": "keep"}}}


def test_a_sign_in_never_shows_its_tokens_or_secret() -> None:
    """The record's text form leaves out the tokens and the client secret."""
    shown = repr(_sign_in())
    for value in (_ACCESS, _REFRESH, _CLIENT_SECRET):
        assert value not in shown


def test_a_delete_keeps_the_other_servers_and_the_providers(gcfg: pathlib.Path) -> None:
    secret_store.save_secret("anthropic", "sk-1")
    mcp_sign_in.save("tracker", _sign_in())
    mcp_sign_in.save("wiki", _sign_in(binding="b2"))
    assert mcp_sign_in.delete("tracker") is True
    assert mcp_sign_in.delete("tracker") is False
    assert mcp_sign_in.load("tracker") is None
    assert mcp_sign_in.load("wiki") == _sign_in(binding="b2")
    assert secret_store.resolve_api_key("anthropic", None) == "sk-1"


def test_a_delete_on_a_fresh_machine_creates_nothing(gcfg: pathlib.Path) -> None:
    assert mcp_sign_in.delete("tracker") is False
    assert not (gcfg / "agent6").exists()


@pytest.mark.parametrize(
    ("edit", "field"),
    [
        ('access_token = ""', "access_token"),
        ('flavour = "x"', "flavour"),
        ('iss_supported = "yes"', "iss_supported"),
        ('client_secret = ""', "client_secret"),
        ('client_auth = "jwt"', "client_auth"),
        ('issued_at = "soon"', "issued_at"),
        ('expires_at = "inf"', "expires_at"),
        ("issued_at = 1000.5", "issued_at"),
        ("expires_at = false", "expires_at"),
        ("scope_wanted = true", "scope_wanted"),
    ],
)
def test_a_damaged_sign_in_names_its_field_and_no_value(
    gcfg: pathlib.Path, edit: str, field: str
) -> None:
    """A hand-edited entry that does not parse is a named refusal, never a silent sign-out."""
    path = mcp_sign_in.save("tracker", _sign_in())
    key = edit.split(" = ", 1)[0]
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith(key)
    ]
    at = lines.index("[mcp.servers.tracker]") + 1
    path.write_text("\n".join([*lines[:at], edit, *lines[at:]]) + "\n", encoding="utf-8")
    with pytest.raises(secret_store.SecretsError) as refused:
        mcp_sign_in.load("tracker")
    text = str(refused.value)
    assert "[mcp.servers.tracker]" in text and f"`{field}`" in text
    for value in (_ACCESS, _REFRESH, _CLIENT_SECRET):
        assert value not in text


def test_a_missing_field_is_named(gcfg: pathlib.Path) -> None:
    path = mcp_sign_in.save("tracker", _sign_in())
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('resource = "https://mcp.example.com/mcp"\n', ""), "utf-8")
    with pytest.raises(secret_store.SecretsError, match="`resource` is missing"):
        mcp_sign_in.load("tracker")


def test_concurrent_provider_and_sign_in_saves_lose_nothing(gcfg: pathlib.Path) -> None:
    """Provider credentials and MCP sign-ins share the one lock, so no write drops another."""
    n = 4
    barrier = threading.Barrier(2 * n)

    def provider(i: int) -> None:
        barrier.wait()
        secret_store.save_secret(f"prov{i}", f"sk-{i}")

    def server(i: int) -> None:
        barrier.wait()
        mcp_sign_in.save(f"server{i}", _sign_in(binding=f"b{i}"))

    threads = [threading.Thread(target=provider, args=(i,)) for i in range(n)]
    threads += [threading.Thread(target=server, args=(i,)) for i in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    for i in range(n):
        assert secret_store.resolve_api_key(f"prov{i}", None) == f"sk-{i}"
        assert mcp_sign_in.load(f"server{i}") == _sign_in(binding=f"b{i}")
