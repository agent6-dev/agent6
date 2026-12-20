# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.config.secret_store (storage, permissions, key resolution)."""

from __future__ import annotations

import pathlib
import stat
import threading

import pytest

from agent6.config import secret_store


@pytest.fixture
def gcfg(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    return tmp_path / "g"


@pytest.mark.parametrize("account", [None, "account-9"])
def test_bound_grant_round_trips_optional_account(gcfg: pathlib.Path, account: str | None) -> None:
    """Bound records retain account metadata without requiring it in older records."""
    grant = secret_store.StoredGrant(
        binding="binding",
        access_token="access",
        refresh_token="refresh",
        issued_at=1.0,
        expires_at=3601.0,
        exchange_access_token="",
        exchange_issued_at=0.0,
        exchange_expires_at=None,
        account_id=account,
    )
    path = secret_store.save_oauth_grant("alias", grant)
    assert secret_store.load_oauth_grant("alias") == grant
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text()
    assert ("oauth_account_id" in text) is (account is not None)
    assert "id_token" not in text and "plan" not in text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("oauth_version", "2"),
        ("oauth_binding", ""),
        ("oauth_access_token", False),
        ("oauth_account_id", 1),
        ("oauth_issued_at", "later"),
        ("oauth_exchange_expires_at", "later"),
    ],
)
def test_a_malformed_bound_grant_loads_as_absent(
    gcfg: pathlib.Path, field: str, value: object
) -> None:
    """An invalid field invalidates the whole grant without raising a parse error."""
    entry: dict[str, object] = {
        "oauth_version": 1,
        "oauth_binding": "binding",
        "oauth_access_token": "access",
    }
    grant = secret_store.load_oauth_grant("alias", secrets={"providers": {"alias": entry}})
    assert grant is not None and grant.expires_at is None
    entry[field] = value
    assert secret_store.load_oauth_grant("alias", secrets={"providers": {"alias": entry}}) is None


def test_save_secret_is_0600(gcfg: pathlib.Path) -> None:
    p = secret_store.save_secret("anthropic", "sk-ant-xyz")
    assert p.is_file()
    mode = stat.S_IMODE(p.stat().st_mode)
    assert mode == 0o600
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-xyz"


def test_an_unreadable_secrets_file_is_a_named_refusal(gcfg: pathlib.Path) -> None:
    """Root-owned after a `sudo connect`, or a plain chmod 000.

    The operator's environment, not a bug in agent6. It escaped as an unexpected PermissionError
    with a saved traceback and an invitation to report it, and no run could start.
    """
    path = secret_store.save_secret("anthropic", "sk-ant-xyz")
    path.chmod(0o000)
    try:
        with pytest.raises(secret_store.SecretsError, match="could not read"):
            secret_store.load_secrets()
    finally:
        path.chmod(0o600)


def test_telemetry_headers_resolve_from_their_table_and_survive_a_provider_save(
    gcfg: pathlib.Path,
) -> None:
    """Header values live under `[telemetry.headers]`; a missing one is named; a save keeps them."""
    path = secret_store.save_secret("anthropic", "sk-ant-xyz")
    with pytest.raises(secret_store.SecretsError, match=r"\[telemetry.headers\]"):
        secret_store.telemetry_headers(("Authorization",))
    path.write_text(
        path.read_text(encoding="utf-8")
        + '\n[telemetry.headers]\nAuthorization = "Bearer t"\n"X-Scope-OrgID" = "team"\n',
        encoding="utf-8",
    )
    assert secret_store.telemetry_headers(("Authorization", "X-Scope-OrgID")) == {
        "Authorization": "Bearer t",
        "X-Scope-OrgID": "team",
    }
    secret_store.save_secret("openai", "sk-oai")
    assert secret_store.telemetry_headers(("X-Scope-OrgID",)) == {"X-Scope-OrgID": "team"}
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-xyz"
    smuggled = {"telemetry": {"headers": {"Authorization": "a\r\nX-Evil: 1"}}}
    with pytest.raises(secret_store.SecretsError, match="outside visible ASCII"):
        secret_store.telemetry_headers(("Authorization",), secrets=smuggled)


def test_a_save_keeps_a_hand_written_quoted_provider_name_and_field(gcfg: pathlib.Path) -> None:
    """A name or field the operator quoted by hand is written back quoted.

    Written bare, `[providers.corp.proxy]` moved the entry under `corp`, and a field with a
    space left a file that no longer parsed.
    """
    path = secret_store.save_secret("anthropic", "sk-ant-xyz")
    path.write_text(
        path.read_text(encoding="utf-8")
        + '\n[providers."corp.proxy"]\napi_key = "k1"\n"odd field" = "v"\n',
        encoding="utf-8",
    )
    secret_store.save_secret("openai", "sk-oai")
    assert secret_store.load_secrets()["providers"]["corp.proxy"] == {
        "api_key": "k1",
        "odd field": "v",
    }
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-xyz"


def test_save_secret_preserves_other_providers(gcfg: pathlib.Path) -> None:
    secret_store.save_secret("anthropic", "sk-ant-1")
    secret_store.save_secret("openrouter", "sk-or-2")
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-1"
    assert secret_store.resolve_api_key("openrouter", None) == "sk-or-2"


def test_save_secret_escapes_control_chars(gcfg: pathlib.Path) -> None:
    # A control char in a pasted key must not write unparseable secrets.toml.
    # A raw newline/\x01 in a basic string is illegal TOML, so the whole file
    # fails to parse and EVERY provider's key reads back missing -- while the
    # save reported success.
    secret_store.save_secret("openrouter", "sk-or-clean")
    secret_store.save_secret("anthropic", "sk-\x01\nbroken")
    assert secret_store.resolve_api_key("anthropic", None) == "sk-\x01\nbroken"
    assert secret_store.resolve_api_key("openrouter", None) == "sk-or-clean"


def test_env_takes_precedence_over_secrets(
    gcfg: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_store.save_secret("anthropic", "from-secrets")
    monkeypatch.setenv("MY_KEY", "from-env")
    assert secret_store.resolve_api_key("anthropic", "MY_KEY") == "from-env"
    # Empty env falls back to secrets.
    monkeypatch.setenv("MY_KEY", "")
    assert secret_store.resolve_api_key("anthropic", "MY_KEY") == "from-secrets"


def test_resolve_missing_returns_none(gcfg: pathlib.Path) -> None:
    assert secret_store.resolve_api_key("nope", None) is None


def test_load_secrets_refuses_group_readable(gcfg: pathlib.Path) -> None:
    p = secret_store.save_secret("anthropic", "sk-ant-xyz")
    p.chmod(0o644)
    with pytest.raises(secret_store.SecretsError, match="unsafe permissions"):
        secret_store.load_secrets()


def test_load_secrets_absent_is_empty(gcfg: pathlib.Path) -> None:
    assert secret_store.load_secrets() == {}


def test_save_secret_does_not_follow_a_planted_tmp_symlink(
    gcfg: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """save_secret does not follow a planted tmp symlink.

    A pre-planted `secrets.toml.tmp` symlink must not redirect the write to its target (the sudo-
    connect symlink-redirect vector); atomic_write uses an unpredictable mkstemp name, so a fixed-
    name symlink is ignored.
    """
    victim = tmp_path / "victim"
    victim.write_text("KEEP ME\n", encoding="utf-8")
    gcfg.mkdir(parents=True, exist_ok=True)
    (gcfg / "secrets.toml.tmp").symlink_to(victim)
    secret_store.save_secret("anthropic", "sk-ant-xyz")
    assert victim.read_text(encoding="utf-8") == "KEEP ME\n"  # untouched
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-xyz"
    assert not (gcfg / "secrets.toml").is_symlink()


def test_concurrent_save_secret_loses_no_provider(gcfg: pathlib.Path) -> None:
    """Concurrent save_secret calls lose no provider.

    Two concurrent connects reading the same base file would let the later publish drop the earlier
    provider's credential (a lost update); save_secret serializes on portable.locked_file, removed
    on release.
    """
    n = 8
    barrier = threading.Barrier(n)

    def save(i: int) -> None:
        barrier.wait()
        secret_store.save_secret(f"prov{i}", f"sk-{i}")

    threads = [threading.Thread(target=save, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    for i in range(n):
        assert secret_store.resolve_api_key(f"prov{i}", None) == f"sk-{i}"
    p = secret_store.save_secret("final", "sk-final")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert not p.with_name(p.name + ".lock").exists()


def test_delete_provider_secrets_preserves_siblings(gcfg: pathlib.Path) -> None:
    secret_store.save_secret("anthropic", "sk-1")
    secret_store.save_oauth_grant(
        "chatgpt", secret_store.StoredGrant("binding", "a", "r", 0, 100, "", 0, None, "id")
    )
    assert secret_store.delete_provider_secrets("chatgpt") is True
    assert secret_store.delete_provider_secrets("chatgpt") is False
    assert secret_store.load_oauth_grant("chatgpt") is None
    assert secret_store.resolve_api_key("anthropic", None) == "sk-1"


def test_a_logout_on_a_fresh_machine_creates_no_open_config_dir(gcfg: pathlib.Path) -> None:
    """A logout on a fresh machine creates no open config dir.

    `delete_provider_secrets` takes its lock before anything has created the config dir, and the
    lock file's own parent walk would make `$XDG_CONFIG_HOME/agent6` at the umask's 755 with nothing
    left to tighten it; the config dir is created by the state tree's one creator, 0700, or not at
    all.
    """
    import os

    old = os.umask(0o022)
    try:
        assert secret_store.delete_provider_secrets("nobody") is False
        assert not (gcfg / "agent6").exists()
        secret_store.save_secret("anthropic", "sk-1")
    finally:
        os.umask(old)
    assert stat.S_IMODE((gcfg / "agent6").stat().st_mode) == 0o700


def test_a_write_refuses_when_the_lock_cannot_be_taken(gcfg: pathlib.Path) -> None:
    """A rewrite of the secrets file never runs unserialized: an untakeable lock refuses it."""
    first = secret_store.save_secret("anthropic", "sk-first")
    (first.with_name(first.name + ".lock")).mkdir()  # a lock path no process can open as a file
    with pytest.raises(secret_store.SecretsError, match="lock"):
        secret_store.save_secret("openrouter", "sk-second")
    with pytest.raises(secret_store.SecretsError, match="lock"):
        secret_store.delete_provider_secrets("anthropic")
    assert secret_store.resolve_api_key("anthropic", None) == "sk-first"
    assert secret_store.resolve_api_key("openrouter", None) is None


def test_a_symlinked_secrets_file_is_refused_at_the_open(
    gcfg: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The file is opened without following links and judged by the descriptor it opened."""
    real = tmp_path / "elsewhere.toml"
    real.write_text('[providers.anthropic]\napi_key = "sk-planted"\n', encoding="utf-8")
    real.chmod(0o600)
    path = secret_store.paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(real)
    with pytest.raises(secret_store.SecretsError, match="symlink"):
        secret_store.load_secrets()
    with pytest.raises(secret_store.SecretsError, match="symlink"):
        secret_store.save_secret("anthropic", "sk-new")
    assert real.read_text(encoding="utf-8").count("sk-planted") == 1


def test_a_provider_write_keeps_an_mcp_sign_in(gcfg: pathlib.Path) -> None:
    """A provider save, a telemetry header write and a provider delete keep `[mcp.servers.x]`.

    The renderer wrote back only `[providers.*]` and `[telemetry.headers]`, so the next write
    after a sign-in dropped the MCP server's tokens and registration.
    """
    path = secret_store.save_secret("anthropic", "sk-ant-xyz")
    table = '\n[mcp.servers.tracker]\nbinding = "b1"\naccess_token = "AT"\niss_supported = true\n'
    path.write_text(path.read_text(encoding="utf-8") + table, encoding="utf-8")
    secret_store.save_secret("openai", "sk-oai")
    secret_store.write_telemetry_header("Authorization", "Bearer t")
    secret_store.delete_provider_secrets("anthropic")
    assert secret_store.load_secrets()["mcp"] == {
        "servers": {"tracker": {"binding": "b1", "access_token": "AT", "iss_supported": True}}
    }
