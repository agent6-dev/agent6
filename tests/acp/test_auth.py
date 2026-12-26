# SPDX-License-Identifier: Apache-2.0
"""An editor checks the launch directory's default without starting sign-in."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import shlex
import time
from typing import Any

import pytest

from agent6 import paths
from agent6.config import layer, provider_config, provider_templates, secret_store
from agent6.providers import claude_code, oauth, oauth_protocol, token_command, transport
from tests.acp import schema_check, test_runner

_DEFAULT = '[models.default]\nmodel = "work/x"\n'
_PROVIDER = _DEFAULT + '[providers.work]\nbackend = "anthropic"\n'


@pytest.fixture(autouse=True)
def _local(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if the RPC attempts to use or renew a credential."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("an authentication check tried to use a credential")

    monkeypatch.setattr(claude_code, "login_status", unexpected)
    monkeypatch.setattr(token_command.CommandToken, "token", unexpected)
    monkeypatch.setattr(oauth.OAuthCredential, "token", unexpected)
    monkeypatch.setattr(transport, "http_request", unexpected)


def _offer(wire: test_runner._Wire, version: int) -> None:
    key = "clientCapabilities" if version == 1 else "capabilities"
    caps: dict[str, Any] = {"auth": {"terminal": True if version == 1 else {}}}
    wire.send(id=1, method="initialize", params={"protocolVersion": version, key: caps})
    assert wire.recv()["result"]["authMethods"]


def _login(wire: test_runner._Wire, method: str, method_id: str = "connect") -> dict[str, Any]:
    wire.send(id=2, method=method, params={"methodId": method_id})
    return wire.recv()


@pytest.mark.parametrize("version", [1, 2])
def test_status_reports_the_launch_default_without_a_terminal_or_session(version: int) -> None:
    """The editor can poll the same process while another process changes the config and key."""
    check = schema_check.errors if version == 1 else schema_check.v2_errors
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True)
    with contextlib.closing(test_runner._Wire()) as wire:
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        init = wire.recv()["result"]
        caps = init["agentCapabilities" if version == 1 else "capabilities"]
        assert caps["auth"] == ({"logout": {}, "status": {}} if version == 1 else {"status": {}})
        assert init["authMethods"] == []

        def expect(state: str) -> None:
            wire.send(id=2, method="auth/status", params={})
            result = wire.recv()["result"]
            assert result == {"state": state}
            assert not check("AuthStatusResponse", result)

        expect("unauthenticated")
        cfg.write_text(_DEFAULT)
        expect("unauthenticated")
        cfg.write_text(_PROVIDER)
        expect("unauthenticated")
        secret_store.save_secret("work", "private-key")
        expect("authenticated")
        paths.secrets_path().chmod(0o644)
        expect("unknown")
        paths.secrets_path().unlink()
        expect("unauthenticated")
        cfg.write_text(_PROVIDER + 'auth_style = "none"\n')
        expect("not_required")
        cfg.write_text("not toml")
        expect("unknown")


@pytest.mark.parametrize(("version", "method"), [(1, "authenticate"), (2, "auth/login")])
def test_login_checks_only_the_method_offered_in_the_selected_version(
    version: int, method: str
) -> None:
    with contextlib.closing(test_runner._Wire()) as wire:
        _offer(wire, version)
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        assert wire.recv()["result"]["authMethods"] == []
        assert _login(wire, method)["error"]["code"] == -32602
    with contextlib.closing(test_runner._Wire()) as wire:
        _offer(wire, version)
        other = "auth/login" if version == 1 else "authenticate"
        assert _login(wire, other)["error"]["code"] == -32601
        assert _login(wire, method, "other")["error"]["code"] == -32602
        assert _login(wire, method)["error"]["code"] == -32000
        assert not paths.global_config_path().exists() and not paths.secrets_path().exists()


@pytest.mark.parametrize(("version", "method"), [(1, "authenticate"), (2, "auth/login")])
def test_login_rereads_the_launch_layers_and_key_on_the_same_connection(
    monkeypatch: pytest.MonkeyPatch, version: int, method: str
) -> None:
    overlay = pathlib.Path("editor.toml")
    overlay.write_text(_DEFAULT)
    monkeypatch.setenv("EDITOR_API_KEY", "  ")
    with contextlib.closing(test_runner._Wire(config_paths=(overlay,))) as wire:
        _offer(wire, version)
        assert _login(wire, method)["error"]["code"] == -32000
        overlay.write_text(_PROVIDER + 'api_key_env = "EDITOR_API_KEY"\n')
        assert _login(wire, method)["error"]["code"] == -32000
        monkeypatch.setenv("EDITOR_API_KEY", "from-env")
        assert _login(wire, method)["result"] == {}
        monkeypatch.delenv("EDITOR_API_KEY")
        assert _login(wire, method)["error"]["code"] == -32000
        secret_store.save_secret("work", "from-file")
        assert _login(wire, method)["result"] == {}


def test_login_under_a_broken_launch_file_names_it_in_the_check_to_run() -> None:
    """`agent6 check config` reads no launch file, so it found nothing wrong."""
    overlay = pathlib.Path("editor.toml")
    overlay.write_text("[budget]\nbogus_key = 1\n")
    with contextlib.closing(test_runner._Wire(config_paths=(overlay,))) as wire:
        _offer(wire, 1)
        # The operator's terminal stands in another folder than the server.
        command = shlex.join(("agent6", "--config", str(overlay.resolve()), "check", "config"))
        assert _login(wire, "authenticate")["error"]["message"] == (
            f"Cannot read the config. Run `{command}`."
        )


@pytest.mark.parametrize(
    "provider",
    [
        'backend = "openai"\nauth_style = "none"',
        'backend = "anthropic"\ntoken_command = ["supply-token"]',
        'backend = "claude_code"',
    ],
)
def test_login_accepts_keyless_and_external_providers_without_probing(provider: str) -> None:
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True)
    cfg.write_text(f"{_DEFAULT}[providers.work]\n{provider}\n")
    with contextlib.closing(test_runner._Wire()) as wire:
        _offer(wire, 2)
        assert _login(wire, "auth/login")["result"] == {}


def test_an_endpoint_that_takes_no_key_opens_a_session_as_a_run_starts_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`connect ollama` with a blank key writes no credential, and a run starts without one."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True)
    ollama = provider_templates.PROVIDER_TEMPLATES["ollama"]
    cfg.write_text(
        '[models.default]\nmodel = "ollama/x"\n[providers.ollama]\n'
        + "".join(f'{key} = "{value}"\n' for key, value in ollama.items())
    )
    repo = test_runner._repo(tmp_path / "repo", configured=False)
    with contextlib.closing(test_runner._Wire()) as wire:
        wire.send(id=1, method="initialize", params={"protocolVersion": 1})
        wire.recv()
        wire.send(id=2, method="auth/status", params={})
        assert wire.recv()["result"] == {"state": "not_required"}
        wire.send(id=3, method="session/new", params={"cwd": str(repo)})
        assert "sessionId" in wire.recv()["result"]


def test_login_checks_grant_binding_account_and_expiry_without_refresh() -> None:
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True)
    cfg.write_text(_DEFAULT + '[providers.work]\nbackend = "chatgpt"\n')
    entry = layer.load_effective(pathlib.Path.cwd()).config.providers["work"]
    assert isinstance(entry, provider_config.ChatGPTProviderEntry)
    token = oauth_protocol.TokenGrant("access", "renew", 3600)
    grant = oauth.stored_grant_for(token, entry, now=time.time())
    with contextlib.closing(test_runner._Wire()) as wire:
        _offer(wire, 1)
        secret_store.save_oauth_grant("work", grant)
        assert _login(wire, "authenticate")["error"]["code"] == -32000
        bound = dataclasses.replace(grant, account_id="account")
        secret_store.save_oauth_grant("work", bound)
        assert _login(wire, "authenticate")["result"] == {}
        secret_store.save_oauth_grant("work", dataclasses.replace(bound, binding="another"))
        assert _login(wire, "authenticate")["error"]["code"] == -32000
        expired = dataclasses.replace(bound, expires_at=1.0)
        secret_store.save_oauth_grant("work", dataclasses.replace(expired, refresh_token=""))
        assert _login(wire, "authenticate")["error"]["code"] == -32000
        secret_store.save_oauth_grant("work", expired)
        assert _login(wire, "authenticate")["result"] == {}
        assert secret_store.load_oauth_grant("work") == expired
