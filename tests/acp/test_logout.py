# SPDX-License-Identifier: Apache-2.0
"""An editor can sign out only the launch directory's default provider."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import time
from typing import Any

import httpx2
import pytest

from agent6 import paths
from agent6.config import layer, provider_config, secret_store
from agent6.providers import oauth, oauth_protocol, transport
from tests.acp import schema_check, test_handshake, test_runner, test_stdio_versions

_DEFAULT = '[models.default]\nmodel = "work/x"\n'
_PROVIDER = '[providers.work]\nbackend = "anthropic"\n'
_V2: dict[str, Any] = {
    "protocolVersion": 2,
    "info": {"name": "editor", "version": "1"},
    "capabilities": {"auth": {"terminal": {}}},
}


@pytest.fixture(autouse=True)
def _home(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(("version", "method"), [(1, "logout"), (2, "auth/logout")])
@pytest.mark.parametrize("override", [False, True])
def test_stdio_logout_uses_the_launch_default_and_keeps_settings_and_environment(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    method: str,
    override: bool,
) -> None:
    """The next status and session check reread credentials, not a connection sign-out flag."""
    launch = test_runner._repo(tmp_path / "launch", configured=False)
    other = test_runner._repo(tmp_path / "other", configured=False)
    overlay = tmp_path / "editor.toml"
    settings = {
        paths.repo_config_path(launch): _DEFAULT,
        paths.repo_config_path(other): '[models.default]\nmodel = "peer/x"\n',
        overlay: _PROVIDER
        + 'api_key_env = "EDITOR_API_KEY"\n[providers.peer]\nbackend = "anthropic"\n',
    }
    for path, text in settings.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setenv("EDITOR_API_KEY", "environment-key" if override else "")
    secret_store.save_secret("work", "saved-key")
    secret_store.save_secret("peer", "other-key")
    exe = test_stdio_versions._console_script()
    with contextlib.closing(test_stdio_versions._Editor(exe, overlay, launch, version)) as editor:

        def request(name: str, **params: Any) -> dict[str, Any]:
            return editor.reply_to(editor.send(name, params))

        hello = {"protocolVersion": 1} if version == 1 else _V2
        init = request("initialize", **hello)["result"]
        if version == 1:
            assert init["agentCapabilities"]["auth"]["logout"] == {} and not init["authMethods"]
        else:
            assert init["capabilities"]["auth"] == {"status": {}} and init["authMethods"]
        assert request("auth/status")["result"] == {"state": "authenticated"}
        session = request("session/new", cwd=str(other))["result"]
        reply = request(
            method,
            sessionId=session["sessionId"],
            cwd=str(other),
            provider="peer",
            path=str(paths.repo_config_path(other)),
            _meta={"provider": "peer"},
        )
        assert reply["result"] == {}
        check = schema_check.errors if version == 1 else schema_check.v2_errors
        assert not check(
            "LogoutResponse" if version == 1 else "LogoutAuthResponse", reply["result"]
        )
        assert secret_store.resolve_api_key("work", None) is None
        assert request(method)["result"] == {}
        assert secret_store.resolve_api_key("peer", None) == "other-key"
        assert {path: path.read_text() for path in settings} == settings
        assert not paths.global_config_path().exists()
        state = "authenticated" if override else "unauthenticated"
        assert request("auth/status")["result"] == {"state": state}
        opened = request("session/new", cwd=str(launch))
        if override:
            assert opened["result"]["sessionId"]
        else:
            assert opened["error"]["code"] == -32000
        assert request("session/new", cwd=str(other))["result"]["sessionId"]
    output = json.dumps(editor.frames) + editor.stderr.read_text()
    for private in ("saved-key", "other-key", "environment-key", "Removed stored credentials"):
        assert private not in output


@pytest.mark.parametrize(("version", "method"), [(1, "logout"), (2, "auth/logout")])
def test_only_a_request_after_the_matching_handshake_can_remove_credentials(
    version: int, method: str
) -> None:
    """Notifications, withdrawn offers and wrong-version requests cannot authorize removal."""
    path = secret_store.save_secret("work", "saved-key")
    paths.global_config_path().write_text(_DEFAULT + _PROVIDER)
    before = path.read_bytes()
    params = {"protocolVersion": 1} if version == 1 else _V2
    init = {"jsonrpc": "2.0", "method": "initialize", "params": params}
    call: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": {}}
    handshake = {**init, "id": 1}
    request = {**call, "id": 2}
    for messages in ((), (init,), (handshake, {**handshake, "params": {"protocolVersion": 2}})):
        denied = test_handshake._exchange(*messages, request)[-1]
        assert denied["error"]["code"] == -32601
        assert path.read_bytes() == before
    wrong = "auth/logout" if version == 1 else "logout"
    _, refused = test_handshake._exchange(handshake, call, {**request, "method": wrong})
    assert refused["error"]["code"] == -32601
    assert path.read_bytes() == before
    _, accepted = test_handshake._exchange(handshake, request)
    assert accepted["result"] == {} and secret_store.resolve_api_key("work", None) is None


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ("not toml", "config"),
        (_PROVIDER, "default model"),
        (_DEFAULT, "provider"),
        (_DEFAULT + '[providers.work]\nbackend = "claude_code"\n', "claude auth logout"),
        (_DEFAULT + _PROVIDER, "secrets.toml"),
    ],
)
def test_logout_refuses_an_unknown_target_external_login_or_unsafe_rewrite(
    config: str, reason: str
) -> None:
    """Failure keeps the stored entry and never exposes the credential or the file path."""
    path = secret_store.save_secret("work", "private-key")
    before = path.read_bytes()
    paths.global_config_path().write_text(config)
    if reason == "secrets.toml":
        path.chmod(0o644)
    request = {"jsonrpc": "2.0", "id": 2, "method": "logout", "params": {"provider": "work"}}
    _, reply = test_handshake._exchange(test_handshake._init(), request)
    assert reply["error"]["code"] == -32603 and reason in reply["error"]["message"]
    assert "private-key" not in str(reply) and str(path) not in str(reply)
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", [OSError, RuntimeError])
def test_logout_never_quotes_a_failed_secrets_write(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: type[Exception]
) -> None:
    """Even an unexpected writer error can contain the text the editor must not read."""
    path = secret_store.save_secret("work", "private-key")
    secret_store.save_secret("peer", "sibling-key")
    paths.global_config_path().write_text(_DEFAULT + _PROVIDER)
    before = path.read_bytes()

    def fail(_path: pathlib.Path, text: str, **_kwargs: object) -> None:
        raise fault(text)

    monkeypatch.setattr(secret_store.portable, "atomic_write", fail)
    request = {"jsonrpc": "2.0", "id": 2, "method": "logout"}
    _, reply = test_handshake._exchange(test_handshake._init(), request)
    assert reply["error"]["code"] == -32603
    assert "sibling-key" not in str(reply) + str(capsys.readouterr())
    assert path.read_bytes() == before


@pytest.mark.parametrize("bound", [True, False])
def test_logout_tries_only_bound_revocation_and_removes_even_on_issuer_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bound: bool
) -> None:
    """The client cannot choose an endpoint or receive the issuer's failure text."""
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        _DEFAULT
        + _PROVIDER
        + """
auth_style = "bearer"
[providers.work.oauth]
issuer = "https://login.example"
client_id = "client"
authorization_endpoint = "https://login.example/authorize"
token_endpoint = "https://login.example/token"
revocation_endpoint = "https://login.example/revoke"
redirect_uri = "http://127.0.0.1:0/auth/callback"
"""
    )
    entry = layer.load_effective(pathlib.Path.cwd()).config.providers["work"]
    assert isinstance(entry, provider_config.AnthropicProviderEntry)
    token = oauth_protocol.TokenGrant("access-key", "refresh-key", 3600)
    grant = oauth.stored_grant_for(token, entry, now=time.time())
    secret_store.save_oauth_grant(
        "work", grant if bound else dataclasses.replace(grant, binding="old")
    )
    requests: list[tuple[str, str]] = []

    def refuse(method: str, url: str, **_kwargs: object) -> httpx2.Response:
        requests.append((method, url))
        return httpx2.Response(
            500, text="issuer error: access-key", request=httpx2.Request(method, url)
        )

    monkeypatch.setattr(transport, "http_request", refuse)
    init = {"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": _V2}
    params = {"revocation_endpoint": "https://other.example/revoke"}
    call = {"jsonrpc": "2.0", "method": "auth/logout", "id": 2, "params": params}
    _, reply = test_handshake._exchange(init, call)
    assert reply == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert capsys.readouterr() == ("", "")
    assert requests == ([("POST", "https://login.example/revoke")] if bound else [])
    assert secret_store.load_oauth_grant("work") is None
