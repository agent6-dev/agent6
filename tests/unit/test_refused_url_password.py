# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The refusal of a URL shows no password: on standard error, on the web, in an editor."""

from __future__ import annotations

import json
import pathlib
import threading
from collections.abc import Callable

import pydantic
import pytest

from agent6 import paths
from agent6.config import oauth_config, sandbox_config
from agent6.providers import oauth_guard
from agent6.ui.acp import rpc, session
from agent6.ui.cli import entry
from agent6.ui.web import server
from tests.web import signin

_PROVIDER = '[providers.p]\nbackend = "openai"\nbase_url = "{base_url}"\n'
_LOCAL = _PROVIDER.format(base_url="http://127.0.0.1:9/v1")
_OAUTH = (
    _LOCAL + '[providers.p.oauth]\nissuer = "https://auth.example.com"\nclient_id = "c"\n'
    'token_endpoint = "https://auth.example.com/token"\n'
)
_NO_USERINFO = "carries userinfo (not shown); credentials never ride a URL"
_NO_PORT = ": not a URL with a valid port"
_NOT_A_HOST = (
    "is not a host: an entry is '*', a host name such as 'pypi.org', or a dot and a host name"
    " such as '.pypi.org' for the domain and its subdomains"
)
_HOST_ALONE = "an entry holds a user or a password: write the host alone,"
_REDIRECT = "http://127.0.0.1:0/cb"


def _standard_error(root: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> str:
    del root
    assert entry.cli_main(["config", "show"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    return captured.err


def _web(root: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> str:
    del capsys
    srv = server.WebServer(("127.0.0.1", 0), root, "", secret=signin.SECRET)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    conn = signin.SignedIn(srv.server_address[1], timeout=10)
    try:
        conn.request("GET", "/api/config")
        response = conn.getresponse()
        assert response.status == 422
        return json.loads(response.read())["error"]
    finally:
        conn.close()
        srv.shutdown()
        srv.server_close()
        thread.join()


def _editor(root: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> str:
    del capsys
    sessions = session.Sessions(run=lambda _current, _text: "", state_dir_for=paths.state_dir)
    with pytest.raises(rpc.RpcError) as refused:
        sessions._load_config(root)
    return refused.value.message


@pytest.mark.parametrize("surface", [_standard_error, _web, _editor])
@pytest.mark.parametrize(
    ("config", "said"),
    [
        pytest.param(
            _PROVIDER.format(base_url="http://ana:made-up-pw@llm.example.com/v1"),
            f"providers.p.base_url: base_url 'http://llm.example.com/v1' {_NO_USERINFO}\n",
            id="base_url",
        ),
        pytest.param(
            '[mcp]\nenabled = true\n[mcp.servers.s]\nurl = "https://ana:made-up-pw@mcp.example.com/x"\n',
            f"mcp.servers.s.url: url 'https://mcp.example.com/x' {_NO_USERINFO}\n",
            id="mcp",
        ),
        pytest.param(
            _LOCAL + '[providers.p.oauth]\nissuer = "https://auth.example.com"\nclient_id = "c"\n'
            'token_endpoint = "https://ana:made-up-pw@auth.example.com/token"\n',
            "providers.p.oauth.token_endpoint: oauth.token_endpoint 'https://auth.example.com/token'"
            f" {_NO_USERINFO}\n",
            id="oauth",
        ),
        pytest.param(
            _OAUTH + 'redirect_uri = "http://ana:made-up-pw@127.0.0.1:0/cb"\n',
            "providers.p.oauth.redirect_uri: oauth.redirect_uri 'http://127.0.0.1:0/cb'"
            f" {_NO_USERINFO}\n",
            id="oauth-redirect",
        ),
        pytest.param(
            _LOCAL + '[providers.p.oauth]\nissuer = "https://ana:made-up-pw@auth.example.com"\n'
            'client_id = "c"\ntoken_endpoint = "https://auth.example.com/token"\n',
            f"providers.p.oauth.issuer: oauth.issuer 'https://auth.example.com' {_NO_USERINFO}\n",
            id="oauth-issuer",
        ),
        pytest.param(
            _OAUTH + 'authorization_endpoint = "https://ana:made-up-pw@auth.example.com/a"\n',
            "providers.p.oauth.authorization_endpoint: oauth.authorization_endpoint"
            f" 'https://auth.example.com/a' {_NO_USERINFO}\n",
            id="oauth-authorization",
        ),
        pytest.param(
            _OAUTH + "authorization_endpoint = "
            '"https://auth.example.com/a?client_secret=made-up-pw&audience=x"\n',
            "providers.p.oauth.authorization_endpoint: oauth.authorization_endpoint sets the"
            " sign-in's own parameters in its query: client_secret\n",
            id="oauth-authorization-query",
        ),
        pytest.param(
            _OAUTH
            + 'device_authorization_endpoint = "https://ana:made-up-pw@auth.example.com/d"\n',
            "providers.p.oauth.device_authorization_endpoint: oauth.device_authorization_endpoint"
            f" 'https://auth.example.com/d' {_NO_USERINFO}\n",
            id="oauth-device",
        ),
        pytest.param(
            _OAUTH + 'revocation_endpoint = "https://ana:made-up-pw@auth.example.com/r"\n',
            "providers.p.oauth.revocation_endpoint: oauth.revocation_endpoint"
            f" 'https://auth.example.com/r' {_NO_USERINFO}\n",
            id="oauth-revocation",
        ),
        pytest.param(
            _OAUTH + 'device_authorization_endpoint = "https://auth.example.com/d"\n'
            '[providers.p.oauth.exchange]\nendpoint = "https://ana:made-up-pw@api.example.com/x"\n',
            "providers.p.oauth.exchange.endpoint: oauth.exchange.endpoint"
            f" 'https://api.example.com/x' {_NO_USERINFO}\n",
            id="oauth-exchange",
        ),
        pytest.param(
            _LOCAL + 'price_list_fallback = "ftp://ana:made-up-pw@prices.example.com/models"\n',
            "providers.p.price_list_fallback: price_list_fallback"
            " 'ftp://prices.example.com/models' must start with http:// or https://\n",
            id="price-list",
        ),
        pytest.param(
            '[sandbox]\nhosts = ["https://ana:made-up-pw@pypi.org"]\n',
            f"sandbox.hosts: 'https://pypi.org' {_NOT_A_HOST}\n",
            id="hosts",
        ),
        pytest.param(
            '[sandbox]\nhosts = ["https://ana:made/up-pw@pypi.org"]\n',
            f"sandbox.hosts: an entry (not shown) {_NOT_A_HOST}\n",
            id="hosts-no-port",
        ),
        pytest.param(
            '[sandbox]\nhosts = ["ana:made-up-pw@pypi.org"]\n',
            f"sandbox.hosts: {_HOST_ALONE} 'pypi.org'\n",
            id="hosts-user",
        ),
        pytest.param(
            '[sandbox]\nhosts = ["ana:made-up-pw@.pypi.org"]\n',
            f"sandbox.hosts: {_HOST_ALONE} '.pypi.org'\n",
            id="hosts-user-subdomains",
        ),
        pytest.param(
            '[telemetry]\nendpoint = "ftp://ana:made-up-pw@telemetry.example.com"\n',
            "telemetry.endpoint: [telemetry].endpoint = 'ftp://telemetry.example.com' is not an"
            " http(s) URL with a host\n",
            id="telemetry",
        ),
        pytest.param(
            '[telemetry]\nendpoint = "http://ana:made-up-pw@127.0.0.1:4318"\n',
            f"telemetry.endpoint: [telemetry].endpoint = 'http://127.0.0.1:4318' {_NO_USERINFO}:"
            " name a header in telemetry.headers and keep its value under [telemetry.headers] in"
            " secrets.toml\n",
            id="telemetry-userinfo",
        ),
        pytest.param(
            '[telemetry]\nendpoint = "https://ana:made/up-pw@telemetry.example.com"\n',
            "telemetry.endpoint: [telemetry].endpoint is not a URL with a valid port\n",
            id="telemetry-no-port",
        ),
    ],
)
def test_a_refused_config_names_the_key_and_the_host_and_no_password(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    surface: Callable[[pathlib.Path, pytest.CaptureFixture[str]], str],
    config: str,
    said: str,
) -> None:
    """The refusal printed the password it said must never ride a URL."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config, encoding="utf-8")
    text = surface(tmp_path, capsys)
    assert "up-pw" not in text and "ana" not in text.split("set in the")[0], text
    assert f"  - {said}" in text


@pytest.mark.parametrize(
    ("url", "said"),
    [
        ("ftp://ana:made-up-pw@h/v1", "base_url 'ftp://h/v1' must start with http:// or https://"),
        ("ana:made-up-pw@h/v1", "base_url 'h/v1' must start with http:// or https://"),
        ("https:ana:made-up-pw@h/v1", "base_url 'h/v1' has no host"),
        ("http://ana:made-up-pw@/v1", "base_url 'http:///v1' has no host"),
        ("http://ana:made-up-pw@{r}.h/v1", "base_url 'http://{r}.h/v1' has '{r}' in its host"),
        ("http://ana:made-up-pw@[::1]:9/v1", f"base_url 'http://[::1]:9/v1' {_NO_USERINFO}"),
        ("http://ana:made@up-pw@h/v1", f"base_url 'http://h/v1' {_NO_USERINFO}"),
        ("http://ana:made\t-up-pw@h/v1", f"base_url 'http://h/v1' {_NO_USERINFO}"),
        # A `/` in the password ends the authority before the `@`: what stands there is no port.
        ("http://ana:made/up-pw@h/v1", "invalid base_url: not a URL with a valid port"),
        ("http://ana:made-up-pw@[::1/v1", "invalid base_url: not a URL with a valid port"),
        ("https://h:99999/v1", "invalid base_url: not a URL with a valid port"),
        # Without an `@` in the authority the URL is quoted as it is.
        ("https://h/@scope/v1#f", "base_url 'https://h/@scope/v1#f' carries a fragment, which no"),
        ("HTTPS://h:0/v1?", "base_url 'HTTPS://h:0/v1?' has an invalid port"),
        ("h/v1", "base_url 'h/v1' must start with http:// or https://"),
    ],
)
def test_each_refusal_of_a_base_url_shows_it_without_userinfo(url: str, said: str) -> None:
    with pytest.raises(ValueError) as refused:
        sandbox_config.validate_base_url(url)
    assert str(refused.value).startswith(said)
    assert "up-pw" not in str(refused.value)


@pytest.mark.parametrize(
    ("url", "said"),
    [
        ("https://ana:made-up-pw@h/t", f"token 'https://h/t' {_NO_USERINFO}"),
        ("ftp://ana:made-up-pw@h/t", "token 'ftp://h/t' must start with https:// (http:// only"),
        ("https://ana:made/up-pw@h/t", "token: not a URL with a valid port"),
        ("http://h/t", "token 'http://h/t' is plain http off a loopback address; "),
    ],
)
def test_each_refusal_of_a_credential_url_shows_it_without_userinfo(url: str, said: str) -> None:
    refusal = oauth_config.credential_url_refusal(url, field="token")
    assert refusal.startswith(said) and "up-pw" not in refusal


@pytest.mark.parametrize(
    ("key", "url", "said"),
    [
        ("redirect_uri", "http://ana:made-up-pw@127.0.0.1:0/cb", f" '{_REDIRECT}' {_NO_USERINFO}"),
        ("redirect_uri", "http://ana:made/up-pw@127.0.0.1:0/cb", _NO_PORT),
        ("redirect_uri", "http://ana:made-up-pw@127.0.0.1:99999/cb", _NO_PORT),
        ("redirect_uri", "http://ana:made-up-pw@[::1/cb", _NO_PORT),
        (
            "redirect_uri",
            "https://ana:made-up-pw@127.0.0.1:0/cb",
            " 'https://127.0.0.1:0/cb' must be http://127.0.0.1 or http://[::1] with a port",
        ),
        (
            "redirect_uri",
            "http://ana:made-up-pw@app.example.com/cb",
            " 'http://app.example.com/cb' must be http://127.0.0.1 or http://[::1] with a port",
        ),
        # Without userinfo the URL is quoted as it is.
        (
            "redirect_uri",
            "http://127.0.0.1:0",
            " 'http://127.0.0.1:0' needs a path, such as /auth/callback",
        ),
        ("redirect_uri", f"{_REDIRECT}?a@b", f" '{_REDIRECT}?a@b' takes no query or fragment"),
        # A query is where a secret stands: the refusal names the parameters and quotes no URL.
        (
            "authorization_endpoint",
            "https://auth.example.com/a?state=x&client_secret=made-up-pw",
            " sets the sign-in's own parameters in its query: client_secret, state",
        ),
    ],
)
def test_each_refusal_of_a_sign_in_address_shows_it_without_userinfo(
    key: str, url: str, said: str
) -> None:
    """The refusals of `redirect_uri` quoted the password whole, and a part of it as the port.

    The refusal of a query quoted the secret in it.
    """
    table = {
        "issuer": "https://auth.example.com",
        "client_id": "c",
        "token_endpoint": "https://auth.example.com/token",
        key: url,
    }
    with pytest.raises(pydantic.ValidationError) as refused:
        oauth_config.OAuthConfig.model_validate(table)
    assert [e["msg"] for e in refused.value.errors()] == [f"Value error, oauth.{key}{said}"]


@pytest.mark.parametrize(
    ("server_url", "url", "said"),
    [
        (
            "https://mcp.example.com/mcp",
            "https://ana:made-up-pw@auth.example.com/" + "a" * 400,
            f"token {'https://auth.example.com/' + 'a' * 75!r}... {_NO_USERINFO}",
        ),
        (
            "http://127.0.0.1:9/mcp",
            "http://ana:made-up-pw@127.0.0.1:9/" + "a" * 400,
            f"token {'http://127.0.0.1:9/' + 'a' * 81!r}... {_NO_USERINFO}",
        ),
        (
            "https://mcp.example.com/mcp",
            "https://ana:made-up-pw@auth.example.com/\u202e",
            "token 'https://auth.example.com/\\u202e' holds a character other than printable ASCII",
        ),
        (
            "https://mcp.example.com/mcp",
            "https://ana:made/up-pw\u202e@auth.example.com/",
            "token holds a character other than printable ASCII",
        ),
        (
            "http://127.0.0.1:9/mcp",
            "http://ana:made/up-pw@127.0.0.1:9/",
            "token: not a URL with a valid port",
        ),
    ],
    ids=["long", "long-loopback", "character", "character-no-port", "no-port"],
)
def test_a_refused_address_of_a_sign_in_is_shown_short_and_without_userinfo(
    server_url: str, url: str, said: str
) -> None:
    """The guard shortens the address that the refusal shows, and names the scheme it was given."""
    guard = oauth_guard.Guard.for_server(server_url)
    assert guard.refusal(url, field="token") == said
