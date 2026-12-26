# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Live credential checks and token life in `agent6 connect --status`."""

from __future__ import annotations

import dataclasses
import pathlib
import subprocess
import time
import tomllib

import httpx2
import pytest

from agent6 import paths
from agent6.config import provider_config, secret_store
from agent6.providers import oauth, oauth_protocol, transport
from agent6.ui.cli import connect_mcp, connect_status
from agent6.ui.cli import entry as cli_entry
from agent6.ui.cli import parser as cli_parser


@pytest.fixture
def status_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.parametrize("credential", ["key", "command"])
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (200, "verified"),
        (401, "refused: HTTP 401"),
        (403, "refused: HTTP 403"),
        (503, "refused: HTTP 503"),
        ("connection", "unreachable: connection refused"),
        ("timeout", "unreachable: timed out"),
    ],
)
def test_status_probes_keys_and_command_tokens(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    credential: str,
    response: int | str,
    expected: str,
) -> None:
    """A status row probes once, reports the reply and bounds both command and request time."""
    command = 'token_command = ["mint-token"]\n' if credential == "command" else ""
    status_config.write_text(
        '[providers.work]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n' + command
    )
    secret_store.save_secret("work", "stored-secret")
    commands: list[list[str]] = []
    requests: list[str] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(argv)
        assert kwargs["timeout"] == 7.0
        return subprocess.CompletedProcess(argv, 0, stdout="command-secret\n", stderr="")

    def request(
        method: str, url: str, *, headers: dict[str, str], timeout: float
    ) -> httpx2.Response:
        requests.append(url)
        assert method == "GET" and timeout == 7.0
        token = "command-secret" if credential == "command" else "stored-secret"
        assert headers["authorization"] == f"Bearer {token}"
        if response == "connection":
            raise httpx2.ConnectError("connection refused")
        if response == "timeout":
            raise httpx2.ReadTimeout("timed out")
        assert isinstance(response, int)
        return httpx2.Response(response, json={"data": {}}, request=httpx2.Request(method, url))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status"]) == 0
    output = capsys.readouterr()
    assert output.out.splitlines()[1].endswith(expected)
    assert output.out.splitlines()[0].split() == [
        "name",
        "backend",
        "authentication",
        "state",
        "live",
        "plan",
    ]
    assert requests == ["https://openrouter.ai/api/v1/key"]
    assert commands == ([["mint-token"]] if credential == "command" else [])
    assert "stored-secret" not in output.out + output.err
    assert "command-secret" not in output.out + output.err


@pytest.mark.parametrize("kind", ["chatgpt", "issuer", "exchange"])
@pytest.mark.parametrize("response", [200, 401])
def test_status_renews_an_expired_sign_in_before_the_live_check(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    response: int,
) -> None:
    """An expired access token read "expired" and "refused: HTTP 401" while a run renewed it."""
    backend = "chatgpt" if kind == "chatgpt" else "openai"
    config = f'[providers.work]\nbackend = "{backend}"\n'
    if kind != "chatgpt":
        config += (
            'base_url = "https://models.example/v1"\n'
            '[providers.work.oauth]\nissuer = "https://login.example"\n'
            'client_id = "agent6"\ntoken_endpoint = "https://login.example/token"\n'
            'authorization_endpoint = "https://login.example/auth"\n'
        )
    if kind == "exchange":
        config += '[providers.work.oauth.exchange]\nendpoint = "https://login.example/exchange"\n'
    status_config.write_text(config)
    raw = tomllib.loads(config)["providers"]["work"]
    entry = (
        provider_config.ChatGPTProviderEntry.model_validate(raw)
        if kind == "chatgpt"
        else provider_config.OpenAIProviderEntry.model_validate(raw)
    )
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("access-secret", "refresh-secret", 3600), entry, now=1000
    )
    grant = dataclasses.replace(
        grant,
        account_id="account-7",
        exchange_access_token="exchanged-secret" if kind == "exchange" else "",
        exchange_issued_at=1000 if kind == "exchange" else 0,
        exchange_expires_at=4600 if kind == "exchange" else None,
    )
    secret_store.save_oauth_grant("work", grant)
    monkeypatch.setattr(time, "time", lambda: 5000.0)
    fresh = "fresh-exchanged" if kind == "exchange" else "fresh-access"
    token_url = oauth.profile_for(entry).token_endpoint
    requests: list[tuple[str, str]] = []

    def request(
        method: str, url: str, *, headers: dict[str, str], timeout: float, **_: object
    ) -> httpx2.Response:
        requests.append((method, url))
        sent = httpx2.Request(method, url)
        if url == token_url:
            renewed = {"access_token": "fresh-access", "refresh_token": "fresh-refresh"}
            return httpx2.Response(200, json={**renewed, "expires_in": 3600}, request=sent)
        if url.endswith("/exchange"):
            assert headers["authorization"] == "Bearer fresh-access"
            return httpx2.Response(
                200, json={"access_token": fresh, "expires_in": 3600}, request=sent
            )
        assert method == "GET" and timeout == 7.0
        if kind == "chatgpt":
            assert headers["chatgpt-account-id"] == "account-7"
        # The backend refuses the expired bearer, as it did before the renewal.
        status = response if headers["authorization"] == f"Bearer {fresh}" else 401
        body: dict[str, object] = {"data": [], "models": []}
        if url.endswith("/usage"):
            # The free usage read: the account's windows; the email in the body is never kept.
            body = {
                "email": "operator@example",
                "rate_limit": {
                    "primary_window": {"used_percent": 73.0, "reset_after_seconds": 7800}
                },
            }
        return httpx2.Response(status, json=body, request=sent)

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status", "work"]) == 0
    output = capsys.readouterr()
    row = " ".join(output.out.splitlines()[1].split())
    expected = "verified" if response == 200 else "refused: HTTP 401"
    if kind == "chatgpt" and response == 200:
        # The plan column follows a verified sign-in: the window's percent and its reset.
        expected += " 73% · resets in 2h 10min"
    assert row.endswith(f"ok account-7 refreshes on use {expected}")
    assert "operator@example" not in output.out
    endpoint = (
        "https://chatgpt.com/backend-api/codex/models?client_version=1.0.0"
        if kind == "chatgpt"
        else "https://models.example/v1/models"
    )
    exchange = [("POST", "https://login.example/exchange")] if kind == "exchange" else []
    usage = [("GET", "https://chatgpt.com/backend-api/codex/usage")] if kind == "chatgpt" else []
    # A 401 on the renewed bearer rotates it once more, as a run does: an exchange
    # profile exchanges again, any other refreshes again.
    rotation = exchange or [("POST", token_url)]
    after = usage if response == 200 else [*rotation, ("GET", endpoint)]
    assert requests == [("POST", token_url), *exchange, ("GET", endpoint), *after]
    stored = secret_store.load_oauth_grant("work")
    assert stored is not None and stored.refresh_token == "fresh-refresh"
    for secret in ("access-secret", "refresh-secret", "exchanged-secret", "fresh-"):
        assert secret not in output.out + output.err


def test_status_help_does_not_deny_the_renewal() -> None:
    """The `--status` help said "without refreshing" while the status renews an expired sign-in."""
    connect = next(
        action.choices["connect"]
        for action in cli_parser.build_parser()._actions
        if isinstance(action.choices, dict) and "connect" in action.choices
    )
    status = next(a.help or "" for a in connect._actions if "--status" in a.option_strings)
    assert "without refreshing" not in status
    assert status.startswith("List local credential state and a free live check, without spending.")


@pytest.mark.parametrize("second", [200, 401])
def test_status_rotates_a_refused_unexpired_token_once(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    second: int,
) -> None:
    """A 401 on an unexpired bearer read "refused" while a run rotated it and went on."""
    status_config.write_text('[providers.work]\nbackend = "chatgpt"\n')
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    # The sign-in's own clock is the real one, so the grant is issued now.
    start = time.time()
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("access-secret", "refresh-secret", 3600), entry, now=start
    )
    secret_store.save_oauth_grant("work", dataclasses.replace(grant, account_id="account-7"))
    monkeypatch.setattr(time, "time", lambda: start)
    token_url = oauth.profile_for(entry).token_endpoint
    requests: list[str] = []

    def request(method: str, url: str, *, headers: dict[str, str], **_: object) -> httpx2.Response:
        requests.append(url)
        sent = httpx2.Request(method, url)
        if url == token_url:
            renewed = {"access_token": "fresh-access", "refresh_token": "fresh-refresh"}
            return httpx2.Response(200, json={**renewed, "expires_in": 3600}, request=sent)
        fresh = headers["authorization"] == "Bearer fresh-access"
        body = {
            "rate_limit": {"primary_window": {"used_percent": 5.0, "reset_after_seconds": 7800}}
        }
        return httpx2.Response(second if fresh else 401, json=body, request=sent)

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status", "work"]) == 0
    row = " ".join(capsys.readouterr().out.splitlines()[1].split())
    models = "https://chatgpt.com/backend-api/codex/models?client_version=1.0.0"
    usage = ["https://chatgpt.com/backend-api/codex/usage"] if second == 200 else []
    assert requests == [models, token_url, models, *usage]
    plan = "verified 5% · resets in 2h 10min"
    assert row.endswith(
        f"ok account-7 expires in 1h 0min {plan if second == 200 else 'refused: HTTP 401'}"
    )


def test_a_usage_reply_nested_deeply_reads_as_unread(
    status_config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `/usage` reply nested 100,000 deep crashed `connect --status` with RecursionError."""
    status_config.write_text('[providers.work]\nbackend = "chatgpt"\n')
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    start = time.time()
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("access-secret", "refresh-secret", 3600), entry, now=start
    )
    secret_store.save_oauth_grant("work", dataclasses.replace(grant, account_id="account-7"))
    monkeypatch.setattr(time, "time", lambda: start)

    def request(method: str, url: str, **_: object) -> httpx2.Response:
        deep = "[" * 100_000 + "]" * 100_000
        text = deep if url.endswith("/usage") else '{"models": []}'
        return httpx2.Response(200, text=text, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status", "work"]) == 0
    row = " ".join(capsys.readouterr().out.splitlines()[1].split())
    assert row.endswith("verified unread: the value is nested 100000 levels deep; the limit is 100")


def test_status_names_an_unreachable_token_endpoint_unreachable(
    status_config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A renewal that could not reach the token endpoint read "refused"."""
    status_config.write_text('[providers.work]\nbackend = "chatgpt"\n')
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("access-secret", "refresh-secret", 3600), entry, now=1000
    )
    secret_store.save_oauth_grant("work", grant)
    monkeypatch.setattr(time, "time", lambda: 5000.0)

    def request(method: str, url: str, **_: object) -> httpx2.Response:
        assert method == "POST"
        raise httpx2.ConnectError("connection refused")

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status", "work"]) == 0
    row = " ".join(capsys.readouterr().out.splitlines()[1].split())
    token_url = oauth.profile_for(entry).token_endpoint
    assert row.endswith(f"unreachable: could not reach {token_url}: connection refused")


@pytest.mark.parametrize("signed_in", [True, False])
def test_status_checks_claude_code_login_without_a_model_call(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signed_in: bool,
) -> None:
    """Claude Code uses the configured binary's login check, never a model invocation."""
    status_config.write_text(
        '[providers.claude]\nbackend = "claude_code"\nbinary = "claude-work"\n'
    )
    commands: list[list[str]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(argv)
        assert kwargs["timeout"] == 7.0
        return subprocess.CompletedProcess(
            argv,
            0 if signed_in else 1,
            stdout=b'{"loggedIn": true}' if signed_in else b'{"loggedIn": false}',
            stderr=b"",
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert cli_entry.main(["connect", "--status"]) == 0
    row = capsys.readouterr().out.splitlines()[1]
    if signed_in:
        assert row.endswith("verified")
    else:
        assert "refused: Claude Code is not signed in" in row
    assert commands == [["claude-work", "auth", "status", "--json"]]


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ('backend = "chatgpt"\n', "missing"),
        ('backend = "anthropic"\n', "key unset"),
        ('backend = "openai"\napi_key_env = "CST_UNSET_KEY"\n', "key unset"),
        (
            'backend = "openai"\ndeployment = "azure"\nauth_style = "none"\n'
            'base_url = "https://azure.example"\nextra_query = {api-version = "2025-01-01"}\n',
            "no /models listing for this deployment",
        ),
    ],
)
def test_status_skips_without_credentials_or_listing(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: str,
    reason: str,
) -> None:
    """A missing credential or listing never sends a request and gives a skip reason."""
    status_config.write_text("[providers.work]\n" + config)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a skipped provider must not send a request")

    monkeypatch.setattr(transport, "http_request", forbidden)
    assert cli_entry.main(["connect", "--status"]) == 0
    assert capsys.readouterr().out.splitlines()[1].endswith(f"skipped: {reason}")


@pytest.mark.parametrize("backend", ["openai", "responses"])
@pytest.mark.parametrize(("reply", "live"), [(200, "verified"), (401, "refused: HTTP 401")])
def test_status_checks_a_provider_a_run_calls_without_a_key(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    reply: int,
    live: str,
) -> None:
    """An entry that names no key read "key unset" and was skipped, and a run started on it."""
    url = "http://localhost:11434/v1"
    status_config.write_text(f'[providers.local]\nbackend = "{backend}"\nbase_url = "{url}"\n')
    sent: list[tuple[str, dict[str, str]]] = []

    def request(
        method: str, url: str, *, headers: dict[str, str], timeout: float
    ) -> httpx2.Response:
        sent.append((url, headers))
        return httpx2.Response(reply, json={"data": []}, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status"]) == 0
    row = capsys.readouterr().out.splitlines()[1]
    assert " ".join(row.split()) == f"local {backend} none ok {live}"
    assert sent == [(url + "/models", {})]


def test_status_with_nothing_configured_says_so_in_one_line(
    status_config: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty status printed a header row over no rows."""
    status_config.write_text("")
    assert cli_entry.main(["connect", "--status"]) == 0
    assert capsys.readouterr().out == (
        "no providers configured. Set one up with `agent6 connect <provider>`.\n"
    )


def test_status_rows_are_sorted_by_name(
    status_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rows followed the config file, so a provider stood where its table was written."""
    status_config.write_text(
        "".join(
            f'[providers.{name}]\nbackend = "openai"\nauth_style = "none"\n'
            'base_url = "http://127.0.0.1:1/v1"\n'
            for name in ("work", "local", "azure-east")
        )
        + "[mcp]\nenabled = true\n"
        + "".join(
            f'[mcp.servers.{name}]\nurl = "https://{name}.example.invalid/mcp"\n'
            for name in ("wiki", "bugs")
        )
    )

    def state(*_: object) -> str:
        return "signed in"

    def listing(*_: object) -> tuple[bool, str]:
        return True, ""

    monkeypatch.setattr(connect_status, "_live_status", state)
    monkeypatch.setattr(connect_mcp, "stored_state", state)
    monkeypatch.setattr(connect_mcp, "tool_listing", listing)
    assert cli_entry.main(["connect", "--status"]) == 0
    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert names == ["name", "azure-east", "local", "work", "mcp.bugs", "mcp.wiki"]


@pytest.mark.parametrize("config", ["", '[providers.work]\nbackend = "anthropic"\n'])
def test_status_of_a_provider_that_is_not_configured_exits_2(
    status_config: pathlib.Path, capsys: pytest.CaptureFixture[str], config: str
) -> None:
    """`connect TYPO --status` warned and exited 0, so a script read success."""
    status_config.write_text(config)
    assert cli_entry.main(["connect", "typo", "--status"]) == 2
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "ERROR: provider 'typo' is not configured.\n")


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("work", "is not valid TOML"),
        ("", "is not valid TOML"),
        ("typo", "provider 'typo' is not configured."),
    ],
)
def test_status_with_unreadable_secrets_exits_2(
    status_config: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    said: str,
) -> None:
    """An unreadable secrets file exited 0, and once hid that a typo names no provider."""
    status_config.write_text('[providers.work]\nbackend = "anthropic"\n')
    secret_store.save_secret("work", "stored-secret")
    paths.secrets_path().write_text("not toml")
    assert cli_entry.main(["connect", *([name] if name else []), "--status"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("ERROR: ") == 1 and said in captured.err


@pytest.mark.parametrize("name", ["work", ""])
def test_status_with_an_unreadable_config_exits_2(
    status_config: pathlib.Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """`connect NAME --status` printed the config error and exited 0, so a script read success."""
    status_config.write_text("not toml")
    assert cli_entry.main(["connect", *([name] if name else []), "--status"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("ERROR: ") and captured.err.count(str(status_config)) == 1


@pytest.mark.parametrize(
    ("remaining", "expected"),
    [
        (14367 * 60, "expires in 9d 23h"),
        (192 * 60, "expires in 3h 12min"),
        (42 * 60, "expires in 42min"),
        (0, "refreshes on use"),
    ],
)
def test_status_token_life_uses_the_largest_two_units(
    monkeypatch: pytest.MonkeyPatch, remaining: int, expected: str
) -> None:
    """A token's life uses days and hours, hours and minutes, or minutes; a spent one renews."""
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("access-secret", "refresh-secret", remaining), entry, now=1000
    )
    secret_store.save_oauth_grant("work", grant)
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    _, state = connect_status.credential_status("work", entry, secret_store.load_secrets())
    assert state == f"ok {expected}"
