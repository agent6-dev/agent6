# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 connect mcp.<name>` through the real entry point, over a fake server and service."""

from __future__ import annotations

import base64
import dataclasses
import json
import pathlib
import socket
import sys
import threading
from collections.abc import Iterator
from typing import Any
from urllib import parse

import httpx2
import pytest

from agent6 import __version__, paths
from agent6.config import mcp_sign_in, provider_config
from agent6.providers import oauth_discovery, oauth_guard, oauth_mcp
from agent6.ui.cli import completers, connect_mcp, connect_oauth
from tests import mcp_peer
from tests import mcp_sign_in_env as env


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[env.Fakes]:
    yield from env.serve(monkeypatch, tmp_path)


# Refusals, before anything is dialled


@pytest.mark.parametrize(
    ("args", "name", "error"),
    [
        ((), "nope", "no MCP server named 'nope'; servers with a url: fixed, plain, s"),
        ((), "tool", "MCP server 'tool' runs as a command and takes credentials from its"),
        ((), "fixed", "MCP server 'fixed' sends the token in $MCP_TOKEN"),
        ((), "plain", "MCP server 'plain' has a plain http url off this machine"),
        (("--flow", "device"), env.NAME, "--flow device: an MCP sign-in has no device flow"),
        (("--repo",), env.NAME, "--repo: an MCP sign-in writes no config"),
        (("--status",), "tool", "MCP server 'tool' runs as a command"),
        (("--status", "--repo"), env.NAME, "--status cannot combine with --repo."),
    ],
)
def test_a_refusal_names_the_way_forward_and_dials_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    name: str,
    error: str,
) -> None:
    code, _out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, *args, name=name)
    assert code == 2
    assert error in err
    assert fakes.hits == []
    assert env.stored() is None


def test_an_entry_that_runs_a_command_is_refused_before_its_program_starts(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first question is a server's start, which for a command would run the program."""
    started = tmp_path / "started"
    command = json.dumps([sys.executable, "-c", f"open({str(started)!r}, 'w')"])
    config = tmp_path / "config.toml"
    config.write_text(
        f"[mcp]\nenabled = true\n[mcp.servers.tool]\ncommand = {command}\n", encoding="utf-8"
    )
    argv = ["--config", str(config), "connect", "mcp.tool"]
    assert env.drive(capsys, monkeypatch, argv) == (
        2,
        "",
        "ERROR: MCP server 'tool' runs as a command and takes credentials from its environment"
        " (mcp.servers.tool.env in secrets.toml or mcp.servers.tool.pass_env), not a sign-in\n",
    )
    assert not started.exists()
    assert fakes.hits == []


def test_a_provider_name_never_holds_the_mcp_prefix() -> None:
    """`mcp.<name>` is never a provider: a provider name cannot hold a dot."""
    assert provider_config.provider_name_refusal("mcp.s")
    assert provider_config.provider_name_refusal("mcp") == ""


def test_a_server_that_asks_for_no_sign_in_stores_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.status = 200
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--flow", "paste")
    assert code == 0
    assert out == (
        f"MCP server s at {fakes.url} answered HTTP 200 without asking for a sign-in.\n"
        "Nothing is stored.\n"
    )
    assert fakes.count("auth") == 0
    assert env.stored() is None


@pytest.mark.parametrize(("status", "expected"), [(299, 0), (300, 1), (403, 1), (500, 1)])
def test_an_error_answer_that_asks_for_no_sign_in_exits_1(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected: int,
) -> None:
    """A server that answered HTTP 500 ended `connect` with exit 0, as one that works does."""
    fakes.status = status
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--flow", "paste")
    assert (code, err) == (expected, "")
    assert out == (
        f"MCP server s at {fakes.url} answered HTTP {status} without asking for a sign-in.\n"
        "Nothing is stored.\n"
    )
    assert fakes.count("auth") == 0
    assert env.stored() is None


# The first question


@pytest.mark.parametrize(
    ("setting", "wire", "asked"),
    [
        ("auto", env.LEGACY, ["server/discover"]),
        ("auto", env.MODERN, ["server/discover"]),
        (env.LEGACY, env.LEGACY, ["initialize", "notifications/initialized", "tools/list"]),
        (env.MODERN, env.MODERN, ["tools/list"]),
    ],
)
def test_a_401_to_any_request_of_the_start_begins_the_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    wire: str,
    asked: list[str],
) -> None:
    """`auth/scope-step-up`: the server lets an `initialize` pass, or answers it HTTP 400.

    `connect` asked with one `initialize`, so it took the server for one without a sign-in.
    """
    fakes.wire = wire
    code, out, err = env.connect(
        tmp_path,
        fakes,
        capsys,
        monkeypatch,
        "--flow",
        "paste",
        answers=["y", env.paste],
        protocol_version=setting,
    )
    assert (code, err) == (0, env.PASTE)
    assert out.endswith("\ns: 1 tool.\n")
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-1"
    assert fakes.methods[: len(asked)] == asked
    assert fakes.tokens[: len(asked)] == [""] * len(asked)
    assert set(fakes.tokens[len(asked) :]) == {"Bearer at-1"}


def test_a_stored_token_is_not_sent_with_the_first_question(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that still takes the stored token is asked without it, and signs in anew."""
    env.store(fakes)
    fakes.valid = {"stored-access"}
    code, _out, _err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=[env.paste]
    )
    assert code == 0
    assert fakes.tokens == ["", *["Bearer at-1"] * 3]


def _connect_to(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    *keys: str,
) -> tuple[int, str, str]:
    """Run `agent6 connect mcp.s` over a config whose one server is at `url`."""
    config = tmp_path / "config.toml"
    entry = [f"[mcp.servers.{env.NAME}]", f'url = "{url}"', *keys]
    config.write_text("[mcp]\nenabled = true\n" + "\n".join(entry) + "\n", encoding="utf-8")
    argv = ["--config", str(config), "connect", f"mcp.{env.NAME}"]
    return env.drive(capsys, monkeypatch, argv)


@pytest.mark.usefixtures("fakes")
def test_the_first_question_is_the_start_of_a_run(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`http-standard-headers` and `request-metadata`: a bare `initialize` carried none of it."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        url = peer.spec.http.url
        code, out, err = _connect_to(tmp_path, capsys, monkeypatch, url)
    assert (code, err) == (0, "")
    assert out == (
        f"MCP server s at {url} answered HTTP 200 without asking for a sign-in.\n"
        "Nothing is stored.\n"
    )
    assert peer.methods == ["server/discover", "tools/list"]
    for request, headers in peer.seen:
        assert headers["mcp-protocol-version"] == mcp_peer.MODERN
        assert headers["mcp-method"] == request["method"]
        assert request["params"]["_meta"] == {
            mcp_peer.PREFIX + "protocolVersion": mcp_peer.MODERN,
            mcp_peer.PREFIX + "clientCapabilities": {},
            mcp_peer.PREFIX + "clientInfo": {"name": "agent6", "version": __version__},
        }
        assert "authorization" not in headers


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("version", "sent"),
    [
        (mcp_peer.LEGACY, "server/discover initialize"),
        (mcp_peer.LEGACY, "server/discover initialize notifications/initialized"),
        (mcp_peer.LEGACY, "server/discover initialize notifications/initialized tools/list"),
        (mcp_peer.MODERN, "server/discover tools/list"),
    ],
)
def test_a_401_to_each_request_after_the_discovery_begins_the_sign_in(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    sent: str,
) -> None:
    """The server answers `server/discover` without a token, and asks at the last request sent."""
    methods = sent.split()
    with mcp_peer.endpoint(version) as peer:
        peer.answers[methods[-1]] = lambda _: (401, b"")
        assert peer.spec.http is not None
        url = peer.spec.http.url
        code, out, _err = _connect_to(tmp_path, capsys, monkeypatch, url)
    # This server publishes no metadata, so the sign-in ends at its next step.
    assert (code, out) == (1, f"MCP server s at {url} asks for a sign-in.\n")
    assert peer.methods == methods


def test_a_server_on_a_closed_port_is_unreachable(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The words are the client's: the sign-in had its own, with the system's error text."""
    fakes.close_mcp()
    said = env.connect(tmp_path, fakes, capsys, monkeypatch)
    assert said == (1, "", "ERROR: server 's' unreachable (ConnectError)\n")


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("sent", "hangs_up", "said"),
    [
        (b"", False, "did not answer within 0.5s"),
        (b"content-type: text/event-stream\r\n\r\n", False, "did not answer within 0.5s"),
        (b"content-length: 9\r\n\r\n{", True, "unreachable (RemoteProtocolError)"),
    ],
    ids=["nothing", "an open stream", "half a body"],
)
def test_a_server_that_never_ends_its_answer_is_an_error_in_the_clients_words(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    sent: bytes,
    hangs_up: bool,
    said: str,
) -> None:
    """The headers of HTTP 200 alone are no answer, and no reason to exit 0.

    The wait is the entry's `startup_timeout_s`; it was that of a token request, 30 s.
    """
    held: list[socket.socket] = []
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def answer() -> None:
            peer, _ = listener.accept()
            held.append(peer)
            peer.recv(1 << 16)
            if sent:
                peer.sendall(b"HTTP/1.1 200 OK\r\n" + sent)
            if hangs_up:
                peer.shutdown(socket.SHUT_WR)

        threading.Thread(target=answer, daemon=True).start()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        shown = _connect_to(tmp_path, capsys, monkeypatch, url, "startup_timeout_s = 0.5")
    for peer in held:
        peer.close()
    assert shown == (1, "", f"ERROR: server 's' {said}\n")


@pytest.mark.parametrize("answer", ["n", "", "no", None])
def test_a_declined_continue_sends_the_sign_in_service_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: str | None,
) -> None:
    """End of input declines too."""
    answers: list[env.Answer] = [] if answer is None else [answer]
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, answers=answers)
    assert code == 1
    assert out == (
        f"MCP server s at {fakes.url} asks for a sign-in.\n"
        f"It names this sign-in service: {fakes.issuer}\n"
        "Scopes asked: files:read\nContinue? [y/N] "
    )
    assert "stopped; nothing was sent to the sign-in service" in err
    assert fakes.count("auth") == 0
    assert env.stored() is None


# The two flows


def test_a_paste_sign_in_stores_the_grant_and_lists_the_tools(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/basic-dcr` through the command: dynamic registration, PKCE, `resource`, `iss`."""
    code, out, err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y", env.paste]
    )
    assert (code, err) == (0, env.PASTE)
    stored = env.stored()
    assert stored is not None
    assert (stored.client_id, stored.access_token, stored.refresh_token) == (
        "dyn-1",
        "at-1",
        "rt-1",
    )
    assert (stored.issuer, stored.resource, stored.scope) == (fakes.issuer, fakes.url, "files:read")
    assert stored.binding == oauth_mcp.fingerprint(fakes.url, "")
    asked = next(f for f in fakes.forms if f["path"] == "/authorize")
    assert (asked["resource"], asked["scope"], asked["code_challenge_method"]) == (
        fakes.url,
        "files:read",
        "S256",
    )
    exchange = next(f for f in fakes.forms if f["path"] == "/token")
    assert (exchange["resource"], exchange["client_id"]) == (fakes.url, "dyn-1")
    assert out.endswith("Signed in. The token lasts 1h 0min; agent6 refreshes it.\ns: 1 tool.\n")
    assert env.CODE not in out and "at-1" not in out and "rt-1" not in out


@pytest.mark.parametrize(
    ("life", "refresh_token", "line"),
    [
        (3600.0, "rt", "Signed in. The token lasts 1h 0min; agent6 refreshes it."),
        (30 * 86400.0, "rt", "Signed in. The token lasts 30d 0h; agent6 refreshes it."),
        (
            30 * 86400.0,
            "",
            "Signed in. The token lasts 30d 0h; then run agent6 connect mcp.s again.",
        ),
        (None, "rt", "Signed in. The token states no expiry."),
    ],
)
def test_the_signed_in_line_words_the_token_life_as_the_state_rows_do(
    life: float | None, refresh_token: str, line: str
) -> None:
    """A token that lasts 30 days read `lasts 43200 minutes`."""
    sign_in = mcp_sign_in.SignIn(
        binding="b",
        issuer="https://auth.example.com",
        token_endpoint="https://auth.example.com/token",
        revocation_endpoint="",
        iss_supported=True,
        resource="https://mcp.example.com/mcp",
        client_id="c",
        client_secret="",
        client_auth="none",
        access_token="at",
        refresh_token=refresh_token,
        issued_at=1000.0,
        expires_at=None if life is None else 1000.0 + life,
        scope="",
        scope_wanted="",
    )
    assert connect_mcp.signed_in_line("s", sign_in) == line


def test_a_browser_sign_in_takes_the_redirect_on_the_real_listener(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []

    def stand_in(url: str) -> bool:
        opened.append(url)
        location = httpx2.get(url, follow_redirects=False).headers["location"]
        assert httpx2.get(location).status_code == 200
        return True

    monkeypatch.setattr(connect_oauth, "open_browser", stand_in)
    code, out, err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "browser", answers=["y"]
    )
    assert (code, err) == (0, "")
    assert len(opened) == 1 and opened[0].startswith(f"{fakes.issuer}/authorize?")
    assert "Waiting for the sign-in redirect on localhost:" in out
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-1"


def test_a_taken_port_refuses_the_browser_flow_and_names_paste(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = parse.urlsplit(oauth_discovery.REDIRECT_URI).port
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", port or 0))
        taken.listen()
        code, _out, err = env.connect(
            tmp_path, fakes, capsys, monkeypatch, "--flow", "browser", answers=["y"]
        )
    assert code == 1
    assert f"port {port} is taken" in err and "sign in with --flow paste" in err
    assert env.stored() is None


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"state": "forged"}, "state"),
        ({"iss": "http://127.0.0.1:9"}, "iss"),
    ],
)
def test_a_wrong_state_or_iss_is_refused(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, str],
    refusal: str,
) -> None:
    """`auth/iss-*` through the command: a callback from another sign-in is never exchanged."""
    code, _out, err = env.connect(
        tmp_path,
        fakes,
        capsys,
        monkeypatch,
        "--flow",
        "paste",
        answers=["y", lambda printed: env.browse(printed, **changes)],
    )
    assert code == 1
    assert refusal in err
    assert "/token" not in " ".join(fakes.paths("auth"))
    assert env.stored() is None


def test_the_listener_refuses_a_redirect_that_names_another_issuer(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/iss-*` at the listener: the forged redirect gets a 400 and is never exchanged."""
    monkeypatch.setattr(connect_oauth, "CALLBACK_WAIT_S", 1.0)
    answered: list[int] = []

    def stand_in(url: str) -> bool:
        location = httpx2.get(url, follow_redirects=False).headers["location"]
        answered.append(httpx2.get(env.changed(location, iss="http://127.0.0.1:9")).status_code)
        return True

    monkeypatch.setattr(connect_oauth, "open_browser", stand_in)
    code, _out, err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "browser", answers=["y"]
    )
    assert (code, answered) == (1, [400])
    assert "no sign-in code came back" in err
    assert "POST /token" not in fakes.paths("auth")
    assert env.stored() is None


# Registration


def test_a_client_metadata_document_is_used_when_the_service_fetches_one(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/basic-cimd` through the command."""
    fakes.metadata = {"client_id_metadata_document_supported": True}
    code, _out, _err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y", env.paste]
    )
    assert code == 0
    stored = env.stored()
    assert stored is not None and stored.client_id == oauth_discovery.CLIENT_METADATA_URL
    assert "POST /register" not in fakes.paths("auth")


@pytest.mark.parametrize(
    ("methods", "answers", "auth"),
    [
        (["none"], ["y", env.paste], ("none", "")),
        (["client_secret_basic"], ["y", "hand-secret", env.paste], ("basic", "hand-secret")),
        (["client_secret_post"], ["y", "hand-secret", env.paste], ("form", "hand-secret")),
    ],
)
def test_a_client_registered_by_hand_is_asked_for_its_secret_only_when_the_service_wants_one(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    methods: list[str],
    answers: list[env.Answer],
    auth: tuple[str, str],
) -> None:
    """`auth/pre-registration` and `auth/token-endpoint-auth-*` through the command."""
    fakes.metadata = {"token_endpoint_auth_methods_supported": methods}
    code, out, _err = env.connect(
        tmp_path,
        fakes,
        capsys,
        monkeypatch,
        "--flow",
        "paste",
        answers=answers,
        oauth_client_id="hand-1",
    )
    assert code == 0
    stored = env.stored()
    assert stored is not None
    assert (stored.client_id, stored.client_auth, stored.client_secret) == ("hand-1", *auth)
    assert stored.binding == oauth_mcp.fingerprint(fakes.url, "hand-1")
    assert "POST /register" not in fakes.paths("auth")
    assert "hand-secret" not in out
    exchange = next(f for f in fakes.forms if f["path"] == "/token")
    if auth[0] == "basic":
        assert exchange["authorization"].startswith("Basic ")
    if auth[0] == "form":
        assert exchange["client_secret"] == "hand-secret"


def test_a_service_with_no_way_to_register_names_oauth_client_id(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.metadata = {"registration_endpoint": None}
    code, _out, err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y"]
    )
    assert code == 1
    assert "it needs a client registered by hand (oauth_client_id)" in err
    assert "GET /authorize" not in fakes.paths("auth")
    assert env.stored() is None


def test_metadata_that_names_another_server_is_refused(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/resource-mismatch` through the command: refused before the question."""
    fakes.resource = {"resource": "http://127.0.0.1:9/other"}
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, answers=["y"])
    assert code == 1
    assert "Continue?" not in out
    assert fakes.count("auth") == 0


# Asking again


@pytest.mark.parametrize(
    "issuer", ["http://auth.example.com", "https://user@auth.example.com", "ftp://127.0.0.1"]
)
def test_a_sign_in_service_the_guard_refuses_is_refused_before_the_question(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    issuer: str,
) -> None:
    fakes.resource = {"authorization_servers": [issuer]}
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, answers=["y"])
    assert code == 1
    assert "Continue?" not in out
    assert "issuer" in err
    assert fakes.count("auth") == 0


def test_an_authorization_address_a_terminal_would_act_on_is_refused_unshown(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.metadata = {"authorization_endpoint": f"{fakes.issuer}/authorize\x1b[2J\u202e"}
    code, out, err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y"]
    )
    assert code == 1
    assert "holds a character other than printable ASCII" in err
    assert "\x1b" not in out + err and "\u202e" not in out + err
    assert "Open this URL" not in out
    assert "GET /authorize" not in fakes.paths("auth")


@pytest.mark.parametrize(("tail", "asked"), [("x" * 5000, True), ("\x1b[2J\u202e" * 500, False)])
def test_a_hostile_issuer_is_shown_bounded_or_refused_printable(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tail: str,
    asked: bool,
) -> None:
    """A long issuer is shown cut short; one a terminal would act on is refused, escaped."""
    fakes.resource = {"authorization_servers": [f"{fakes.issuer}/{tail}"]}
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, answers=["n"])
    assert code == 1
    assert ("Continue? [y/N]" in out) is asked
    assert "\x1b" not in out + err and "\u202e" not in out + err
    assert max(len(line) for line in (out + err).splitlines()) < 400
    assert ("holds a character other than printable ASCII" in err) is not asked
    assert fakes.count("auth") == 0


def test_a_sign_in_stored_under_another_url_is_asked_about_again(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The binding, not the name, makes a stored sign-in this server's."""
    env.store(fakes, binding=oauth_mcp.fingerprint("https://elsewhere.example/mcp", ""))
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, answers=["n"])
    assert code == 1
    assert "Continue? [y/N]" in out
    assert fakes.count("auth") == 0


def test_a_second_sign_in_at_the_same_issuer_skips_the_question(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y", env.paste]
    )
    assert first[0] == 0
    fakes.valid.clear()
    code, out, _err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=[env.paste]
    )
    assert code == 0
    assert "Continue?" not in out
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-2"


def test_a_server_that_names_another_issuer_is_asked_about_again(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/authorization-server-migration` through the command."""
    first = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y", env.paste]
    )
    assert first[0] == 0
    moved = env.listen(fakes.auth_answer)
    try:
        issuer = f"http://127.0.0.1:{moved.server_port}"
        fakes.resource = {"authorization_servers": [issuer]}
        fakes.metadata = {
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/authorize",
            "token_endpoint": f"{issuer}/token",
            "registration_endpoint": f"{issuer}/register",
            "revocation_endpoint": f"{issuer}/revoke",
        }
        fakes.redirect = {"iss": issuer}
        fakes.valid.clear()
        code, out, _err = env.connect(
            tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["n"]
        )
    finally:
        moved.shutdown()
        moved.server_close()
    assert code == 1
    assert f"It names this sign-in service: {issuer}" in out
    assert "Continue? [y/N]" in out
    stored = env.stored()
    assert stored is not None and stored.issuer == fakes.issuer


def test_a_403_s_scopes_are_asked_for_at_the_next_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`auth/scope-step-up` through the command: a run stores the scopes, `connect` asks them."""
    first = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=["y", env.paste]
    )
    assert first[0] == 0
    stored = env.stored()
    assert stored is not None
    mcp_sign_in.save(env.NAME, dataclasses.replace(stored, scope_wanted="files:read files:write"))
    fakes.valid.clear()
    code, out, _err = env.connect(
        tmp_path, fakes, capsys, monkeypatch, "--flow", "paste", answers=[env.paste]
    )
    assert code == 0
    assert "Scopes asked: files:read files:write" in out
    asked = [f for f in fakes.forms if f["path"] == "/authorize"][-1]
    assert asked["scope"] == "files:read files:write"
    again = env.stored()
    assert again is not None and again.scope_wanted == ""


# The proxy sentence


@pytest.mark.parametrize("trust_env", [False, True])
def test_an_unreachable_sign_in_service_names_the_direct_dial_once_under_http_trust_env(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    trust_env: bool,
) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    closed = f"http://127.0.0.1:{env.free_port()}"
    fakes.resource = {"authorization_servers": [closed]}
    code, _out, err = env.connect(
        tmp_path,
        fakes,
        capsys,
        monkeypatch,
        "--flow",
        "paste",
        answers=["y"],
        http_trust_env=trust_env,
    )
    assert code == 1
    assert f"could not reach {closed}" in err
    assert err.count(oauth_guard.DIRECT) == (1 if trust_env else 0)


# Status


@pytest.mark.parametrize(
    ("changes", "state", "dialled"),
    [
        (None, "mcp.s: no sign-in stored", 0),
        ({}, "mcp.s: signed in (expires ", 3),
        ({"expires_at": 1.0}, "mcp.s: signed in (expired ", 0),
        ({"expires_at": 1.0, "refresh_token": ""}, "mcp.s: sign-in expired", 0),
        ({"expires_at": None}, "mcp.s: signed in (no expiry, refreshes)", 3),
    ],
)
def test_status_shows_the_stored_state_and_never_refreshes(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any] | None,
    state: str,
    dialled: int,
) -> None:
    if changes is not None:
        env.store(fakes, **changes)
    fakes.valid = {"stored-access"}
    before = pathlib.Path(tmp_path / "g").rglob("secrets.toml")
    snapshot = {p: p.read_bytes() for p in before}
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--status")
    assert code == 0
    assert out.startswith(state)
    assert fakes.count("auth") == 0
    assert fakes.count("mcp") == dialled
    if dialled:
        assert "s: 1 tool." in out
    assert {p: p.read_bytes() for p in snapshot} == snapshot


def test_status_sends_a_refused_token_once_and_never_refreshes_it(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that refuses an unexpired token gets no refresh from `--status`."""
    env.store(fakes)
    secrets_file = paths.secrets_path()
    before = secrets_file.read_bytes()
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--status")
    assert code == 0
    assert out.startswith("mcp.s: signed in (expires ")
    assert "listing the tools failed: server 's' needs a sign-in: run agent6 connect mcp.s" in err
    assert fakes.count("auth") == 0
    assert secrets_file.read_bytes() == before


def test_status_names_the_command_when_the_stored_token_lacks_a_scope(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The config holds the server here, so `agent6 connect` can ask for the scope."""
    env.store(fakes)
    fakes.valid, fakes.wanted = {"stored-access"}, "files:write"
    code, _out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--status")
    assert (code, err) == (
        0,
        "ERROR: listing the tools failed: server 's' wants more access (scopes: files:write):"
        " run agent6 connect mcp.s\n",
    )


# Sign-out


@pytest.mark.parametrize(
    ("revoke_status", "endpoint", "said"),
    [
        (200, True, "Signed out of MCP server 's'."),
        (503, True, "Signed out of MCP server 's'; the sign-in service was not told: HTTP 503"),
        (200, False, "Signed out of MCP server 's'; the sign-in service was not told: it names no"),
    ],
)
def test_logout_revokes_when_it_can_and_always_deletes(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    revoke_status: int,
    endpoint: bool,
    said: str,
) -> None:
    env.store(fakes, revocation_endpoint=f"{fakes.issuer}/revoke" if endpoint else "")
    fakes.revoke_status = revoke_status
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--logout")
    assert code == 0
    assert said in out
    assert env.stored() is None
    revoked = [f for f in fakes.forms if f["path"] == "/revoke"]
    if endpoint:
        assert [(f["token"], f["token_type_hint"], f["client_id"]) for f in revoked] == [
            ("stored-refresh", "refresh_token", "dyn-1"),
            ("stored-access", "access_token", "dyn-1"),
        ]
    else:
        assert revoked == []
    assert "stored-access" not in out and "stored-refresh" not in out


def test_logout_authenticates_a_client_with_a_secret_and_never_shows_it(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC 7009 section 2.1: a confidential client authenticates; an echo of it is scrubbed."""
    env.store(fakes, client_id="hand-1", client_auth="basic", client_secret="hand-secret")
    fakes.revoke_status, fakes.revoke_echo = 400, True
    code, out, err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--logout")
    assert code == 0
    revoked = [f for f in fakes.forms if f["path"] == "/revoke"]
    basic = base64.b64encode(b"hand-1:hand-secret").decode()
    assert [f["authorization"] for f in revoked] == [f"Basic {basic}"] * 2
    assert all("client_secret" not in f for f in revoked)
    assert "the sign-in service was not told: HTTP 400" in out
    for secret in ("hand-secret", basic, "stored-access", "stored-refresh"):
        assert secret not in out + err
    assert env.stored() is None


def test_logout_without_a_sign_in_says_so(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, out, _err = env.connect(tmp_path, fakes, capsys, monkeypatch, "--logout")
    assert code == 0
    assert "MCP server 's' has no stored sign-in." in out
    assert fakes.hits == []


# Completion


def test_completion_offers_each_url_server_beside_the_providers(
    fakes: env.Fakes, tmp_path: pathlib.Path
) -> None:
    config = env.write_config(tmp_path, fakes)
    offered = completers._complete_providers("", parsed_args=_Parsed(config=[config]))
    assert {"mcp.s", "mcp.fixed", "mcp.plain"} <= set(offered)
    assert "mcp.tool" not in offered
    assert completers._complete_providers("mcp.", parsed_args=_Parsed(config=[config])) == [
        "mcp.fixed",
        "mcp.plain",
        "mcp.s",
    ]


@dataclasses.dataclass(slots=True)
class _Parsed:
    config: list[pathlib.Path]
