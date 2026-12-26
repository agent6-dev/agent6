# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 mcp add` signs in when the server asks, and `agent6 mcp remove` signs out first."""

from __future__ import annotations

import pathlib
from collections.abc import Iterator

import pytest

from agent6 import paths
from agent6.config import layer, mcp_sign_in
from agent6.ui.cli import connect_oauth
from tests import mcp_peer
from tests import mcp_sign_in_env as env


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[env.Fakes]:
    # `mcp add` takes the default flow: no browser here, so it reads the pasted address.
    monkeypatch.setattr(connect_oauth, "gui_browser_available", lambda: False)
    yield from env.serve(monkeypatch, tmp_path)


def _add(
    fakes: env.Fakes,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *flags: str,
    answers: list[env.Answer],
) -> tuple[int, str, str]:
    argv = ["mcp", "add", env.NAME, "--url", fakes.url, *flags]
    return env.drive(capsys, monkeypatch, argv, answers)


def _entry(tmp_path: pathlib.Path) -> dict[str, object] | None:
    """Return the server's entry as the global config file holds it, read back."""
    servers = layer.load_effective(tmp_path).config.mcp.servers
    srv = servers.get(env.NAME)
    return None if srv is None else {"url": srv.url, "oauth_client_id": srv.oauth_client_id}


def test_add_signs_in_lists_the_tools_then_writes_the_entry_and_the_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, out, _err = _add(fakes, capsys, monkeypatch, answers=["y", env.paste])
    assert code == 0
    assert f"MCP server s at {fakes.url} asks for a sign-in." in out
    assert "\ns: 1 tool\n" in out
    assert out.index("s: 1 tool") < out.index("written to the global config.")
    assert out.rstrip().endswith("Signed in. The token lasts 1h 0min; agent6 refreshes it.")
    assert _entry(tmp_path) == {"url": fakes.url, "oauth_client_id": ""}
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-1"
    assert "at-1" not in out and "rt-1" not in out


@pytest.mark.parametrize("wire", [env.LEGACY, env.MODERN])
def test_add_signs_in_to_a_server_that_asks_past_its_initialize(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    wire: str,
) -> None:
    """`auth/scope-step-up`: the add asked with one `initialize`, which got no 401.

    It then failed with `needs a sign-in: run agent6 connect mcp.s`, for an entry not written.
    """
    fakes.wire = wire
    code, out, _err = _add(fakes, capsys, monkeypatch, answers=["y", env.paste])
    assert code == 0
    assert "\ns: 1 tool\n" in out
    assert _entry(tmp_path) == {"url": fakes.url, "oauth_client_id": ""}
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-1"
    assert ("initialize" in fakes.methods) is (wire == env.LEGACY)


def test_add_of_a_server_on_a_closed_port_says_so_and_writes_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.close_mcp()
    assert _add(fakes, capsys, monkeypatch, answers=[]) == (
        1,
        "",
        "ERROR: server 's' unreachable (ConnectError)\n       nothing was written to config.\n",
    )
    assert _entry(tmp_path) is None


@pytest.mark.parametrize(
    ("refuse", "wanted", "said"),
    [
        (True, "", "server 's' returned HTTP 401"),
        (False, "files:write", "server 's' wants more access (scopes: files:write)"),
    ],
)
def test_add_names_no_command_when_the_server_refuses_the_new_token(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    refuse: bool,
    wanted: str,
    said: str,
) -> None:
    """The text ended in `run agent6 connect mcp.s`, which finds no entry to sign in to."""
    fakes.wire, fakes.refuse_tokens, fakes.wanted = env.LEGACY, refuse, wanted
    code, out, err = _add(fakes, capsys, monkeypatch, answers=["y", env.paste])
    assert code == 1
    assert err == (
        f"{env.PASTE}[agent6] connecting to {fakes.url} ...\n"
        f"ERROR: s did not answer: {said}\n"
        "       nothing was written to config.\n"
    )
    assert "agent6 connect" not in out + err
    assert fakes.tokens[-1] == "Bearer at-1"
    assert _entry(tmp_path) is None
    assert env.stored() is None


@pytest.mark.usefixtures("fakes")
def test_add_names_no_command_for_a_401_that_comes_after_the_first_question(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server asked for no sign-in at the first start and answered the second with 401."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:

        def listed_once(_request: mcp_peer.Message) -> mcp_peer.Reply:
            if peer.methods.count("tools/list") > 1:
                return 401, b"the trial is over"
            return 200, {"result": {"tools": []}}

        peer.answers["tools/list"] = listed_once
        assert peer.spec.http is not None
        url = peer.spec.http.url
        said = env.drive(capsys, monkeypatch, ["mcp", "add", env.NAME, "--url", url])
    assert said == (
        1,
        "",
        f"[agent6] connecting to {url} ...\n"
        "ERROR: s did not answer: server 's' returned HTTP 401: the trial is over\n"
        "       nothing was written to config.\n",
    )
    assert _entry(tmp_path) is None


@pytest.mark.parametrize("stop", ["declined", "wrong state", "no tools"])
def test_a_stopped_sign_in_or_probe_writes_neither_the_entry_nor_the_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    def fail_after(printed: str) -> str:
        fakes.status = 500  # the sign-in completes; the probe's requests then fail
        return env.paste(printed)

    answers: dict[str, list[env.Answer]] = {
        "declined": ["n"],
        "wrong state": ["y", lambda printed: env.browse(printed, state="forged")],
        "no tools": ["y", fail_after],
    }
    code, _out, err = _add(fakes, capsys, monkeypatch, answers=answers[stop])
    assert code == 1
    assert "nothing was written to config." in err
    assert _entry(tmp_path) is None
    assert env.stored() is None
    if stop == "declined":
        assert fakes.count("auth") == 0


def test_add_with_a_hand_registered_client_writes_the_key_and_registers_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flags = ("--oauth-client-id", "hand-1")
    code, _out, _err = _add(fakes, capsys, monkeypatch, *flags, answers=["y", env.paste])
    assert code == 0
    assert _entry(tmp_path) == {"url": fakes.url, "oauth_client_id": "hand-1"}
    stored = env.stored()
    assert stored is not None and stored.client_id == "hand-1"
    assert "POST /register" not in fakes.paths("auth")


def test_add_of_a_server_that_asks_for_no_sign_in_stores_none_and_says_nothing_of_one(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mcp add` reports no sign-in state nobody asked about; `connect mcp.<name>` does."""
    fakes.status = 200
    code, out, _err = _add(fakes, capsys, monkeypatch, answers=[])
    assert code == 0
    assert out.startswith("\ns: 1 tool\n")
    assert "sign-in" not in out
    assert _entry(tmp_path) == {"url": fakes.url, "oauth_client_id": ""}
    assert env.stored() is None
    assert fakes.count("auth") == 0


def _configured(fakes: env.Fakes) -> None:
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'[mcp.servers.{env.NAME}]\nurl = "{fakes.url}"\n', encoding="utf-8")


@pytest.mark.parametrize(
    ("revoke_status", "said"),
    [
        (200, "Signed out of MCP server 's'.\n"),
        (503, "Signed out of MCP server 's'; the sign-in service was not told: HTTP 503"),
    ],
)
def test_remove_signs_out_first_and_removes_the_entry_even_when_the_service_is_not_told(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    revoke_status: int,
    said: str,
) -> None:
    _configured(fakes)
    env.store(fakes)
    fakes.revoke_status = revoke_status
    code, out, _err = env.drive(capsys, monkeypatch, ["mcp", "remove", env.NAME])
    assert code == 0
    assert said in out
    assert out.index("Signed out") < out.index("removed s from the global config")
    assert [f["token"] for f in fakes.forms if f["path"] == "/revoke"] == [
        "stored-refresh",
        "stored-access",
    ]
    assert _entry(tmp_path) is None
    assert env.stored() is None


def test_remove_of_a_server_without_a_sign_in_says_nothing_of_one(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configured(fakes)
    code, out, _err = env.drive(capsys, monkeypatch, ["mcp", "remove", env.NAME])
    assert (code, out) == (0, "removed s from the global config\n")
    assert fakes.hits == []
    assert _entry(tmp_path) is None


def test_remove_keeps_the_entry_when_the_sign_in_cannot_be_read(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token that could not be deleted keeps its server: no token outlives its entry."""
    _configured(fakes)
    env.store(fakes)
    paths.secrets_path().chmod(0o644)
    code, _out, err = env.drive(capsys, monkeypatch, ["mcp", "remove", env.NAME])
    assert code == 1
    assert "s stays in the global config." in err
    assert _entry(tmp_path) == {"url": fakes.url, "oauth_client_id": ""}
    paths.secrets_path().chmod(0o600)
    assert isinstance(mcp_sign_in.load(env.NAME), mcp_sign_in.SignIn)
