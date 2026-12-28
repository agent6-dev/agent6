# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The stored MCP sign-in's state on `mcp list`, `check mcp` and `connect --status`."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import time
from collections.abc import Iterator
from typing import Any

import pytest

from agent6 import paths
from agent6.config import mcp_sign_in, secret_store
from agent6.providers import oauth_mcp
from agent6.sandbox import detect
from tests import mcp_sign_in_env as env

# Expiry offsets from now, each 30 s inside its whole minute: a slow test reads the same words.
_HOUR_OUT = 3600.0 - 30
_MONTH_OUT = 30 * 86400.0 - 30
_TWO_HOURS_PAST = -7200.0 + 30


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[env.Fakes]:
    yield from env.serve(monkeypatch, tmp_path)


def _store(fakes: env.Fakes, offset: float | None, **changes: Any) -> None:
    """Store the sign-in expiring `offset` seconds from now; None stores no expiry."""
    env.store(fakes, expires_at=None if offset is None else time.time() + offset, **changes)


def _only_s(tmp_path: pathlib.Path, fakes: env.Fakes) -> list[str]:
    """Return the `--config` flag of a config holding only the fake server: nothing else dials."""
    path = tmp_path / "only-s.toml"
    path.write_text(
        f'[mcp]\nenabled = true\n[mcp.servers.{env.NAME}]\nurl = "{fakes.url}"\n'
        f'protocol_version = "{env.LEGACY}"\n',
        encoding="utf-8",
    )
    return ["--config", str(path)]


@pytest.mark.parametrize(
    ("stored", "state"),
    [
        (None, ""),
        ((_HOUR_OUT, {}), "signed in (expires in 1h 0min, refreshes)"),
        ((_MONTH_OUT, {}), "signed in (expires in 30d 0h, refreshes)"),
        ((_HOUR_OUT, {"refresh_token": ""}), "signed in (expires in 1h 0min)"),
        ((_TWO_HOURS_PAST, {}), "signed in (expired 2h 0min ago, refreshes)"),
        ((_TWO_HOURS_PAST, {"refresh_token": ""}), "sign-in expired"),
        ((None, {"refresh_token": ""}), "signed in (no expiry)"),
    ],
)
def test_mcp_list_shows_how_long_the_sign_in_lasts_and_dials_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stored: tuple[float | None, dict[str, Any]] | None,
    state: str,
) -> None:
    """A sign-in's expiry reads as a duration, as a provider's does: a clock time names no day."""
    if stored is not None:
        _store(fakes, stored[0], **stored[1])
    config = env.write_config(tmp_path, fakes)
    code, out, _err = env.drive(capsys, monkeypatch, ["--config", str(config), "mcp", "list"])
    assert code == 0
    after_s = out.split(f"  {env.NAME:<16} connect {fakes.url}\n", 1)[1].splitlines()[0]
    assert after_s == (f"  {'':<16} {state}" if state else f"  {'tool':<16} spawn   true")
    assert (
        f"  {'fixed':<16} connect https://mcp.example.com/mcp\n  {'':<16} token from $MCP_TOKEN\n"
        in out
    )
    assert fakes.hits == []


def test_mcp_list_shows_no_sign_in_for_a_server_that_sends_token_env(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `token_env` server sends that token, so a sign-in stored under its name is no state."""
    env.store(fakes)
    stored = env.stored()
    assert stored is not None
    bound = oauth_mcp.fingerprint("https://mcp.example.com/mcp", "")
    mcp_sign_in.save("fixed", dataclasses.replace(stored, binding=bound))
    config = env.write_config(tmp_path, fakes)
    code, out, _err = env.drive(capsys, monkeypatch, ["--config", str(config), "mcp", "list"])
    assert code == 0
    fixed = (
        f"  {'fixed':<16} connect https://mcp.example.com/mcp\n  {'':<16} token from $MCP_TOKEN\n"
    )
    assert f"{fixed}  plain " in out


def test_mcp_list_says_why_a_sign_in_cannot_be_read(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env.store(fakes)
    paths.secrets_path().chmod(0o644)
    config = env.write_config(tmp_path, fakes)
    code, out, _err = env.drive(capsys, monkeypatch, ["--config", str(config), "mcp", "list"])
    paths.secrets_path().chmod(0o600)
    assert code == 0
    assert f"  {'':<16} sign-in unreadable: " in out


@pytest.fixture
def probed(fakes: env.Fakes, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Let `check mcp` probe without a jail: a `url` server runs in agent6's own process.

    The workspace sits beside the config home, not above it: a run refuses a workspace that
    holds agent6's private files.
    """
    del fakes  # set up first, so the workspace below replaces its cwd
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(detect, "probed_environment", object)

    def _full(_requested: str, _env: object) -> str:
        return "full"

    monkeypatch.setattr(detect, "resolve_isolation", _full)


@pytest.mark.usefixtures("probed")
def test_check_mcp_names_the_sign_in_a_401_needs(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = [*_only_s(tmp_path, fakes), "check", "mcp"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert code == 1
    assert "[FAIL] mcp.s: server 's' needs a sign-in: run agent6 connect mcp.s\n" in out
    assert fakes.count("auth") == 0


@pytest.mark.usefixtures("probed")
def test_check_mcp_refreshes_a_stale_token_as_a_run_does_and_shows_the_new_state(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env.store(fakes, expires_at=time.time() - 10)
    argv = [*_only_s(tmp_path, fakes), "check", "mcp"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert code == 0
    row = next(line for line in out.splitlines() if line.startswith("[PASS] mcp.s: "))
    assert re.fullmatch(
        r"\[PASS\] mcp\.s: 1 tool, protocol 2025-11-25, network: remote \(not jailed\),"
        r" approve: \w+, signed in \(expires in 1h 0min, refreshes\)",
        row,
    )
    assert [f["grant_type"] for f in fakes.forms if f["path"] == "/token"] == ["refresh_token"]
    stored = env.stored()
    assert stored is not None and stored.access_token == "at-1"


@pytest.mark.usefixtures("probed")
def test_check_mcp_adds_no_state_for_a_server_without_a_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes.status = 200
    argv = [*_only_s(tmp_path, fakes), "check", "mcp"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert code == 0
    row = next(line for line in out.splitlines() if line.startswith("[PASS] mcp.s: "))
    assert re.fullmatch(
        r"\[PASS\] mcp\.s: 1 tool, protocol [^,]+, network: [^,]+, approve: \w+", row
    )


@pytest.mark.parametrize(
    ("offset", "changes", "row", "refreshed"),
    [
        (
            _HOUR_OUT,
            {},
            r"mcp\.s +mcp +sign-in +signed in \(expires in 1h 0min, refreshes\) +verified",
            False,
        ),
        (
            _MONTH_OUT,
            {},
            r"mcp\.s +mcp +sign-in +signed in \(expires in 30d 0h, refreshes\) +verified",
            False,
        ),
        (
            _TWO_HOURS_PAST,
            {},
            r"mcp\.s +mcp +sign-in +signed in \(expired 2h 0min ago, refreshes\) +verified",
            True,
        ),
        (
            _TWO_HOURS_PAST,
            {"refresh_token": ""},
            r"mcp\.s +mcp +sign-in +sign-in expired"
            r" +failed: server 's' needs a sign-in: run agent6 connect mcp\.s",
            False,
        ),
    ],
)
def test_connect_status_has_a_row_per_signed_in_server_with_the_checks_answer(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offset: float,
    changes: dict[str, Any],
    row: str,
    refreshed: bool,
) -> None:
    _store(fakes, offset, **changes)
    fakes.valid = {"stored-access"}
    argv = [*_only_s(tmp_path, fakes), "connect", "--status"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert code == 0
    lines = out.splitlines()
    assert lines[0].split() == ["name", "backend", "authentication", "state", "live", "plan"]
    assert len(lines) == 2
    assert re.fullmatch(row, lines[1])
    tokens = [f["grant_type"] for f in fakes.forms if f["path"] == "/token"]
    assert tokens == (["refresh_token"] if refreshed else [])


@pytest.mark.usefixtures("probed")
def test_private_header_on_the_sign_in_probe_and_resend_but_not_oauth(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _only_s(tmp_path, fakes)
    key = "mcp.servers.s.headers.X-Key"
    assert (
        env.drive(
            capsys, monkeypatch, [*config, "config", "set", "--secret", key, "private-header"]
        )[0]
        == 0
    )
    connect = [*config, "connect", "mcp.s"]
    code, output, err = env.drive(
        capsys, monkeypatch, [*connect, "--flow", "paste"], ["yes", env.paste]
    )
    assert code == 0, output + err
    assert fakes.tokens[0] == "" and "Bearer at-1" in fakes.tokens
    assert fakes.mcp_fields[0][1]["x-key"] == "private-header"
    assert env.stored() is not None
    fakes.valid.clear()
    before = len(fakes.tokens)
    code, output, err = env.drive(capsys, monkeypatch, [*config, "check", "mcp"])
    assert code == 0, output + err
    assert "signed in" in output and "headers from secrets.toml: X-Key" in output
    assert "private-header" not in output + err
    assert fakes.tokens[before : before + 2] == ["Bearer at-1", "Bearer at-2"]
    assert fakes.methods[before] == fakes.methods[before + 1]
    assert env.drive(capsys, monkeypatch, [*connect, "--logout"])[0] == 0
    assert env.stored() is None
    assert secret_store.load_secrets()["mcp"]["servers"]["s"] == {
        "headers": {"X-Key": "private-header"}
    }
    code, output, err = env.drive(capsys, monkeypatch, [*config, "check", "mcp"])
    assert code == 1 and "private-header" not in output + err
    assert (
        "[FAIL] mcp.s: server 's' returned HTTP 401: check [mcp.servers.s.headers] in secrets.toml;"
        " if the server supports OAuth, run agent6 connect mcp.s,"
        " headers from secrets.toml: X-Key\n"
    ) in output
    assert fakes.paths("auth") == [
        "GET /.well-known/oauth-authorization-server",
        "POST /register",
        "GET /authorize",
        "POST /token",
        "POST /token",
        "POST /revoke",
        "POST /revoke",
    ]
    assert fakes.mcp_fields[0][0] == "POST /mcp"
    assert "GET /.well-known/oauth-protected-resource/mcp" in fakes.paths("mcp")
    assert len(fakes.auth_fields) == 7
    for target, fields in fakes.mcp_fields + fakes.auth_fields:
        if target == "POST /mcp":
            assert fields["x-key"] == "private-header"
        else:
            assert "x-key" not in fields and "private-header" not in fields.values()


def _private_header() -> None:
    """Add a private header for the server beside whatever the secrets file holds."""
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(f'[mcp.servers.{env.NAME}.headers]\nX-Key = "private"\n')
    path.chmod(0o600)


@pytest.mark.usefixtures("probed")
def test_check_mcp_names_the_sign_in_that_expired_beside_a_private_header(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored sign-in is what stops the request: no header was sent, so none was refused."""
    _store(fakes, _TWO_HOURS_PAST, refresh_token="")
    _private_header()
    argv = [*_only_s(tmp_path, fakes), "check", "mcp"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert code == 1
    assert (
        "[FAIL] mcp.s: server 's' needs a sign-in: run agent6 connect mcp.s,"
        " headers from secrets.toml: X-Key\n"
    ) in out
    assert fakes.hits == []


@pytest.mark.parametrize("headers", [False, True])
def test_connect_status_has_no_row_for_a_server_without_a_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    headers: bool,
) -> None:
    if headers:
        _private_header()
    argv = [*_only_s(tmp_path, fakes), "connect", "--status"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert (code, out) == (
        0,
        "no providers configured. Set one up with `agent6 connect <provider>`.\n",
    )
    assert fakes.hits == []
