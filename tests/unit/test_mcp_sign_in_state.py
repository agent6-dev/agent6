# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The stored MCP sign-in's state on `mcp list`, `check mcp` and `connect --status`."""

from __future__ import annotations

import calendar
import dataclasses
import os
import pathlib
import re
import time
from collections.abc import Iterator
from typing import Any

import pytest

from agent6 import paths
from agent6.config import mcp_sign_in
from agent6.providers import oauth_mcp
from agent6.sandbox import detect
from tests import mcp_sign_in_env as env

# 12:00 UTC on these days reads 08:30 at UTC-3:30, a zone with no daylight time.
_FUTURE = float(calendar.timegm((2030, 1, 15, 12, 0, 0)))
_PAST = float(calendar.timegm((2020, 1, 15, 12, 0, 0)))


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[env.Fakes]:
    yield from env.serve(monkeypatch, tmp_path)


@pytest.fixture
def local_zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    before = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "XST+3:30")
    time.tzset()
    yield
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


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
    ("changes", "state"),
    [
        (None, ""),
        ({"expires_at": _FUTURE}, "signed in (expires 08:30, refreshes)"),
        ({"expires_at": _PAST}, "signed in (expired 08:30, refreshes)"),
        ({"expires_at": _PAST, "refresh_token": ""}, "sign-in expired"),
        ({"expires_at": None, "refresh_token": ""}, "signed in (no expiry)"),
    ],
)
@pytest.mark.usefixtures("local_zone")
def test_mcp_list_shows_the_sign_in_in_local_time_and_dials_nothing(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any] | None,
    state: str,
) -> None:
    if changes is not None:
        env.store(fakes, **changes)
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
        r" approve: \w+, signed in \(expires \d\d:\d\d, refreshes\)",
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
    ("changes", "row", "refreshed"),
    [
        (
            {"expires_at": _FUTURE},
            r"mcp\.s +mcp +sign-in +signed in \(expires 08:30, refreshes\) +verified",
            False,
        ),
        (
            {"expires_at": _PAST},
            r"mcp\.s +mcp +sign-in +signed in \(expired 08:30, refreshes\) +verified",
            True,
        ),
        (
            {"expires_at": _PAST, "refresh_token": ""},
            r"mcp\.s +mcp +sign-in +sign-in expired"
            r" +failed: server 's' needs a sign-in: run agent6 connect mcp\.s",
            False,
        ),
    ],
)
@pytest.mark.usefixtures("local_zone")
def test_connect_status_has_a_row_per_signed_in_server_with_the_checks_answer(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
    row: str,
    refreshed: bool,
) -> None:
    env.store(fakes, **changes)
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


def test_connect_status_has_no_row_for_a_server_without_a_sign_in(
    fakes: env.Fakes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = [*_only_s(tmp_path, fakes), "connect", "--status"]
    code, out, _err = env.drive(capsys, monkeypatch, argv)
    assert (code, out.split()) == (
        0,
        ["name", "backend", "authentication", "state", "live", "plan"],
    )
    assert fakes.hits == []
