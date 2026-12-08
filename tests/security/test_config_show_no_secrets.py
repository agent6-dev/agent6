# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 config show` never prints secret material.

Not the api_key from secrets.toml, not the value of an `api_key_env` variable; the
secrets file never enters `Config`, and this pins that a show or render change cannot
start leaking it.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6.ui.cli import config_cmds

_SECRET = "sk-super-secret-do-not-print"
_ENV_SECRET = "env-secret-also-hidden"
_MCP_TOKEN = "mcp-sign-in-token-do-not-print"


@pytest.fixture
def config_home(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    home = tmp_path / "agent6-config"
    (home / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.chdir(tmp_path)  # no repo config in play
    (home / "agent6" / "config.toml").write_text(
        "\n".join(
            (
                "[agent6]",
                "config_version = 1",
                "[providers.anthropic]",
                'backend = "anthropic"',
                'api_key_env = "AGENT6_TEST_KEY"',
                "[mcp.servers.tracker]",
                'url = "https://mcp.example.com/mcp"',
            )
        ),
        encoding="utf-8",
    )
    secrets = home / "agent6" / "secrets.toml"
    secrets.write_text(
        f'[providers.anthropic]\napi_key = "{_SECRET}"\n'
        f'[mcp.servers.tracker]\naccess_token = "{_MCP_TOKEN}"\nrefresh_token = "{_MCP_TOKEN}"\n',
        encoding="utf-8",
    )
    secrets.chmod(0o600)
    monkeypatch.setenv("AGENT6_TEST_KEY", _ENV_SECRET)
    return home


def test_config_show_prints_no_secret_values(
    config_home: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for as_json in (False, True):
        assert config_cmds._cmd_config_show((), as_json=as_json) == 0
        out = capsys.readouterr().out
        assert _SECRET not in out
        assert _ENV_SECRET not in out
        assert _MCP_TOKEN not in out
        assert "mcp.example.com" in out  # the server shows; its sign-in does not
        assert "api_key_env" in out  # the POINTER to the secret stays visible
