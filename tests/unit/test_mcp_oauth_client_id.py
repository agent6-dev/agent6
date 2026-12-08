# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`mcp.servers.<name>.oauth_client_id`: a client registered by hand, for a `url` server only."""

from __future__ import annotations

import pathlib

import pytest

from agent6.config import model as config_model
from agent6.ui.cli import config_cmds


def _server(**fields: object) -> config_model.Config:
    return config_model.Config.model_validate({"mcp": {"servers": {"s": fields}}})


def test_the_client_id_defaults_to_empty_and_takes_a_hand_registered_id() -> None:
    assert _server(url="https://h/mcp").mcp.servers["s"].oauth_client_id == ""
    entry = _server(url="https://h/mcp", oauth_client_id="Iv1.a b~").mcp.servers["s"]
    assert entry.oauth_client_id == "Iv1.a b~"


def test_a_spawned_server_refuses_a_client_id() -> None:
    with pytest.raises(ValueError, match="oauth_client_id is for `url` servers; a spawned one"):
        _server(command=["srv"], oauth_client_id="c")


def test_a_fixed_token_refuses_a_client_id() -> None:
    with pytest.raises(ValueError, match="oauth_client_id is for a sign-in; a server with"):
        _server(url="https://h/mcp", token_env="TOKEN", oauth_client_id="c")


@pytest.mark.parametrize("value", ["a\tb", "a\nb", "café", "a\x7fb", "c" * 256])
def test_a_client_id_that_is_not_printable_ascii_or_too_long_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="printable ASCII of at most 255 characters"):
        _server(url="https://h/mcp", oauth_client_id=value)
    assert _server(url="https://h/mcp", oauth_client_id="c" * 255)


def test_config_show_prints_the_client_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A client id is not a secret: the operator audits it like any other key."""
    home = tmp_path / "config"
    (home / "agent6").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    (home / "agent6" / "config.toml").write_text(
        "[agent6]\nconfig_version = 1\n[mcp.servers.tracker]\n"
        'url = "https://mcp.example.com/mcp"\noauth_client_id = "hand-registered-1"\n',
        encoding="utf-8",
    )
    for as_json in (False, True):
        assert config_cmds._cmd_config_show((), as_json=as_json) == 0
        assert "hand-registered-1" in capsys.readouterr().out
