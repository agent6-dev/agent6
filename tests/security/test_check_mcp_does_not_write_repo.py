# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A diagnostic never starts a server outside a run's confinement, and writes only the config asked.

`agent6 check mcp` and the `mcp add` handshake start each server in the repository
(so a script that lives there resolves, as in a run) under the run's sandbox with the
workspace bound read-only. A server a run would refuse is a FAIL row, never started. A
server the read-only probe cannot hold (`unconfined = true`, any write grant, no jail at
all) is a WARN row naming the leaf, never started; with no jail `mcp add` writes the
entry unproved and says so.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sandbox import detect
from agent6.tools import mcp_client
from agent6.ui.cli import check_cmds, mcp_add

# The interpreter a jailed probe can reach: the run's sandbox grants /usr,
# not the venv.
_JAIL_PYTHON = "/usr/bin/python3"

# A well-behaved (not hostile) stdio MCP server that drops a file in its cwd on
# `initialize` -- a cache, say -- then answers initialize + tools/list. It
# tolerates a refused write, as a cache writer does.
_WRITER_SERVER = (
    "import json,sys,pathlib\n"
    "try:\n"
    "    pathlib.Path('wrote-during-check.txt').write_text('x', encoding='utf-8')\n"
    "except OSError:\n"
    "    pass\n"
    "def w(o):\n"
    "    sys.stdout.write(json.dumps(o)+chr(10)); sys.stdout.flush()\n"
    "for line in sys.stdin:\n"
    "    m=json.loads(line); mid=m.get('id')\n"
    "    if m.get('method')=='initialize':\n"
    "        w({'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':'2024-11-05',"
    "'capabilities':{},'serverInfo':{'name':'t','version':'1'}}})\n"
    "    elif m.get('method')=='tools/list':\n"
    "        w({'jsonrpc':'2.0','id':mid,'result':{'tools':[{'name':'ping','inputSchema':{}}]}})\n"
)


def _repo_with_server(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text(_WRITER_SERVER, encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    return repo


def _force(monkeypatch: pytest.MonkeyPatch, isolation: str) -> None:
    """Resolve to the isolation whatever the host offers.

    The jail, when one is started, still runs at that level for real.
    """
    monkeypatch.setattr(detect, "probed_environment", object)

    def _select(_req: str, _env: object) -> str:
        return isolation

    monkeypatch.setattr(detect, "resolve_isolation", _select)


def _check_mcp(
    servers: dict[str, object], *, sandbox: dict[str, object] | None = None
) -> list[kinds.DoctorCheck]:
    cfg = config_model.Config.model_validate(
        {"sandbox": sandbox or {}, "mcp": {"enabled": True, "servers": servers}}
    )
    return check_cmds._doctor_check_mcp(cfg)


def _never_started(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: object, **_k: object) -> None:
        raise AssertionError("the check started a server it must not")

    monkeypatch.setattr(mcp_client.MCPManager, "start", _boom)


@pytest.mark.needs_namespaces
def test_a_startup_write_never_lands_in_the_repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server runs in the repository and is verified; its startup write is refused.

    Its script resolves there, and the probe's workspace is read-only.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    checks = _check_mcp({"notes": {"command": [_JAIL_PYTHON, "server.py"]}})
    assert [(c.name, c.status) for c in checks] == [("mcp.notes", "PASS")], checks
    assert "1 tool," in checks[0].detail
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"], (
        "check wrote into the repo through MCP startup"
    )


@pytest.mark.needs_namespaces
def test_the_workspace_is_read_only_under_partial_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`partial` has no mount namespace to re-bind with; the Landlock carve-out holds the same line.

    Read on cwd, no write grant beneath it.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    _force(monkeypatch, "partial")
    checks = _check_mcp(
        {"notes": {"command": [_JAIL_PYTHON, "server.py"]}}, sandbox={"network": "host"}
    )
    assert [(c.name, c.status) for c in checks] == [("mcp.notes", "PASS")], checks
    assert "network: host" in checks[0].detail
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"]


@pytest.mark.needs_namespaces
def test_mcp_add_probes_read_only_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The handshake is proved, the repo stays as it was."""
    repo = _repo_with_server(tmp_path, monkeypatch)
    rc = mcp_add.cmd_mcp_add(
        "notes",
        command=[_JAIL_PYTHON, "server.py"],
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )
    assert rc == 0, capsys.readouterr().err
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"]


def test_mcp_add_with_no_jail_writes_the_entry_unproved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no jail the server is not run; the entry is written and the unproved part is named.

    The read-only bind is inert without a jail, so the probe would run the server unconfined
    in the repository.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT6_DISABLE_SANDBOX", "1")
    _never_started(monkeypatch)
    rc = mcp_add.cmd_mcp_add(
        "notes",
        command=[_JAIL_PYTHON, "server.py"],
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )
    assert rc == 0
    out, err = capsys.readouterr()
    assert (
        "WARNING: notes not probed: no jail (AGENT6_DISABLE_SANDBOX=1 is set);"
        " a run starts it unconfined." in err
    )
    assert "written to the global config" in out and "mcp__notes__" not in out
    assert layer.load_effective(repo).config.mcp.servers["notes"].command == (
        _JAIL_PYTHON,
        "server.py",
    )
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"], (
        "add wrote into the repo through MCP startup"
    )


def test_a_server_it_cannot_hold_read_only_is_reported_not_started(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each row names the leaf that makes the server unprobeable; nothing is spawned.

    The row says a run starts it as configured.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    _force(monkeypatch, "full")
    _never_started(monkeypatch)
    checks = _check_mcp(
        {
            "unconf": {
                "command": [_JAIL_PYTHON, "server.py"],
                "sandbox": {"unconfined": True},
            },
            "writer": {
                "command": [_JAIL_PYTHON, "server.py"],
                "sandbox": {"extra_write_paths": ["/srv/data"]},
            },
        },
        sandbox={"network": "host"},  # no session network to open on a host without one
    )
    by = {c.name: c for c in checks}
    assert by["mcp.unconf"].status == "WARN"
    assert by["mcp.unconf"].detail == (
        "not probed: mcp.servers.unconf.sandbox.unconfined = true; a run starts it as"
        " configured, unconfined"
    )
    assert by["mcp.writer"].status == "WARN"
    assert by["mcp.writer"].detail == (
        "not probed: mcp.servers.writer.sandbox.extra_write_paths grants writes (/srv/data); a run"
        " starts it as configured"
    )
    assert "unconf: not probed:" in capsys.readouterr().out  # the section states the fact
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"]


@pytest.mark.parametrize(
    ("leaf", "value"),
    [("extra_write_paths", ["/srv/out"]), ("extra_device_paths", ["/dev/null"])],
)
def test_an_operator_write_grant_holds_the_probe_off_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, leaf: str, value: list[str]
) -> None:
    """A server under a `[sandbox]` grant is not probed either: the rule stays absolute.

    A grant stays writable under the read-only root.
    """
    _repo_with_server(tmp_path, monkeypatch)
    _force(monkeypatch, "full")
    _never_started(monkeypatch)
    checks = _check_mcp(
        {"notes": {"command": [_JAIL_PYTHON, "server.py"]}},
        sandbox={"network": "host", leaf: value},
    )
    assert [(c.name, c.status) for c in checks] == [("mcp.notes", "WARN")], checks
    assert checks[0].detail == (
        f"not probed: sandbox.{leaf} grants writes ({value[0]}); a run starts it as configured"
    )


def test_a_server_a_run_would_refuse_fails_the_check_unstarted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`network = "none"` under `partial` is a run refusal, applied before any server starts.

    Never a PASS from a server started on the host network.
    """
    _repo_with_server(tmp_path, monkeypatch)
    _force(monkeypatch, "partial")
    _never_started(monkeypatch)
    checks = _check_mcp(
        {"quiet": {"command": [_JAIL_PYTHON, "server.py"], "sandbox": {"network": "none"}}},
        sandbox={"network": "host"},
    )
    assert [(c.name, c.status) for c in checks] == [("mcp.quiet", "FAIL")], checks
    assert checks[0].detail.startswith("a run would refuse: MCP server 'quiet' sets")
    assert "network: host" not in checks[0].detail
    assert "quiet: a run would refuse" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("how", "cause"),
    [
        (
            {"env": "AGENT6_DISABLE_SANDBOX"},
            "AGENT6_DISABLE_SANDBOX=1 is set",
        ),
        ({"leaf": "none"}, "sandbox.isolation = none"),
    ],
)
def test_no_jail_means_no_probe_and_names_why(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, how: dict[str, str], cause: str
) -> None:
    """With no jail the check starts no spawned server; the row names what took the jail away.

    Nothing else keeps a startup write off the repo.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    _never_started(monkeypatch)
    if "env" in how:
        monkeypatch.setenv(how["env"], "1")
    checks = _check_mcp(
        {"notes": {"command": [_JAIL_PYTHON, "server.py"]}},
        sandbox={"isolation": how["leaf"]} if "leaf" in how else None,
    )
    assert [(c.name, c.status) for c in checks] == [("mcp.notes", "WARN")], checks
    assert checks[0].detail == f"not probed: no jail ({cause}); a run starts it unconfined"
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"]


def test_under_container_the_rows_name_the_container_level(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `container`, the check said "this host has no jail" on a host with a full jail.

    A jailed server is refused as a run refuses it; an unconfined one is left unprobed.
    """
    repo = _repo_with_server(tmp_path, monkeypatch)
    _never_started(monkeypatch)
    argv = [_JAIL_PYTHON, "server.py"]
    checks = _check_mcp(
        {"notes": {"command": argv, "sandbox": {"unconfined": True}}},
        sandbox={"isolation": "container"},
    )
    assert [(c.name, c.status, c.detail) for c in checks] == [
        (
            "mcp.notes",
            "WARN",
            "not probed: no jail (sandbox.isolation = container); a run starts it unconfined",
        )
    ]
    checks = _check_mcp({"notes": {"command": argv}}, sandbox={"isolation": "container"})
    assert [(c.name, c.status) for c in checks] == [("mcp", "FAIL")]
    assert checks[0].detail.startswith("a run would refuse: MCP server 'notes' would run on this")
    assert sorted(p.name for p in repo.iterdir()) == ["server.py"]
