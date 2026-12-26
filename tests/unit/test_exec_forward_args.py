# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`exec` and `forward` command grammars.

Only the first `--` separates an optional session from the command, the command rides verbatim, and
a bare number to `forward` is a port of the newest session.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

import pytest

from agent6 import paths
from agent6.sandbox import detect
from agent6.sessions import layout as sessions_layout
from agent6.sessions import process
from agent6.tools import policy
from agent6.ui.cli import entry


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> dict[str, Any]:
    calls: dict[str, Any] = {}

    def _resolve(target: str) -> sessions_layout.SessionLayout:
        return sessions_layout.SessionLayout(state_dir=tmp_path, session_id=target or "newest-run")

    def _exec(
        layout: sessions_layout.SessionLayout,
        cfg: Any,
        cwd: pathlib.Path,
        argv: tuple[str, ...],
        *,
        disable_sandbox: bool = False,
    ) -> int:
        calls.update(target=layout.session_id, argv=argv)
        return 0

    def _forward(layout: sessions_layout.SessionLayout, port: int, local_port: int | None) -> int:
        calls.update(target=layout.session_id, port=port)
        return 0

    def _effective(*args: Any, **kwargs: Any) -> Any:
        return type("E", (), {"config": None})()

    monkeypatch.setattr("agent6.ui.cli.common.resolve_target", _resolve)
    monkeypatch.setattr("agent6.ui.cli.net_cmds.exec_in_session", _exec)
    monkeypatch.setattr("agent6.ui.cli.net_cmds.forward", _forward)
    monkeypatch.setattr("agent6.config.layer.load_effective", _effective)
    return calls


def test_exec_command_after_separator_runs_in_the_newest_session(seen: dict[str, Any]) -> None:
    assert entry.main(["exec", "--", "echo", "hi"]) == 0
    assert seen == {"target": "newest-run", "argv": ("echo", "hi")}


def test_exec_names_a_session_before_the_separator(seen: dict[str, Any]) -> None:
    assert entry.main(["exec", "brave-otter", "--", "echo", "hi"]) == 0
    assert seen == {"target": "brave-otter", "argv": ("echo", "hi")}


def test_exec_keeps_a_later_separator_in_the_command(seen: dict[str, Any]) -> None:
    assert entry.main(["exec", "brave-otter", "--", "git", "log", "--", "p"]) == 0
    assert seen["argv"] == ("git", "log", "--", "p")


def test_exec_without_separator_is_all_command(seen: dict[str, Any]) -> None:
    assert entry.main(["exec", "ls", "-la"]) == 0
    assert seen == {"target": "newest-run", "argv": ("ls", "-la")}


def test_exec_refuses_two_tokens_before_the_separator(
    seen: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["exec", "a", "b", "--", "cmd"]) == 2
    assert "at most one session id" in capsys.readouterr().err
    assert seen == {}


def test_forward_bare_number_is_a_port_of_the_newest_session(seen: dict[str, Any]) -> None:
    assert entry.main(["forward", "8000"]) == 0
    assert seen == {"target": "newest-run", "port": 8000}


def test_forward_session_and_port(seen: dict[str, Any]) -> None:
    assert entry.main(["forward", "brave-otter", "8000"]) == 0
    assert seen == {"target": "brave-otter", "port": 8000}


@pytest.mark.parametrize(
    "target",
    ["9" * (sys.get_int_max_str_digits() + 1), "123456", "\u00b2"],
    ids=["past the int digit limit", "past 5 digits", "a digit int does not read"],
)
def test_forward_reads_a_target_that_is_not_a_port_as_a_session(
    seen: dict[str, Any], monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A target `isdigit` passed and `int` refused ended `forward` with "unexpected ValueError"."""
    resolved: list[str] = []
    # The resolver returns no layout: no directory holds a name this long, and on Python 3.13
    # `Path.is_file` raises ENAMETOOLONG for one.
    monkeypatch.setattr("agent6.ui.cli.common.resolve_target", resolved.append)
    assert entry.main(["forward", target]) == 2
    assert resolved == [target]
    assert seen == {}


def test_forward_without_a_listener_is_a_refusal(
    seen: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """A REFUSING diagnostic is the shared exit-2 class, not a runtime failure."""
    assert entry.main(["forward", "brave-otter"]) == 2
    assert capsys.readouterr().err.startswith("REFUSING:")
    assert seen == {}


def test_exec_refuses_a_workspace_under_a_hidden_path(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec` into a live run built a jail for a workspace a `sandbox.hide_paths` entry covers."""
    from agent6.config import model as config_model
    from agent6.ui.cli import exec_cmds, net_cmds

    def _full(req: str, env: Any) -> str:
        return "full"

    def _ran(policy: Any, session_net: Any = None) -> int:
        return 0

    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(exec_cmds, "run_attached", _ran)
    (tmp_path / "run").mkdir()
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="run")
    process.write_worker_pid(layout.session_dir, os.getpid())
    workspace = tmp_path / "repo"
    workspace.mkdir()
    cfg = config_model.Config.model_validate(
        {"sandbox": {"network": "host", "hide_paths": [str(tmp_path)]}}
    )
    assert net_cmds.exec_in_session(layout, cfg, workspace, ("true",)) == 2
    assert f"the workspace {str(workspace)!r} is under {str(tmp_path)!r}" in capsys.readouterr().err


def test_exec_refuses_a_session_network_nobody_holds(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec` joins a live session's network only; an ended run is refused by name.

    The isolation seam is pinned to `full` so the policy derives "session" on every host this suite
    runs on.
    """
    from agent6.config import model as config_model
    from agent6.ui.cli import net_cmds

    def _full(req: str, env: Any) -> str:
        return "full"

    monkeypatch.setattr(detect, "resolve_isolation", _full)
    (tmp_path / "run").mkdir()
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="run")
    # live, but holding no network
    process.write_worker_pid(layout.session_dir, os.getpid())
    cfg = config_model.Config.model_validate({"sandbox": {"network": "session"}})
    rc = net_cmds.exec_in_session(layout, cfg, tmp_path, ("true",))
    err = capsys.readouterr().err
    assert rc == 2
    assert "no network of its own to reach into" in err


def test_attach_presentation_modes_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Combining --json with --raw or --tui is refused by the parser: one presentation at a time."""
    with pytest.raises(SystemExit) as exc:
        entry.main(["attach", "--json", "--raw"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_attach_since_needs_raw(capsys: pytest.CaptureFixture[str]) -> None:
    """--since replays event lines only the --raw tail renders; other views ignored it silently."""
    rc = entry.main(["attach", "--since", "5"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("ERROR:") and "--since applies to --raw only" in err


def test_exec_uses_the_runs_recorded_policy_over_current_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`exec` reproduces the isolation and network the run's manifest recorded, not the config.

    A run with no stamp falls back to the current config with a warning.
    """
    import types

    from agent6.config import model as config_model
    from agent6.ui.cli import net_cmds

    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="r1")
    layout.ensure()
    # exec joins a live run only
    process.write_worker_pid(layout.session_dir, os.getpid())
    (layout.session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "session_id": "r1",
                "mode": "run",
                "policy": {"run_commands": "allow", "isolation": "none", "network": "host"},
            }
        ),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_jail_policy(
        cwd: pathlib.Path, cfg: config_model.Config, isolation: str, argv: Any, **kw: Any
    ) -> Any:
        captured["isolation"] = isolation
        captured["network"] = kw.get("network")
        raise RuntimeError("stop before running anything")

    def _no_pid(_d: pathlib.Path) -> None:
        return None

    def _env() -> Any:
        return types.SimpleNamespace(sandbox_available=True)

    def _resolve(word: str, _env_v: Any) -> str:
        return word

    monkeypatch.setattr(policy, "jail_policy", fake_jail_policy)
    monkeypatch.setattr(process, "read_session_netns_pid", _no_pid)
    monkeypatch.setattr(detect, "probed_environment", _env)
    monkeypatch.setattr(detect, "resolve_isolation", _resolve)

    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full"}})
    with pytest.raises(RuntimeError, match="stop before"):
        net_cmds.exec_in_session(layout, cfg, tmp_path, ("true",))
    assert captured["isolation"] == "none"  # the stamp, not the config
    assert captured["network"] == "host"

    # No stamp: current config with a loud warning.
    (layout.session_dir / "manifest.json").write_text(
        json.dumps({"session_id": "r1", "mode": "run"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="stop before"):
        net_cmds.exec_in_session(layout, cfg, tmp_path, ("true",))
    assert captured["isolation"] == "full"
    assert "recorded no launch policy" in capsys.readouterr().err


def test_exec_and_forward_resolve_a_session_the_way_every_other_verb_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`exec` and `forward` name an ambiguous prefix as ambiguous, as `attach` does."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    for name in ("ambig-one11", "ambig-two11"):
        layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=name)
        layout.ensure()
        layout.manifest_path.write_text(
            json.dumps({"version": 0, "session_id": name, "mode": "run", "user_task": "t"}) + "\n",
            encoding="utf-8",
        )
        layout.logs_path.write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
            encoding="utf-8",
        )

    assert entry.main(["exec", "ambig", "--", "true"]) == 2
    assert entry.main(["forward", "ambig", "8000"]) == 2

    err = capsys.readouterr().err
    assert err.count("is ambiguous (2 matches)") == 2, err


def test_forward_names_a_finished_run_instead_of_blaming_the_config(tmp_path: pathlib.Path) -> None:
    """`forward` on a finished run says so: a session network lives only while the run does.

    The config explanation is kept for a live run that made no network.
    """
    import io
    import json
    import os

    from agent6.ui.cli import net_cmds

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="done-run-AAAAAA")
    layout.ensure()
    run = layout.session_dir
    (run / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    out = io.StringIO()
    assert net_cmds.forward(layout, 8765, 0, out=out) == 2
    assert "done-run-AAAAAA is passed; a session network exists only while its run does" in (
        out.getvalue()
    )
    assert "full isolation" not in out.getvalue()

    # Live (a worker holds it) but without a network of its own: the config explanation.
    (run / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(run, os.getpid())
    out = io.StringIO()
    assert net_cmds.forward(layout, 8765, 0, out=out) == 2
    assert "full isolation" in out.getvalue()


def test_exec_refuses_a_run_that_is_over(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`exec` on a finished run is refused: the help promises the run's own jail, which is gone."""
    import json
    import os

    from agent6 import kinds
    from agent6.config import model as config_model
    from agent6.ui.cli import net_cmds as cli_net_cmds

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="over-run-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    (layout.session_dir / "worker.pid").write_text("999999999", encoding="utf-8")
    ran: list[tuple[str, ...]] = []

    def fake_run(policy: kinds.JailPolicy, _session_net: object = None) -> int:
        ran.append(tuple(policy.argv))
        return os.EX_OK

    monkeypatch.setattr("agent6.ui.cli.exec_cmds.run_attached", fake_run)

    rc = cli_net_cmds.exec_in_session(layout, config_model.Config(), repo, ("pwd",))

    assert rc == 2 and ran == []
    err = capsys.readouterr().err
    assert "REFUSING: over-run-AAAA11 is " in err and "exists only while its run does" in err


def test_exec_keeps_a_host_network_run_on_the_host_network(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec` under `network = "host"` stays on the host network beside a session netns.

    A run with one MCP server scoped to the session holds a session netns while its own commands run
    on the host network; the holder is not the answer.
    """
    import types

    from agent6 import kinds
    from agent6.config import model as config_model
    from agent6.ui.cli import exec_cmds, net_cmds

    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / "state", session_id="live-run-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(layout.session_dir, os.getpid())
    # the MCP server's
    process.write_session_netns_pid(layout.session_dir, os.getpid())
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": layout.session_id,
                "mode": "run",
                "policy": {"run_commands": "allow", "isolation": "full", "network": "host"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}

    def fake_run(policy: kinds.JailPolicy, session_net: Any = None) -> int:
        seen["network"] = policy.network
        seen["borrowed"] = session_net is not None
        return 0

    def _full(_req: str, _env: Any) -> str:
        return "full"

    monkeypatch.setattr(
        detect, "probed_environment", lambda: types.SimpleNamespace(sandbox_available=True)
    )
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(exec_cmds, "run_attached", fake_run)

    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "full", "network": "host"},
            "mcp": {
                "enabled": True,
                "servers": {"docs": {"command": ["true"], "sandbox": {"network": "session"}}},
            },
        }
    )
    assert net_cmds.exec_in_session(layout, cfg, tmp_path, ("true",)) == 0
    assert seen == {"network": "host", "borrowed": False}


def test_exec_runs_in_the_sessions_worktree_with_its_recorded_git_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec` on a worktree session runs in that worktree, not in the operator's checkout.

    The policy was built from the operator's cwd, so `agent6 exec ID -- touch f` on a
    `run --worktree` or fork session wrote into the checkout.
    """
    import types

    from agent6 import kinds
    from agent6.config import model as config_model
    from agent6.ui.cli import exec_cmds, net_cmds

    checkout, worktree, git_dir = (tmp_path / n for n in ("checkout", "worktree", "gitdir"))
    admin = git_dir / "worktrees" / "tree"
    for d in (checkout, worktree, admin):
        d.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    (admin / "commondir").write_text("../..\n", encoding="utf-8")
    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / "state", session_id="tree-run-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(layout.session_dir, os.getpid())
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": layout.session_id,
                "mode": "run",
                "policy": {"run_commands": "allow", "isolation": "full", "network": "host"},
                "worktree": str(worktree),
                "worktree_git_dir": str(git_dir),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}

    def fake_run(policy: kinds.JailPolicy, _session_net: Any = None) -> int:
        seen["cwd"] = policy.cwd
        seen["ro"] = policy.extra_ro_paths
        return 0

    def _full(_req: str, _env: Any) -> str:
        return "full"

    monkeypatch.setattr(
        detect, "probed_environment", lambda: types.SimpleNamespace(sandbox_available=True)
    )
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(exec_cmds, "run_attached", fake_run)

    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full", "network": "host"}})
    assert net_cmds.exec_in_session(layout, cfg, checkout, ("pwd",)) == 0
    assert seen["cwd"] == worktree
    assert git_dir in seen["ro"]


def test_exec_refuses_when_the_netns_holder_dies_mid_flight(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A holder that exits before `exec` opens its namespaces is refused, not a traceback.

    The holder here is a real process, killed inside that window.
    """
    import subprocess

    from agent6.config import model as config_model
    from agent6.ui.cli import net_cmds

    def _full(req: str, env: Any) -> str:
        return "full"

    monkeypatch.setattr(detect, "resolve_isolation", _full)
    (tmp_path / "run").mkdir()
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="run")
    process.write_worker_pid(layout.session_dir, os.getpid())
    holder = subprocess.Popen(["sleep", "30"])
    try:
        process.write_session_netns_pid(layout.session_dir, holder.pid)
        real_policy = policy.jail_policy

        def _holder_dies(*args: Any, **kwargs: Any) -> Any:
            holder.kill()
            holder.wait()
            return real_policy(*args, **kwargs)

        monkeypatch.setattr(policy, "jail_policy", _holder_dies)
        cfg = config_model.Config.model_validate({"sandbox": {"network": "session"}})
        rc = net_cmds.exec_in_session(layout, cfg, tmp_path, ("true",))
        assert rc == 2
        assert "the session's network is gone" in capsys.readouterr().err
    finally:
        holder.kill()
        holder.wait()


def test_forward_leaves_no_connect_timeout_on_the_bridge(tmp_path: pathlib.Path) -> None:
    """The forwarded socket's connect timeout is cleared before the pump reads it.

    `create_connection(timeout=10)` leaves the timeout on the socket, so a slow dev server made
    `sendall` raise and the pump drop the connection. The bound is the connect's, not the bridge's.
    The forwarder is a process of its own here, as the CLI is: Python warns of a fork beside
    another thread, whose lock can stay held in the child, and pytest's process holds many.
    """
    import re
    import socket
    import subprocess

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="busy-run-AAAA11", subdir="runs"
    )
    layout.session_dir.mkdir(parents=True)
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    # a live holder: us
    process.write_session_netns_pid(layout.session_dir, os.getpid())
    with socket.create_server(("127.0.0.1", 0)) as inside_server:
        # The netns join needs a live run; the bridge socket does not.
        script = (
            "import sys\n"
            "from agent6.ui.cli import entry, net_cmds\n"
            "net_cmds._HOLDER_POLL_S = 0.05\n"
            "net_cmds.join_session_network = lambda _dir: None\n"
            "net_cmds._pump = lambda _local, inside: print(inside.gettimeout(), flush=True)\n"
            "sys.exit(entry.main(['forward', *sys.argv[1:], '--local-port', '0']))\n"
        )
        port = str(inside_server.getsockname()[1])
        forwarder = subprocess.Popen(
            [
                *(sys.executable, "-W", "always:This process:DeprecationWarning"),
                *("-c", script, layout.session_id, port),
            ],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert forwarder.stderr is not None
            status = forwarder.stderr.readline()
            bound = re.search(r"http://127\.0\.0\.1:(\d+)", status)
            assert bound is not None, status
            with socket.create_connection(("127.0.0.1", int(bound[1])), timeout=30) as client:
                assert client.recv(1) == b""  # the bridge has come and gone
            process.clear_session_netns_pid(layout.session_dir)  # the run ends, and forward with it
            handed, notes = forwarder.communicate(timeout=30)
        finally:
            forwarder.kill()
            forwarder.wait(timeout=10)

    assert forwarder.returncode == 0, notes
    assert handed.strip() == "None", f"the bridge carries the connect's {handed}s timeout"
    assert "multi-threaded" not in notes, notes


def test_forward_drops_a_connection_it_cannot_fork_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed fork() in the accept loop drops one connection and the bridge keeps accepting."""
    import errno
    import io
    import socket
    import threading
    import time

    from agent6.ui.cli import net_cmds

    monkeypatch.setattr(net_cmds, "_HOLDER_POLL_S", 0.05)

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="fwd")
    layout.session_dir.mkdir(parents=True)
    # a live holder: us
    process.write_session_netns_pid(layout.session_dir, os.getpid())
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    forks = 0

    def _no_fork() -> int:
        nonlocal forks
        forks += 1
        raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(net_cmds.os, "fork", _no_fork)

    def knock() -> None:
        for _ in range(200):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    pass
                break
            except OSError:
                time.sleep(0.02)
        # The run ends, so the next accept timeout returns the loop.
        (layout.session_dir / "netns.pid").unlink()

    thread = threading.Thread(target=knock)
    thread.start()
    out = io.StringIO()
    rc = net_cmds.forward(layout, 3000, port, out=out)
    thread.join()
    assert forks == 1
    assert rc == 0
    assert "could not fork" in out.getvalue()


def test_forward_closes_its_listener_when_the_bind_fails(tmp_path: pathlib.Path) -> None:
    """A taken local port is refused with the listener closed."""
    import gc
    import io
    import socket
    import warnings

    from agent6.ui.cli import net_cmds

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="busy-port-AAAAAA")
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_session_netns_pid(layout.session_dir, os.getpid())
    out = io.StringIO()
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert net_cmds.forward(layout, 9999, busy.getsockname()[1], out=out) == 2
            gc.collect()
    assert "Address already in use" in out.getvalue()
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_exec_module_imports_without_linux_namespace_constants() -> None:
    """The exec verb imports on a non-Linux host, where a host-network command runs unconfined."""
    import subprocess
    import sys

    code = "import os\ndel os.CLONE_NEWUSER\ndel os.CLONE_NEWNET\nimport agent6.ui.cli.net_cmds\n"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("local_port", [-1, 65536])
def test_forward_refuses_an_out_of_range_local_port(
    tmp_path: pathlib.Path, local_port: int
) -> None:
    """A port outside TCP's range is refused, not an OverflowError."""
    import io

    from agent6.ui.cli import net_cmds

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="serving-run-AAAAAA")
    layout.ensure()
    process.write_session_netns_pid(layout.session_dir, os.getpid())
    out = io.StringIO()
    rc = net_cmds.forward(layout, 3000, local_port, out=out)

    assert rc == 2
    assert f"cannot listen on 127.0.0.1:{local_port}" in out.getvalue()


def test_forward_local_port_zero_picks_a_free_port(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--local-port 0` asks the host for a free port and the start line names the one it got."""
    import io

    from agent6.ui.cli import net_cmds

    monkeypatch.setattr(net_cmds, "_HOLDER_POLL_S", 0.05)

    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path, session_id="free-port-run", subdir="runs"
    )
    layout.session_dir.mkdir(parents=True)
    probes = iter([4242])  # alive at the preflight; gone at the first accept timeout

    def _probe(_dir: pathlib.Path) -> int | None:
        return next(probes, None)

    monkeypatch.setattr(process, "read_session_netns_pid", _probe)
    out = io.StringIO()
    assert net_cmds.forward(layout, 8080, 0, out=out) == 0
    line = next(ln for ln in out.getvalue().splitlines() if "forwarding http://127.0.0.1:" in ln)
    bound = int(line.split("127.0.0.1:", 1)[1].split()[0])
    assert bound not in (0, 8080)


def test_exec_refuses_a_run_stamped_with_an_isolation_level_it_does_not_know(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run recorded under an older name (`strict`) read as unstamped and fell back to today."""
    import json

    from agent6.config import model as config_model
    from agent6.ui.cli import net_cmds

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="old-1", subdir="runs")
    layout.session_dir.mkdir(parents=True)
    process.write_worker_pid(layout.session_dir, os.getpid())
    (layout.session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "mode": "run",
                "session_id": "old-1",
                "models": {"driver": {"provider": "p", "model": "m"}},
                "policy": {"run_commands": "ask", "isolation": "strict"},
            }
        ),
        encoding="utf-8",
    )
    assert net_cmds.exec_in_session(layout, config_model.Config(), tmp_path, ("true",)) == 2
    err = capsys.readouterr().err
    assert "recorded isolation 'strict'" in err and "older" in err
    assert "recorded no launch policy" not in err
