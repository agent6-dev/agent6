# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 mcp add` proves the server works BEFORE writing config.

A server named in config that turns out not to answer is a run that starts,
logs "failed to start", and quietly has fewer tools than the operator thinks --
discovered mid-task, if at all.
"""

from __future__ import annotations

import errno
import json
import os
import pathlib
import sys
from collections.abc import Callable

import pytest

from agent6 import paths, portable
from agent6.config import layer, mcp_secrets, write
from agent6.sandbox import detect
from agent6.tools import policy
from agent6.ui.cli import entry as cli_entry
from agent6.ui.cli import mcp_add as cli_mcp_add
from tests import linked_worktree_env, mcp_peer

# The interpreter a jailed probe can reach: the run's sandbox grants /usr,
# not the venv (a server there needs `extra_read_paths`, which is the point).
_JAIL_PYTHON = "/usr/bin/python3"


def _server_argv(
    *, tools: bool = True, description: str = "Read a page.", name: str = "read_page"
) -> list[str]:
    """A minimal stdio MCP server: handshake, then one tool (or none); -32601 for the rest."""
    tool = {"name": name, "description": description, "inputSchema": {"type": "object"}}
    listed = json.dumps([tool]) if tools else "[]"
    script = (
        "import json,sys\n"
        "def w(o): sys.stdout.write(json.dumps(o)+chr(10)); sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    m=json.loads(line)\n"
        "    if m.get('method')=='initialize':\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'result':{'protocolVersion':'2024-11-05',"
        "'capabilities':{},'serverInfo':{'name':'t','version':'1'}}})\n"
        "    elif m.get('method')=='tools/list':\n"
        f"        w({{'jsonrpc':'2.0','id':m['id'],'result':{{'tools':{listed}}}}})\n"
        "    elif 'id' in m:\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'error':{'code':-32601,"
        "'message':'Method not found'}})\n"
    )
    return [_JAIL_PYTHON, "-c", script]


def test_a_server_that_answers_is_written_with_its_tools_shown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "mcp__browser__read_page" in out, "the operator sees what they are getting"
    assert "Read a page." in out
    # The master switch is security-relevant and stays the operator's call.
    assert "config set mcp.enabled true" in out

    entry = layer.load_effective(tmp_path).config.mcp.servers["browser"]
    assert entry.command == tuple(_server_argv())
    assert entry.enabled is True


def test_a_tool_description_prints_without_its_escape_sequences(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server-chosen description loses each escape sequence whole, and prints on one line.

    With only the ESC byte dropped, `[31m` stayed in the line as text.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "browser",
        command=_server_argv(description="\x1b[31mRead\x1b[0m a\npage.\u202e"),
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )

    assert rc == 0
    assert "  mcp__browser__read_page  Read a page.\n" in capsys.readouterr().out


@pytest.mark.parametrize(("setting", "value"), [("home", "tmp"), ("network", "session")])
def test_a_config_a_run_refuses_is_written_unprobed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    value: str,
) -> None:
    """Under a config a run refuses (`home = "tmp"` below `full`), the entry lands unprobed.

    The add probed under a policy the run never builds: the server got a cache HOME while the
    run refuses to start.
    """
    from agent6.sandbox import detect

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    cfg = tmp_path.parent / f"{tmp_path.name}-cfg" / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(f'[sandbox]\n{setting} = "{value}"\n', encoding="utf-8")

    def _partial(_requested: str, _env: object) -> str:
        return "partial"

    monkeypatch.setattr(detect, "resolve_isolation", _partial)

    def _no_probe(_spec: object) -> tuple[tuple[()], tuple[()], str]:
        raise AssertionError("the add probed under a config a run refuses")

    monkeypatch.setattr(cli_mcp_add, "_probe", _no_probe)

    rc = cli_mcp_add.cmd_mcp_add(
        "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
    )

    assert rc == 0
    assert (
        f"not probed: a run would refuse: sandbox.{setting} = {value!r}" in capsys.readouterr().err
    )
    assert layer.load_effective(tmp_path).config.mcp.servers["browser"].enabled is True


@pytest.mark.parametrize("level", ["full", "none"])
def test_a_write_grant_reaching_a_linked_git_dir_leaves_the_entry_unprobed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
) -> None:
    """The add started the server under a config that a run refuses."""
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cfg = tmp_path / "cfg/agent6/config.toml"
    cfg.parent.mkdir(parents=True)
    if level == "full":
        monkeypatch.setattr(detect, "resolve_isolation", linked_worktree_env.full)
        entry = repo
        said = linked_worktree_env.covered(repo)
    else:
        entry = repo / ".git/objects"
        said = linked_worktree_env.refused(entry, repo / ".git")
    cfg.write_text(
        f'[sandbox]\nisolation = "{level}"\nextra_write_paths = ["{entry}"]\n', encoding="utf-8"
    )

    rc = cli_mcp_add.cmd_mcp_add(
        "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
    )

    assert rc == 0
    warned = f"[agent6] WARNING: browser not probed: a run would refuse: {said}\n"
    assert capsys.readouterr().err == warned


def test_under_container_a_command_server_lands_unprobed_as_a_run_refuses_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `container`, the add said "a run starts it unconfined" of a server a run refuses."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    cfg = tmp_path.parent / f"{tmp_path.name}-cfg" / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('[sandbox]\nisolation = "container"\n', encoding="utf-8")

    def _no_probe(_spec: object) -> tuple[tuple[()], tuple[()], str]:
        raise AssertionError("the add probed a server a run refuses")

    monkeypatch.setattr(cli_mcp_add, "_probe", _no_probe)

    rc = cli_mcp_add.cmd_mcp_add(
        "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert "browser not probed: a run would refuse: MCP server 'browser' would run on" in err
    assert "a run starts it unconfined" not in err


def test_the_enable_hint_names_the_config_the_entry_went_to(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The enable hint names the config the entry went to.

    Following the hint after `--repo` enables MCP for this repository, not for every repository on
    the machine.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=True
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "written to the repo config" in out
    assert "agent6 config set --repo mcp.enabled true" in out
    assert cli_mcp_add.cmd_mcp_list() == 0
    assert "disabled (agent6 config set --repo mcp.enabled true)" in capsys.readouterr().out

    assert write.set_config_value(tmp_path, "mcp.enabled", "true", to_repo=True) is None
    rc = cli_mcp_add.cmd_mcp_add(
        "second", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=True
    )
    assert rc == 0
    assert capsys.readouterr().out.endswith("\nwritten to the repo config.\n")


def test_a_second_add_under_the_same_name_says_it_replaces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    args: dict[str, object] = {"url": "", "token_env": "", "pass_env": [], "to_repo": False}

    assert cli_mcp_add.cmd_mcp_add("browser", command=_server_argv(), **args) == 0  # pyrefly: ignore[bad-argument-type]
    assert "replacing" not in capsys.readouterr().out
    argv = [*_server_argv(), "--again"]
    assert cli_mcp_add.cmd_mcp_add("browser", command=argv, **args) == 0  # pyrefly: ignore[bad-argument-type]

    assert "written to the global config, replacing browser." in capsys.readouterr().out
    assert layer.load_effective(tmp_path).config.mcp.servers["browser"].command == tuple(argv)


def test_an_entry_in_the_other_layer_is_named_not_called_replaced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The merged config is not the layer being written.

    A repo-layer entry plus a global add leaves the repo entry winning, and the inverse shadows
    the global one; each write says which.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    args: dict[str, object] = {"url": "", "token_env": "", "pass_env": []}

    assert cli_mcp_add.cmd_mcp_add("b", command=_server_argv(), to_repo=True, **args) == 0  # pyrefly: ignore[bad-argument-type]
    capsys.readouterr()
    argv = [*_server_argv(), "--global"]
    assert cli_mcp_add.cmd_mcp_add("b", command=argv, to_repo=False, **args) == 0  # pyrefly: ignore[bad-argument-type]
    out = capsys.readouterr().out
    assert "written to the global config; the repo config's entry for b keeps winning." in out
    assert "replacing" not in out
    assert layer.load_effective(tmp_path).config.mcp.servers["b"].command == tuple(_server_argv())

    assert cli_mcp_add.cmd_mcp_add("c", command=_server_argv(), to_repo=False, **args) == 0  # pyrefly: ignore[bad-argument-type]
    capsys.readouterr()
    assert cli_mcp_add.cmd_mcp_add("c", command=argv, to_repo=True, **args) == 0  # pyrefly: ignore[bad-argument-type]
    out = capsys.readouterr().out
    assert "written to the repo config; it shadows the global config's entry for c." in out
    assert layer.load_effective(tmp_path).config.mcp.servers["c"].command == tuple(argv)


def _server_with_a_private_header(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, config: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write the config and a private header of its server `s`; return both files."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    files = paths.global_config_path(), paths.secrets_path()
    files[0].parent.mkdir(parents=True)
    files[0].write_text(config, encoding="utf-8")
    files[1].write_text('[mcp.servers.s.headers]\nX-Key = "private-key"\n', encoding="utf-8")
    files[1].chmod(0o600)
    return files


@pytest.mark.parametrize(
    ("server", "refusal"),
    [
        (
            '[mcp.servers.s]\nurl = "https://example.org/mcp"\n',
            "set exactly one of `command` (spawn) or `url` (connect)",
        ),
        (
            '[mcp]\nservers.s = { url = "https://example.org/mcp" }\n',
            "mcp.servers.s.enabled lives inside mcp.servers, which is not a plain [table]",
        ),
    ],
    ids=["returned", "raised"],
)
def test_an_add_that_validation_refuses_keeps_the_private_headers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    server: str,
    refusal: str,
) -> None:
    """The add deleted the headers, and then the config refused the new entry."""
    files = _server_with_a_private_header(
        tmp_path, monkeypatch, f'[sandbox]\nisolation = "none"\n{server}'
    )
    before = [file.read_bytes() for file in files]

    assert cli_entry.cli_main(["mcp", "add", "s", "--", "srv"]) == 2

    assert [file.read_bytes() for file in files] == before
    out, err = capsys.readouterr()
    assert refusal in err
    assert "removed" not in out


def test_an_accepted_add_deletes_the_private_headers_before_it_writes_the_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new `url` on disk beside the old server's headers would send them to the new server."""
    config, secrets = _server_with_a_private_header(
        tmp_path, monkeypatch, '[mcp.servers.s]\nurl = "https://example.org/mcp"\n'
    )
    publish = portable.atomic_write
    secrets_at_the_write: list[str] = []

    def spy(path: pathlib.Path, data: str | bytes, *, mode: int | None = None) -> None:
        if path == config:
            secrets_at_the_write.append(secrets.read_text(encoding="utf-8"))
        publish(path, data, mode=mode)

    monkeypatch.setattr(portable, "atomic_write", spy)
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        url = peer.spec.http.url
        assert cli_entry.cli_main(["mcp", "add", "s", "--url", url]) == 0

    assert "removed mcp.servers.s.headers from secrets.toml\n" in capsys.readouterr().out
    assert layer.load_effective(tmp_path).config.mcp.servers["s"].url == url
    (held,) = secrets_at_the_write
    assert "X-Key" not in held


def test_an_add_that_cannot_rewrite_the_secrets_file_writes_no_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = _server_with_a_private_header(
        tmp_path, monkeypatch, '[mcp.servers.s]\nurl = "https://example.org/mcp"\n'
    )
    before = [file.read_bytes() for file in files]

    def full(_path: pathlib.Path, _data: str | bytes, *, mode: int | None = None) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(portable, "atomic_write", full)
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        assert cli_entry.cli_main(["mcp", "add", "s", "--url", peer.spec.http.url]) == 1

    out, err = capsys.readouterr()
    said = "could not clear private headers for s: [Errno 28] No space left on device\n"
    assert err.endswith(f"ERROR: {said}")
    assert "removed" not in out
    assert [file.read_bytes() for file in files] == before


_OLD_URL = "https://example.org/mcp"


def _add_s_where_a_write_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: Callable[[pathlib.Path, pathlib.Path, pathlib.Path], bool],
    *,
    renamed: bool = False,
) -> str:
    """Add another `url` over the server `s`, which has a private header; return that `url`.

    Args:
        tmp_path: The workspace.
        monkeypatch: Sets the config folder and the failing write.
        fails: Given the path of a write, the config file and the secrets file, says whether
            that write raises.
        renamed: The write that raises does so after its rename, so its file has changed.

    Returns:
        The `url` of the add, which ended with the `OSError` of the write.
    """
    config, secrets = _server_with_a_private_header(
        tmp_path, monkeypatch, f'[mcp.servers.s]\nurl = "{_OLD_URL}"\n'
    )
    publish = portable.atomic_write

    def write_or_fail(path: pathlib.Path, data: str | bytes, *, mode: int | None = None) -> None:
        failed = fails(path, config, secrets)
        if renamed or not failed:
            publish(path, data, mode=mode)
        if failed:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(portable, "atomic_write", write_or_fail)
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        url = peer.spec.http.url
        with pytest.raises(OSError, match="No space left on device"):
            cli_mcp_add.cmd_mcp_add(
                "s", command=[], url=url, token_env="", pass_env=[], to_repo=False
            )
    return url


def test_an_add_whose_config_write_fails_puts_the_private_headers_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The headers were deleted, the config write failed, and the old entry stayed without them."""
    _add_s_where_a_write_fails(tmp_path, monkeypatch, lambda path, config, _: path == config)

    cfg = layer.load_effective(tmp_path).config
    assert cfg.mcp.servers["s"].url == _OLD_URL
    assert mcp_secrets.load(cfg, "s").headers == (("X-Key", "private-key"),)
    assert capsys.readouterr().out.endswith(
        "removed mcp.servers.s.headers from secrets.toml\n"
        "restored mcp.servers.s.headers in secrets.toml\n"
    )


def test_an_add_whose_config_write_fails_after_its_rename_leaves_the_headers_deleted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Headers that are put back beside the new `url` go to the new server."""
    url = _add_s_where_a_write_fails(
        tmp_path, monkeypatch, lambda path, config, _: path == config, renamed=True
    )

    cfg = layer.load_effective(tmp_path).config
    assert cfg.mcp.servers["s"].url == url
    assert mcp_secrets.load(cfg, "s").headers == ()
    out = capsys.readouterr().out
    assert out.endswith("removed mcp.servers.s.headers from secrets.toml\n")


def test_an_add_that_cannot_put_the_private_headers_back_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The config write failed, and nothing said that the old entry had lost its headers."""
    # The secrets file is written twice: the deletion goes through, and the restoring does not.
    secrets_write_fails = iter([False, True])

    def fails(path: pathlib.Path, config: pathlib.Path, secrets: pathlib.Path) -> bool:
        return path == config or (path == secrets and next(secrets_write_fails))

    _add_s_where_a_write_fails(tmp_path, monkeypatch, fails)

    cfg = layer.load_effective(tmp_path).config
    assert cfg.mcp.servers["s"].url == _OLD_URL
    assert mcp_secrets.load(cfg, "s").headers == ()
    out, err = capsys.readouterr()
    assert out.endswith("removed mcp.servers.s.headers from secrets.toml\n")
    said = "could not restore private headers for s: [Errno 28] No space left on device\n"
    assert err.endswith(f"ERROR: {said}")


def test_a_binary_missing_on_the_host_is_named_without_a_sandbox_hint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path that exists nowhere is a plain ENOENT.

    No `extra_read_paths` grant would change it, so the sandbox hint stays out.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "dead",
        command=["/nonexistent/agent6-test-server"],
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )

    assert rc == 1
    err = capsys.readouterr().err
    assert "/nonexistent/agent6-test-server: no such file on this host" in err
    assert "extra_read_paths" not in err


def test_an_existing_file_that_is_not_executable_is_named_as_such(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    script = tmp_path / "server.py"
    script.write_text("print(1)\n", encoding="utf-8")
    script.chmod(0o644)

    rc = cli_mcp_add.cmd_mcp_add(
        "plain", command=[str(script)], url="", token_env="", pass_env=[], to_repo=False
    )

    assert rc == 1
    assert f"{script}: not executable on this host" in capsys.readouterr().err


def test_a_server_that_does_not_answer_writes_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole point of the order: config never names a server that failed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "dead",
        command=["/nonexistent/agent6-test-server"],
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )

    assert rc == 1
    assert "nothing was written" in capsys.readouterr().err
    assert layer.load_effective(tmp_path).config.mcp.servers == {}


def test_a_server_with_no_tools_writes_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It handshakes fine and is still useless.

    Naming it would add a server the model can never call.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    rc = cli_mcp_add.cmd_mcp_add(
        "empty",
        command=_server_argv(tools=False),
        url="",
        token_env="",
        pass_env=[],
        to_repo=False,
    )

    assert rc == 1
    assert layer.load_effective(tmp_path).config.mcp.servers == {}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"command": [], "url": ""}, "exactly one"),
        ({"command": ["x"], "url": "https://h/mcp"}, "exactly one"),
        ({"command": ["x"], "url": "", "token_env": "T"}, "--pass-env"),
        ({"command": [], "url": "https://h/mcp", "pass_env": ["V"]}, "--token-env"),
    ],
)
def test_a_mismatched_transport_and_env_flag_is_named(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kwargs: dict[str, object],
    message: str,
) -> None:
    """A mismatched transport and env flag is named.

    Each transport owns one env flag, so the wrong pairing is a mistake worth naming rather than a
    setting that silently does nothing.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    args: dict[str, object] = {"token_env": "", "pass_env": [], "to_repo": False, **kwargs}

    rc = cli_mcp_add.cmd_mcp_add("s", **args)  # pyrefly: ignore[bad-argument-type]

    assert rc == 2
    assert message in capsys.readouterr().err
    assert layer.load_effective(tmp_path).config.mcp.servers == {}


def test_an_argv_round_trips_through_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written as a TOML array, not a shell string.

    A string would validate as a tuple of characters and the server would never start again.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    argv = [*_server_argv(), "--flag=a b", 'quote"inside']

    assert (
        cli_mcp_add.cmd_mcp_add("q", command=argv, url="", token_env="", pass_env=[], to_repo=False)
        == 0
    )
    assert layer.load_effective(tmp_path).config.mcp.servers["q"].command == tuple(argv)


def test_the_listing_says_how_each_server_is_reached(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    from agent6 import paths

    cfg_path = paths.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        "[mcp.servers.spawned]\ncommand = ['x', '-y']\n"
        "[mcp.servers.dialled]\nurl = 'https://h/mcp'\ntoken_env = 'T'\n",
        encoding="utf-8",
    )

    assert cli_mcp_add.cmd_mcp_list() == 0
    out = capsys.readouterr().out
    assert "spawn   x -y" in out
    assert "connect https://h/mcp" in out
    assert "token from $T" in out
    assert "disabled (agent6 config set mcp.enabled true)" in out, (
        "mcp.enabled is off by default and that is worth saying; the servers are global"
    )


def test_the_listing_while_mcp_is_enabled_starts_with_its_first_server(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`MCP is enabled` and a blank line stood above the servers: a state at rest."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "c.toml"
    config.write_text(
        "[mcp]\nenabled = true\n[mcp.servers.spawned]\ncommand = ['x', '-y']\n", encoding="utf-8"
    )
    assert cli_mcp_add.cmd_mcp_list((config,)) == 0
    assert capsys.readouterr().out == f"  {'spawned':<16} spawn   x -y\n"


def test_the_listing_of_nothing_says_how_to_add_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    assert cli_mcp_add.cmd_mcp_list() == 0
    assert "agent6 mcp add" in capsys.readouterr().out


def test_a_server_whose_every_tool_is_unusable_is_refused_with_the_reasons(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal names each skipped tool and why, so the operator can correct the server.

    It said only "started but exposed no tools", which hid the reasons it held.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    argv = _server_argv(name="read page")
    rc = cli_mcp_add.cmd_mcp_add(
        "p", command=argv, url="", token_env="", pass_env=[], to_repo=False
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "tool 'read page' of MCP server 'p' is not offered to the model: its name has" in err
    assert not (tmp_path.parent / f"{tmp_path.name}-cfg" / "agent6" / "config.toml").exists()


def test_the_probe_leaves_no_server_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It starts one to ask what it can do, and must not leak it into the operator's session."""
    import subprocess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    # The token rides the -c script, so a leaked server's /proc cmdline would
    # carry it and pgrep -f would find it; pid-suffixed so parallel runs and
    # stale processes cannot collide. The tool it lists proves the probe really
    # spawned this argv (its workspace is read-only, so no marker file can).
    token = f"agent6-leak-probe-{os.getpid()}"
    argv = _server_argv()
    argv[2] = f"# {token}\n" + argv[2]

    assert (
        cli_mcp_add.cmd_mcp_add("p", command=argv, url="", token_env="", pass_env=[], to_repo=False)
        == 0
    )
    assert "mcp__p__read_page" in capsys.readouterr().out, "the probe really did start it"
    left = subprocess.run(["pgrep", "-f", token], capture_output=True, check=False)
    assert left.returncode != 0, f"probe server leaked: pids {left.stdout.decode()!r}"


def test_a_passed_secret_is_redacted_from_a_server_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passed secret is redacted from a server failure.

    A third-party server may echo a pass_env credential to stderr; that tail rides into MCPError and
    the durable mcp.server_unavailable event, so the passed value is redacted before it leaves the
    transport.
    """
    from agent6.tools import mcp_client, mcp_rpc

    srv_py = tmp_path / "srv.py"
    srv_py.write_text(
        "import os, sys\n"
        "sys.stderr.write('boom: ' + os.environ.get('MY_MCP_SECRET', '') + '\\n')\n"
        "sys.stderr.flush()\n"
        # readline: accept the initialize write before dying, so death is
        # detected on the response wait (the path that carries the stderr
        # tail), never as a write-time EPIPE (which carries no server words).
        "sys.stdin.readline()\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MY_MCP_SECRET", "sk-supersecret-123")
    srv = mcp_client._MCPServer(
        name="leaky",
        command=("/usr/bin/python3", str(srv_py)),
        startup_timeout_s=3.0,
        call_timeout_s=3.0,
        pass_env=("MY_MCP_SECRET",),
        policy=None,
    )
    try:
        with pytest.raises(mcp_rpc.MCPError) as exc:
            srv.start()
    finally:
        srv.close()
    msg = str(exc.value)
    assert "sk-supersecret-123" not in msg
    assert "<REDACTED>" in msg


@pytest.mark.parametrize("machine", [False, True])
def test_pass_env_refuses_the_web_sign_in_secret_at_config_load(*, machine: bool) -> None:
    """The name is reserved even when no provider uses it and the variable is unset."""
    import pydantic

    from agent6.config import model as config_model

    env = ["AGENT6_WEB_SECRET"]
    raw = (
        {"machine": {"allowed_env": env}}
        if machine
        else {"mcp": {"servers": {"s": {"command": ["srv"], "pass_env": env}}}}
    )
    with pytest.raises(
        pydantic.ValidationError,
        match="AGENT6_WEB_SECRET holds the web sign-in secret; remove it from this list",
    ):
        config_model.Config.model_validate(raw)


def test_direct_config_also_refuses_a_provider_key_in_pass_env() -> None:
    """The invariant lives in Config, not only `mcp add`.

    A direct TOML edit naming a provider's api_key_env in a server's pass_env is rejected at load,
    so it cannot hand a third-party server a provider API key.
    """
    from agent6.config import model as config_model

    with pytest.raises(Exception, match="never passes a provider key"):
        config_model.Config.model_validate(
            {
                "providers": {"anthropic": {"backend": "anthropic", "api_key_env": "ANTH_KEY"}},
                "mcp": {"servers": {"s": {"command": ["srv"], "pass_env": ["ANTH_KEY"]}}},
            }
        )


def test_add_confirms_a_plaintext_nonloopback_token_and_no_is_the_default(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Add confirms a plaintext non-loopback token, and no is the default.

    A url and token_env over plaintext http to a non-loopback host is connectable (a VPN or internal
    endpoint is a real case) but confirmed first, naming the cost. Declining probes nothing and
    writes nothing.
    """
    from agent6.tools import mcp_catalog, mcp_client
    from agent6.ui.cli import mcp_add

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))

    class _Tty:
        def isatty(self) -> bool:
            return True

    def _no_probe(
        spec: mcp_client.MCPServerSpec,
    ) -> tuple[tuple[mcp_catalog.MCPToolDescriptor, ...], tuple[mcp_catalog.MCPToolSkip, ...], str]:
        pytest.fail("declined add must not probe")

    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")
    monkeypatch.setattr(mcp_add, "_probe", _no_probe)
    rc = cli_mcp_add.cmd_mcp_add(
        "corp",
        command=[],
        url="http://mcp.corp.internal/mcp",
        token_env="TOK",
        pass_env=[],
        to_repo=False,
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "WARNING" in err and "readable on the network" in err
    assert not (tmp_path / "cfg" / "agent6" / "config.toml").exists()


def test_add_headless_warns_and_proceeds_on_plaintext_nonloopback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no terminal to ask, the add proceeds with the same loud warning (warn, never refuse.

    The config is explicit).
    """
    import io

    from agent6.tools import mcp_catalog, mcp_client
    from agent6.ui.cli import mcp_add

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    monkeypatch.setattr(sys, "stdin", io.StringIO())

    def _fake_probe(
        spec: mcp_client.MCPServerSpec,
    ) -> tuple[tuple[mcp_catalog.MCPToolDescriptor, ...], tuple[mcp_catalog.MCPToolSkip, ...], str]:
        return (
            (
                mcp_catalog.MCPToolDescriptor(
                    server_name="corp", tool_name="t", description="", input_schema={}
                ),
            ),
            (),
            "",
        )

    monkeypatch.setattr(mcp_add, "_probe", _fake_probe)
    url = "http://mcp.corp.internal/mcp?key=private-query"
    rc = cli_mcp_add.cmd_mcp_add(
        "corp",
        command=[],
        url=url,
        token_env="TOK",
        pass_env=[],
        to_repo=False,
    )
    assert rc == 0
    assert cli_mcp_add.cmd_mcp_list() == 0
    out, err = capsys.readouterr()
    assert "WARNING" in err and "readable on the network" in err
    assert "private-query" not in out + err
    assert "http://mcp.corp.internal/mcp?<REDACTED>" in out
    written = layer.load_effective(tmp_path).config.mcp.servers["corp"]
    assert written.url == url and written.token_env == "TOK"


def test_mcp_add_argv_does_not_clobber_the_dispatch_verb() -> None:
    """The `mcp add` argv does not clobber the dispatch verb.

    An `add` positional sharing its dest with the root subparser's command verb makes the
    `--`-separated argv dispatch on a list and crash (unhashable dict key) before any of add's
    own validation.
    """
    from agent6.ui.cli import parser

    args = parser.build_parser().parse_args(["mcp", "add", "files", "--", "npx", "-y", "srv"])
    assert args.command == "mcp"
    assert args.server_command == ["npx", "-y", "srv"]


def test_mcp_add_without_a_transport_refuses_cleanly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mcp add x` reached the dispatch table with args.command rebound to an empty list.

    "unexpected TypeError", a crash log, exit 1.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    monkeypatch.delenv("AGENT6_DEBUG", raising=False)
    assert cli_entry.cli_main(["mcp", "add", "x"]) == 2
    err = capsys.readouterr().err
    assert "exactly one" in err
    assert "unexpected" not in err


def test_add_probes_a_spawned_server_under_the_runs_sandbox(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handshake proves the server the run will spawn.

    A spawned server is probed with the run's jail policy, a --url server with none.
    """
    from agent6.tools import mcp_catalog, mcp_client
    from agent6.ui.cli import mcp_add, mcp_sign_in_flow

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    seen: list[mcp_client.MCPServerSpec] = []

    def _asks_for_none(*_args: object) -> None:
        return None

    # The sign-in has its own tests; here the url server answers as one that asks for none.
    monkeypatch.setattr(mcp_sign_in_flow, "sign_in_interactively", _asks_for_none)

    def _fake_probe(
        spec: mcp_client.MCPServerSpec,
    ) -> tuple[tuple[mcp_catalog.MCPToolDescriptor, ...], tuple[mcp_catalog.MCPToolSkip, ...], str]:
        seen.append(spec)
        return (), (), "did not start"

    monkeypatch.setattr(mcp_add, "_probe", _fake_probe)
    assert (
        cli_mcp_add.cmd_mcp_add(
            "calc", command=["python3", "s.py"], url="", token_env="", pass_env=[], to_repo=False
        )
        == 1
    )
    assert (
        cli_mcp_add.cmd_mcp_add(
            "web",
            command=[],
            url="http://127.0.0.1:1/mcp",
            token_env="",
            pass_env=[],
            to_repo=False,
        )
        == 1
    )
    spawned, connected = seen
    assert spawned.policy is not None and spawned.policy.cwd == tmp_path
    assert connected.policy is None


def test_remove_drops_the_entry_from_the_layer_that_declares_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mcp remove` is the inverse of add: the entry goes as a unit."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    assert (
        cli_mcp_add.cmd_mcp_add(
            "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
        )
        == 0
    )
    capsys.readouterr()

    assert cli_mcp_add.cmd_mcp_remove("browser") == 0

    assert "browser" not in layer.load_effective(tmp_path).config.mcp.servers
    assert "removed browser from the global config" in capsys.readouterr().out


def test_remove_names_the_other_layer_rather_than_removing_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A global-only entry is not in the repo config.

    The refusal says which command reaches it, instead of "nothing to remove".
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path.parent / f"{tmp_path.name}-cfg"))
    assert (
        cli_mcp_add.cmd_mcp_add(
            "browser", command=_server_argv(), url="", token_env="", pass_env=[], to_repo=False
        )
        == 0
    )
    capsys.readouterr()

    assert cli_mcp_add.cmd_mcp_remove("browser", to_repo=True) == 2

    err = capsys.readouterr().err
    assert "agent6 mcp remove browser" in err
    assert "browser" in layer.load_effective(tmp_path).config.mcp.servers, "nothing was removed"


def test_remove_refuses_an_entry_it_cannot_rewrite_instead_of_claiming_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Remove refuses an entry it cannot rewrite instead of claiming success.

    The line surgery deletes a `[mcp.servers.<name>]` header; a dotted key or an inline table is
    invisible to it, and reporting "removed" there leaves the entry live and its tools reaching the
    model.
    """
    monkeypatch.chdir(tmp_path)
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    (cfg_home / "agent6" / "config.toml").write_text(
        "[agent6]\nconfig_version = 1\n\n[mcp]\nenabled = true\n"
        'servers.dotted = { command = ["true"] }\n',
        encoding="utf-8",
    )

    assert cli_mcp_add.cmd_mcp_remove("dotted") == 2

    assert "not written as a [mcp.servers.dotted] table" in capsys.readouterr().err
    assert "dotted" in layer.load_effective(tmp_path).config.mcp.servers, "nothing was removed"
