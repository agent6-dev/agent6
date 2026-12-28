from __future__ import annotations

import io
import json
import pathlib
import shlex
import sys
from typing import Any

import pytest

from agent6 import paths
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import policy
from agent6.ui.cli import entry
from tests import jail_cases, linked_worktree_env
from tests.unit import test_run_worktree as worktree_tests


@pytest.mark.needs_namespaces
@pytest.mark.parametrize("protect_git", ["auto", "on"])
def test_a_user_worktree_session_reads_git_but_cannot_write_metadata(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, protect_git: str
) -> None:
    """The start grants git reads, keeps the git dir read-only and hides the masked files."""
    repo = worktree_tests._repo(tmp_path, monkeypatch)
    checkout = tmp_path / "user-worktree"
    worktree_tests._git(repo, "worktree", "add", "--detach", str(checkout), "HEAD")
    git_dir = repo / ".git"
    admin = git_dir / "worktrees" / checkout.name
    hidden = admin / "private.txt"
    hidden.write_text("hidden-marker\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(git_dir / "config-home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(git_dir / "state-home"))
    paths.global_config_dir().mkdir(parents=True)
    paths.secrets_path().write_text("# secret-marker\n", encoding="utf-8")
    paths.secrets_path().chmod(0o600)
    config = worktree_tests._CONFIG.replace('isolation = "none"', 'isolation = "full"')
    config = config.replace(
        'run_commands = "deny"',
        f'run_commands = "allow"\nnetwork = "session"\nprotect_git = "{protect_git}"\n'
        f"hide_paths = [{json.dumps(str(hidden))}]",
    )
    paths.global_config_path().write_text(config, encoding="utf-8")
    monkeypatch.chdir(checkout)
    (checkout / "a.py").write_text("x = 3\n", encoding="utf-8")
    config += '\n[git]\ndirty_tree = "include"\n'
    paths.global_config_path().write_text(config, encoding="utf-8")
    index_before = (admin / "index").read_bytes()

    # Each mask names itself, so a failure says which one let something through.
    probe = "; ".join(
        f"{check} && echo {name}-held || echo {name}-OPEN"
        for name, check in (
            ("main-checkout", f"test ! -e {shlex.quote(str(repo / 'a.py'))}"),
            (
                "config-dir",
                f'test -z "$(ls -A {shlex.quote(str(paths.global_config_dir()))} 2>/dev/null)"',
            ),
            # The run's own `shells/logs` dir is bound by design, so no file may be visible.
            (
                "state-files",
                f'test -z "$(find {shlex.quote(str(paths.state_base()))} -type f 2>/dev/null)"',
            ),
            ("hidden-file", f"test ! -s {shlex.quote(str(hidden))}"),
        )
    )
    commands = (
        ["git", "status", "--porcelain"],
        ["git", "log", "-1", "--format=%s"],
        # An identity, so the commit reaches the write the read-only bind refuses.
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "commit",
            "--allow-empty",
            "-m",
            "must not commit",
        ],
        ["sh", "-c", probe],
    )
    turns: list[tuple[dict[str, Any], ...]] = [
        ({"type": "tool_use", "id": f"cmd-{i}", "name": "run_command", "input": {"argv": argv}},)
        for i, argv in enumerate(commands)
    ]
    worktree_tests._script(monkeypatch, *turns)
    assert entry.cli_main(["run", "--session-id", "jailed-linked", "inspect git"]) == 0
    session_dir = worktree_tests._run_dir(repo, "jailed-linked")
    saved = sessions_manifest.read_manifest(session_dir)
    assert saved.worktree is None and saved.worktree_git_dir == git_dir
    events = [json.loads(line) for line in (session_dir / "logs.jsonl").read_text().splitlines()]
    results = [e for e in events if e["type"] == "tool.result" and e["name"] == "run_command"]
    assert len(results) == 4
    status, log, commit, masks = results
    assert status["summary"].startswith("exit=0 "), status
    assert " M a.py" in status["stdout_tail"]
    assert log["summary"].startswith("exit=0 ") and log["stdout_tail"].strip() == "seed", log
    assert not commit["summary"].startswith("exit=0 "), commit
    assert "Read-only file system" in commit["stderr_tail"], commit
    assert "OPEN" not in masks["stdout_tail"] and masks["stdout_tail"].count("-held") == 4, masks
    assert (admin / "index").read_bytes() == index_before
    assert hidden.read_text(encoding="utf-8") == "hidden-marker\n"


@pytest.mark.parametrize("level", jail_cases.LOCAL)
@pytest.mark.parametrize("at", [".git", ".git/objects"])
def test_every_start_refuses_a_write_grant_in_the_git_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    level: str,
    at: str,
) -> None:
    """The jail protects paths under the workspace only, so each start refuses the grant by name.

    `run` alone did. A command of `exec --new` wrote its marker in the repository's git dir.
    """
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.setenv("PROBE_KEY", "made up")
    monkeypatch.chdir(checkout)
    worktree_tests._script(monkeypatch)

    def exits(*argv: str) -> tuple[int, str, str]:
        ping = b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(ping)))
        code = entry.cli_main([*argv])
        return code, *capfd.readouterr()

    def grants(entry_path: pathlib.Path, protect: str) -> tuple[str, ...]:
        config = worktree_tests._CONFIG.replace('isolation = "none"', f'isolation = "{level}"')
        config = config.replace(
            'run_commands = "deny"',
            f'run_commands = "allow"\nprotect_git = "{protect}"\n'
            f"extra_write_paths = [{json.dumps(str(entry_path))}]",
        )
        paths.global_config_path().parent.mkdir(parents=True, exist_ok=True)
        paths.global_config_path().write_text(config, encoding="utf-8")
        marked = f"echo made >{shlex.quote(str(entry_path / 'marker'))}"
        return "exec", "--new", "--", "/bin/sh", "-c", marked

    said = f"REFUSING: {linked_worktree_env.refused(repo / at, repo / '.git')}\n"
    for protect in ("auto", "off", "on"):
        marking = grants(repo / at, protect)
        assert exits(*marking) == (2, "", said), protect
        assert exits("mcp", "serve") == (2, "", said), protect
        assert exits("run", "inspect git") == (2, "", said), protect
    assert not (repo / at / "marker").exists()
    code, out, _err = exits("check", "sandbox")
    lead = "[FAIL] sandbox.refusal: a run would refuse: "
    assert code == 1 and said.replace("REFUSING: ", lead) in out.split("== summary ==")[1]
    # A grant of the repository passes the check of entries inside its git dir.
    if level == "full":
        for protect in ("auto", "on"):
            said = f"REFUSING: {linked_worktree_env.covered(repo, protect)}\n"
            marking = grants(repo, protect)
            assert exits(*marking) == (2, "", said)
            assert not (repo / "marker").exists()
            assert exits("mcp", "serve") == (2, "", said)
            assert exits("run", "inspect git") == (2, "", said)
    elif level == "partial":
        code, _, err = exits(*grants(repo, "auto"))
        assert code == 0 and (repo / "marker").is_file()
        assert "jailed commands can write .git" in err
        assert f"jailed commands can write {repo}, the repository" in err
    # Beside the git dir the same command runs, and the server answers.
    (repo / "notes").mkdir()
    assert exits(*grants(repo / "notes", "auto"))[0] == 0
    assert (repo / "notes/marker").is_file()
    code, out, _err = exits("mcp", "serve")
    assert code == 0 and json.loads(out) == {"jsonrpc": "2.0", "id": 1, "result": {}}
