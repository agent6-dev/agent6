# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`.git` protection covers each folder of the workspace that git reads the repository from.

A `.git` file can name a git dir inside the workspace, and a `commondir` file a common dir. The jail
bound the `.git` file read-only and left those folders writable: hooks, config and refs. The edit
tools wrote them at every level, also where `.git` is a link.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import kinds
from agent6.app import confine, preflight
from agent6.app.machine import run as machine_run
from agent6.app.machine import state_configs
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.harness.prompt import preview as prompt_preview
from agent6.prompts import loop
from agent6.sandbox import detect, jail, jail_launcher, landlock
from agent6.tools import dispatch, git_jail, tool_errors
from agent6.tools import policy as tools_policy
from agent6.ui.cli import check_sandbox, exec_cmds
from tests import child_env, git_layouts, tool_env

_LEVELS: tuple[kinds.IsolationLevel, ...] = ("full", "partial", "none")
_UNPROTECTED = (
    {"sandbox": {"protect_git": "off"}},
    {"git": {"control": "model"}},
)


def _cfg(**sandbox: Any) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": sandbox})


def _bound(policy: kinds.JailPolicy) -> set[pathlib.Path]:
    """Return what the launcher is told to bind read-only in the workspace, each path once."""
    listed = jail_launcher.policy_spec(policy)["extra_protect_paths"]
    assert len(listed) == len({*listed})
    return {*map(pathlib.Path, listed)}


def _policy(
    ws: pathlib.Path, cfg: config_model.Config, level: kinds.IsolationLevel = "full"
) -> kinds.JailPolicy:
    return tools_policy.jail_policy(ws, cfg, level, ("true",))


@pytest.mark.parametrize("word", ["auto", "on"])
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_a_full_jail_binds_the_git_dirs_read_only_and_keeps_their_names(
    tmp_path: pathlib.Path, kind: str, word: str
) -> None:
    """The `.git` file alone was bound, and the folder it names was the commands' to write.

    A mount pins its own name and no folder above it: below the first level of the workspace a
    command could move the git dir away with its folder, and put its own at the old name.
    """
    made = git_layouts.make(tmp_path, kind)
    ws, bound = made.workspace, _bound(_policy(made.workspace, _cfg(protect_git=word)))
    assert bound == {(ws / ".git").resolve(), made.kept}
    for git_dir in made.dirs:
        assert any(git_dir.is_relative_to(path) for path in bound)
        assert confine.movable_folder(git_dir, [ws], bound) is None


@pytest.mark.parametrize("kind", git_layouts.OUTSIDE)
def test_a_git_dir_outside_the_workspace_gives_the_launcher_nothing_to_bind(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """The launcher reports a protected path outside the workspace on stderr at every start."""
    made = git_layouts.make(tmp_path, kind)
    assert _bound(_policy(made.workspace, _cfg(protect_git="on"))) == {made.workspace / ".git"}
    assert confine.config_refusal(_cfg(protect_git="on"), "full", made.workspace) is None


@pytest.mark.parametrize("kind", git_layouts.BROKEN)
def test_a_git_file_that_names_no_repository_starts_or_refuses_as_before(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """A run refuses the checkout, and a jail there protects the `.git` file and no other folder."""
    ws = git_layouts.broken(tmp_path, kind)
    assert _bound(_policy(ws, _cfg(protect_git="on"))) == {ws / ".git"}
    assert confine.config_refusal(_cfg(protect_git="on"), "full", ws) is None
    assert preflight.git_repo_refusal(ws) == (
        f"{ws / '.git'} is not a valid linked worktree pointer; no git dir is granted."
    )


def _of_exec(ws: pathlib.Path) -> kinds.JailPolicy:
    with exec_cmds.exec_policy(ws, config_model.Config(), "full", ("true",)) as policy:
        return policy


def _of_server(ws: pathlib.Path) -> kinds.JailPolicy:
    server = sandbox_config.MCPServerEntry(command=("notes",))
    policy = session_setup.mcp_server_policy(config_model.Config(), ws, "full", server)
    assert policy is not None
    return policy


def _of_tool_state(ws: pathlib.Path) -> kinds.JailPolicy:
    states = {"check": state_configs.StateConfig(config_model.Config(), "full")}
    build = machine_run.machine_tool_policy_factory(
        states, ws, protect_paths=(), data_dir=None, shared_writes=()
    )
    return build("check", ("true",), 5.0, ())


@pytest.mark.parametrize("build", [_of_exec, _of_server, _of_tool_state])
@pytest.mark.parametrize("kind", ["first level", "worktree around its repository"])
def test_each_jail_in_the_workspace_protects_them(
    tmp_path: pathlib.Path, kind: str, build: Any
) -> None:
    """A run's commands alone got the read grant of a linked worktree's git dir."""
    made = git_layouts.make(tmp_path, kind)
    assert _bound(build(made.workspace)) == {made.workspace / ".git", made.kept}


@pytest.mark.parametrize("raw", _UNPROTECTED, ids=["protect_git off", "git.control model"])
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_a_config_that_lets_the_model_write_git_leaves_them_writable(
    tmp_path: pathlib.Path, kind: str, raw: dict[str, Any]
) -> None:
    made, cfg = git_layouts.make(tmp_path, kind), config_model.Config.model_validate(raw)
    assert _policy(made.workspace, cfg).extra_protect_paths == ()
    tools = dispatch.ToolDispatcher(root=made.workspace, config=cfg, isolation="full")
    for git_dir in made.dirs:
        note = git_dir.relative_to(made.workspace) / "note"
        tools.dispatch("apply_edit", _creating(str(note)))
        assert (git_dir / "note").is_file()
    tools.close()


def _creating(path: str) -> dict[str, Any]:
    return {"path": path, "edits": [{"kind": "create", "old_string": "", "new_string": "x\n"}]}


@pytest.mark.parametrize("level", _LEVELS)
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_the_edit_tools_write_in_no_git_dir(
    tmp_path: pathlib.Path, kind: str, level: kinds.IsolationLevel
) -> None:
    """They run outside the jail: `apply_edit` of `meta.git/config` was written at every level."""
    made = git_layouts.make(tmp_path, kind)
    ws, before = made.workspace, sorted(tmp_path.rglob("*"))
    (ws / "decoy").symlink_to(made.common)
    tools = dispatch.ToolDispatcher(root=ws, config=_cfg(protect_git="auto"), isolation=level)
    for git_dir in made.dirs:
        shown = git_dir.relative_to(ws)
        for path in (f"{shown}/hooks/planted", f"{git_dir}/hooks/planted"):
            patch = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n"
            for tool, call in (("apply_edit", _creating(path)), ("apply_patch", {"patch": patch})):
                if tool == "apply_patch" and path.startswith("/"):
                    call["path"] = path
                with pytest.raises(tool_errors.ToolError) as said:
                    tools.dispatch(tool, call)
                start = f"Refusing to write under {shown}/ (git history/metadata)"
                assert str(said.value).startswith(start) and repr(path) in str(said.value)
    with pytest.raises(tool_errors.ToolError, match="Refusing to write under"):
        tools.dispatch("apply_edit", _creating("decoy/planted"))
    (ws / "decoy").unlink()
    assert sorted(tmp_path.rglob("*")) == before
    # Beside a git dir an edit works, in the folder that a `full` jail binds with it too.
    beside = made.common.parent / "notes.md"
    tools.dispatch("apply_edit", _creating(str(beside.relative_to(ws))))
    assert beside.is_file()
    tools.close()


def test_the_edit_tools_refuse_a_git_dir_that_a_write_grant_covers(tmp_path: pathlib.Path) -> None:
    """Below `full` such a start only warns, and says that the edit tools still refuse `.git`."""
    made = git_layouts.make(tmp_path, "elsewhere")
    cfg = _cfg(isolation="full", extra_write_paths=[str(made.common.parent)])
    tools = dispatch.ToolDispatcher(root=made.workspace, config=cfg, isolation="full")
    path = f"{made.common}/hooks/planted"
    with pytest.raises(tool_errors.ToolError) as said:
        tools.dispatch("apply_edit", _creating(path))
    assert str(said.value) == (
        f"Refusing to write under {made.common}/ (git history/metadata): {path!r}"
    )
    tools.dispatch("apply_edit", _creating(f"{made.common.parent}/notes.md"))
    tools.close()


def test_a_git_file_rewritten_during_a_session_moves_no_protection(tmp_path: pathlib.Path) -> None:
    """The folders are those of the start: no command, and nothing on the host, can move them.

    At `full` the file is read-only to commands. Below it, or from the host, it can change.
    """
    made = git_layouts.make(tmp_path, "first level")
    ws, planted, cfg = made.workspace, made.workspace / "planted", _cfg(protect_git="auto")
    child_env.git(ws, "init", "-q", "--bare", str(planted))
    running = _policy(ws, cfg)
    tools = dispatch.ToolDispatcher(root=ws, config=cfg, isolation="none")
    (ws / ".git").write_text("gitdir: planted\n", encoding="utf-8")
    assert _bound(running) == {ws / ".git", made.git_dir}
    with pytest.raises(tool_errors.ToolError, match=r"Refusing to write under meta\.git/ "):
        tools.dispatch("apply_edit", _creating("meta.git/hooks/planted"))
    tools.close()
    # The next start reads the file again.
    assert _bound(_policy(ws, cfg)) == {ws / ".git", planted}


def test_a_machines_clone_keeps_its_own_git_dir_where_the_checkout_has_a_link(
    tmp_path: pathlib.Path,
) -> None:
    """The link's target was carried over, so the clone's own `.git` was writable.

    Its object files are hard links to the repository's: at `full` agent6 copies none.
    """
    made = git_layouts.make(tmp_path, "link")
    clone = tmp_path.resolve() / "clone"
    child_env.git(made.workspace, "clone", "-q", str(made.workspace), str(clone))
    policy = machine_run._in_clone(_of_tool_state(made.workspace), clone, made.workspace)
    assert clone / ".git" in _bound(policy)


def test_agent6s_own_git_writes_the_repository_that_the_commands_jail_protects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder left in its jail's read-only list would end each of its commits."""
    made = git_layouts.make(tmp_path, "worktree around its repository")

    def full(*_args: object, **_kwargs: object) -> str:
        return "full"

    monkeypatch.setattr(tools_policy, "workspace_isolation", full)
    operator = git_jail.OperatorGitConfig((), None, None)
    cfg = _cfg(protect_git="auto")
    opened = git_jail.for_checkout(made.workspace, cfg, operator, worktree_git_dir=made.common)
    assert opened is not None
    opened.close()
    assert opened.policy.extra_protect_paths == ()
    assert made.common in opened.policy.extra_rw_paths


def _force(monkeypatch: pytest.MonkeyPatch, level: str) -> None:
    """Make `check sandbox` report a level on any host, with passing probes."""
    host = detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="6.14", major=6, minor=14),
        userns_supported=True,
        landlock_abi=8,
        seccomp_arch_supported=True,
        sandbox_available=True,
    )

    def select(_requested: str, _env: object) -> str:
        return level

    def run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(detect, "probed_environment", lambda: host)
    monkeypatch.setattr(detect, "resolve_isolation", select)
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 8)
    monkeypatch.setattr(jail, "run_in_jail", run)
    tool_env.tool_folders(monkeypatch)


@pytest.mark.parametrize("level", _LEVELS)
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_check_sandbox_has_a_row_for_each_git_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    level: str,
) -> None:
    """One row said that `.git` was read-only, for the file, and none named the folder."""
    made = git_layouts.make(tmp_path, kind)
    monkeypatch.chdir(made.workspace)
    _force(monkeypatch, level)
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = capsys.readouterr().out.partition("commands (run_command")[2].splitlines()
    note = "sandbox.protect_git: configured auto, "
    if level != "full":
        writable = f"  ! ({note}writable: protection requires full isolation)"
        assert f"    rw           {made.common}{writable}" in rows
        assert not [row for row in rows if f" {made.common.parent}  (sandbox.protect_git" in row]
        return
    assert f"    ro           {made.common}  ({note}read-only under full)" in rows
    around = f"({note}read-only under full: it holds the repository's git dir)"
    said = [row for row in rows if around in row]
    assert said == ([] if made.kept == made.common else [f"    ro           {made.kept}  {around}"])


@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_check_sandbox_calls_a_git_dir_writable_where_the_model_controls_git(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    """But for the repository of a linked worktree, which a run's commands are granted to read."""
    made = git_layouts.make(tmp_path, kind)
    monkeypatch.chdir(made.workspace)
    _force(monkeypatch, "full")
    check_sandbox.check_sandbox_section(config_model.Config.model_validate(_UNPROTECTED[1]))
    rows = capsys.readouterr().out.partition("commands (run_command")[2].splitlines()
    note = "sandbox.protect_git: configured auto, "
    expected = (
        f"    rw           {made.common}  ({note}writable: auto is off under git.control = 'model')"
    )
    if kind == "worktree around its repository":
        expected = f"    ro           {made.common}  ({note}read-only under full)"
    assert expected in rows
    assert not [row for row in rows if "it holds the repository's git dir" in row]


@pytest.mark.parametrize("level", ["full", "partial"])
def test_the_prompt_says_read_only_only_where_no_command_writes_the_git_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """In a linked worktree around its repository the rule was false at `partial`."""

    def shown(_config: config_model.Config) -> str:
        return level

    monkeypatch.setattr(prompt_preview, "_shown_isolation", shown)
    made = git_layouts.make(tmp_path, "worktree around its repository")
    beside = made.common.parent / "beside"
    child_env.git(made.common.parent, "worktree", "add", "-q", "--detach", str(beside))

    def reads(cfg: config_model.Config, root: pathlib.Path) -> bool:
        return loop.GIT_PROTECT_RULE in prompt_preview.system_prompt_for(cfg, root)

    # A run gets a read grant on the repository of a linked worktree, whatever the config says.
    for cfg in (_cfg(), *map(config_model.Config.model_validate, _UNPROTECTED)):
        # The git dir of `beside` lies outside it, where no command of a session there writes.
        assert reads(cfg, beside)
        assert reads(cfg, made.workspace) is (level == "full")
        # The repository's own checkout has a `.git` folder.
        assert reads(cfg, made.common.parent) is (level == "full" and cfg.protects_git)
