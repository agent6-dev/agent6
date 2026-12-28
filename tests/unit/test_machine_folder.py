# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""At `full` the first-level folder that holds a machine's files is read-only for its states.

A mount pins its own name and no folder above it. After `mv m m2` a command made another
`m/r/scripts/check.sh`, and the next state ran it.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app import confine
from agent6.app import reporter as app_reporter
from agent6.app.machine import agent, host_preflight, run, state_configs
from agent6.config import layer
from agent6.config import model as config_model
from agent6.machine import contracts, live_world
from agent6.sandbox import jail, tool_paths
from agent6.sessions import layout
from tests import child_env, linked_worktree_env
from tests.unit import test_skill_folders

# Pytest keeps its files in the host's /tmp by default, which `partial` grants.
home_outside_tmp = test_skill_folders.home_outside_tmp

_TOOL = """
machine = "checker"
version = 1
initial = "check"

[budget]
max_transitions = 5

[states.check]
kind = "tool"
command = ["scripts/check.sh"]
timeout_s = 5
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


def _bundle(folder: pathlib.Path) -> pathlib.Path:
    """Write a machine with one tool state and its script; return the machine file."""
    (folder / "scripts").mkdir(parents=True)
    script = folder / "scripts/check.sh"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    machine = folder / "checker.asm.toml"
    machine.write_text(_TOOL, encoding="utf-8")
    return machine


def _kept(
    machine: pathlib.Path,
    cwd: pathlib.Path,
    isolation: kinds.IsolationLevel,
    configs: tuple[pathlib.Path, ...] = (),
) -> tuple[pathlib.Path, ...]:
    files = host_preflight.machine_protect_paths(machine, cwd, configs)
    return host_preflight.protected_at(isolation, files, cwd)


def test_a_file_in_a_subfolder_is_kept_by_the_folder_directly_below_the_workspace(
    tmp_path: pathlib.Path,
) -> None:
    ws = tmp_path.resolve()
    deep, top = _bundle(ws / "machines/nightly"), _bundle(ws)
    ops = ws / "ops/env/prod.toml"
    ops.parent.mkdir(parents=True)
    ops.write_text("", encoding="utf-8")
    files = (deep, deep.parent / "scripts", ops)
    assert _kept(deep, ws, "full", (ops,)) == (ws / "machines", ws / "ops")
    for level in ("partial", "none"):
        assert _kept(deep, ws, level, (ops,)) == files
    # Directly in the workspace each file is its own mount, and what is kept stays the same.
    for level in ("full", "partial", "none"):
        assert _kept(top, ws, level) == (top, ws / "scripts")
    assert _kept(top, ws, "full", (ops,)) == (top, ws / "scripts", ws / "ops")
    # By the resolved name, and nothing outside the workspace.
    (ws / "cur").symlink_to(ws / "machines/nightly")
    assert _kept(ws / "cur/checker.asm.toml", ws, "full") == (ws / "machines",)
    assert _kept(deep, ws / "ops", "full") == ()


@pytest.fixture
def full(monkeypatch: pytest.MonkeyPatch) -> list[kinds.JailPolicy]:
    """Resolve `full` on any host, answer each command with success, and collect the policies."""
    ran: list[kinds.JailPolicy] = []

    def ok(policy: kinds.JailPolicy) -> kinds.CommandResult:
        ran.append(policy)
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", ok)
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    # No PATH folder of the host draws a warning.
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", tuple)
    return ran


def _operator(text: str) -> None:
    target = paths.global_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _started(machine: pathlib.Path, *configs: pathlib.Path) -> list[str]:
    """Run the machine to its end and return the warnings of its start."""
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(machine, reporter, config_paths=configs) == 0, said
    start = "[agent6] WARNING: "
    return [line.removeprefix(start) for line in said if line.startswith(start)]


@pytest.mark.parametrize("level", ["full", "partial"])
@pytest.mark.parametrize("folder", ["machines", ".", "machines/nightly"])
def test_a_start_protects_the_folder_in_each_jail_and_prints_nothing_new(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: list[kinds.JailPolicy],
    folder: str,
    level: str,
) -> None:
    ws = tmp_path.resolve() / "ws"
    machine = _bundle(ws / folder)
    monkeypatch.chdir(ws)
    _operator(f'[sandbox]\nisolation = "{level}"\n')
    said = _started(machine.relative_to(ws))
    if level == "full":
        assert said == []
    whole = level == "full" and folder != "."
    kept = (ws / "machines",) if whole else (machine, machine.parent / "scripts")
    assert full and all(
        tuple(p for p in policy.extra_protect_paths if p != ws / ".git") == kept for policy in full
    )


def test_a_start_protects_the_folder_of_a_config_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: list[kinds.JailPolicy]
) -> None:
    ws = tmp_path.resolve() / "ws"
    machine, ops = _bundle(tmp_path.resolve() / "elsewhere"), ws / "ops/env/prod.toml"
    ops.parent.mkdir(parents=True)
    ops.write_text('[sandbox]\nisolation = "full"\n', encoding="utf-8")
    monkeypatch.chdir(ws)
    assert _started(machine, ops) == []
    assert [policy.extra_protect_paths for policy in full] == [(ws / ".git", ws / "ops")]


@pytest.mark.parametrize("level", ["full", "partial"])
@pytest.mark.parametrize("clones", [False, True])
def test_an_agent_state_gets_the_list_of_its_level_at_its_own_checkout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    clones: bool,
) -> None:
    """One list goes to the state's process, which gives it to its jail and to its edit tools."""
    ws = tmp_path.resolve() / "ws"
    machine = _bundle(ws / "machines/nightly")
    files = host_preflight.machine_protect_paths(machine, ws)
    seen: list[dict[str, Any]] = []

    def popen(argv: list[str], **_kwargs: object) -> None:
        seen.append(json.loads(pathlib.Path(argv[-2]).read_text(encoding="utf-8")))
        raise OSError("no process here")

    def no_clone(*_args: object, **_kwargs: object) -> None:
        return None

    def no_import(*args: object) -> object:
        return args[4]

    monkeypatch.setattr(agent.subprocess, "Popen", popen)
    monkeypatch.setattr(agent, "clone_at_machine_chain", no_clone)
    monkeypatch.setattr(agent, "_import_machine_clone", no_import)
    runner = agent.build_machine_agent_runner(
        {"fix": agent.StateOverlay({}, level)},
        ws,
        tmp_path / "m" / "agent_transcripts",
        files,
        machine_id="m" if clones else None,
        clone_root=tmp_path / "clones" if clones else None,
    )
    runner(contracts.AgentRequest(prompt="p", timeout_s=5.0, state_name="fix"), None)
    root = tmp_path / "clones/state-0000" if clones else ws
    kept = [ws / "machines"] if level == "full" else files
    assert seen[0]["root"] == str(root)
    assert seen[0]["protect_paths"] == [str(root / path.relative_to(ws)) for path in kept]


def _moved(said: list[str]) -> list[str]:
    return [line for line in said if "this machine's" in line]


def test_a_grant_that_lets_commands_move_the_workspace_of_a_machine_warns_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: list[kinds.JailPolicy]
) -> None:
    """A command put another folder where the workspace was, with other machine files in it."""
    you = tmp_path.resolve() / "you"
    ws = you / "a/ws"
    machine = _bundle(ws / "machines")
    monkeypatch.chdir(ws)
    _granting("full", "off", you)
    assert _moved(_started(machine)) == [
        f"jailed commands can rename {you / 'a'}, which holds this machine's workspace {ws},"
        f" because it sits inside {you} (sandbox.extra_write_paths). A command could then put"
        f" other machine files in its place. Grant the folders below {you} that commands write."
    ]
    assert full


def test_a_link_to_the_files_of_a_machine_warns_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: list[kinds.JailPolicy]
) -> None:
    """The machine file and its scripts are behind one link, which a command can change."""
    ws = tmp_path.resolve() / "ws"
    _bundle(ws / "real")
    (ws / "machines").symlink_to("real")
    monkeypatch.chdir(ws)
    _operator('[sandbox]\nisolation = "full"\n')
    assert _moved(_started(pathlib.Path("machines/checker.asm.toml"))) == [
        f"jailed commands can change the link {ws / 'machines'} -> {ws / 'real'}, which leads to"
        " this machine's files. A command could then put other machine files in its place. Replace"
        " the link with the folder it leads to."
    ]
    assert (ws / "real") in full[0].extra_protect_paths


def test_a_link_to_a_file_of_a_machine_is_replaced_by_the_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: list[kinds.JailPolicy]
) -> None:
    """The warning for the machine file's own link said to put a folder in its place."""
    ws = tmp_path.resolve() / "ws"
    _bundle(ws / "real")
    names = {"checker.asm.toml": "file", "scripts": "folder"}
    for name in names:
        (ws / name).symlink_to(f"real/{name}")
    monkeypatch.chdir(ws)
    _operator('[sandbox]\nisolation = "full"\n')
    assert _moved(_started(pathlib.Path("checker.asm.toml"))) == [
        f"jailed commands can change the link {ws / name} -> {ws / 'real' / name}, which leads to"
        " this machine's files. A command could then put other machine files in its place. Replace"
        f" the link with the {what} it leads to."
        for name, what in names.items()
    ]
    assert full


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("case", ["partial", "outside", "beside", "inner link"])
def test_a_machine_whose_files_keep_their_place_draws_no_warning(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: list[kinds.JailPolicy],
    case: str,
) -> None:
    """Below `full`, for an installed machine, directly below a grant, and in a protected folder."""
    you = tmp_path.resolve() / "you"
    ws = you / "ws" if case == "beside" else you / "a/ws"
    grants = [you] if case != "inner link" else []
    ws.mkdir(parents=True)
    machine = _bundle(tmp_path / "installed" if case == "outside" else ws / "machines/nightly")
    if case == "inner link":
        (ws / "machines/cur").symlink_to("nightly")
        machine = ws / "machines/cur/checker.asm.toml"
    monkeypatch.chdir(ws)
    level = "partial" if case == "partial" else "full"
    _operator(
        f'[sandbox]\nisolation = "{level}"\nprotect_git = "off"\n'
        f"extra_write_paths = {[*map(str, grants)]}\n"
    )
    assert _moved(_started(machine)) == []
    assert full


def test_a_tool_states_policy_takes_the_list_of_its_own_level(tmp_path: pathlib.Path) -> None:
    ws = tmp_path.resolve()
    machine = _bundle(ws / "machines")
    levels: dict[str, kinds.IsolationLevel] = {"jailed": "full", "shared": "partial"}
    build: live_world.ToolPolicyFactory = run.machine_tool_policy_factory(
        {
            name: state_configs.StateConfig(config_model.Config(), level)
            for name, level in levels.items()
        },
        ws,
        protect_paths=host_preflight.machine_protect_paths(machine, ws),
        data_dir=None,
        in_place=False,
        shared_writes=(),
    )
    kept = {name: build(name, ("true",), 5.0, ()).extra_protect_paths for name in levels}
    assert kept == {
        "jailed": (ws / ".git", ws / "machines"),
        "shared": (machine, ws / "machines/scripts"),
    }


def _exit(machine: pathlib.Path, start: str = "REFUSING: ") -> tuple[int, list[str]]:
    """Run the machine, and return the exit code and the lines that start so."""
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    code = run.run_machine(machine, reporter)
    return code, [line for line in said if line.startswith(start)]


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("level", ["full", "partial"])
@pytest.mark.parametrize("hidden", ["deep/in/app.env", "absent.env", "."])
def test_a_hidden_path_in_the_machines_own_data_folder_refuses_the_start(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: list[kinds.JailPolicy],
    hidden: str,
    level: str,
) -> None:
    """Each tool state's jail gets `data/` over the masks, so its commands read the entry."""
    ws = tmp_path.resolve() / "ws"
    machine = _bundle(ws)
    monkeypatch.chdir(ws)
    data = layout.machines_root(paths.state_dir(ws)) / "checker" / "data"
    (data / "deep/in").mkdir(parents=True)
    (data / "deep/in/app.env").touch()
    entry = data / hidden
    _operator(f'[sandbox]\nisolation = "{level}"\nhide_paths = ["{entry}"]\n')
    assert _exit(machine) == (
        2,
        [
            f"REFUSING: sandbox.hide_paths lists {str(entry)!r}, which overlaps {str(data)!r}"
            " (the machine's data folder). A tool state's command gets that folder whole, so"
            " nothing in it stays hidden. Drop the entry, or keep what it names outside that"
            " folder."
        ],
    )
    assert full == []


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize(
    ("level", "hidden"),
    [
        ("full", "other/data/app.env"),
        ("partial", "other/data/app.env"),
        ("full", "checker"),
        ("partial", "checker"),
        ("none", "checker/data/app.env"),
    ],
)
def test_a_hidden_path_that_no_tool_state_is_given_alone_starts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: list[kinds.JailPolicy],
    level: str,
    hidden: str,
) -> None:
    """Another instance's folder, the whole instance folder, and a level with no jail."""
    ws = tmp_path.resolve() / "ws"
    machine = _bundle(ws)
    monkeypatch.chdir(ws)
    entry = layout.machines_root(paths.state_dir(ws)) / hidden
    _operator(f'[sandbox]\nisolation = "{level}"\nhide_paths = ["{entry}"]\n')
    assert _exit(machine) == (0, [])
    assert full


@pytest.mark.parametrize("protect", ["auto", "off", "on"])
def test_a_machine_in_a_linked_worktree_refuses_a_write_grant_in_the_git_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: list[kinds.JailPolicy],
    protect: str,
) -> None:
    """`agent6 run` refused the grant, and `machine run` gave it to each state."""
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    machine = _bundle(checkout / "machines")
    child_env.git(checkout, "add", "-A")
    child_env.git(checkout, "commit", "-q", "-m", "machine")
    monkeypatch.chdir(checkout)
    grant = repo / ".git/objects"
    _operator(
        f'[sandbox]\nisolation = "full"\nprotect_git = "{protect}"\n'
        f'extra_write_paths = ["{grant}"]\n'
    )
    said = linked_worktree_env.refused(grant, repo / ".git")
    assert _exit(machine) == (2, [f"REFUSING: {said}"])
    assert full == []


_CLONING = """
machine = "checker"
version = 1
initial = "check"

[budget]
max_transitions = 5

[states.check]
kind = "tool"
command = ["scripts/check.sh"]
timeout_s = 5
on = { ok = "done", nonzero = "fix", timeout = "done" }

[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.fix]
kind = "agent"
mode = "MODE"
prompt = "fix it"
output = "out"
timeout_s = 5
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


@pytest.fixture
def cloning(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make a repository two levels below `you` with a machine whose states work in clones."""
    ws = tmp_path.resolve() / "you/a/ws"
    ws.parent.mkdir(parents=True)
    child_env.init_repo(ws)
    machine = _bundle(ws)
    _commit(machine, "run")
    monkeypatch.chdir(ws)
    return machine


def _commit(machine: pathlib.Path, mode: str) -> None:
    """Commit the machine with its agent state in a mode: one that runs is committed."""
    machine.write_text(_CLONING.replace("MODE", mode), encoding="utf-8")
    child_env.git(machine.parent, "add", "-A")
    child_env.git(machine.parent, "commit", "-q", "-m", f"machine {mode}")


# A model for the agent state, then the table of an MCP server's own sandbox settings.
_MODEL = (
    '[providers.stub]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1/v1"\n'
    'auth_style = "none"\n[models.default]\nmodel = "stub/m"\n'
)
_SERVER = (
    '[mcp]\nenabled = true\n[mcp.servers.notes]\ncommand = ["notes"]\n[mcp.servers.notes.sandbox]\n'
)


def _granting(level: str, protect: str, grant: pathlib.Path, *, served: bool = False) -> None:
    """Write a config whose one write grant is the commands', or an MCP server's own."""
    _operator(
        f'{_MODEL}[sandbox]\nisolation = "{level}"\nprotect_git = "{protect}"\n'
        f'{_SERVER if served else ""}extra_write_paths = ["{grant}"]\n'
    )


def _cloned(said: list[str]) -> list[str]:
    return [line for line in said if "that this machine's states clone" in line]


@pytest.mark.usefixtures("full", "home_outside_tmp")
def test_a_grant_that_covers_the_repository_a_machine_clones_warns_once_at_partial(
    cloning: pathlib.Path,
) -> None:
    """The states' commands could write the repository itself, and nothing said so."""
    ws = cloning.parent
    _granting("partial", "auto", ws.parent)
    # At `partial` the clone of a state ends the run: this process has no jail for agent6's git.
    code, said = _exit(cloning, "[agent6] WARNING: ")
    assert code == 1
    assert _cloned(said) == [
        f"[agent6] WARNING: jailed commands can write {ws}, the repository that this machine's"
        f" states clone, because {ws.parent} (sandbox.extra_write_paths) covers it. A command could"
        " change its files and its .git, which git on this host uses. Grant the folders below"
        f" {ws.parent} that commands write."
    ]


@pytest.mark.parametrize("protect", ["auto", "on"])
@pytest.mark.parametrize("git_file", [False, True])
def test_a_grant_that_covers_the_repository_a_machine_clones_refuses_at_full(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], protect: str, git_file: bool
) -> None:
    """The start ran each state with the repository writable."""
    ws = cloning.parent
    if git_file:
        # A state's clone has a `.git` directory all the same, so `off` starts the machine.
        store = ws.parent.parent / "store"
        child_env.git(ws, "init", "-q", "--separate-git-dir", str(store))
    _granting("full", protect, ws.parent)
    assert _exit(cloning) == (
        2,
        [
            f"REFUSING: sandbox.protect_git = '{protect}' requires a repository that commands"
            f" cannot write, but sandbox.extra_write_paths entry {ws.parent} covers {ws}, the"
            f" repository that this machine's states clone. Grant the folders below {ws.parent}"
            " that commands write, or set sandbox.protect_git = 'off' to let commands write .git."
        ],
    )
    assert full == []


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize(
    ("level", "protect"), [("full", "auto"), ("full", "on"), ("partial", "auto")]
)
def test_a_servers_own_grant_does_not_count_for_the_repository_a_machine_clones(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], level: str, protect: str
) -> None:
    """The start refused, or warned, for a folder that no state writes: no state gets a server."""
    grant = cloning.parent.parent
    _granting(level, protect, grant, served=True)
    code, said = _exit(cloning, "")
    assert _cloned(said) == []
    # At `partial` the clone of a state ends the run: this process has no jail for agent6's git.
    assert code == (0 if level == "full" else 1), said
    assert bool(full) is (level == "full")
    assert not [policy for policy in full if grant in policy.extra_rw_paths]


def _starts_for_a_servers_grant_alone(
    machine: pathlib.Path,
    full: list[kinds.JailPolicy],
    grant: pathlib.Path,
    refused: str,
    *,
    protect: str,
    served: bool,
) -> None:
    """Check that a machine starts with a server's own grant, and refuses the commands' own.

    Args:
        machine: The machine file, in the workspace.
        full: The policies of the commands that ran.
        grant: The one write grant.
        refused: What a refusal says of the grant, after its key.
        protect: The `sandbox.protect_git` of the start.
        served: The grant is an MCP server's own; else `sandbox.extra_write_paths` lists it.
    """
    _granting("full", protect, grant, served=served)
    code, said = _exit(machine)
    if not served:
        # Each state's jail gets this grant.
        assert (code, len(said), full) == (2, 1, [])
        assert f"but sandbox.extra_write_paths entry {grant} {refused}" in said[0]
        return
    assert (code, said) == (0, [])
    assert full and not [policy for policy in full if grant in policy.extra_rw_paths]
    # A session starts the server, so its start refuses the same config.
    cfg = layer.load_effective(machine.parent).config
    session = confine.config_refusal(cfg, "full", machine.parent) or ""
    assert f"but mcp.servers.notes.sandbox.extra_write_paths entry {grant} {refused}" in session


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("served", [True, False])
@pytest.mark.parametrize("mode", ["run", "read_only"])
@pytest.mark.parametrize("protect", ["auto", "on"])
def test_a_servers_own_grant_that_holds_the_workspace_two_levels_down_starts_a_machine(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], protect: str, mode: str, served: bool
) -> None:
    """The start refused for a folder that no state can rename: no state gets a server."""
    ws = cloning.parent
    if mode != "run":
        _commit(cloning, mode)
    refused = f"holds it below a folder that commands can rename: {ws.parent}."
    _starts_for_a_servers_grant_alone(
        cloning, full, ws.parent.parent, refused, protect=protect, served=served
    )


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("served", [True, False])
@pytest.mark.parametrize("mode", ["run", "read_only"])
@pytest.mark.parametrize("protect", ["auto", "on"])
def test_a_servers_own_grant_on_the_repository_of_a_linked_worktree_starts_a_machine(
    cloning_worktree: pathlib.Path,
    full: list[kinds.JailPolicy],
    protect: str,
    mode: str,
    served: bool,
) -> None:
    """From a linked worktree the start refused for a repository that no state can write."""
    repo = cloning_worktree.parent.parent.parent / "a/ws"
    if mode != "run":
        _commit(cloning_worktree, mode)
    refused = f"covers {repo}, the repository "
    _starts_for_a_servers_grant_alone(
        cloning_worktree, full, repo.parent, refused, protect=protect, served=served
    )


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("case", ["network", "link", "hidden"])
def test_a_machine_is_not_refused_for_what_a_server_alone_would_get(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], case: str
) -> None:
    """The start refused for a server's network, a link on its grant, its grant in a hidden path."""
    ws, you = cloning.parent, cloning.parent.parent.parent
    level, sandbox = "full", ""
    if case == "network":
        level, server = "partial", 'network = "session"\n'
    elif case == "link":
        (you / "real").mkdir()
        (you / "link").symlink_to(you / "real")
        server = f'extra_read_paths = ["{you / "link/notes"}"]\n'
    else:
        (you / "secret/notes").mkdir(parents=True)
        sandbox = f'hide_paths = ["{you / "secret"}"]\n'
        server = f'extra_write_paths = ["{you / "secret/notes"}"]\n'
    _operator(f'{_MODEL}[sandbox]\nisolation = "{level}"\n{sandbox}{_SERVER}{server}')
    code, said = _exit(cloning)
    assert said == []
    # At `partial` the clone of a state ends the run: this process has no jail for agent6's git.
    assert (code, bool(full)) == ((0, True) if level == "full" else (1, False))
    # A session starts the server, so its start refuses the same config.
    session = confine.config_refusal(layer.load_effective(ws).config, level, ws) or ""
    assert "notes" in session


@pytest.mark.parametrize("protect", ["on", "auto"])
def test_a_machine_whose_states_work_in_place_is_not_judged_by_its_repository(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], protect: str
) -> None:
    """Its commands write the workspace anyway: no state works in a clone."""
    ws = cloning.parent
    _commit(cloning, "read_only")
    _granting("full", protect, ws.parent)
    assert _cloned(_started(cloning)) == []
    assert full


@pytest.mark.parametrize("state", ["check", "fix"])
@pytest.mark.parametrize("protect", ["auto", "on"])
def test_the_refusal_names_the_state_whose_own_config_protects_git(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], state: str, protect: str
) -> None:
    """A tool state writes in a clone too, even if only that state protects git."""
    ws = cloning.parent
    own = f'\n[states.{state}.config.sandbox]\nprotect_git = "{protect}"\n'
    cloning.write_text(cloning.read_text(encoding="utf-8") + own, encoding="utf-8")
    child_env.git(ws, "commit", "-qam", protect)
    _granting("full", "off", ws.parent)
    code, said = _exit(cloning)
    assert (code, len(said), full) == (2, 1, [])
    lead = f"REFUSING: [states.{state}.config]: sandbox.protect_git = '{protect}' requires"
    assert said[0].startswith(lead)
    assert f" covers {ws}, the repository that this machine's states clone. " in said[0]


@pytest.fixture
def cloning_worktree(cloning: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Give the machine of `cloning` a linked worktree to start in, in a folder `trees`."""
    repo = cloning.parent
    checkout = repo.parent.parent / "trees/one"
    checkout.parent.mkdir()
    child_env.git(repo, "worktree", "add", "-q", "--detach", str(checkout))
    monkeypatch.chdir(checkout)
    return checkout / cloning.name


def _of_the_source(said: list[str]) -> list[str]:
    """Return each line about the source, whatever it is called: a machine's or a session's."""
    return [
        line
        for line in said
        if line.removeprefix("[agent6] WARNING: ").startswith("jailed commands can write")
    ]


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("at", ["trees", "a", "."])
def test_a_machine_that_clones_a_linked_worktree_judges_it_and_its_repository(
    cloning_worktree: pathlib.Path, full: list[kinds.JailPolicy], at: str
) -> None:
    """The machine starts in the worktree, whose `.git` a state in a clone could then change.

    The repository drew two warnings for one grant, and the worktree none.
    """
    checkout = cloning_worktree.parent
    you = checkout.parent.parent
    grant = you / at
    judged = [
        (path, called)
        for path, called in (
            (checkout, "the checkout that this machine's states clone"),
            (you / "a/ws", "the repository that this machine's states clone"),
        )
        if path.is_relative_to(grant)
    ]
    for protect in ("auto", "on"):
        _granting("full", protect, grant)
        code, said = _exit(cloning_worktree)
        assert (code, len(said), full) == (2, 1, [])
        assert f"sandbox.protect_git = '{protect}'" in said[0]
        if at == "trees":
            path, called = judged[0]
            assert f" entry {grant} covers {path}, {called}. Grant the folders below" in said[0]
    _granting("partial", "auto", grant)
    _, said = _exit(cloning_worktree, "[agent6] WARNING: ")
    assert sum("jailed commands can write .git" in line for line in said) == 1
    assert _of_the_source(said) == [
        f"[agent6] WARNING: jailed commands can write {path}, {called}, because {grant}"
        " (sandbox.extra_write_paths) covers it. A command could change its files and its .git,"
        f" which git on this host uses. Grant the folders below {grant} that commands write."
        for path, called in judged
    ]


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("covers", [False, True])
def test_a_machine_that_clones_a_checkout_judges_the_git_dir_that_its_git_file_names(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], covers: bool
) -> None:
    """The start warned of nothing, and `on` ran each state with that git dir writable."""
    ws = cloning.parent
    git_dir = ws.parent.parent / "store/one.git"
    git_dir.parent.mkdir()
    child_env.git(ws, "init", "-q", "--separate-git-dir", str(git_dir))
    assert (ws / ".git").is_file()
    called = f"{git_dir}, the git dir of the repository that this machine's states clone"
    change = "A command could change what git on this host reads there."
    if covers:
        grant = git_dir.parent
        warned = (
            f"write {called}, because {grant} (sandbox.extra_write_paths) covers it. {change} Grant"
            f" the folders below {grant} that commands write."
        )
    else:
        grant = git_dir / "objects"
        warned = (
            f"write in {called}, because of {grant} (sandbox.extra_write_paths). {change} Remove"
            " the entry."
        )
    for protect in ("auto", "on"):
        _granting("full", protect, grant)
        code, said = _exit(cloning)
        assert (code, len(said), full) == (2, 1, [])
        assert f"sandbox.protect_git = '{protect}'" in said[0]
        reaches = "covers" if covers else "lets commands write in"
        assert f" entry {grant} {reaches} {git_dir}, the git dir of the repository " in said[0]
    _granting("partial", "auto", grant)
    _, said = _exit(cloning, "[agent6] WARNING: ")
    assert [line for line in said if str(git_dir) in line] == [
        f"[agent6] WARNING: jailed commands can {warned}"
    ]


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("mode", ["run", "read_only"])
@pytest.mark.parametrize("reach", ["in the git dir", "around it", "moves the workspace"])
def test_a_refused_grant_advises_off_where_it_starts_the_states_of_a_machine(
    cloning: pathlib.Path, full: list[kinds.JailPolicy], reach: str, mode: str
) -> None:
    """For states in clones of a checkout with a separate git dir, the refusal left `off` out.

    `off` starts them, since each clone has a `.git` directory. It starts no state that works in
    the checkout itself.
    """
    ws = cloning.parent
    you = ws.parent.parent
    git_dir = you / "store/one.git"
    git_dir.parent.mkdir()
    child_env.git(ws, "init", "-q", "--separate-git-dir", str(git_dir))
    if mode != "run":
        _commit(cloning, mode)
    grant = {"in the git dir": git_dir / "objects", "around it": git_dir.parent}.get(reach, you)
    step = f"Grant the folders below {grant} that commands write"
    if reach == "in the git dir":
        step = "Remove the entry"
    to_off = ", or set sandbox.protect_git = 'off' to let commands write .git"
    for protect in ("auto", "on"):
        _granting("full", protect, grant)
        code, said = _exit(cloning)
        assert (code, len(said), full) == (2, 1, [])
        assert said[0].endswith(f". {step}{to_off if mode == 'run' else ''}."), said[0]
        named = "that this machine's states clone" in said[0]
        assert named is (mode == "run" and reach != "moves the workspace"), said[0]
    _granting("full", "off", grant)
    code, said = _exit(cloning, "")
    # A state then ends either run: this process has no jail for agent6's git.
    assert code == 1
    assert not [line for line in said if line.startswith("REFUSING: ")]
    no_worktree = f"jail unavailable: {ws / '.git'} is a file that names no linked worktree"
    assert any(no_worktree in line for line in said) is (mode != "run"), said


@pytest.mark.usefixtures("home_outside_tmp")
def test_a_grant_that_the_machines_own_config_drops_does_not_refuse_its_start(
    cloning: pathlib.Path, full: list[kinds.JailPolicy]
) -> None:
    """The operator's own config is judged as for a session: clones change the words alone."""
    ws = cloning.parent
    dropped = "[config.sandbox]\nextra_write_paths = []\n\n[budget]"
    cloning.write_text(
        cloning.read_text(encoding="utf-8").replace("[budget]", dropped), encoding="utf-8"
    )
    child_env.git(ws, "commit", "-qam", "no grant")
    _granting("full", "auto", ws.parent)
    assert _exit(cloning) == (0, [])
    assert full and not [policy for policy in full if ws.parent in policy.extra_rw_paths]


@pytest.mark.parametrize("protect", ["on", "auto"])
def test_a_machine_that_works_in_a_linked_worktree_is_not_judged_by_it(
    cloning_worktree: pathlib.Path, full: list[kinds.JailPolicy], protect: str
) -> None:
    """Its commands write that workspace anyway: no state works in a clone."""
    _commit(cloning_worktree, "read_only")
    _granting("full", protect, cloning_worktree.parent.parent)
    assert _of_the_source(_started(cloning_worktree)) == []
    assert full
