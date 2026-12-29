# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Machine tool egress: per-state network, bundle validation, the bundle read-only in run jails."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

from agent6 import errors, kinds, paths
from agent6.app.machine import bundle as machine_bundle
from agent6.app.machine import host_preflight, run, state_configs
from agent6.config import model as config_model
from agent6.machine import contracts, live_world, schema, semantics
from agent6.machine import engine as machine_engine
from agent6.machine import journal as machine_journal
from agent6.sandbox import detect, jail
from agent6.sessions import layout
from agent6.tools import policy as tools_policy
from tests import child_env

# A two-tool machine: the first tool opts into the network, the second does not.
NET_MACHINE = """
machine = "netdemo"
version = 1
initial = "fetch"

[budget]
max_usd = 1.0
max_transitions = 100

[states.fetch]
kind = "tool"
command = ["scripts/fetch.sh"]
timeout_s = 5
on = { ok = "store", nonzero = "stop_fail", timeout = "stop_fail" }

[states.fetch.config.sandbox]
network = "host"

[states.store]
kind = "tool"
command = ["store"]
timeout_s = 5
on = { ok = "stop_ok", nonzero = "stop_fail", timeout = "stop_fail" }

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "done"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""

TOOL_ONLY_MACHINE = """
machine = "toolonly"
version = 1
initial = "check"

[budget]
max_transitions = 5

[states.check]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "checked"

[states.fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""


SAY_MACHINE = """
machine = "say"
version = 1
initial = "speak"

[budget]
max_transitions = 5

[states.speak]
kind = "tool"
command = ["python3", "scripts/say.py"]
timeout_s = 30
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "spoke"

[states.fail]
kind = "terminal"
status = "failed"
reason = "the script failed"
"""

PARKED_MACHINE = """
machine = "parked"
version = 1
initial = "poll"

[budget]
max_transitions = 5

[states.poll]
kind = "wait"
delay_s = "3600"
on = { tick = "done", signal = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"
"""

# The `partial` cases need no namespaces: Landlock and seccomp bind without them.
_NS = pytest.mark.needs_namespaces
_FULL = pytest.param("full", marks=_NS)


def _write(tmp_path: pathlib.Path, text: str, name: str = "m.asm.toml") -> pathlib.Path:
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return f


def _bundle_beside_a_repository(base: pathlib.Path) -> pathlib.Path:
    """Return the machine file of `base/bundle`; `base/repo` plants a failing `scripts/say.py`."""
    bundle = base / "bundle"
    (bundle / "scripts").mkdir(parents=True)
    (bundle / "scripts" / "say.py").write_text('print("bundle")\n', encoding="utf-8")
    repo = base / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "say.py").write_text('raise SystemExit("planted")\n', encoding="utf-8")
    return _write(bundle, SAY_MACHINE)


@pytest.fixture
def scratch() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-machine-bundle-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.fixture(autouse=True)
def _system_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start agent6 with PATH `/usr/bin:/bin`, not the PATH that ran pytest.

    Under `partial`, `python3` cannot read the `pyvenv.cfg` of an ungranted venv first on PATH.
    """
    monkeypatch.setenv("PATH", "/usr/bin:/bin")


# --- a tool state's network is its config table's -----------------------


def test_a_tool_state_sets_its_network_in_its_config_table(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path, NET_MACHINE))
    fetch = spec.states["fetch"]
    store = spec.states["store"]
    assert isinstance(fetch, schema.ToolState) and fetch.config == {"sandbox": {"network": "host"}}
    assert isinstance(store, schema.ToolState) and store.config == {}


def test_a_network_field_on_a_tool_state_fails_the_load(tmp_path: pathlib.Path) -> None:
    """One spelling: a state's network is `config.sandbox.network`, for tool and agent states."""
    text = NET_MACHINE.replace('command = ["store"]\n', 'command = ["store"]\nnetwork = "host"\n')
    with pytest.raises(schema.MachineError, match="network"):
        semantics.load_machine(_write(tmp_path, text))


# --- the engine names each tool call's state to the World ----------------


@dataclasses.dataclass
class _RecordingWorld:
    state_calls: list[tuple[tuple[str, ...], str]]

    def run_tool(
        self,
        argv: tuple[str, ...],
        timeout_s: float,
        *,
        state: str = "",
        pass_env: tuple[str, ...] = (),
        step_seq: int = 0,
    ) -> contracts.ToolExecResult:
        self.state_calls.append((argv, state))
        return contracts.ToolExecResult(exit_code=0, stdout="", timed_out=False)

    def run_agent(self, request: Any) -> Any:  # pragma: no cover - no agent states here
        raise AssertionError("no agent states")

    def now(self) -> float:
        return 1000.0

    def sleep_until(self, wake_epoch: float | None) -> Any:  # pragma: no cover

        return contracts.WaitWake("tick")

    def materialize_poke(self, payload: Any) -> None:  # pragma: no cover
        pass

    def notify(self, kind: str, state: str, message: str, level: str) -> None:  # pragma: no cover
        pass


def test_engine_names_the_state_of_each_tool_call(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path, NET_MACHINE))
    journal = machine_journal.MachineJournal(tmp_path / "inst")
    world = _RecordingWorld(state_calls=[])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "ok"
    assert world.state_calls == [(("scripts/fetch.sh",), "fetch"), (("store",), "store")]


# LiveWorld builds each call's policy from its state's config; the bounds are checked at startup.


def _patch_jail(monkeypatch: pytest.MonkeyPatch) -> list[kinds.JailPolicy]:
    """Capture every JailPolicy run_tool builds, without forking a real jail."""
    seen: list[kinds.JailPolicy] = []

    def fake_run_in_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(policy)
        return kinds.CommandResult(policy.argv, 0, "", "", 0.0)

    monkeypatch.setattr(jail, "run_in_jail", fake_run_in_jail)
    # Fake command results must not fill the real namespace probe's process-wide cache.
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    return seen


def _world(
    tmp_path: pathlib.Path,
    isolation: kinds.IsolationLevel,
    *,
    cfg: config_model.Config | None = None,
    protect_paths: tuple[pathlib.Path, ...] = (),
    data_dir: pathlib.Path | None = None,
) -> live_world.LiveWorld:
    """A LiveWorld wired exactly as run_machine wires it, through the shared policy builder."""
    factory = run.machine_tool_policy_factory(
        {"": state_configs.StateConfig(cfg or config_model.Config(), isolation)},
        tmp_path,
        protect_paths=protect_paths,
        data_dir=data_dir,
        shared_writes=(),
    )
    return live_world.LiveWorld(
        cwd=tmp_path,
        journal=machine_journal.MachineJournal(tmp_path / "i"),
        tool_policy=factory,
        data_dir=data_dir,
    )


def test_machine_tool_jail_carries_operator_grants_and_protect_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The machine tool jail is built by the same policy builder as run commands.

    An operator's extra read and write grants, hide_paths and protect_git reach it.
    """
    seen = _patch_jail(monkeypatch)
    (tmp_path / ".git").mkdir()
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "extra_read_paths": ["/srv/ro"],
                "extra_write_paths": ["/srv/rw"],
                "hide_paths": ["/srv/secret"],
                "protect_git": "on",
            }
        }
    )
    world = _world(tmp_path, "full", cfg=cfg)
    world.run_tool(("true",), 5.0)
    policy = seen[-1]
    assert pathlib.Path("/srv/ro") in policy.extra_ro_paths
    assert pathlib.Path("/srv/rw") in policy.extra_rw_paths
    assert pathlib.Path("/srv/secret") in policy.hide_paths
    assert (tmp_path / ".git").resolve() in policy.extra_protect_paths


@pytest.mark.parametrize(("isolation", "writable"), [("none", True), ("full", False)])
def test_tool_state_records_its_checkout_before_the_command(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    writable: bool,
) -> None:
    """Only a jail that could write the checkout's git directory leaves the record."""
    (tmp_path / ".git").mkdir()
    world = _world(tmp_path, isolation)

    def check_record(policy: kinds.JailPolicy) -> kinds.CommandResult:
        assert paths.git_exposure_record(policy.cwd).is_file() is writable
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0
        )

    monkeypatch.setattr(jail, "run_in_jail", check_record)
    world.run_tool(("true",), 5.0)


def test_liveworld_non_network_tool_is_isolated(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_jail(monkeypatch)
    world = _world(tmp_path, "full")
    world.run_tool(("true",), 5.0)
    assert seen[-1].network == "none"


def test_liveworld_tool_joins_the_host_network_when_its_config_says_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_jail(monkeypatch)
    world = _world(
        tmp_path, "full", cfg=config_model.Config.model_validate({"sandbox": {"network": "host"}})
    )
    world.run_tool(("true",), 5.0)
    assert seen[-1].network == "host"


def test_liveworld_refuses_a_state_with_no_resolved_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool call never runs under another state's config, or the machine's, by fallback."""
    seen = _patch_jail(monkeypatch)
    world = _world(tmp_path, "full")
    with pytest.raises(contracts.EngineError, match="no config was resolved for state 'ghost'"):
        world.run_tool(("true",), 5.0, state="ghost")
    assert seen == []


def test_liveworld_grants_data_dir_rw_and_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The data dir is RW in every tool jail and exported as $AGENT6_MACHINE_DATA_DIR.
    seen = _patch_jail(monkeypatch)
    data = tmp_path / "i" / "data"
    world = _world(tmp_path, "partial", data_dir=data)
    world.run_tool(("true",), 5.0)
    policy = seen[-1]
    assert data in policy.extra_rw_paths
    # The data dir keeps its host path at every level, so $AGENT6_MACHINE_DATA_DIR holds it.
    assert ("AGENT6_MACHINE_DATA_DIR", str(data)) in policy.env


def test_liveworld_no_data_dir_grants_only_the_home(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_jail(monkeypatch)
    world = _world(tmp_path, "partial")
    world.run_tool(("true",), 5.0)
    # `partial`'s persistent HOME is the only extra grant: no data dir, no data grant.
    assert seen[-1].extra_rw_paths == (paths.jail_cache_home(tmp_path),)
    assert all(k != "AGENT6_MACHINE_DATA_DIR" for k, _ in seen[-1].env)


def test_liveworld_disables_python_bytecode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_jail(monkeypatch)
    world = _world(tmp_path, "partial")
    world.run_tool(("python3", "-m", "unittest"), 5.0)
    assert ("PYTHONDONTWRITEBYTECODE", "1") in seen[-1].env


def test_liveworld_passes_protect_paths_to_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_jail(monkeypatch)
    guarded = (tmp_path / "m.asm.toml", tmp_path / "scripts")
    world = _world(tmp_path, "full", protect_paths=guarded)
    world.run_tool(("true",), 5.0)
    assert guarded[0] in seen[-1].extra_protect_paths
    assert guarded[1] in seen[-1].extra_protect_paths


def test_a_bundle_in_a_subdirectory_runs_its_own_scripts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`machine check` resolves `scripts/` against the bundle, so the run does too.

    A bundle under `machines/` run from the repository root otherwise passes check and fails
    every tool step on a script the jail's cwd does not hold.
    """
    seen = _patch_jail(monkeypatch)
    bundle = tmp_path / "machines"
    (bundle / "scripts").mkdir(parents=True)
    factory = run.machine_tool_policy_factory(
        {"": state_configs.StateConfig(config_model.Config(), "full")},
        tmp_path,
        protect_paths=(),
        data_dir=None,
        bundle_dir=bundle,
        shared_writes=(),
    )
    world = live_world.LiveWorld(
        cwd=tmp_path, journal=machine_journal.MachineJournal(tmp_path / "i"), tool_policy=factory
    )
    world.run_tool(
        ("python3", "scripts/count.py", "./scripts/x.sh", "notes/scripts", "/bin/true"), 5.0
    )
    assert seen[-1].argv == (
        "python3",
        "machines/scripts/count.py",
        "machines/scripts/x.sh",
        "notes/scripts",
        "/bin/true",
    )


def _outside_tool_policy(
    machine: pathlib.Path, repo: pathlib.Path, isolation: kinds.IsolationLevel
) -> live_world.ToolPolicyFactory:
    """Return the tool policy builder `machine run` wires for a machine file outside `repo`."""
    return run.machine_tool_policy_factory(
        {"": state_configs.StateConfig(config_model.Config(), isolation)},
        repo,
        protect_paths=host_preflight.machine_protect_paths(machine, repo),
        data_dir=None,
        bundle_dir=machine.parent,
        shared_writes=(),
    )


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_a_bundle_outside_the_working_directory_runs_its_own_scripts(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A bundle outside the cwd names its script by full path and grants its `scripts/` alone.

    The run otherwise executes `<cwd>/scripts/say.py`, a workspace file a model can write.
    """
    machine = _bundle_beside_a_repository(tmp_path)
    repo = tmp_path / "repo"
    build = _outside_tool_policy(machine, repo, isolation)
    policy = build("", ("python3", "scripts/say.py", "./scripts/x.sh", "notes/scripts"), 5.0, ())
    scripts = (machine.parent / "scripts").resolve()
    assert policy.argv == (
        "python3",
        str(scripts / "say.py"),
        str(scripts / "x.sh"),
        "notes/scripts",
    )
    assert policy.cwd == repo
    bundle = machine.parent.resolve()
    grants = (*policy.extra_ro_paths, *policy.extra_rw_paths, *policy.extra_protect_paths)
    assert [p for p in grants if p.is_relative_to(bundle) or bundle.is_relative_to(p)] == [scripts]
    assert scripts in policy.extra_ro_paths


def test_a_linked_scripts_folder_is_named_where_the_jail_binds_it(tmp_path: pathlib.Path) -> None:
    """The jail binds a grant at its real path, so the command names that path too."""
    machine = _bundle_beside_a_repository(tmp_path)
    real = machine.parent / "lib"
    (machine.parent / "scripts").rename(real)
    (machine.parent / "scripts").symlink_to("lib")
    policy = _outside_tool_policy(machine, tmp_path / "repo", "full")(
        "", ("scripts/say.py",), 5.0, ()
    )
    assert policy.argv == (str(real.resolve() / "say.py"),)
    assert real.resolve() in policy.extra_ro_paths


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_tool_jail_reads_an_outside_bundles_scripts_and_nothing_beside_them(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The tool jail reads the bundle's `scripts/`, cannot write it, nor read the machine file."""
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    machine = _bundle_beside_a_repository(scratch)
    build = _outside_tool_policy(machine, scratch / "repo", isolation)
    scripts = machine.parent / "scripts"

    def run_jailed(*argv: str) -> kinds.CommandResult:
        return jail.run_in_jail(build("", argv, 10.0, ()))

    ran = run_jailed("python3", "scripts/say.py")
    assert (ran.returncode, ran.stdout) == (0, "bundle\n"), ran.stderr
    wrote = run_jailed("sh", "-c", f"echo x > {scripts}/new.py")
    assert wrote.returncode != 0 and not (scripts / "new.py").exists()
    read = run_jailed("cat", str(machine))
    assert read.returncode != 0 and "machine" not in read.stdout


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_an_outside_bundle_with_no_scripts_folder_runs_its_tool_states_clean(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The grant names a `scripts/` that does not exist; the jail runs the command, silently."""
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    (scratch / "bundle").mkdir()
    (scratch / "repo").mkdir()
    machine = _write(scratch / "bundle", TOOL_ONLY_MACHINE)
    build = _outside_tool_policy(machine, scratch / "repo", isolation)
    assert (machine.parent / "scripts") in build("", ("true",), 10.0, ()).extra_ro_paths
    ran = jail.run_in_jail(build("", ("sh", "-c", "echo plain"), 10.0, ()))
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "plain\n", "")


@pytest.mark.parametrize("isolation", [_FULL, "partial", "none"])
def test_check_test_and_run_take_an_outside_bundles_own_script(
    scratch: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """`machine run` executes the script `check` and `test` validated, not the workspace's.

    A scratch folder off /tmp: below `full` every state writes the host's /tmp.
    """
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    from agent6.ui.cli import entry

    machine = _bundle_beside_a_repository(scratch)
    (machine.parent / "scripts" / "say_test.py").write_text(
        "import subprocess, sys\n"
        'said = subprocess.run([sys.executable, "scripts/say.py"], capture_output=True)\n'
        'assert said.stdout == b"bundle\\n", said\n',
        encoding="utf-8",
    )
    config = _write(scratch, f'[sandbox]\nisolation = "{isolation}"\n', "operator.toml")
    monkeypatch.chdir(scratch / "repo")
    for verb in ("check", "test", "run"):
        assert entry.main(["--config", str(config), "machine", verb, str(machine)]) == 0, verb
    assert "OK: say ended in 'done'" in capsys.readouterr().out


@pytest.mark.parametrize("isolation", [_FULL, "partial", "none"])
def test_a_bundle_a_state_can_write_is_refused(
    scratch: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """A tool state ran a script an earlier state rewrote through a write grant over the bundle."""
    from agent6.ui.cli import entry

    machine = _bundle_beside_a_repository(scratch)
    bundle = machine.parent
    config = _write(
        scratch,
        f'[sandbox]\nisolation = "{isolation}"\nextra_write_paths = ["{bundle}"]\n',
        "operator.toml",
    )
    monkeypatch.chdir(scratch / "repo")
    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 2
    assert (
        f"{bundle / 'scripts'} (the machine's scripts folder) overlaps {bundle}, which a state"
        " of this machine can write"
    ) in capsys.readouterr().err


def _bundle_at(folder: pathlib.Path) -> pathlib.Path:
    """Write the say machine and its script into a folder; return the machine file."""
    (folder / "scripts").mkdir(parents=True)
    (folder / "scripts" / "say.py").write_text('print("bundle")\n', encoding="utf-8")
    return _write(folder, SAY_MACHINE)


@pytest.mark.parametrize(
    ("isolation", "home"),
    [("partial", ""), pytest.param("full", 'home = "cache"\n', marks=_NS, id="full-cache")],
)
def test_a_bundle_in_the_jails_home_is_refused(
    scratch: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
    home: str,
) -> None:
    """A tool state rewrote a script of a bundle kept in the jail's persistent HOME."""
    from agent6.ui.cli import entry

    repo = scratch / "repo"
    repo.mkdir()
    # The suite's cache home is under /tmp, which `partial` grants whole and refuses first.
    monkeypatch.setenv("XDG_CACHE_HOME", str(scratch / "xdg-cache"))
    jail_home = paths.jail_cache_home(paths.checkout_root(repo))
    jail_home.mkdir(mode=0o700, parents=True)
    machine = _bundle_at(jail_home / "bundle")
    config = _write(scratch, f'[sandbox]\nisolation = "{isolation}"\n{home}', "operator.toml")
    monkeypatch.chdir(repo)
    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 2
    assert (
        f"{machine.parent / 'scripts'} (the machine's scripts folder) overlaps {jail_home},"
    ) in capsys.readouterr().err


def test_a_bundle_in_the_instances_data_folder_is_refused(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool state rewrote a script of a bundle kept in `data/`, which every tool state writes."""
    from agent6.ui.cli import entry

    repo = scratch / "repo"
    repo.mkdir()
    # The suite's state home is under /tmp, which `partial` grants whole and refuses first.
    monkeypatch.setenv("XDG_STATE_HOME", str(scratch / "xdg-state"))
    data = layout.machines_root(paths.state_dir(repo)) / "say" / "data"
    machine = _bundle_at(data / "bundle")
    config = _write(scratch, '[sandbox]\nisolation = "partial"\n', "operator.toml")
    monkeypatch.chdir(repo)
    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 2
    assert (
        f"{machine.parent / 'scripts'} (the machine's scripts folder) overlaps {data},"
    ) in capsys.readouterr().err


@pytest.mark.parametrize("isolation", ["partial", _FULL])
def test_a_workspace_holding_the_install_stores_is_refused_at_start(
    scratch: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """A tool state rewrote an installed skill and machine: the data folder was in the checkout."""
    from agent6.ui.cli import entry

    machine = _bundle_at(scratch / "bundle")
    repo = scratch / "repo"
    skill = repo / "xdg-data" / "agent6" / "skills" / "sk"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sk\ndescription: d\n---\nb\n", encoding="utf-8")
    monkeypatch.setenv("XDG_DATA_HOME", str(repo / "xdg-data"))
    config = _write(scratch, f'[sandbox]\nisolation = "{isolation}"\n', "operator.toml")
    monkeypatch.chdir(repo)
    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 2
    assert (
        f"agent6's installed skills folder {str(skill.parent)!r} is inside the workspace"
        f" {str(repo)!r}: jailed commands could rewrite what a later run or machine runs. Start"
        " agent6 in a folder that does not hold it, such as a project's folder.\n"
    ) in capsys.readouterr().err


def test_a_packed_workspace_holds_no_install_store(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pack's `.agent6/skills` is a copy: the pack rule refuses the start until unpack."""
    from agent6.app import confine
    from agent6.ui.cli import entry

    machine = _bundle_at(scratch / "bundle")
    skill = paths.data_dir() / "skills" / "sk"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sk\ndescription: d\n---\nb\n", encoding="utf-8")
    repo = scratch / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    assert entry.main(["pack"]) == 0
    assert (repo / ".agent6" / "skills" / "sk" / "SKILL.md").is_file()
    assert confine.check_workspace_outside_private_dirs(repo) is None
    config = _write(scratch, '[sandbox]\nisolation = "partial"\n', "operator.toml")
    run = ["--config", str(config), "machine", "run", str(machine)]
    with pytest.raises(errors.PackError, match="a pack is present"):
        entry.main(run)
    assert entry.main(["unpack", "--yes"]) == 0
    assert entry.main(run) == 0, capsys.readouterr().err


@pytest.mark.parametrize(("isolation", "refused"), [("partial", True), ("full", False)])
def test_a_bundle_in_the_host_tmp_is_refused_below_full(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, refused: bool
) -> None:
    """Below `full` every state writes the host's /tmp, so a bundle there could be rewritten."""
    resolved = state_configs.StateConfig(config_model.Config(), isolation)
    configs = state_configs.MachineConfigs(resolved, resolved, {"speak": resolved})
    shared = state_configs.shared_write_regions(configs, tmp_path)
    scripts = tools_policy.HOST_TMP / "a-bundle" / "scripts"
    refusal = host_preflight.scripts_grant_refusal(scripts, configs, {}, tmp_path, shared, ())
    if refused:
        assert refusal is not None
        assert (
            f"overlaps {tools_policy.HOST_TMP}" in refusal
            and "Move the machine out of /tmp" in refusal
        )
    else:
        assert refusal is None


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_bundle_under_a_hidden_path_is_refused(
    scratch: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """The scripts grant reopened a folder `sandbox.hide_paths` lists, and a tool read it."""
    from agent6.ui.cli import entry

    machine = _bundle_beside_a_repository(scratch)
    bundle = machine.parent
    config = _write(
        scratch,
        f'[sandbox]\nisolation = "{isolation}"\nhide_paths = ["{bundle}"]\n',
        "operator.toml",
    )
    monkeypatch.chdir(scratch / "repo")
    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 2
    assert (
        f"sandbox.hide_paths lists {str(bundle)!r}, and {str(bundle / 'scripts')!r}"
        " (the machine's scripts folder) lies inside it"
    ) in capsys.readouterr().err


def test_a_live_instance_of_an_outside_bundle_refuses_an_edited_script(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The instance records an outside bundle and holds a continuation to it, as for any bundle."""
    from agent6.ui.cli import entry

    script = tmp_path / "bundle" / "scripts" / "do.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('hi')\n", encoding="utf-8")
    machine = _write(tmp_path / "bundle", PARKED_MACHINE)
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path / "repo")
    assert entry.main(["machine", "run", str(machine), "--exit-on-wait"]) == 0
    script.write_text("print('changed')\n", encoding="utf-8")
    assert entry.main(["machine", "run", str(machine), "--exit-on-wait"]) == 2
    assert "scripts/do.py differs from the instance's recorded copy" in capsys.readouterr().err


# --- machine-file immutability (_machine_protect_paths) --------------------


def test_protect_paths_include_machine_file_and_scripts(tmp_path: pathlib.Path) -> None:
    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    got = host_preflight.machine_protect_paths(f, tmp_path)
    assert f.resolve() in got
    assert (tmp_path / "scripts").resolve() in got


def test_protect_paths_skip_missing_scripts(tmp_path: pathlib.Path) -> None:
    f = _write(tmp_path, NET_MACHINE)  # no scripts/ dir
    got = host_preflight.machine_protect_paths(f, tmp_path)
    assert got == (f.resolve(),)


def test_protect_paths_exclude_machine_outside_cwd(tmp_path: pathlib.Path) -> None:
    # A machine file outside the mounted cwd is not in the child's view, so cannot be protected.
    outside = tmp_path.parent / "outside.asm.toml"
    outside.write_text(NET_MACHINE, encoding="utf-8")
    sub = tmp_path / "repo"
    sub.mkdir()
    assert host_preflight.machine_protect_paths(outside, sub) == ()


# --- bundle / script-path validation ---------------------------------------


def test_bundle_ok_when_script_exists(tmp_path: pathlib.Path) -> None:
    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "fetch.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    spec = semantics.load_machine(f)
    assert machine_bundle.validate_bundle(spec, f) == []


def test_bundle_flags_missing_script(tmp_path: pathlib.Path) -> None:
    f = _write(tmp_path, NET_MACHINE)  # references scripts/fetch.sh, never created
    spec = semantics.load_machine(f)
    problems = machine_bundle.validate_bundle(spec, f)
    assert any("not found in bundle" in p for p in problems)


def test_bundle_flags_escaping_command_ref(tmp_path: pathlib.Path) -> None:
    text = NET_MACHINE.replace(
        'command = ["scripts/fetch.sh"]', 'command = ["scripts/../../etc/x"]'
    )
    f = _write(tmp_path, text)
    spec = semantics.load_machine(f)
    problems = machine_bundle.validate_bundle(spec, f)
    assert any("resolves outside the bundle's scripts folder" in p for p in problems)


def test_bundle_flags_symlink_escape(tmp_path: pathlib.Path) -> None:
    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    outside = tmp_path.parent / "outside_secret"
    outside.write_text("secret", encoding="utf-8")
    (tmp_path / "scripts" / "fetch.sh").symlink_to(outside)
    spec = semantics.load_machine(f)
    problems = machine_bundle.validate_bundle(spec, f)
    assert any("outside the bundle" in p for p in problems)


@pytest.mark.parametrize("target", ["../elsewhere", "../missing", "."])
def test_bundle_refuses_a_scripts_link_that_leaves_it(tmp_path: pathlib.Path, target: str) -> None:
    """A tool jail grants the real `scripts/` of an outside bundle, so a link out refuses.

    It refuses with nothing in it too, since the run would grant whatever is there later, and
    as the bundle itself, which holds the machine file.
    """
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    f = _write(bundle, TOOL_ONLY_MACHINE)
    (tmp_path / "elsewhere").mkdir()
    (bundle / "scripts").symlink_to(target)
    out = bundle / target
    problems = machine_bundle.validate_bundle(semantics.load_machine(f), f)
    assert len(problems) == 1 and problems[0].startswith("scripts"), problems
    assert str(out.resolve()) in problems[0]


@pytest.mark.parametrize("shape", ["entry", "command"])
def test_bundle_refuses_a_script_that_leaves_the_scripts_folder(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """A tool jail of an outside bundle reads `scripts/` alone, so check refuses what is beside it.

    `machine check` passed a script elsewhere in the bundle, which then ran only at levels where
    the bundle's whole folder is readable.
    """
    beside = tmp_path / "lib" / "x.py"
    beside.parent.mkdir()
    beside.write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    command = '["true"]'
    if shape == "entry":
        (tmp_path / "scripts" / "x.py").symlink_to("../lib/x.py")
    else:
        command = '["python3", "scripts/../lib/x.py"]'
    f = _write(tmp_path, TOOL_ONLY_MACHINE.replace('["true"]', command))
    problems = machine_bundle.validate_bundle(semantics.load_machine(f), f)
    assert len(problems) == 1 and problems[0].endswith(
        f"scripts folder ({beside.resolve()}); refused"
    ), problems


def test_bundle_accepts_a_link_that_stays_in_the_scripts_folder(tmp_path: pathlib.Path) -> None:
    """Only a script outside `scripts/` refuses: a link to another script there is accepted."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "say.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "scripts" / "alias.py").symlink_to("say.py")
    command = '["python3", "scripts/alias.py", "scripts/./say.py"]'
    f = _write(tmp_path, TOOL_ONLY_MACHINE.replace('["true"]', command))
    assert machine_bundle.validate_bundle(semantics.load_machine(f), f) == []


def test_bundle_reports_circular_symlink_in_scripts(tmp_path: pathlib.Path) -> None:
    # A circular symlink makes Path.resolve() raise; the validator reports it as a problem.
    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "loop").symlink_to(tmp_path / "scripts" / "loop")
    spec = semantics.load_machine(f)
    problems = machine_bundle.validate_bundle(spec, f)  # must not raise
    assert any("loop" in p for p in problems)


def test_bundle_reports_circular_symlink_command_ref(tmp_path: pathlib.Path) -> None:
    text = NET_MACHINE.replace('command = ["scripts/fetch.sh"]', 'command = ["scripts/loop"]')
    f = _write(tmp_path, text)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "loop").symlink_to(tmp_path / "scripts" / "loop")
    spec = semantics.load_machine(f)
    problems = machine_bundle.validate_bundle(spec, f)  # must not raise
    assert any("fetch" not in p and "loop" in p for p in problems)


def test_machine_check_fails_on_bad_bundle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent6.ui.cli import entry

    text = NET_MACHINE.replace('command = ["scripts/fetch.sh"]', 'command = ["scripts/../escape"]')
    f = _write(tmp_path, text)
    monkeypatch.chdir(tmp_path)
    assert entry.main(["machine", "check", str(f)]) == 1


def test_machine_check_passes_with_valid_bundle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent6.ui.cli import entry

    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "fetch.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # An explicit ceiling does not depend on whether auto resolves to session or host here.
    paths.global_config_path().parent.mkdir(parents=True, exist_ok=True)
    paths.global_config_path().write_text('[sandbox]\nnetwork = "none"\n', encoding="utf-8")
    assert entry.main(["machine", "check", str(f)]) == 1
    paths.global_config_path().write_text('[sandbox]\nnetwork = "host"\n', encoding="utf-8")
    assert entry.main(["machine", "check", str(f)]) == 0


def test_machine_run_refuses_escaping_bundle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `machine run` re-validates the bundle: a `scripts/` symlink escaping it must refuse first.
    from agent6.ui.cli import entry

    f = _write(tmp_path, NET_MACHINE)
    (tmp_path / "scripts").mkdir()
    outside = tmp_path.parent / "outside_secret_run"
    outside.write_text("secret", encoding="utf-8")
    (tmp_path / "scripts" / "fetch.sh").symlink_to(outside)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    assert entry.main(["machine", "run", str(f)]) == 1


def test_machine_run_validates_config_overlay_for_pure_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A pure wait/terminal machine still validates its [config] overlay.
    from agent6.ui.cli import entry

    pure = (
        'machine = "pure"\nversion = 1\ninitial = "go"\n'
        "[budget]\nmax_transitions = 5\n"
        "[config.harness]\nbogus_key = 42\n"
        '[states.go]\nkind = "wait"\nuntil = "2020-01-01T00:00:00Z"\n'
        'on = { tick = "done", signal = "done" }\n'
        '[states.done]\nkind = "terminal"\nstatus = "ok"\nreason = "x"\n'
    )
    f = _write(tmp_path, pure)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    assert entry.main(["machine", "run", str(f)]) == 2
