# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.isolation = "container"`: the table, the refusals and every surface that says so."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import tomllib

import pydantic
import pytest

from agent6 import kinds, paths
from agent6.app import confine, stamps, worktrees
from agent6.app import reporter as app_reporter
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.sandbox import container, detect
from agent6.sessions import layout, manifest
from agent6.tools import target_policy
from agent6.ui.cli import check_sandbox, exec_cmds, net_cmds
from tests.unit import test_container as fake_runtime

_AGENT_MACHINE = """\
machine = "agent-config"
version = 1
initial = "judge"

[budget]
max_transitions = 5

[schemas.verdict]
ok = "bool"

[vars.agent]
verdict = { type = "verdict" }

[states.judge]
kind = "agent"
prompt = "judge"
output = "verdict"
timeout_s = 5
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


def _cfg(**sandbox: object) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"isolation": "container", **sandbox}})


def test_opensandbox_recipe_selects_the_running_container_without_discovery(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published prefix targets the named Podman container and its mounted checkout."""
    page = (pathlib.Path(__file__).resolve().parents[2] / "docs/cli.md").read_text()
    recipe = page.partition("### OpenSandbox")[2].partition("\n### ")[0]
    example = recipe.partition("```toml\n")[2].partition("```")[0]
    assert "sandbox-<id>" in example
    name = "sandbox-1234"
    cfg = config_model.Config.model_validate(tomllib.loads(example.replace("sandbox-<id>", name)))
    assert cfg.sandbox.isolation == "container"

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("a manual exec prefix must bypass runtime discovery")

    monkeypatch.setattr(container.shutil, "which", forbidden)
    monkeypatch.setattr(container.subprocess, "Popen", forbidden)
    selected = container.discover(tmp_path, session_runtime.container_options(cfg))
    assert selected.exec == ("podman", "exec", "-i", name)
    assert selected.target.command_root == pathlib.Path("/work")
    assert selected.runtime == ()


def test_the_container_table_validates_its_argv_and_workspace() -> None:
    """Every `[container]` leaf has a real default; argv words and the workspace path are checked.

    A relative or traversing workspace path, an empty argv word and an unknown key refuse.
    """
    cfg = config_model.Config.model_validate({})
    assert cfg.container.exec == "auto" and cfg.container.runtime == "auto"
    assert cfg.container.workspace == "auto"
    assert cfg.container.start == () and cfg.container.stop == ()
    cfg = config_model.Config.model_validate(
        {
            "container": {
                "exec": ["sudo", "-n", "docker", "exec", "-i", "agent6-dev"],
                "runtime": ["sudo", "-n", "docker"],
                "workspace": "/workspaces/agent6",
                "start": ["devcontainer", "up", "--workspace-folder", "."],
                "stop": ["docker", "stop", "agent6-dev"],
            }
        }
    )
    assert cfg.container.exec[0] == "sudo" and cfg.container.workspace == "/workspaces/agent6"
    with pytest.raises(pydantic.ValidationError, match="non-empty"):
        config_model.Config.model_validate({"container": {"exec": ["docker", ""]}})
    for bad in ("relative/path", "/a/../b", "/tab\there"):
        with pytest.raises(pydantic.ValidationError, match="absolute container path"):
            config_model.Config.model_validate({"container": {"workspace": bad}})
    with pytest.raises(pydantic.ValidationError):
        config_model.Config.model_validate({"container": {"image": "x"}})


@pytest.mark.parametrize(
    ("table", "key", "empty"),
    [
        ("container", "exec", []),
        ("container", "runtime", []),
        ("container", "workspace", ""),
        ("git.worktree", "base_dir", ""),
    ],
)
def test_an_empty_work_it_out_value_names_auto(table: str, key: str, empty: object) -> None:
    """An empty value meant "work it out" before `auto` did; it now fails naming `auto`."""
    raw: dict[str, object] = {key: empty}
    for part in reversed(table.split(".")):
        raw = {part: raw}
    with pytest.raises(pydantic.ValidationError, match=f'{table}.{key} = "auto"'):
        config_model.Config.model_validate(raw)


def test_container_options_leave_auto_to_discovery(tmp_path: pathlib.Path) -> None:
    """The `auto` keys reach discovery empty, and `base_dir = "auto"` the cache directory's."""
    options = session_runtime.container_options(config_model.Config())
    assert options.exec == () and options.runtime == () and options.workspace is None
    assert paths.worktree_base("auto") == paths.cache_dir() / "worktrees"
    resolved = confine.resolved_config_values(config_model.Config(), tmp_path)
    assert resolved["git.worktree.base_dir"].value == str(paths.cache_dir() / "worktrees")


def test_config_show_names_the_worktree_folder_a_container_run_uses(
    tmp_path: pathlib.Path,
) -> None:
    """A container run placed worktrees under the checkout; the view named the cache's folder."""
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    cfg = _cfg()
    placed = worktrees.place(cfg, tmp_path, "group")
    resolved = confine.resolved_config_values(cfg, tmp_path)
    assert resolved["git.worktree.base_dir"].value == str(placed.parent.parent)
    assert placed.is_relative_to(tmp_path.resolve() / ".agent6" / "worktrees")


def test_filling_the_table_alone_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `[container]` table under a local isolation level selects no container and probes none."""
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none"}, "container": {"exec": ["docker", "exec", "-i", "x"]}}
    )

    def never(*_args: object, **_kwargs: object) -> container.ContainerDiscovery:
        raise AssertionError("a local level must not discover a container")

    monkeypatch.setattr(container, "discover", never)
    env = detect.probed_environment()
    assert detect.resolve_isolation(cfg.sandbox.isolation, env) == "none"
    assert stamps._policy_stamp(cfg, "none").isolation == "none"


def test_container_resolves_to_the_launchers_none_branch_without_host_probes() -> None:
    """The word selects the transport; the launcher inside runs its `none` branch."""
    env = detect.probed_environment()
    assert detect.resolve_isolation("container", env) == "none"
    offline = dataclasses.replace(
        env, sandbox_available=False, userns_supported=False, landlock_abi=0
    )
    assert detect.resolve_isolation("container", offline) == "none"


def test_the_manifest_keeps_the_word_container(tmp_path: pathlib.Path) -> None:
    """A container run's policy stamp says container, not the launcher's level inside."""
    stamp = stamps._policy_stamp(_cfg(), "none")
    assert stamp.isolation == "container" and stamp.network == "host"
    assert stamps._policy_stamp(_cfg(), "").isolation == "container"


@pytest.mark.parametrize(
    ("sandbox", "needle"),
    [
        ({"network": "session"}, "a container's network is the runtime's"),
        ({"protect_git": "on"}, "resolved to 'container'"),
        ({"home": "tmp"}, "has no place inside a container"),
        ({"home": "cache"}, "has no place inside a container"),
    ],
)
def test_an_explicit_control_a_container_cannot_honor_refuses(
    tmp_path: pathlib.Path, sandbox: dict[str, object], needle: str
) -> None:
    """Session networking, command-side git protection and a private HOME refuse by name."""
    refusal = confine.startup_refusal(_cfg(**sandbox), "none", tmp_path)
    assert refusal is not None and needle in refusal
    assert confine.startup_refusal(_cfg(home="host"), "none", tmp_path) is None
    assert confine.startup_refusal(_cfg(network="host"), "none", tmp_path) is None


def test_config_show_probes_nothing_for_a_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The listing names no runtime, starts nothing and resolves no `auto` against a probe."""

    def never() -> detect.Environment:
        raise AssertionError("config show must not probe the host for a container run")

    monkeypatch.setattr(detect, "probed_environment", never)
    assert "sandbox.isolation" not in confine.resolved_config_values(_cfg(network="auto"), tmp_path)


def test_the_start_warning_names_the_container_not_the_host(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """Under container isolation the gap warning says where the commands run."""
    env = detect.probed_environment()
    confine.warn_sandbox_gaps("none", env, _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "inside the selected container" in err and "UNSANDBOXED" not in err


def test_a_container_run_warns_for_a_skills_folder_in_the_workspace(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """The container's commands write the workspace it mounts, and the start said nothing."""
    folder = tmp_path / "myskills"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "container"}, "skills": {"extra_dirs": [str(folder)]}}
    )
    confine.warn_sandbox_gaps("none", detect.probed_environment(), cfg, root=tmp_path)
    assert (
        f"[agent6] WARNING: commands can write the skills in {folder} (it is inside the"
        " workspace): a command can rewrite a skill, and every later run that lists"
        f" `{folder}` in `skills.extra_dirs` loads it.\n" in capsys.readouterr().err
    )


@pytest.mark.parametrize("writable", [True, False])
def test_check_sandbox_warns_for_a_store_the_container_mounts_writable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    writable: bool,
) -> None:
    """The container section showed no skills row; a read-only mount writes nothing.

    No real container runs: the fake runtime answers `ps` and `inspect`.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(workspace)
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    cli = fake_runtime.runtime(workspace)
    mounted = {**fake_runtime.mount(data, "/home/vscode/.local/share"), "RW": writable}
    fake_runtime.ready(
        cli,
        fake_runtime.inspect_row(
            workspace, mounts=[fake_runtime.mount(workspace, "/work"), mounted]
        ),
    )
    rows = [r for r in check_sandbox.check_sandbox_section(_cfg()) if r.name == "sandbox.skills"]
    out = capsys.readouterr().out
    if not writable:
        assert rows == []
        return
    detail = (
        f"commands can write the skills in {store} (it is inside {data}, which the container"
        " mounts writable): a command can rewrite a skill, and every later run loads it."
    )
    assert [(r.status, r.detail) for r in rows] == [("WARN", detail)]
    assert f"  ! {detail}" in out


@pytest.mark.parametrize("over_the_store", [True, False])
def test_a_writable_mount_over_the_store_warns_once_the_container_is_known(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, over_the_store: bool
) -> None:
    """A run warned for the workspace alone, and never for a store a writable mount exposes.

    No real container runs: the fake runtime answers `ps` and `inspect`.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    folder = workspace / "myskills"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "container"}, "skills": {"extra_dirs": [str(folder)]}}
    )
    mounts = [fake_runtime.mount(workspace, "/work")]
    if over_the_store:
        mounts.append(fake_runtime.mount(data, "/home/vscode/.local/share"))
    fake_runtime.ready(
        fake_runtime.runtime(workspace), fake_runtime.inspect_row(workspace, mounts=mounts)
    )

    def nothing(*_args: object, **_kwargs: object) -> None:
        return None

    for name in ("check_checkout", "check_hidden_paths", "prepare"):
        monkeypatch.setattr(container, name, nothing)
    warned: list[str] = []
    reporter = app_reporter.Reporter(out=lambda _s: None, err=warned.append)
    env = detect.probed_environment()
    confine.warn_sandbox_gaps("none", env, cfg, root=workspace, reporter=reporter)
    session_runtime.prepare_container_execution(
        cfg,
        workspace,
        session_runtime.container_options(cfg),
        state_dir=paths.state_dir(workspace),
        session_id="r1",
        execution_id="e1",
        reporter=reporter,
    )
    later = "a command can rewrite a skill, and every later run"
    expected = [
        f"[agent6] WARNING: commands can write the skills in {folder} (it is inside the"
        f" workspace): {later} that lists `{folder}` in `skills.extra_dirs` loads it."
    ]
    if over_the_store:
        mounted = f"it is inside {data}, which the container mounts writable"
        expected += [
            f"[agent6] WARNING: commands can write the skills in {store} ({mounted}): {later}"
            " loads it.",
            f"[agent6] WARNING: commands can write the machines in {data / 'agent6' / 'machines'}"
            f" ({mounted}): a command can rewrite an installed machine, and every later run of"
            " it runs what the command wrote.",
        ]
    assert [line for line in warned if "commands can write" in line] == expected


def test_check_sandbox_warns_for_the_workspace_when_no_container_is_found(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no container to inspect, the workspace alone is what its commands write."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(workspace)
    folder = workspace / "myskills"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "container"}, "skills": {"extra_dirs": [str(folder)]}}
    )
    rows = {r.name: r for r in check_sandbox.check_sandbox_section(cfg)}
    assert rows["container.discovery"].status == "FAIL"
    assert rows["sandbox.skills"].detail == (
        f"commands can write the skills in {folder} (it is inside the workspace): a command can"
        f" rewrite a skill, and every later run that lists `{folder}` in `skills.extra_dirs`"
        " loads it."
    )
    assert f"  ! {rows['sandbox.skills'].detail}" in capsys.readouterr().out


def test_selection_skips_the_unconfined_confirm(tmp_path: pathlib.Path) -> None:
    """The container is the boundary the operator chose; no `none` confirmation fires."""

    def confirm(_level: kinds.IsolationLevel, _cfg: config_model.Config) -> bool:
        raise AssertionError("the unconfined confirm is for sandbox.isolation = none")

    reporter = app_reporter.Reporter(out=lambda _msg: None, err=lambda _msg: None)
    selected = session_runtime.select_isolation(
        _cfg(run_commands="allow"), cwd=tmp_path, confirm_unconfined=confirm, reporter=reporter
    )
    assert selected == "none"


def test_the_control_rows_name_the_container_as_the_owner() -> None:
    """Every sandbox leaf reads with its effective behaviour and enforcement owner."""
    cfg = _cfg(network="session", pass_env=["A6_PROBE"])
    rows = {c.leaf: c for c in target_policy.container_controls(cfg)}
    assert rows["sandbox.pass_env"].configured == ("A6_PROBE",)
    assert not rows["sandbox.pass_env"].effective
    assert rows["sandbox.isolation"].effective == "container"
    assert rows["sandbox.network"].owner == "container" and rows["sandbox.network"].reason
    assert rows["sandbox.home"].effective == "host"
    assert rows["sandbox.protect_git"].owner == "host file tools"
    assert rows["sandbox.extra_write_paths"].owner == "host file tools"
    assert rows["sandbox.memory_limit_mib"].owner == "agent6"
    assert len(rows) == len(type(config_model.Config.model_validate({}).sandbox).model_fields)


def _discovery(
    mounts: tuple[tuple[str, str, bool], ...], container_id: str | None
) -> container.ContainerDiscovery:
    return container.ContainerDiscovery(
        exec=("docker", "exec", "-i", "x"),
        target=kinds.ExecutionTarget(
            transport="container",
            host_root=pathlib.Path("/home/op/repo"),
            command_root=pathlib.Path("/work"),
            user="1000",
            home=None,
            container_id=container_id,
            environment=kinds.ExecutionEnvironment(variables=(), inherit=True),
        ),
        mounts=mounts,
    )


def test_a_hidden_path_a_mount_exposes_refuses() -> None:
    """An explicit hidden path reachable inside the container refuses; unseen mounts refuse too."""
    found = _discovery(
        (("/home/op/repo", "/work", True), ("/home/op/.ssh", "/root/.ssh", False)), "a" * 64
    )
    container.check_hidden_paths(found, ())
    container.check_hidden_paths(found, ("/home/op/other",))
    with pytest.raises(container.ContainerMappingError, match="exposed to commands"):
        container.check_hidden_paths(found, ("/home/op/.ssh/id_ed25519",))
    with pytest.raises(container.ContainerMappingError, match="exposed to commands"):
        container.check_hidden_paths(found, ("/home/op",))
    opaque = _discovery((), None)
    with pytest.raises(container.ContainerMappingError, match="cannot be inspected"):
        container.check_hidden_paths(opaque, ("/home/op/.ssh",))
    container.check_hidden_paths(opaque, ())


def test_exposures_name_host_paths_and_sockets_outside_the_workspace() -> None:
    """The start block warns about what the container mounts beyond the workspace."""
    found = _discovery(
        (
            ("/home/op/repo", "/work", True),
            ("/var/run/docker.sock", "/var/run/docker.sock", True),
            ("/home/op/.aws", "/home/vscode/.aws", False),
        ),
        "a" * 64,
    )
    assert container.exposures(found) == (
        "socket /var/run/docker.sock mounted at /var/run/docker.sock",
        "host path /home/op/.aws mounted at /home/vscode/.aws",
    )


def test_the_mounted_root_is_the_repository_of_a_linked_worktree(tmp_path: pathlib.Path) -> None:
    """Discovery looks up the workspace the container mounts, not the worktree under it."""
    repo = tmp_path / "repo"
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "container"}})
    assert session_runtime.mounted_root(cfg, repo / "wt", repo / ".git") == repo
    assert session_runtime.mounted_root(cfg, repo, None) == repo
    child = repo / ".agent6/worktrees/repo-1/run-p1/child-1"
    assert session_runtime.mounted_root(cfg, child, None) == repo
    assert (
        session_runtime.mounted_root(cfg, child / ".agent6/worktrees/x/panel/child-2", None) == repo
    )


def test_the_prompt_tells_the_model_both_roots() -> None:
    """Commands get the container path, file tools the host path, and no placeholder leaks.

    A run whose commands are denied reads neither.
    """
    repo = kinds.RepoSummary(
        root=pathlib.Path("/home/op/repo"),
        branch="main",
        head_sha="",
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    prompt, denied = (
        prompt_blocks.build_system_prompt(
            config=_cfg(),
            repo=repo,
            skills=None,
            isolation="none",
            container_roots=("/work", "/home/op/repo"),
            commands_allowed=commands,
        )
        for commands in (True, False)
    )
    assert "run_command runs inside a container" in prompt
    assert "`/work`" in prompt and "`/home/op/repo`" in prompt
    assert "__CONTAINER_RULE__" not in denied and "inside a container" not in denied
    for mode in ("run", "plan", "ask", "read_only"):
        local = prompt_blocks.build_system_prompt(
            config=config_model.Config.model_validate({}), repo=repo, mode=mode, skills=None
        )
        assert "__CONTAINER_RULE__" not in local and "inside a container" not in local


def test_exec_refuses_under_container_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 exec` joins only a local jail; a container run names the runtime's own exec."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert exec_cmds.exec_new(_cfg(), tmp_path, ("true",)) == 2
    assert "runtime's own exec" in capsys.readouterr().err
    saved = layout.SessionLayout(paths.state_dir(tmp_path), "r1")
    saved.ensure()
    stamps.write_manifest(
        saved.manifest_path,
        manifest.SessionManifest(
            session_id="r1", policy=manifest.PolicyStamp(isolation="container", network="host")
        ),
    )
    assert net_cmds._launch_policy(saved, config_model.Config.model_validate({}), None) is None
    assert "runtime's own exec" in capsys.readouterr().err


def test_check_sandbox_inspects_the_container_and_starts_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`check sandbox` names the container, user, workspace, refusals and controls."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(workspace)
    cli = fake_runtime.runtime(workspace)
    fake_runtime.ready(
        cli,
        fake_runtime.inspect_row(
            workspace,
            metadata=[{"remoteUser": "vscode"}],
            mounts=[
                fake_runtime.mount(workspace, "/work/project"),
                fake_runtime.mount("/var/run/docker.sock", "/var/run/docker.sock"),
            ],
        ),
    )
    rows = check_sandbox.check_sandbox_section(_cfg(network="session"))
    out = capsys.readouterr().out
    by_name = {row.name: row for row in rows}
    assert by_name["container.discovery"].status == "PASS"
    assert "user vscode" in by_name["container.discovery"].detail
    assert "/work/project" in by_name["container.discovery"].detail
    assert by_name["container.exposure"].status == "WARN"
    assert "docker.sock" in by_name["container.exposure"].detail
    assert by_name["sandbox.refusal"].status == "FAIL"
    assert "a container's network is the runtime's" in by_name["sandbox.refusal"].detail
    assert "sandbox.network: the container's network (container, not probed)" in out
    calls = [call["argv"][0] for call in cli.calls()]
    assert calls == ["ps", "inspect"]


def test_host_programs_show_the_runtime_that_matched_the_workspace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first runtime on PATH need not own the selected container."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(workspace)
    docker = fake_runtime.runtime(workspace)
    docker.replies({"stdout": ""})
    podman = fake_runtime.runtime(workspace, "podman")
    fake_runtime.ready(podman, fake_runtime.inspect_row(workspace))

    check_sandbox.check_sandbox_section(_cfg())
    rows = [line.split(maxsplit=1) for line in capsys.readouterr().out.splitlines()]
    assert ["podman", f"{podman.path}  (container runtime)"] in rows
    assert [call["argv"][0] for call in podman.calls()] == ["ps", "inspect"]


@pytest.mark.parametrize("setting", ["exec", "runtime"])
def test_host_programs_name_a_missing_container_prefix(
    setting: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit container program missing from PATH has a row of its own."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "container"}, "container": {setting: ["my-runtime", "arg"]}}
    )
    check_sandbox.check_sandbox_section(cfg)
    rows = [line.split(maxsplit=1) for line in capsys.readouterr().out.splitlines()]
    assert ["my-runtime", "not found  (container runtime)"] in rows


_MACHINE_REFUSAL = (
    "sandbox.isolation = 'container' is for runs: a machine's states run their commands"
    " on this host. Set sandbox.isolation to a local level for machines, or run agent6"
    " inside the container."
)
_CREATE_REFUSAL = (
    "sandbox.isolation = 'container' is for runs: `agent6 machine create` runs its"
    " commands on this host. Set sandbox.isolation to a local level for machines, or run"
    " agent6 inside the container."
)


def test_a_machine_refuses_under_container_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine's states run on this host; container isolation is for runs."""
    from agent6.app.machine import run as machine_run

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    # agent6's private directories stay outside the checkout, as a run requires.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    explicit = tmp_path / "explicit.toml"
    explicit.write_text(
        '[providers.local]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n\n'
        '[models.default]\nmodel = "local/test-model"\n\n[sandbox]\nisolation = "container"\n',
        encoding="utf-8",
    )
    mfile = repo / "judge.asm.toml"
    mfile.write_text(_AGENT_MACHINE, encoding="utf-8")
    # `machine run` accepts a committed machine only.
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base"],
        cwd=repo,
        check=True,
    )
    refused: list[str] = []
    reporter = app_reporter.Reporter(out=lambda _msg: None, err=refused.append)
    assert machine_run.run_machine(mfile, reporter, config_paths=(explicit,)) == 2
    assert any(_MACHINE_REFUSAL in line for line in refused), refused
    assert json.dumps(refused)  # the reporter received text, not objects


def test_machine_check_and_list_report_the_refusal_a_run_gives_under_container_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`machine check` and `machine list` called a machine valid that `machine run` refuses."""
    from agent6.app.machine import bundle as machine_bundle
    from agent6.app.machine import check as machine_check

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    explicit = tmp_path / "explicit.toml"
    explicit.write_text('[sandbox]\nisolation = "container"\n', encoding="utf-8")
    mfile = repo / "judge.asm.toml"
    mfile.write_text(_AGENT_MACHINE, encoding="utf-8")
    with pytest.raises(machine_check.CheckError) as caught:
        machine_check.check_bundle(mfile, repo, config_paths=(explicit,))
    assert caught.value.label == "config"
    assert _MACHINE_REFUSAL in caught.value.problems[0]
    summary = machine_bundle.summarize_machine_file(
        mfile, repo, (explicit,), detect.probed_environment()
    )
    assert summary.spec == "1 issue"


def test_machine_create_refuses_under_container_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`machine create` ran its model's commands on this host with no jail under `container`."""
    from agent6.app.machine import create as machine_create

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    explicit = tmp_path / "explicit.toml"
    explicit.write_text(
        '[providers.local]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n\n'
        '[models.default]\nmodel = "local/test-model"\n\n[sandbox]\nisolation = "container"\n',
        encoding="utf-8",
    )

    def selected(*_args: object, **_kwargs: object) -> kinds.IsolationLevel:
        raise AssertionError("machine create went on to select an isolation level")

    monkeypatch.setattr(session_runtime, "select_isolation", selected)
    refused: list[str] = []
    reporter = app_reporter.Reporter(out=lambda _msg: None, err=refused.append)
    code = machine_create.create_machine(
        "count files",
        reporter,
        output=None,
        max_attempts=1,
        confirm_unconfined=lambda _level, _cfg: True,
        config_paths=(explicit,),
    )
    assert code == 2
    assert any(_CREATE_REFUSAL in line for line in refused), refused
