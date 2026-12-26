# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The jail grants of a skill's folder cover the files `use_skill` serves, and no other."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
from typing import Any
from unittest import mock

import pytest

from agent6 import installs, kinds, paths
from agent6.app import confine, role_providers, sandbox_paths
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.context import skills
from agent6.sandbox import container, detect, jail_session
from agent6.tools import dispatch, skill_folders, skill_tools, tool_errors
from agent6.tools import policy as tools_policy
from agent6.ui.cli import entry, exec_cmds, skills_cmds
from tests.unit import test_container as fake_runtime
from tests.unit import test_queued_question_lifecycle as lifecycle


def _skill(base: pathlib.Path, name: str = "demo") -> skills.Skill:
    folder = base / name
    (folder / "scripts").mkdir(parents=True)
    text = f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n\nBODY\n"
    (folder / "SKILL.md").write_text(text, encoding="utf-8")
    (folder / "scripts" / "x.py").write_text("print('x')\n", encoding="utf-8")
    return skills.Skill(name=name, description="d", dir=folder, text=text)


def _reach(
    skill: skills.Skill,
    root: pathlib.Path,
    *,
    hide: tuple[pathlib.Path, ...] = (),
    isolation: kinds.IsolationLevel = "full",
    shared_writes: tuple[pathlib.Path, ...] = (),
) -> skill_folders.Reach:
    config = config_model.Config.model_validate({"sandbox": {"hide_paths": [str(p) for p in hide]}})
    grants = tools_policy.resolve_grants(config, root, shared_writes=shared_writes)
    reach = skill_folders.resolve(
        config, root, isolation, grants, (skill,), shared_writes=shared_writes
    )
    return reach.of(skill)


@pytest.fixture
def home_outside_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Stand the host's /tmp apart from the test's folders, as a real home is.

    Pytest's default temp folder is inside /tmp, which commands write under `partial`.
    """
    monkeypatch.setattr(tools_policy, "HOST_TMP", tmp_path / "host-tmp")
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def test_a_folder_with_nothing_withheld_is_one_grant(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    skill = _skill(tmp_path / "skills")
    (skill.dir / "scripts" / "lib -> x").symlink_to("x.py")  # a link withholds nothing
    reach = _reach(skill, root)
    assert reach == skill_folders.Reach(dir=skill.dir, grants=(skill.dir,))


def test_a_hidden_entry_splits_its_directory_into_the_entries_beside_it(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """A grant on the folder itself would hand commands `.origin.toml` and a nested `.env`."""
    skill = _skill(tmp_path / "skills")
    folder = skill.dir
    (folder / ".origin.toml").write_text('url = "https://example.invalid/x"\n', encoding="utf-8")
    (folder / "refs").mkdir()
    (folder / "refs" / "a.md").write_text("A\n", encoding="utf-8")
    (folder / "refs" / ".env").write_text("TOKEN=abc\n", encoding="utf-8")
    (folder / "refs" / "deep").mkdir()
    (folder / "refs" / "deep" / "b.md").write_text("B\n", encoding="utf-8")
    (folder / "link.md").symlink_to(folder / "SKILL.md")
    os.mkfifo(folder / "pipe")
    reach = _reach(skill, root)
    assert reach.dir == folder
    assert reach.grants == (
        folder / "SKILL.md",
        folder / "refs" / "a.md",
        folder / "refs" / "deep",
        folder / "scripts",
    )


def test_a_name_that_is_not_utf8_is_left_out(tmp_path: pathlib.Path, root: pathlib.Path) -> None:
    """The launcher reads its policy as JSON, so one such grant failed every command."""
    skill = _skill(tmp_path / "skills")
    (skill.dir / ".origin.toml").write_text('url = "https://example.invalid/x"\n', encoding="utf-8")
    (skill.dir / os.fsdecode(b"caf\xe9.md")).write_text("latin-1 name\n", encoding="utf-8")
    (skill.dir / "scripts" / os.fsdecode(b"\xff.py")).write_text("x\n", encoding="utf-8")
    reach = _reach(skill, root)
    assert reach.grants == (skill.dir / "SKILL.md", skill.dir / "scripts" / "x.py")


def test_an_installed_skill_is_granted_whole_and_no_install_record_is_served(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """The record inside an installed skill's folder split its grant into one per file.

    Beside the folder, the record leaves an installed skill granted as a hand-made one is. Neither
    it nor the `.origin.toml` an older install left inside reaches the model or a command.
    """
    assert skills_cmds._cmd_skills_install(str(_skill(tmp_path / "src").dir), force=False) == 0
    folder = paths.data_dir() / "skills" / "demo"
    record = installs.record_path(folder)
    config = config_model.Config()
    (installed,) = skill_tools.configured_skills(config).enabled
    assert installed.dir == folder and record.is_file()
    assert _reach(installed, root).grants == (folder,)
    left = folder / ".origin.toml"
    left.write_text(record.read_text(encoding="utf-8"), encoding="utf-8")
    assert _reach(installed, root).grants == (folder / "SKILL.md", folder / "scripts")
    ctx = dispatch.ToolDispatcher(root=root, config=config).tool_context()
    for file in (".origin.toml", "../.origin/demo.toml", str(record), str(left)):
        with pytest.raises(tool_errors.ToolError, match=r"escapes the skill|starts with \"\.\""):
            skill_tools.use_skill(ctx, {"name": "demo", "file": file})


def test_a_folder_whose_path_is_not_utf8_gets_no_grant(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    skill = _skill(tmp_path / os.fsdecode(b"caf\xe9") / "skills")
    reach = _reach(skill, root)
    assert reach.dir is None and reach.grants == ()
    assert "not UTF-8" in reach.note


def test_a_path_hidden_from_the_run_is_left_out_even_before_it_exists(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    skill = _skill(tmp_path / "skills")
    (skill.dir / "private").mkdir()
    (skill.dir / "private" / "key").write_text("K\n", encoding="utf-8")
    hide = (skill.dir / "private", skill.dir / "scripts" / "later")
    reach = _reach(skill, root, hide=hide)
    assert reach.grants == (skill.dir / "SKILL.md", skill.dir / "scripts" / "x.py")


@pytest.mark.parametrize("entry", ["run", "exec"])
def test_exposure_regions_name_exactly_the_grants_for_a_served_skill(
    root: pathlib.Path, tmp_path: pathlib.Path, entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exposure scan missed a skill's read grants, which can omit part of its folder."""
    folder = _skill(tmp_path / "skills").dir
    (folder / ".origin.toml").touch()
    hidden = folder / "scripts" / "private"
    hidden.touch()
    cfg = config_model.Config.model_validate(
        {
            "skills": {"extra_dirs": [str(folder.parent)]},
            "sandbox": {"network": "host", "hide_paths": [str(hidden)]},
        }
    )
    regions: list[tuple[pathlib.Path, str, bool]] = []
    scan = confine._grant_regions

    def record(*args: Any, **kwargs: Any) -> tuple[tuple[pathlib.Path, str, bool], ...]:
        result = scan(*args, **kwargs)
        regions.extend(result)
        return result

    monkeypatch.setattr(confine, "_grant_regions", record)
    with mock.patch.object(skill_tools, "served_skills", wraps=skill_tools.served_skills) as served:
        if entry == "exec":
            with exec_cmds.exec_policy(root, cfg, "full", ("true",)) as policy:
                reads = policy.extra_ro_paths
        else:
            with mock.patch.object(jail_session.JailSession, "open"):
                access = session_runtime.prepare_local_execution(cfg, root, "full", mode="run")
                try:
                    reads = access.policy.extra_ro_paths
                finally:
                    access.close()
        # Read for the grants, then for the PATH folders they show.
        read = mock.call(skill_tools.configured_skills(cfg), "run")
        assert served.call_args_list == [read, read]
    granted = [path for path in reads if path.is_relative_to(folder)]
    assert granted == [folder / "SKILL.md", folder / "scripts" / "x.py"]
    assert [r for r in regions if r[0].is_relative_to(folder)] == [
        (path, "skill demo", False) for path in granted
    ]


def test_a_folder_under_a_hidden_path_gets_no_grant(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    skill = _skill(tmp_path / "vault" / "skills")
    reach = _reach(skill, root, hide=(tmp_path / "vault",))
    assert reach.dir is None and reach.grants == ()
    assert "hidden from this run" in reach.note


def test_a_folder_inside_the_workspace_is_reached_through_it(root: pathlib.Path) -> None:
    skill = _skill(root / "skills")
    assert _reach(skill, root) == skill_folders.Reach(dir=skill.dir)


@pytest.mark.parametrize("held", ["the workspace", "a write grant", "another state's region"])
def test_a_region_commands_write_inside_the_folder_gets_no_grant(
    tmp_path: pathlib.Path, held: str
) -> None:
    """A grant on a workspace inside a skill's folder bound its files read-only under `full`."""
    skill = _skill(tmp_path / "skills")
    region = skill.dir / "work"
    (region / "src").mkdir(parents=True)
    (region / "notes.md").write_text("n\n", encoding="utf-8")
    (tmp_path / "ws").mkdir()
    root = region if held == "the workspace" else tmp_path / "ws"
    writes = [str(region)] if held == "a write grant" else []
    config = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": writes}}
    )
    shared = (region,) if held == "another state's region" else ()
    grants = tools_policy.resolve_grants(config, root, shared_writes=shared)
    reach = skill_folders.resolve(config, root, "full", grants, (skill,), shared_writes=shared)
    assert reach.of(skill) == skill_folders.Reach(
        dir=skill.dir, grants=(skill.dir / "SKILL.md", skill.dir / "scripts")
    )


def test_a_skills_folder_in_a_region_that_holds_one_warns_once_for_the_whole(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder both written whole and holding the workspace gets the whole-folder warning only."""
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    workspace = store / "one" / "work"
    workspace.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    config = config_model.Config.model_validate({"sandbox": {"extra_write_paths": [str(data)]}})
    writes = tools_policy.write_grants(
        config, workspace, tools_policy.resolve_grants(config, workspace)
    )
    machines = data / "agent6" / "machines"
    regions = skill_folders.jail_regions(workspace, "full", writes)
    assert skill_folders.write_warnings(config, workspace, regions) == (
        (
            "skills",
            f"commands can write the skills in {store} (`sandbox.extra_write_paths` covers it):"
            " a command can rewrite a skill, and every later run loads it.",
        ),
        (
            "machines",
            f"commands can write the machines in {machines} (`sandbox.extra_write_paths` covers"
            " it): a command can rewrite an installed machine, and every later run of it runs"
            " what the command wrote.",
        ),
    )


_ENV = detect.Environment(
    in_container=False,
    container_signals=(),
    kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
    userns_supported=True,
    landlock_abi=8,
    seccomp_arch_supported=True,
    sandbox_available=True,
)


def _mcp_writes(
    isolation: str,
    server: pathlib.Path,
    *,
    own: tuple[pathlib.Path, ...] = (),
    extra_dirs: tuple[pathlib.Path, ...] = (),
) -> config_model.Config:
    """Return a config whose jailed MCP server `fs` may write `server`, and the commands `own`."""
    return config_model.Config.model_validate(
        {
            "sandbox": {"isolation": isolation, "extra_write_paths": [str(p) for p in own]},
            "skills": {"extra_dirs": [str(p) for p in extra_dirs]},
            "mcp": {
                "enabled": True,
                "servers": {
                    "fs": {
                        "command": ["/bin/true"],
                        "sandbox": {"extra_write_paths": [str(server)]},
                    }
                },
            },
        }
    )


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_an_mcp_servers_write_grant_over_the_store_warns_at_start(
    tmp_path: pathlib.Path,
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """A jailed MCP server could rewrite every installed skill and machine, and no run said so."""
    data = tmp_path / "data"
    store, machines = data / "agent6" / "skills", data / "agent6" / "machines"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    confine.warn_sandbox_gaps(isolation, _ENV, _mcp_writes(isolation, data), root=root)
    err = capsys.readouterr().err
    key = "`mcp.servers.fs.sandbox.extra_write_paths`"
    assert (
        f"[agent6] WARNING: commands can write the skills in {store} ({key} covers it): a command"
        " can rewrite a skill, and every later run loads it.\n" in err
    )
    assert (
        f"[agent6] WARNING: commands can write the machines in {machines} ({key} covers it): a"
        " command can rewrite an installed machine, and every later run of it runs what the"
        " command wrote.\n" in err
    )


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_the_skills_and_exposure_warnings_count_the_same_write_grants(
    tmp_path: pathlib.Path,
    root: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
) -> None:
    """The skills warning left out an MCP server's write grant that the exposure warning counted.

    Both read `policy.write_grants`, so the folders each names as written, and the key that
    grants each, agree.
    """
    own, server = tmp_path / "own", tmp_path / "server"
    cfg = _mcp_writes(isolation, server, own=(own,), extra_dirs=(own, server))
    exposure = {
        (region, source)
        for region, source, writes in confine._grant_regions(cfg, root, isolation)
        if writes and source.endswith("extra_write_paths")
    }
    assert exposure == {
        (own, "sandbox.extra_write_paths"),
        (server, "mcp.servers.fs.sandbox.extra_write_paths"),
    }
    confine.warn_sandbox_gaps(isolation, _ENV, cfg, root=root)
    named = re.findall(
        r"commands can write the skills in (\S+) \(`([^`]+)` covers it\)", capsys.readouterr().err
    )
    assert {(pathlib.Path(folder), key) for folder, key in named} == exposure


def _warnings(
    root: pathlib.Path, isolation: kinds.IsolationLevel = "full", *extra_dirs: pathlib.Path
) -> list[str]:
    """Return the skills and machines warnings a session with these `skills.extra_dirs` gets."""
    config = config_model.Config.model_validate(
        {"skills": {"extra_dirs": [str(p) for p in extra_dirs]}}
    )
    writes = tools_policy.write_grants(config, root, tools_policy.resolve_grants(config, root))
    regions = skill_folders.jail_regions(root, isolation, writes)
    return [line for _noun, line in skill_folders.write_warnings(config, root, regions)]


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_skill_linked_into_the_workspace_warns(
    tmp_path: pathlib.Path,
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
) -> None:
    """A command rewrote a store skill linked into the workspace, and nothing said so."""
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    real = _skill(root).dir
    (store / "demo").symlink_to(real)
    assert _warnings(root, isolation) == [
        f"commands can write the skill in {store / 'demo'}, which resolves to {real} (it is"
        " inside the workspace): a command can rewrite it, and every later run loads it."
    ]


def test_leaving_the_workspace_by_dotdot_does_not_make_a_skill_writable(
    root: pathlib.Path,
) -> None:
    """A sibling was reported writable just because its spelling passed through the workspace."""
    folder = root / ".." / "skills"
    skill = _skill(folder)
    assert _warnings(root, "full", folder) == []
    assert _reach(skill, root).grants == ()

    (root / "route").symlink_to(folder.resolve())
    warnings = _warnings(root, "full", root / "route")
    assert len(warnings) == 1 and f"a link on its way sits inside {root}" in warnings[0]
    (folder / "inside").symlink_to(_skill(root, "inside").dir)
    warnings = _warnings(root, "full", folder)
    assert len(warnings) == 1 and f"the skill in {folder / 'inside'}" in warnings[0]


def test_a_skill_whose_skill_md_is_linked_into_the_workspace_warns(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """Discovery reads a linked `SKILL.md` where it leads, so a command could rewrite it there."""
    folder = tmp_path / "skills"
    skill = _skill(folder)
    notes = root / "notes.md"
    notes.write_text(skill.text, encoding="utf-8")
    (skill.dir / "SKILL.md").unlink()
    (skill.dir / "SKILL.md").symlink_to(notes)
    assert _warnings(root, "full", folder) == [
        f"commands can write the skill in {skill.dir}, whose SKILL.md resolves to {notes} (it is"
        " inside the workspace): a command can rewrite it, and every later run that lists"
        f" `{folder}` in `skills.extra_dirs` loads it."
    ]


def test_a_skill_reached_through_a_link_in_the_workspace_warns(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """A command can re-point the link on the skill's way, as it can a grant's."""
    real = _skill(tmp_path / "elsewhere").dir
    (root / "lnk").symlink_to(tmp_path / "elsewhere")
    folder = tmp_path / "skills"
    folder.mkdir()
    (folder / "demo").symlink_to(root / "lnk" / "demo")
    assert _warnings(root, "full", folder) == [
        f"commands can write the skill in {folder / 'demo'}, which resolves to {real} (a link on"
        f" its way sits inside {root}): a command can rewrite it, and every later run that lists"
        f" `{folder}` in `skills.extra_dirs` loads it."
    ]


def test_a_skill_in_a_folder_written_whole_warns_once(root: pathlib.Path) -> None:
    """The folder's warning covers every skill in it, linked or not."""
    folder = root / "myskills"
    folder.mkdir()
    (folder / "demo").symlink_to(_skill(root).dir)
    assert _warnings(root, "full", folder) == [
        f"commands can write the skills in {folder} (it is inside the workspace): a command can"
        f" rewrite a skill, and every later run that lists `{folder}` in `skills.extra_dirs`"
        " loads it."
    ]


def test_a_linked_skill_a_write_grant_lies_inside_warns_for_part_of_it(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """The warning said a command could rewrite the whole skill when a grant covers its scripts."""
    real = _skill(tmp_path / "elsewhere").dir
    folder = tmp_path / "skills"
    folder.mkdir()
    (folder / "demo").symlink_to(real)
    scripts = real / "scripts"
    config = config_model.Config.model_validate(
        {
            "sandbox": {"extra_write_paths": [str(scripts)]},
            "skills": {"extra_dirs": [str(folder)]},
        }
    )
    writes = tools_policy.write_grants(config, root, tools_policy.resolve_grants(config, root))
    regions = skill_folders.jail_regions(root, "full", writes)
    assert [line for _noun, line in skill_folders.write_warnings(config, root, regions)] == [
        f"commands can write part of the skill in {folder / 'demo'}, which resolves to {real}"
        f" (`sandbox.extra_write_paths` entry {scripts} lies inside it): a command can rewrite"
        f" part of it, and every later run that lists `{folder}` in `skills.extra_dirs` loads it."
    ]


def test_an_installed_machine_linked_into_the_workspace_warns(
    tmp_path: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`machine run judge` ran what a command wrote into the workspace, and nothing said so."""
    data = tmp_path / "data"
    machines = data / "agent6" / "machines"
    machines.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    real = root / "judge"
    real.mkdir()
    (real / "machine.asm.toml").write_text("", encoding="utf-8")
    (machines / "judge").symlink_to(real)
    assert _warnings(root) == [
        f"commands can write the installed machine in {machines / 'judge'}, which resolves to"
        f" {real} (it is inside the workspace): a command can rewrite it, and every later run of"
        " it runs what the command wrote."
    ]


def test_a_folder_behind_a_link_commands_can_repoint_gets_no_grant(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """A grant resolved through a link in the workspace binds whatever a command points it at."""
    real = _skill(tmp_path / "elsewhere")
    (root / "skills").symlink_to(tmp_path / "elsewhere")
    spelled = dataclasses.replace(real, dir=root / "skills" / "demo")
    reach = _reach(spelled, root)
    assert reach.dir is None and reach.grants == ()
    assert f"its path passes through {root}, which commands write" in reach.note


def test_a_folder_in_a_region_another_state_writes_is_not_reached(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """Another state's commands can re-point it, and this state's commands do not hold it."""
    skill = _skill(tmp_path / "shared" / "skills")
    reach = _reach(skill, root, shared_writes=(tmp_path / "shared",))
    assert reach.dir is None and reach.grants == ()
    assert f"its path passes through {tmp_path / 'shared'}" in reach.note


def test_a_folder_past_a_bound_gets_no_grant(
    tmp_path: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = _skill(tmp_path / "skills")
    (skill.dir / ".origin.toml").write_text("", encoding="utf-8")
    for index in range(5):
        (skill.dir / f"file-{index}.md").write_text("x\n", encoding="utf-8")
    assert len(_reach(skill, root).grants) == 7
    monkeypatch.setattr(skill_folders, "MAX_GRANTS", 6)
    over = _reach(skill, root)
    assert over.dir is None and over.grants == ()
    assert "split it into 7 grants, more than 6" in over.note
    monkeypatch.setattr(skill_folders, "MAX_GRANTS", 64)
    monkeypatch.setattr(skill_folders, "MAX_ENTRIES", 8)
    over = _reach(skill, root)
    assert over.dir is None and over.grants == ()
    assert "it holds more than 8 files and folders" in over.note


def test_no_jail_reaches_the_folder_whole(tmp_path: pathlib.Path, root: pathlib.Path) -> None:
    skill = _skill(tmp_path / "skills")
    (skill.dir / ".origin.toml").write_text("", encoding="utf-8")
    assert _reach(skill, root, isolation="none") == skill_folders.Reach(dir=skill.dir)


def _command_transport(
    repo: pathlib.Path, isolation: str, mounted: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> mock.Mock:
    """Stop at the launcher, after selection, mount inspection and grant preparation."""
    session = mock.Mock(startup_stderr="")
    session.close.return_value = ""
    launch = mock.Mock(return_value=session)
    if isolation == "container":
        cli = fake_runtime.runtime(repo)
        cli.path.parent.mkdir()
        monkeypatch.setenv("PATH", str(cli.path.parent), prepend=os.pathsep)
        mounts = [fake_runtime.mount(repo, "/work"), fake_runtime.mount(mounted, "/extra")]
        fake_runtime.ready(cli, fake_runtime.inspect_row(repo, mounts=mounts))

        def prepare(discovery: container.ContainerDiscovery, **_kwargs: Any) -> mock.Mock:
            session.target = discovery.target
            return session

        launch.side_effect = prepare
        monkeypatch.setattr(container, "prepare", launch)
    else:
        session.target = kinds.ExecutionTarget(
            "local", repo, repo, None, None, kinds.ExecutionEnvironment(())
        )
        # At `full` the launcher takes the copy writer's spawn socket; `Spawner` closes this fd.
        session.launcher_pidfd.side_effect = lambda: os.open(os.devnull, os.O_RDONLY)
        monkeypatch.setattr(jail_session.JailSession, "open", launch)
    return launch


@pytest.mark.parametrize("isolation", ["full", "container"])
@pytest.mark.parametrize("enabled", [True, False])
def test_one_discovery_per_execution(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
    enabled: bool,
) -> None:
    """Warnings, grants, prompt and lookup share discovery, including on a resumed run."""
    select = session_runtime.select_isolation
    repo = lifecycle._setup(tmp_path, monkeypatch)
    monkeypatch.setattr(session_runtime, "select_isolation", select)
    if isolation == "full":
        monkeypatch.setattr(detect, "probed_environment", lambda: _ENV)
    extra = tmp_path / "extra"
    skill = _skill(extra)
    mounted = tmp_path / "mounted"
    for base, name in ((repo, "off"), (mounted, "other")):
        (extra / name).symlink_to(_skill(base, name).dir)
    (repo / ".git/info/exclude").write_text("off/\n", encoding="utf-8")
    cfg = lifecycle._CONFIG.replace(
        'isolation = "none"', f'isolation = "{isolation}"\nnetwork = "host"'
    )
    (paths.global_config_dir() / "config.toml").write_text(
        cfg + '\n[container]\nruntime = ["docker"]\n'
        f'[skills]\nenabled = {str(enabled).lower()}\nextra_dirs = ["{extra}"]\n'
        '[skills.state]\noff = "disabled"\nother = "disabled"\n',
        encoding="utf-8",
    )
    launch = _command_transport(repo, isolation, mounted, monkeypatch)
    counts = []
    for version, argv in enumerate(
        (
            ["run", "--session-id", "skill-START1", "task"],
            ["resume", "skill-START1", "--steer", "continue"],
            ["run", "--session-id", "skill-START2", "task"],
        )
    ):
        if isolation == "container":
            fake_runtime.runtime(repo).log.unlink(missing_ok=True)
        body = f"version-{version}"
        text = skill.text.replace("BODY", body).replace("testing demo", f"testing demo {version}")
        (skill.dir / "SKILL.md").write_text(text, encoding="utf-8")
        uses = tuple(
            {
                "type": "tool_use",
                "id": f"{name}{version}",
                "name": "use_skill",
                "input": {"name": name},
            }
            for name in ("demo", "off")
        )
        provider = lifecycle._Scripted(
            [("", uses), lifecycle._finish()] if enabled else [lifecycle._finish()]
        )
        monkeypatch.setattr(role_providers, "build_role_provider", lifecycle._use(provider))
        with (
            mock.patch.object(skills, "discover_skills", wraps=skills.discover_skills) as discover,
            mock.patch.object(provider, "call", wraps=provider.call) as request,
        ):
            assert entry.cli_main(argv) == 0
        counts.append(discover.call_count)
        lines = capsys.readouterr().err
        assert lines.count(f"commands can write the skill in {extra / 'off'},") == int(enabled)
        assert lines.count(f"commands can write the skill in {extra / 'other'},") == int(
            enabled and isolation == "container"
        )
        system = request.call_args_list[0].kwargs["system"]
        assert "Use when testing off." not in system
        if argv[0] == "run":
            assert (f"Use when testing demo {version}." in system) == enabled
        if isolation == "full":
            reads = launch.call_args.args[0].extra_ro_paths
            assert (skill.dir in reads) == enabled
            assert repo / "off" not in reads and mounted / "other" not in reads
        if enabled:
            messages = lifecycle._dump(provider.seen[1])
            assert body in messages and "unknown or disabled skill 'off'" in messages
            assert ("commands run in a container" in messages) == (isolation == "container")
    assert counts == [int(enabled)] * 3


def test_discovery_belongs_to_the_effective_search_and_hidden_trees(tmp_path: pathlib.Path) -> None:
    """A seed from another checkout must not bypass its hidden paths or skill settings."""
    first = _skill(tmp_path / "first")
    second = _skill(tmp_path / "second")
    hidden = tmp_path / "hidden"
    hidden.symlink_to(second.dir)
    extra = (str(first.dir.parent), str(second.dir.parent))
    store = tmp_path / "store"
    seed = skills.operator_skills(True, extra, {}, store, hidden=(hidden,))
    assert [s.dir for s in seed.discovered] == [first.dir]
    hidden.unlink()
    hidden.symlink_to(first.dir)
    changed = skills.operator_skills(True, extra, {}, store, hidden=(hidden,), resolved=seed)
    assert [s.dir for s in changed.enabled] == [second.dir]
    both = skills.operator_skills(True, extra, {}, store, resolved=changed)
    assert [s.dir for s in both.enabled] == [first.dir]
    reversed_order = skills.operator_skills(True, extra[::-1], {}, store, resolved=both)
    assert [s.dir for s in reversed_order.enabled] == [second.dir]
    disabled = skills.operator_skills(True, extra, {"demo": "disabled"}, store, resolved=both)
    assert not disabled.enabled and disabled.discovered == both.discovered


def test_a_mode_without_use_skill_serves_no_skill(tmp_path: pathlib.Path) -> None:
    _skill(tmp_path / "skills")
    config = config_model.Config.model_validate(
        {"skills": {"extra_dirs": [str(tmp_path / "skills")]}}
    )
    resolved = skill_tools.configured_skills(config)
    assert [s.name for s in skill_tools.served_skills(resolved, "run")] == ["demo"]
    assert [s.name for s in skill_tools.served_skills(resolved, "reviewer")] == ["demo"]
    for mode in ("plan", "ask", "machine", "read_only"):
        assert skill_tools.served_skills(resolved, mode) == ()


def test_the_grants_cover_exactly_what_use_skill_serves(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """Every file of the folder is under a grant if and only if `use_skill` serves it."""
    skill = _skill(tmp_path / "skills")
    folder = skill.dir
    for rel in (
        ".origin.toml",
        ".git/config",
        "refs/a.md",
        "refs/.env",
        "refs/deep/b.md",
        "refs/deep/.cache/c.md",
        "assets/logo.svg",
        "assets/fonts/a.ttf",
        "v1.2/notes.md",
    ):
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text("content\n", encoding="utf-8")
    (folder / "refs" / "link.md").symlink_to(folder / "SKILL.md")
    (folder / "linked").symlink_to(folder / "assets", target_is_directory=True)
    config = config_model.Config.model_validate({"skills": {"extra_dirs": [str(folder.parent)]}})
    ctx = dispatch.ToolDispatcher(root=root, config=config).tool_context()
    grants = _reach(skill, root).grants
    assert not [g for g in grants if g.is_symlink()]
    checked = 0
    for directory, _names, files in os.walk(folder):
        for name in files:
            path = pathlib.Path(directory) / name
            if path.is_symlink():
                continue
            try:
                skill_tools.use_skill(ctx, {"name": "demo", "file": str(path.relative_to(folder))})
                served = True
            except tool_errors.ToolError:
                served = False
            granted = any(path == g or g in path.parents for g in grants)
            assert granted == served, path
            checked += 1
    assert checked == 11


def test_use_skill_names_the_folder_commands_reach(
    tmp_path: pathlib.Path, root: pathlib.Path
) -> None:
    """The model learns the folder's path from the result, or why commands lack it."""
    skill = _skill(tmp_path / "skills")
    config = config_model.Config.model_validate(
        {"skills": {"extra_dirs": [str(tmp_path / "skills")]}}
    )
    access = session_runtime.prepare_local_execution(config, root, "none", mode="run")
    try:
        ctx = dispatch.ToolDispatcher(
            root=root, config=config, isolation="none", command_access=access
        ).tool_context()
        wire = skill_tools.use_skill(ctx, {"name": "demo"}).to_wire()
        assert list(wire) == ["skill", "file", "dir", "content"]
        assert wire["dir"] == str(skill.dir)
        boxed = dataclasses.replace(ctx, skill_reach=skill_folders.in_container((skill,)))
        wire = skill_tools.use_skill(boxed, {"name": "demo"}).to_wire()
        assert "dir" not in wire
        assert wire["note"].startswith("commands run in a container, and agent6 adds no mount")
        assert str(skill.dir) in wire["note"]
        late = dataclasses.replace(ctx, skill_reach=skill_folders.SessionReach())
        wire = skill_tools.use_skill(late, {"name": "demo"}).to_wire()
        assert "dir" not in wire and "was not listed when the commands were set up" in wire["note"]
    finally:
        access.close()
    bare = dispatch.ToolDispatcher(root=root, config=config).tool_context()
    assert list(skill_tools.use_skill(bare, {"name": "demo"}).to_wire()) == [
        "skill",
        "file",
        "content",
    ]
