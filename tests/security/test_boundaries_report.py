# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 check sandbox` tells the truth about what the launcher enforces.

The report's system-path lists are Python mirrors of lists the Rust launcher owns:
SYSTEM_BINDS, and the `partial` system read, write and device grants. The `partial`
hide_paths preflight reads them too. A drift from the enforcer would make the report or the
preflight lie, so the mirrors are pinned against the launcher's source text.
"""

from __future__ import annotations

import pathlib
import re
import tempfile

import pytest

from agent6 import kinds, paths
from agent6.app import sandbox_paths
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail, landlock, tool_paths
from agent6.tools import policy as tools_policy
from agent6.ui.cli import check_sandbox
from tests import link_env, tool_env

_LINUX = pathlib.Path(__file__).resolve().parents[2] / "src" / "agent6" / "jail" / "src" / "linux"
_ENV = detect.Environment(
    in_container=False,
    container_signals=(),
    kernel=detect.KernelInfo(raw="6.8", major=6, minor=8),
    userns_supported=True,
    landlock_abi=5,
    seccomp_arch_supported=True,
    sandbox_available=True,
)
_TOOL_DIR = pathlib.Path("/opt/tools/bin")


def _function(name: str) -> str:
    """Return one function of the launcher's plan on one line, however rustfmt wraps it."""
    src = (_LINUX / "plan.rs").read_text(encoding="utf-8")
    body = re.search(rf"^( *)(?:pub )?(?:const )?fn {name}\b.*?^\1}}", src, re.S | re.M)
    assert body, f"{name} not found in plan.rs"
    return " ".join(body[0].split()).replace("( ", "(").replace(", )", ")")


def _listed(name: str) -> tuple[str, ...]:
    return tuple(re.findall(r'"([^"]+)"', _function(name)))


def test_full_system_binds_mirror_the_launcher() -> None:
    assert (
        "for path in SYSTEM_BINDS { steps.push(Tree(bind(Path::new(path), recursive),"
        in _function("root_steps")
    )
    src = (_LINUX / "plan.rs").read_text(encoding="utf-8")
    table = re.search(r"const SYSTEM_BINDS[^=]*=\s*\[(.*?)\];", src, re.S)
    assert table, "SYSTEM_BINDS not found in plan.rs"
    launcher = tuple(re.findall(r'"([^"]+)"', table[1]))
    assert launcher == tuple(map(str, tool_paths.SYSTEM_BINDS))


def test_partial_ro_base_mirrors_the_launcher() -> None:
    assert "system_rules(rules, self.read)" in _function("partial_rules")
    rule = 'rules.push(FsRule::OptionalWithPath(Path::new(path), access, "ro"));'
    assert f"for path in system_ro() {{ {rule} }}" in _function("system_rules")
    assert _listed("system_ro") == sandbox_paths.PARTIAL_SYSTEM_RO


def test_partial_rw_base_mirrors_the_launcher() -> None:
    """The preflight's writable host regions are the base `landlock_partial` grants."""
    rule = "HostWrite(Path::new(PARTIAL_SYSTEM_RW), self.all, protect_set)"
    assert f"rules.push({rule});" in _function("partial_rules")
    src = (_LINUX / "plan.rs").read_text(encoding="utf-8")
    launcher = re.findall(r'const PARTIAL_SYSTEM_RW: &str = "([^"]+)";', src)
    assert tuple(launcher) == sandbox_paths.PARTIAL_SYSTEM_RW


def test_partial_device_nodes_mirror_the_launcher() -> None:
    """The preflight's device-node regions are the nodes `landlock_partial` grants.

    The read rules name them all; the write rules for the sink devices name a subset.
    """
    partial = _function("partial_rules")
    for nodes, access in (("device_reads", "ReadFile"), ("device_writes", "WriteFile")):
        rules = f"fixed_rules(Vec::new(), &{nodes}(), AccessFs::{access})"
        assert f"rules.extend({rules});" in partial
    assert "rules.push(fixed(path, access));" in _function("fixed_rules")
    write = "rules.push(fixed(path, AccessFs::WriteFile));"
    assert f"for path in device_writes() {{ {write} }}" in _function("full_rules")
    step = "steps.push(DeviceIfPresent(bind(Path::new(path), MsFlags::MS_BIND)));"
    assert f"for path in device_reads() {{ {step} }}" in _function("root_steps")
    assert _listed("device_reads") == sandbox_paths.PARTIAL_DEVICE_NODES
    assert _listed("device_writes") == sandbox_paths.DEVICE_WRITES


# A host keeps its skills and machines outside /tmp, which commands write under `partial`.
_DATA_HOME = "/nonexistent/share"


def _force(monkeypatch: pytest.MonkeyPatch, isolation: str, reason: str | None = None) -> None:
    """Pin the host at one level, with passing probes and one operator tool dir."""
    monkeypatch.setattr(detect, "probed_environment", lambda: _ENV)

    def _select(_req: str, _env: object) -> str:
        return isolation

    def _reason(_env: object) -> str | None:
        return reason

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        rc = 2 if policy.argv[0].endswith("getent") else 0  # the DNS probe reads blocked
        return kinds.CommandResult(
            argv=policy.argv, returncode=rc, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(detect, "resolve_isolation", _select)
    monkeypatch.setattr(detect, "degrade_reason", _reason)
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 5)
    monkeypatch.setattr(jail, "run_in_jail", _run)
    tool_env.tool_folders(monkeypatch, _TOOL_DIR)


def _verdicts(checks: list[kinds.DoctorCheck]) -> list[tuple[str, str]]:
    """Return the rows that are not PASS."""
    return [(c.name, c.status) for c in checks if c.status != "PASS"]


def test_both_levels_build_their_landlock_rules_from_the_one_set_owner() -> None:
    """Both levels take `landlock_sets`, whose /proc set strips Execute.

    A right the ruleset does not pass to `handle_access` is left unrestricted, so a handled
    set narrower than the full ABI turns a lock off without any rule changing; and
    `AccessFs::from_read` carries Execute, so a read grant on /proc would let a jailed
    command execve files there. The behaviour pins cannot see either: seccomp refuses mknod
    first, and nothing under /proc is executable on a stock kernel. The one other ruleset, the
    scope layer's, handles `Refer` alone.
    """
    plan = (_LINUX / "plan.rs").read_text(encoding="utf-8")
    assert plan.count("let handled = AccessFs::from_all(ABI::V3);") == 1
    assert plan.count("all: handled & !AccessFs::MakeChar & !AccessFs::MakeBlock,") == 1
    assert plan.count("read_noexec: read & !AccessFs::Execute,") == 1
    assert re.findall(r'fixed\("/proc", (.*?)\)', _function("full_rules")) == ["self.read_noexec"]
    src = (_LINUX / "landlock.rs").read_text(encoding="utf-8")
    handled = re.findall(r"\.handle_access\((.*?)\)", src)
    assert handled == ["sets.handled", "AccessFs::Refer"]
    for level in ("full", "partial"):
        body = src.split(f"fn landlock_{level}(", 1)[1].split("\n}", 1)[0]
        assert "let sets = plan::landlock_sets();" in body
        assert "let ruleset = create(&sets)?;" in body
        assert f"apply(ruleset, sets.{level}_rules(" in body


def test_boundaries_report_covers_every_actor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One glance answers: who is confined, which files, which network."""
    _force(monkeypatch, "full")
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(hide_paths=("/work/secrets",)))
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert _verdicts(checks) == []
    assert "in-process file tools" in out
    assert "jailed commands" in out
    assert f"    rw           {pathlib.Path.cwd()}  (workspace)" in out
    assert (
        f"    ro           {pathlib.Path.cwd() / '.git'}  "
        "(sandbox.protect_git: configured auto, read-only under full)" in out
    )
    for p in tool_paths.SYSTEM_BINDS:
        assert f"    ro  system   {p}" in out
    assert "rw           /tmp/agent6-home  (HOME" in out
    assert f"    ro  tool     {_TOOL_DIR}  (sandbox.tool_paths)" in out
    assert "    --           /work/secrets  (hidden)" in out
    assert "  network:   session (sandbox.network = auto)" in out
    assert "  memory:    no cap (sandbox.memory_limit_mib = -1)" in out
    assert "mcp servers: none run" in out
    assert "egress is unbounded" in out
    assert "secrets.toml" in out


def test_boundaries_report_names_the_memory_dir_for_the_file_tools_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report hid the file tools' memory exception under the state-base denial."""
    _force(monkeypatch, "full")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    subdir = repo / "src"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    state_home = tmp_path / "statehome"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    mem = paths.state_dir(repo) / "memory"
    assert mem.is_relative_to(paths.state_base())

    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    files, commands = out.split("  jailed commands", 1)
    assert _verdicts(checks) == []
    assert (f"    rw           {mem}  (repo memory, inside the hidden state dir)") in files
    assert f"    --           {paths.state_base()}  (hidden)" in files
    assert not any(
        str(mem) in line and "sandbox.extra_write_paths" in line for line in out.splitlines()
    )
    assert f"rw           {mem}" not in commands
    assert not state_home.exists(), "reporting the memory exception must not create the store"


def test_boundaries_report_is_level_aware(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `partial` the report names Landlock rules and none of `full`'s mounts.

    It also says why `auto` resolved below `full`.
    """
    _force(monkeypatch, "partial", reason="userns blocked (test)")
    monkeypatch.setenv("XDG_DATA_HOME", _DATA_HOME)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _verdicts(checks) == []
    assert "'full' is unavailable because userns blocked (test)" in out
    for p in sandbox_paths.PARTIAL_SYSTEM_RO:
        assert f"    ro  system   {p}" in out
    assert (
        f"rw           {paths.jail_cache_home(pathlib.Path.cwd())}  ! (HOME" in out
        and "persists" in out
    )
    assert "Filesystem enforcement: Landlock; no mount namespace." in out
    assert "re-bound" not in out
    assert "private to the command" not in out
    assert "  network:   host (sandbox.network = auto)" in out


def test_boundaries_report_says_what_partial_leaves_writable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under partial the report left out the host's /tmp and said nothing about `.git`.

    A jailed command writes both there: Landlock grants the host's /tmp, and no mount
    namespace exists to re-bind `.git` read-only. The host's /dev/shm is not granted, which
    the report names beside the device nodes that are.
    """
    _force(monkeypatch, "partial")
    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    git = pathlib.Path.cwd() / ".git"
    assert (
        f"    rw           {git}  ! (sandbox.protect_git: configured auto, writable:"
        " protection requires full isolation)" in out
    )
    assert "    --           /  (denied except the paths below)" in out
    assert "    rw           /tmp  ! (the host's /tmp, shared with every process of yours)" in out
    assert "    --           /proc  ! (process filesystem unavailable" in out
    assert "    --           /dev/shm  ! (host shared memory unavailable" in out


def test_boundaries_report_prints_one_row_for_a_hidden_dev_shm(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`hide_paths = ["/dev/shm"]` under partial printed the path twice: not granted, and hidden."""
    _force(monkeypatch, "partial")
    check_sandbox.check_sandbox_section(
        config_model.Config(sandbox=sandbox_config.SandboxConfig(hide_paths=("/dev/shm",)))
    )
    jailed = capsys.readouterr().out.partition("jailed commands (")[2]
    assert jailed.count("  /dev/shm  ") == 1, jailed
    assert "    --           /dev/shm  ! (host shared memory unavailable; hidden)" in jailed


def test_boundaries_report_drops_the_home_row_under_a_grant_of_its_parent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """With `/home` granted, the home row still read "not mounted", contradicting the grant."""
    home = tmp_path / "users" / "alice"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    _force(monkeypatch, "full")
    check_sandbox.check_sandbox_section(
        config_model.Config(
            sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(tmp_path / "users"),))
        )
    )
    out = capsys.readouterr().out
    assert f"    ro           {tmp_path / 'users'}  (sandbox.extra_read_paths" in out
    assert f"  {home.resolve()}  (not mounted" not in out


def test_boundaries_report_lists_what_the_host_network_reads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report lists the resolver and CA store grants bound for the host network.

    Off the host network `full`'s /etc is empty, and the report says so only there.
    """
    reads = tuple(
        pathlib.Path(p)
        for p in (
            "/etc/ca-certificates",
            "/etc/hosts",
            "/etc/nsswitch.conf",
            "/etc/resolv.conf",
            "/etc/ssl",
        )
    )
    monkeypatch.setattr(tools_policy, "host_network_reads", lambda: reads)
    _force(monkeypatch, "full")
    host = config_model.Config(sandbox=sandbox_config.SandboxConfig(network="host"))
    check_sandbox.check_sandbox_section(host)
    out = capsys.readouterr().out
    for path in reads:
        assert f"    ro  network  {path}" in out
    assert "the rest of /etc is empty" not in out
    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert "    ro  network  /etc/" not in out
    assert "    ro  system   /etc/alternatives\n" in out
    assert "    ro  system   /etc/fonts  (the rest of /etc is empty)" in out
    _force(monkeypatch, "partial")
    check_sandbox.check_sandbox_section(config_model.Config())
    partial = capsys.readouterr().out
    assert "    ro  system   /etc\n" in partial
    for path in reads:
        assert f"    ro  network  {path}" in partial


def test_boundaries_report_shows_each_grant_as_a_run_binds_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """A symlinked grant was listed by its target alone; a dropped grant reads as not granted.

    The commands' jail binds the target at the configured name; the file tools read the target.
    """
    _force(monkeypatch, "full")
    real, link = tmp_path / "tool-1.2", tmp_path / "tool"
    real.mkdir()
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    inside = pathlib.Path.cwd() / "vendored"
    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a link counts under auto.
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(
            isolation="full", extra_read_paths=(str(link), str(inside))
        )
    )
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    bound = f"    ro           {link}  (sandbox.extra_read_paths, bound from {real})"
    read = f"    ro           {real}  (sandbox.extra_read_paths, configured as {link})"
    dropped = (
        f"    rw           {inside}  (sandbox.extra_read_paths: not granted on its own"
        " because it sits inside"
        f" {pathlib.Path.cwd()}, which jailed commands write)"
    )
    assert out.count(bound) == 1 and out.count(read) == 1 and out.count(dropped) == 2, out
    assert f"    ro           {inside}" not in out


def test_boundaries_report_refuses_a_grant_that_a_link_in_the_workspace_leads_to(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """A grant behind a link in the workspace read as left out, and no row said a run refuses."""
    _force(monkeypatch, "full")
    repo, real, grant = tmp_path / "repo", tmp_path / "real", tmp_path / "grant"
    repo.mkdir()
    real.mkdir()
    monkeypatch.chdir(repo)
    (repo / "hop").symlink_to(real, target_is_directory=True)
    grant.symlink_to(repo / "hop", target_is_directory=True)
    # The first link is the system's own; the one it leads to lies in the workspace.
    link_env.system_links(monkeypatch, grant)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(grant),)))
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    refusal = (
        f"sandbox.extra_read_paths entry {grant} goes through a link you can change:"
        f" {repo / 'hop'} -> {real}. A changed link would decide what commands reach. Set the"
        f" entry to the path it leads to: {real}."
    )
    assert f"[FAIL] a run would refuse: {refusal}\n" in out, out
    row = kinds.DoctorCheck(
        name="sandbox.refusal", status="FAIL", detail=f"a run would refuse: {refusal}"
    )
    assert row in checks
    assert f"  {grant}  " not in out and f"  {real}  " not in out, "no row shows it as granted"


def test_boundaries_report_names_the_opted_in_persistent_home(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The jail's HOME is a write grant, so the report lists it.

    Under `home = "cache"` `full`'s is the persistent cache dir, named as such.
    """
    monkeypatch.setenv("HOME", "/home/operator")  # not the jail's own, wherever the test runs
    _force(monkeypatch, "full")
    check_sandbox.check_sandbox_section(
        config_model.Config(sandbox=sandbox_config.SandboxConfig(home="cache"))
    )
    out = capsys.readouterr().out
    assert (
        f"rw           {paths.jail_cache_home(pathlib.Path.cwd())}  ! (HOME" in out
        and "sandbox.home = 'cache'" in out
    )
    assert "/tmp/agent6-home" not in out


def test_boundaries_report_names_the_home_under_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`none` has no jail: HOME is the operator's own by default, and `cache` says what it is not.

    The private dirs nothing hides there are listed all the same.
    """
    _force(monkeypatch, "none")
    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert "    rw           /  ! (sandbox disabled: the whole filesystem and network, as " in out
    home = paths.jail_cache_home(pathlib.Path.cwd())
    assert f"rw           {home}" not in out
    check_sandbox.check_sandbox_section(
        config_model.Config(sandbox=sandbox_config.SandboxConfig(home="cache"))
    )
    out = capsys.readouterr().out
    assert (
        f"rw           {home}  ! (HOME, persists across runs:"
        " a directory by convention only, sandbox.isolation = 'none' confines nothing)"
    ) in out


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_boundaries_report_lists_a_fork_worktrees_git_dir_grant(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """Inside a fork's worktree, the report lists the repository git dir a jailed command reaches.

    The manifest under repository state records `worktree_git_dir`, the repository metadata
    path. The execution's policy builder grants it to commands in the linked worktree.
    """
    import json
    import subprocess

    from agent6.sessions import layout as sessions_layout
    from agent6.vcs.git import worktree_ops

    monkeypatch.setenv("XDG_DATA_HOME", _DATA_HOME)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"],
        check=True,
    )
    worktree = tmp_path / "wt"
    worktree_ops.add_worktree(repo, worktree, "HEAD")
    git_dir = (repo / ".git").resolve()
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="fork-AAAA11"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "fork-AAAA11",
                "mode": "run",
                "worktree": str(worktree),
                "worktree_git_dir": str(git_dir),
            }
        ),
        encoding="utf-8",
    )
    _force(monkeypatch, isolation)
    writable = (
        f"    rw           {git_dir}  ! (sandbox.protect_git: configured auto, writable:"
        " protection requires full isolation)"
    )
    grant = (
        writable
        if isolation == "partial" and git_dir.is_relative_to(pathlib.Path("/tmp").resolve())
        else f"    ro           {git_dir}  (sandbox.protect_git: configured auto, read-only:"
        " repository metadata grant for this linked worktree)"
    )

    monkeypatch.chdir(worktree)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    assert _verdicts(checks) == []
    assert grant in capsys.readouterr().out.splitlines()

    monkeypatch.chdir(repo)
    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    main_row = (
        f"    ro           {git_dir}  (sandbox.protect_git: configured auto, read-only under full)"
        if isolation == "full"
        else writable
    )
    assert main_row in out.splitlines()
    assert "repository metadata grant for this linked worktree" not in out


def test_partial_metadata_row_requires_its_explicit_grant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata outside the workspace and system grants is read-only through its own grant."""
    tool_env.tool_folders(monkeypatch)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(isolation="partial"))
    grants = tools_policy.resolve_grants(cfg, tmp_path)
    ws = tools_policy.workspace_for(cfg, tmp_path, grants=grants)
    git_dir = pathlib.Path("/srv/repository/.git")

    rows = sandbox_paths.command_rows(cfg, ws, grants, "partial", git_dir, 5)

    assert [row for row in rows if row.path == git_dir] == [
        sandbox_paths.Row(
            "ro",
            git_dir,
            "sandbox.protect_git: configured auto, read-only:"
            " repository metadata grant for this linked worktree",
        )
    ]


def test_a_skill_grant_is_a_row_of_the_command_table(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report showed no row for a path the jail grants for a skill, nor why a skill got none."""
    tool_env.tool_folders(monkeypatch)
    workspace, elsewhere = tmp_path / "ws", tmp_path / "elsewhere"
    for folder in (tmp_path / "skills" / "demo", elsewhere / "linked", workspace / "own" / "local"):
        (folder / "scripts").mkdir(parents=True)
        front = f"---\nname: {folder.name}\ndescription: Use when testing.\n---\n"
        (folder / "SKILL.md").write_text(front, encoding="utf-8")
        (folder / ".origin.toml").write_text("", encoding="utf-8")
    (workspace / "link").symlink_to(elsewhere, target_is_directory=True)
    demo, linked = tmp_path / "skills" / "demo", elsewhere / "linked"
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "full"},
            "skills": {
                "extra_dirs": [str(demo.parent), str(workspace / "link"), str(workspace / "own")]
            },
        }
    )
    grants = tools_policy.resolve_grants(cfg, workspace)
    ws = tools_policy.workspace_for(cfg, workspace, grants=grants)

    rows = sandbox_paths.command_rows(cfg, ws, grants, "full", None, 5)

    assert [row for row in rows if row.tag == "skill"] == [
        sandbox_paths.Row("ro", demo / "SKILL.md", "skill demo", "skill"),
        sandbox_paths.Row("ro", demo / "scripts", "skill demo", "skill"),
    ]
    assert [row for row in rows if row.path == linked] == [
        sandbox_paths.Row(
            "--",
            linked,
            "skill linked: commands cannot reach this skill's folder: its path passes through"
            f" {workspace}, which commands write, so it gets no grant of its own",
        )
    ]
    # A skill inside the workspace is the workspace's: no row of its own.
    assert not [row for row in rows if row.path.is_relative_to(workspace / "own")]


@pytest.mark.parametrize(("grant", "mode"), [(False, "--"), (True, "ro")])
def test_private_tmp_does_not_grant_a_skill_in_the_hosts_tmp(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    grant: bool,
    mode: str,
) -> None:
    """A skill behind a writable link inherited the jail's private /tmp in the report."""
    _force(monkeypatch, "full")
    monkeypatch.chdir(tmp_path)
    with tempfile.TemporaryDirectory(dir=tools_policy.HOST_TMP) as store:
        folder = pathlib.Path(store) / "demo"
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Use when testing.\n---\n", encoding="utf-8"
        )
        link = tmp_path / "skills"
        link.symlink_to(store, target_is_directory=True)
        cfg = config_model.Config.model_validate(
            {
                "sandbox": {"isolation": "full", "extra_read_paths": [store] if grant else []},
                "skills": {"extra_dirs": [str(link)]},
            }
        )
        check_sandbox.check_sandbox_section(cfg)
        commands = capsys.readouterr().out.split("jailed commands (run_command", 1)[1]
        assert "    rw           /tmp  (a private tmpfs" in commands
        assert f"    {mode}           {folder}  (skill demo:" in commands, commands


def test_boundaries_report_says_withheld_rather_than_unapproved(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run_commands = "deny"` withholds the command tools, and the header says so.

    "approval: sandbox.run_commands = deny" would describe a prompting policy for tools the
    model never sees.
    """
    _force(monkeypatch, "full")
    check_sandbox.check_sandbox_section(
        config_model.Config(sandbox=sandbox_config.SandboxConfig(run_commands="deny"))
    )
    out = capsys.readouterr().out
    assert "  commands:  withheld from the model (sandbox.run_commands = deny)" in out
    assert "approval: sandbox.run_commands" not in out


def test_boundaries_report_names_each_mcp_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.config import sandbox_config

    _force(monkeypatch, "full")
    cfg = config_model.Config(
        mcp=sandbox_config.MCPConfig(
            enabled=True,
            servers={
                "docs": sandbox_config.MCPServerEntry(url="http://127.0.0.1:9000/mcp"),
                "fs": sandbox_config.MCPServerEntry(
                    command=("mcp-fs",),
                    sandbox=sandbox_config.MCPSandbox(extra_read_paths=("/data",), network="none"),
                ),
                "off": sandbox_config.MCPServerEntry(command=("x",), enabled=False),
                "plain": sandbox_config.MCPServerEntry(command=("y",)),
            },
        )
    )
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert "docs: http http://127.0.0.1:9000/mcp" in out
    assert "fs: spawned in the jail" in out and "paths ro+1 rw+0, network none" in out
    assert "off: disabled" in out
    # The network the server GETS, never the configured word: `auto` is a
    # namespace of its own under `full`.
    assert "plain: spawned in the jail" in out and "paths ro+0 rw+0, network none" in out


def test_boundaries_report_prints_the_refusal_for_a_network_the_level_cannot_give(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `partial` the report prints the refusal for a server's `none` or `session` network.

    A run refuses the server before it starts, so its row never names the host network.
    """
    from agent6.config import sandbox_config

    _force(monkeypatch, "partial", "no user namespaces")
    cfg = config_model.Config(
        mcp=sandbox_config.MCPConfig(
            enabled=True,
            servers={
                "quiet": sandbox_config.MCPServerEntry(
                    command=("y",), sandbox=sandbox_config.MCPSandbox(network="none")
                )
            },
        )
    )
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert "quiet: ! a run would refuse: MCP server 'quiet' sets sandbox.network = 'none'" in out
    assert "network host" not in out


def test_boundaries_report_gives_an_mcp_server_the_network_the_level_can(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a level with no namespaces, `auto` resolves to the host's network and the report says so.

    Never the knob's own word.
    """
    from agent6.config import sandbox_config

    _force(monkeypatch, "partial", "no user namespaces")
    cfg = config_model.Config(
        mcp=sandbox_config.MCPConfig(
            enabled=True, servers={"plain": sandbox_config.MCPServerEntry(command=("y",))}
        )
    )
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert "plain: spawned in the jail" in out and "network host" in out
    assert "network auto" not in out
