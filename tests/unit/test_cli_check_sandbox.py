# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 check sandbox` reports the boundaries a run here gets, then probes that jail.

The jail is stubbed out, so these run on any host. On a host that can only run `partial` the
check passes rather than failing against a `full` jail the agent would never use.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest

from agent6 import host_path, kinds, paths
from agent6.app import confine, sandbox_paths
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail, jail_launcher, landlock, tool_paths
from agent6.sessions import layout as sessions_layout
from agent6.sessions import shells as session_shells
from agent6.tools import background, policy
from agent6.ui.cli import check_cmds, check_render, check_sandbox
from agent6.vcs.git import upload_pack
from agent6.vcs.gitoxide import helper as gitoxide_helper
from tests import link_env, linked_worktree_env, tool_env

# An installed wheel's `rg` changes the report's program row and adds a tool row and a PATH row.
pytestmark = pytest.mark.usefixtures("ripgrep_dir")

_ENV = detect.Environment(
    in_container=False,
    container_signals=(),
    kernel=detect.KernelInfo(raw="6.8", major=6, minor=8),
    userns_supported=True,
    landlock_abi=5,
    seccomp_arch_supported=True,
    sandbox_available=True,
)
_TOOL_FOLDERS = (pathlib.Path("/opt/tools/bin"), pathlib.Path("/opt/tools/lib/x"))


def _fake_result(argv: tuple[str, ...], rc: int) -> kinds.CommandResult:
    return kinds.CommandResult(argv=argv, returncode=rc, stdout="", stderr="", duration_s=0.0)


@pytest.fixture
def probed_jail(monkeypatch: pytest.MonkeyPatch) -> list[kinds.JailPolicy]:
    """Stub landlock_abi and run_in_jail; record every policy the check builds."""
    seen: list[kinds.JailPolicy] = []
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 8)

    def fake_run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(policy)
        if policy.isolation == "partial" and "/proc/" in " ".join(policy.argv):
            # `partial` grants no /proc, as the real launcher answers.
            return kinds.CommandResult(
                argv=policy.argv,
                returncode=1,
                stdout="",
                stderr="cat: /proc/self/status: Permission denied",
                duration_s=0.0,
            )
        # getent (network probe) "fails" (blocked); everything else succeeds.
        rc = 2 if policy.argv[0].endswith("getent") else 0
        return _fake_result(policy.argv, rc)

    monkeypatch.setattr(jail, "run_in_jail", fake_run)
    return seen


@pytest.fixture
def stub_jail(
    probed_jail: list[kinds.JailPolicy], monkeypatch: pytest.MonkeyPatch
) -> list[kinds.JailPolicy]:
    """Stub the jail as `probed_jail` does, with two tool folders in place of the config's."""
    tool_env.tool_folders(monkeypatch, *_TOOL_FOLDERS)
    return probed_jail


def _force_profile(
    monkeypatch: pytest.MonkeyPatch, isolation: str, reason: str | None = None
) -> None:
    monkeypatch.setattr(detect, "probed_environment", lambda: _ENV)

    def _reason(_env: object) -> str | None:
        return reason

    monkeypatch.setattr(detect, "degrade_reason", _reason)

    def fake_select(_req: str, _env: object) -> str:
        return isolation

    monkeypatch.setattr(detect, "resolve_isolation", fake_select)


def _honour_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the resolver to return exactly what the config asked for."""
    _force_profile(monkeypatch, "unused")

    def _resolve(requested: str, _env: object) -> str:
        return requested

    monkeypatch.setattr(detect, "resolve_isolation", _resolve)


@pytest.fixture
def installed_tools(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Lay out a bin folder of links and the installs they lead to: three tool folders in use."""
    bins = tmp_path / "bin"
    bins.mkdir()
    for parent, name, links in (
        ("venvs", "bakabakabaka", ("baka",)),
        ("venvs", "pyxargs", ("pyxargs", "xargs")),
        ("venvs", "uv", ("uv", "uvx")),
        ("tools", "agent6", ("agent6",)),
    ):
        target = tmp_path / parent / name / "bin" / links[0]
        target.parent.mkdir(parents=True)
        target.touch()
        for link in links:
            (bins / link).symlink_to(target)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))
    tool_env.tool_folders(monkeypatch, bins, tmp_path / "tools", tmp_path / "venvs")
    _force_profile(monkeypatch, "full")
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 5)

    def run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return _fake_result(policy.argv, 2 if policy.argv[0].endswith("getent") else 0)

    monkeypatch.setattr(jail, "run_in_jail", run)
    return tmp_path


@pytest.mark.parametrize(
    ("isolation", "network", "clause"),
    [
        ("none", "auto", "commands also run unconfined"),
        ("partial", "auto", "command files are confined; command egress is unbounded"),
        ("full", "host", "command files are confined; command egress is unbounded"),
        ("full", "auto", "command files and egress are confined"),
        ("full", "session", "command files and egress are confined"),
    ],
)
def test_agent_egress_line_names_the_effective_command_boundary(
    isolation: str,
    network: str,
    clause: str,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The agent egress warning does not claim that unconfined commands have a boundary."""
    _force_profile(monkeypatch, isolation)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "network": network}}
    )
    check_sandbox.check_sandbox_section(cfg)
    line = next(line for line in capsys.readouterr().out.splitlines() if "agent process:" in line)
    assert "its own egress is unbounded" in line
    assert clause in line


@pytest.mark.parametrize("isolation", ["partial", "full"])
def test_commands_report_the_background_log_grant_beneath_hidden_state(
    isolation: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command rows show the log directory rebound through the hidden state base."""
    monkeypatch.chdir(tmp_path)
    _force_profile(monkeypatch, isolation)
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "<id>")
    shells = background.BackgroundShells(layout.session_dir / session_shells.SHELLS_DIR)
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    row = next((line for line in rows if str(shells.log_root) in line), "")
    assert row.strip().startswith("rw "), rows
    assert "the run's background-command log dir" in row
    state_row = next(i for i, line in enumerate(rows) if str(paths.state_base()) in line)
    assert rows.index(row) > state_row
    if isolation == "full":
        assert "(hidden)" in rows[state_row]


def _row(checks: list[kinds.DoctorCheck], name: str) -> kinds.DoctorCheck:
    return next(c for c in checks if c.name == name)


def test_host_programs_show_the_git_the_command_started(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The git row names the executable used for the checkout, even with two on PATH."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    real = shutil.which("git")
    assert real is not None
    fake = tmp_path / "bin" / "git"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/sh\necho "$0" > "$0.used"\nexec {shlex.quote(real)} "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake.parent), prepend=os.pathsep)
    _force_profile(monkeypatch, "partial")

    assert check_cmds._cmd_check((), section="sandbox") == 0
    used = fake.with_suffix(".used").read_text().strip()
    assert used == str(fake)
    assert re.search(rf"^    git +{re.escape(used)}(?:  \(|$)", capsys.readouterr().out, re.M)


def _git_in(folder: pathlib.Path) -> pathlib.Path:
    """Put a git that starts the real one in a folder."""
    real = shutil.which("git", path="/usr/bin:/bin") or shutil.which("git")
    assert real is not None
    folder.mkdir()
    git = folder / "git"
    git.write_text(f'#!/bin/sh\nexec {shlex.quote(real)} "$@"\n')
    git.chmod(0o755)
    return git


@pytest.fixture
def two_gits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stub_jail: list[kinds.JailPolicy]
) -> tuple[pathlib.Path, pathlib.Path]:
    """Give agent6 a git no jail shows, and the jail's PATH a folder with another one."""
    own, shown = _git_in(tmp_path / "conda"), _git_in(tmp_path / "tools")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PATH", str(own.parent), prepend=os.pathsep)
    monkeypatch.setattr(tool_paths, "_JAIL_BASE_PATH_DIRS", ())
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (shown.parent,))
    tool_env.tool_folders(monkeypatch, shown.parent)
    return own, shown


def _git_rows(out: str) -> list[str]:
    return [" ".join(line.split()) for line in out.splitlines() if line.startswith("    git ")]


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_host_programs_show_the_git_an_import_starts_in_the_jail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    two_gits: tuple[pathlib.Path, pathlib.Path],
    isolation: str,
) -> None:
    """An import took another git than the one shown, where the jail does not show that one."""
    own, shown = two_gits
    _force_profile(monkeypatch, isolation)
    check_sandbox.check_sandbox_section(config_model.Config())
    assert _git_rows(capsys.readouterr().out) == [
        f"git {own}",
        f"git {shown} (imports, in the jail)",
    ]
    shown.unlink()
    check_sandbox.check_sandbox_section(config_model.Config())
    assert _git_rows(capsys.readouterr().out) == [
        f"git {own}",
        "git not found (imports, in the jail)",
    ]


def test_host_programs_show_one_git_where_an_import_starts_the_same(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    two_gits: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """No second row: the jail shows agent6's git, or no jail runs an import."""
    own, shown = two_gits
    _force_profile(monkeypatch, "none")
    check_sandbox.check_sandbox_section(config_model.Config())
    assert _git_rows(capsys.readouterr().out) == [f"git {own}"]

    def unavailable(_requested: str, _env: object) -> str:
        raise detect.IsolationUnavailableError("no level here")

    with monkeypatch.context() as patch:
        patch.setattr(detect, "resolve_isolation", unavailable)
        check_sandbox.check_sandbox_section(config_model.Config())
    assert _git_rows(capsys.readouterr().out) == [f"git {own}"]

    _force_profile(monkeypatch, "partial")
    for folder in (shown.parent, pathlib.Path("/usr/bin")):
        if not (folder / "git").exists():
            continue
        monkeypatch.setenv("PATH", str(folder))
        check_sandbox.check_sandbox_section(config_model.Config())
        assert _git_rows(capsys.readouterr().out) == [f"git {folder / 'git'}"]


def test_an_import_starts_the_git_check_sandbox_shows(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    two_gits: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """One function picks the git for the row and for the sending side's policy."""
    _own, shown = two_gits
    _force_profile(monkeypatch, "partial")
    sender = policy.jail_policy(pathlib.Path.cwd(), config_model.Config(), "partial", ())
    record = tmp_path / "sender.json"
    upload_pack.command(sender, pathlib.Path.cwd(), record)
    assert json.loads(record.read_text())["argv"][:2] == [str(shown), "upload-pack"]


def test_check_sandbox_names_an_allowed_install_inside_the_workspace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report says what a run's start says: refused without the opt-in, warned with it."""
    monkeypatch.chdir(tmp_path)
    _force_profile(monkeypatch, "none")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    told = f"agent6 runs from {tmp_path / '.venv'}, inside this workspace"
    for value, word in (("", "a run would refuse"), ("1", "AGENT6_ALLOW_WORKSPACE_INSTALL=1")):
        monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, value)
        check_sandbox.check_sandbox_section(config_model.Config())
        said = [line for line in capsys.readouterr().out.splitlines() if told in line]
        assert len(said) == 1 and word in said[0], said


def test_host_programs_name_the_helper_under_the_gitoxide_backend(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `git.backend = "gitoxide"` agent6 starts no git: the row is the helper's."""
    monkeypatch.chdir(tmp_path)
    _force_profile(monkeypatch, "none")
    cfg = config_model.Config.model_validate({"git": {"backend": "gitoxide"}})
    built = tmp_path / "agent6-gitoxide"
    built.write_text("")
    for helper, shown in ((built, str(built)), (tmp_path / "absent", "not found")):
        monkeypatch.setattr(gitoxide_helper, "HELPER", helper)
        check_sandbox.check_sandbox_section(cfg)
        rows = [line.split(maxsplit=1) for line in capsys.readouterr().out.splitlines()]
        assert ["agent6-gitoxide", f'{shown}  (git.backend = "gitoxide")'] in rows
        assert "git" not in [row[0] for row in rows if row]


def test_host_programs_report_missing_executables(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unresolved name, including the bare agent6 spawn fallback, is not a found path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(sys, "argv", ["python"])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    _force_profile(monkeypatch, "none")

    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    for name in ("agent6", "git", "notify-send", "pyrefly", "rg", "ruff"):
        assert re.search(rf"^    {name} +not found(?:  \(|$)", out, re.M), name


@pytest.mark.parametrize(("bundle", "on_path"), [(True, True), (False, True), (False, False)])
def test_host_programs_show_the_rg_agent6_starts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ripgrep_dir: pathlib.Path,
    bundle: bool,
    on_path: bool,
) -> None:
    """The row names the wheel's `rg`, else the one on PATH."""
    bins = tmp_path / "bin"
    bins.mkdir()
    for folder, present in ((ripgrep_dir, bundle), (bins, on_path)):
        if present:
            (folder / "rg").touch(mode=0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(bins))
    _force_profile(monkeypatch, "none")

    check_sandbox.check_sandbox_section(config_model.Config())

    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("    rg ")]
    found = ripgrep_dir / "rg" if bundle else bins / "rg" if on_path else "not found"
    assert rows == [f"    rg           {found}  (history search, read_session regex)"]


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_the_bundled_ripgrep_folder_is_a_tool_row_and_the_last_path_row(
    isolation: str,
    monkeypatch: pytest.MonkeyPatch,
    installed_tools: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    ripgrep_dir: pathlib.Path,
) -> None:
    """The report names the folder where a command finds the wheel's `rg`."""
    (ripgrep_dir / "rg").touch()
    _force_profile(monkeypatch, isolation)
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())

    check_sandbox.check_sandbox_section(config_model.Config())

    out = capsys.readouterr().out
    tools = [line for line in _commands_block(out) if f" {ripgrep_dir} " in line]
    path = out.split("  PATH (searched in order):\n")[1].split("\n\n")[0].splitlines()
    if isolation == "none":
        assert tools == []
        assert path[-1] == f"                 {ripgrep_dir}  (added by agent6)"
    else:
        assert tools == [f"    ro  tool     {ripgrep_dir}  (on the jail's PATH)"]
        assert path[-1] == f"    ro           {ripgrep_dir}  (added by agent6)"


def _commands_block(out: str) -> list[str]:
    """Return the command rows of the report."""
    block = out.split("commands (run_command,", 1)[1].split("\n\n", 1)[0]
    return [line for line in block.splitlines()[1:] if line.startswith("    ")]


def test_check_sandbox_reports_a_landlock_probe_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A host policy denying the Landlock syscall is a failed probe, not a traceback."""
    _force_profile(monkeypatch, "partial")

    def _denied() -> int:
        raise landlock.LandlockError(
            "landlock_create_ruleset version probe failed: Operation not permitted"
        )

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return _fake_result(policy.argv, 0)

    monkeypatch.setattr(landlock, "landlock_abi", _denied)
    monkeypatch.setattr(jail, "run_in_jail", _run)

    checks = check_sandbox.check_sandbox_section(config_model.Config())

    assert _row(checks, "sandbox").status == "FAIL"
    assert "[FAIL] landlock_abi: landlock_create_ruleset" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("network", "told"),
    [
        ("host", "this config gives the run's commands the host's network (sandbox.network)"),
        ("auto", "this config gives the run's commands their own network, with no route off"),
    ],
)
def test_check_sandbox_names_the_network_its_probe_ran_on(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    network: str,
    told: str,
) -> None:
    """The probe read `blocked` under `network = "host"`, where a command reaches the internet.

    The probe's jail has no network whatever the config says, so the line says that and what
    the config gives the run's commands.
    """
    _force_profile(monkeypatch, "full")
    cfg = config_model.Config.model_validate({"sandbox": {"network": network}})
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "PASS", out
    assert (
        "jail_blocks_network: a DNS lookup failed (exit 2) in a probe jail with no network" in out
    )
    assert told in out
    assert stub_jail


def test_check_sandbox_partial_passes_and_skips_network(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _force_profile(monkeypatch, "partial")
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "PASS", out
    assert "isolation: partial  (sandbox.isolation = auto;" in out
    assert "[SKIP] jail_blocks_network: partial has no network namespace" in out
    assert all(p.isolation == "partial" for p in stub_jail)
    assert not any(p.argv[0].endswith("getent") for p in stub_jail)


@pytest.mark.parametrize(
    ("isolation", "sandbox", "line"),
    [
        ("full", {"run_commands": "ask"}, "prompted per call (sandbox.run_commands = ask)"),
        ("full", {}, "auto-approved (sandbox.run_commands = auto)"),
        ("full", {"network": "host"}, "prompted per call (sandbox.run_commands = auto)"),
        ("partial", {}, "prompted per call (sandbox.run_commands = auto)"),
        ("partial", {"run_commands": "allow"}, "auto-approved (sandbox.run_commands = allow)"),
        ("full", {"run_commands": "deny"}, "withheld from the model (sandbox.run_commands = deny)"),
    ],
)
def test_check_sandbox_says_whether_commands_ask_at_the_level_it_resolved(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
    sandbox: dict[str, str],
    line: str,
) -> None:
    """The line named the configured word alone, which says nothing of what `auto` does here."""
    _force_profile(monkeypatch, isolation)
    check_sandbox.check_sandbox_section(config_model.Config.model_validate({"sandbox": sandbox}))
    assert f"  commands:  {line}\n" in capsys.readouterr().out
    assert stub_jail


def test_check_sandbox_full_runs_network_probe(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _force_profile(monkeypatch, "full")
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "PASS", out
    assert "isolation: full  (sandbox.isolation = auto; userns yes, Landlock ABI 5" in out
    # The network probe actually runs under full, with isolation=full.
    getent = [p for p in stub_jail if p.argv[0].endswith("getent")]
    assert len(getent) == 1
    assert getent[0].isolation == "full"
    assert getent[0].network == "none"


def test_check_sandbox_none_skips_probes(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A host with no jail is a FAIL, and the commands table says what that reaches."""
    _force_profile(monkeypatch, "none")
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "FAIL", out
    assert "isolation: none  (sandbox.isolation = auto;" in out
    assert "[FAIL] jail: no jail to probe: this host has no jail; commands run unconfined" in out
    assert stub_jail == []
    user = paths.effective_user()
    rows = _commands_block(out)
    assert rows[0] == (
        "    rw           /  ! (sandbox disabled: the whole filesystem and network, as"
        f" {user.name} (uid {user.uid}), no syscall filter)"
    )
    assert (
        f"    rw           {user.home.resolve()}  ! (your home: ~/.ssh, ~/.aws and every credential"
        in out
    )
    assert (
        f"    rw           {paths.global_config_dir()}  ! (not hidden: secrets.toml is readable)"
        in out
    )
    # Nothing is confined under "none", so no tool mount or grant rows.
    assert not any("  tool  " in line for line in rows)


def test_check_sandbox_degraded_names_why(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A degraded level never appears without its cause.

    On a userns-blocked host the header reads `isolation: partial` and why.
    """
    why = "unprivileged user namespaces are disabled (user.max_user_namespaces = 0)"
    _force_profile(monkeypatch, "partial", reason=why)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "PASS", out
    assert f"'full' is unavailable because {why}" in out
    # Under partial nothing is mounted: the tool dirs are Landlock read grants, one row each.
    assert "    ro  tool     /opt/tools/bin  (sandbox.tool_paths)" in out
    assert "    ro  tool     /opt/tools/lib/x  (sandbox.tool_paths)" in out
    assert "    --           /  (denied except the paths below)" in out


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_check_sandbox_lists_the_commands_path_in_search_order(
    isolation: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PATH keeps the first occurrence and the fixed tail, marking only hidden folders."""
    _force_profile(monkeypatch, isolation)
    root = tmp_path / "repo"
    outside = tmp_path / "venv/bin"
    (root / "tools").mkdir(parents=True)
    outside.mkdir(parents=True)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: ())
    monkeypatch.setenv("PATH", f"{outside}:/bin/:tools::.:missing:{outside}")

    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    header = "  PATH (searched in order):\n"
    assert header in out
    assert out.index("commands (run_command,") < out.index(header) < out.index("mcp servers:")
    rows = out.split(header)[1].split("\n\n")[0].splitlines()
    if isolation == "none":
        assert [line.strip() for line in rows] == [
            str(outside),
            "/bin",
            f"{root}/tools",
            str(root),
            f"{root}/missing  (missing)",
            "/usr/bin  (added by agent6)",
        ]
    else:
        assert rows == [
            f"    --           {outside}  ! (add the folder of its installation to"
            " sandbox.tool_paths)",
            "    ro           /bin",
            f"    rw           {root}/tools",
            f"    rw           {root}",
            f"                 {root}/missing  (missing)",
            "    ro           /usr/bin  (added by agent6)",
        ]


@pytest.mark.usefixtures("stub_jail")
@pytest.mark.parametrize("isolation", ["full", "partial"])
@pytest.mark.parametrize("on_path", [True, False])
@pytest.mark.parametrize("granted", [True, False])
def test_the_folder_of_snap_programs_has_the_reason_and_no_mark(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
    on_path: bool,
    granted: bool,
) -> None:
    """The row named a key, and no snap program starts with the folder granted."""
    _force_profile(monkeypatch, isolation)
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    snap = tmp_path / "snap" / "bin"
    snap.mkdir(parents=True)
    monkeypatch.setattr(tool_paths, "SNAP_BINS", (snap,))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (snap,))
    monkeypatch.setenv("PATH", f"{snap}:/usr/bin:/bin" if on_path else "/usr/bin:/bin")
    reads = (str(snap),) if granted else ()
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=reads))

    check_sandbox.check_sandbox_section(cfg)

    out = capsys.readouterr().out.split("  PATH (searched in order):\n")[1].split("\n\n")[0]
    notes = [*(["added by agent6"] * (not on_path))]
    notes += ["snap programs do not start in a jail"] * (not granted)
    said = f"  ({'; '.join(notes)})" if notes else ""
    assert [line for line in out.splitlines() if str(snap) in line] == [
        f"    {'ro' if granted else '--'}           {snap}{said}"
    ]


@pytest.mark.usefixtures("stub_jail")
@pytest.mark.parametrize(
    ("isolation", "where"),
    [
        *itertools.product(["full", "partial"], ["an entry", "below one", "a private folder"]),
        # `partial` refuses a hidden path in a grant at the start.
        ("full", "in a linked grant"),
    ],
)
def test_a_path_folder_that_the_jail_hides_gets_no_advice(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
    where: str,
) -> None:
    """Its row and each start said to add it to `sandbox.tool_paths`, which shows none of it."""
    _force_profile(monkeypatch, isolation)
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    folder, beside = tmp_path / "opt" / "tool-1.2" / "bin", tmp_path / "opt" / "bin"
    hide, reads = (str(folder.parent if where == "below one" else folder),), ()
    if where == "a private folder":
        folder, hide = tmp_path / "xdg" / "agent6" / "bin", ()
    for made in (folder, beside):
        made.mkdir(parents=True)
    if where == "in a linked grant":
        link = tmp_path / "opt" / "tool"
        link.symlink_to("tool-1.2", target_is_directory=True)
        link_env.system_links(monkeypatch, link)
        folder, reads = link / "bin", (str(link),)
    monkeypatch.setenv("PATH", f"{folder}:{beside}:/usr/bin:/bin")
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(
            isolation=isolation, extra_read_paths=reads, hide_paths=hide
        )
    )

    check_sandbox.check_sandbox_section(cfg)

    out = capsys.readouterr().out.split("  PATH (searched in order):\n")[1].split("\n\n")[0]
    assert out.splitlines()[:2] == [
        f"    --           {folder}",
        f"    --           {beside}  ! (add the folder of its installation to sandbox.tool_paths)",
    ]
    env = detect.probed_environment()
    confine.warn_sandbox_gaps(isolation, env, cfg, root=pathlib.Path.cwd())
    said = [line for line in capsys.readouterr().err.splitlines() if " on PATH;" in line]
    assert [line for line in said if str(tmp_path) in line] == [
        f"[agent6] WARNING: Commands cannot run programs from {beside} on PATH; add the folder of"
        " their installation to sandbox.tool_paths."
    ]


def test_every_tool_folder_in_use_is_a_row(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report counted the links into home dirs; the folders a jail binds were named nowhere."""
    _force_profile(monkeypatch, "full")
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    assert "    ro  tool     /opt/tools/bin  (sandbox.tool_paths)" in rows
    assert "    ro  tool     /opt/tools/lib/x  (sandbox.tool_paths)" in rows


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_each_tool_folder_in_use_has_one_row(
    monkeypatch: pytest.MonkeyPatch,
    installed_tools: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """A tool folder is the commands' alone: the file tools' table has no row for it."""
    _force_profile(monkeypatch, isolation)
    base = installed_tools

    check_sandbox.check_sandbox_section(config_model.Config())

    out = capsys.readouterr().out
    rows = [line for line in _commands_block(out) if f" {base}/" in line]
    in_host_tmp = base.resolve().is_relative_to(pathlib.Path("/tmp").resolve())
    mode = "rw" if isolation == "partial" and in_host_tmp else "ro"
    assert rows == [
        f"    {mode}  tool     {base}/bin  (sandbox.tool_paths; on the jail's PATH)",
        f"    {mode}  tool     {base}/tools  (sandbox.tool_paths)",
        f"    {mode}  tool     {base}/venvs  (sandbox.tool_paths)",
    ]
    files = out.split("  in-process file tools", 1)[1].split("\n\n", 1)[0]
    assert "  tool  " not in files and f" {base}/" not in files


def test_a_write_grant_inside_a_tool_folder_keeps_its_own_row(
    installed_tools: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder granted for writes inside a tool folder shows its own access in both tables."""
    base = installed_tools
    writable = base / "venvs" / "uv"
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_write_paths=(str(writable),))
    )

    check_sandbox.check_sandbox_section(cfg)

    out = capsys.readouterr().out
    rows = [line for line in _commands_block(out) if f" {base}/venvs" in line]
    assert rows == [
        f"    ro  tool     {base}/venvs  (sandbox.tool_paths)",
        f"    rw           {writable}  (sandbox.extra_write_paths)",
    ]
    files = out.split("  in-process file tools", 1)[1].split("\n\n", 1)[0]
    assert f"    rw           {writable}  (sandbox.extra_write_paths)" in files


def test_a_tool_folder_keeps_its_other_provenance(
    installed_tools: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool folder that is a read grant too names both keys in its one row."""
    base = installed_tools
    root = base / "venvs"
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(root),)))

    check_sandbox.check_sandbox_section(cfg)

    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {root}" in line]
    assert rows == [f"    ro  tool     {root}  (sandbox.tool_paths; sandbox.extra_read_paths)"]


def test_rows_sort_by_path_with_a_root_and_a_home_row(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each table opens at `/`, names the home directory, and lists parents before children."""
    monkeypatch.setenv("HOME", "/home/operator")  # a home outside /tmp, wherever the test runs
    _force_profile(monkeypatch, "full")
    check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    home = paths.effective_user().home.resolve()
    files = out.split("  in-process file tools", 1)[1].split("\n\n", 1)[0].splitlines()[1:]
    files = [line for line in files if line.startswith("    ")]
    assert files[0] == "    --           /  (refused except the paths below)"
    assert f"    --           {home}  (refused, except the rows under it below)" in files
    rows = _commands_block(out)
    assert rows[0] == "    --           /  (empty except /proc, /dev and the paths below)"
    assert f"    --           {home}  (not mounted, except the rows under it below)" in rows
    for table in (files, rows):
        found = [pathlib.Path(line[17:].split("  ", 1)[0]) for line in table]
        assert found == sorted(found, key=lambda p: p.parts)
        assert len(found) == len(set(found)), "one row per path"


def test_a_grant_of_the_home_directory_replaces_its_row(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A home grant is listed as the grant it is, warned about, and not as refused."""
    _force_profile(monkeypatch, "full")
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path.resolve()
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(tmp_path),))
    )
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    warn = _row(checks, "sandbox.grants")
    assert warn.status == "WARN"
    assert warn.detail.startswith(f"sandbox.extra_read_paths grants {str(tmp_path)!r}")
    assert f"  ! {warn.detail}" in out
    assert f"    ro           {home}  (sandbox.extra_read_paths)" in out
    assert f"    --           {home}  (" not in out


def test_check_sandbox_warns_for_each_skills_folder_commands_write(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check was silent about a skills folder commands write, which a run warns about."""
    _force_profile(monkeypatch, "full")
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = tmp_path / "repo"
    inside = repo / "myskills"
    inside.mkdir(parents=True)
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"extra_write_paths": [str(data)]},
            "skills": {"extra_dirs": [str(inside)]},
        }
    )
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    warns = [c for c in checks if c.name == "sandbox.skills"]
    assert [c.detail for c in warns] == [
        f"commands can write the skills in {inside} (it is inside the workspace): a command can"
        f" rewrite a skill, and every later run that lists `{inside}` in `skills.extra_dirs`"
        " loads it.",
        f"commands can write the skills in {store} (`sandbox.extra_write_paths` covers it): a"
        " command can rewrite a skill, and every later run loads it.",
    ]
    for warn in warns:
        assert warn.status == "WARN"
        assert f"  ! {warn.detail}" in out


def test_check_sandbox_warns_for_an_mcp_servers_write_grant_over_the_store(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check listed the server's grant and said nothing of the skills it lets it rewrite."""
    _force_profile(monkeypatch, "full")
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {
                    "fs": {"command": ["/bin/true"], "sandbox": {"extra_write_paths": [str(data)]}}
                },
            }
        }
    )
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    warn = _row(checks, "sandbox.skills")
    assert warn.status == "WARN"
    assert warn.detail == (
        f"commands can write the skills in {store} (`mcp.servers.fs.sandbox.extra_write_paths`"
        " covers it): a command can rewrite a skill, and every later run loads it."
    )
    assert f"  ! {warn.detail}" in out
    assert _row(checks, "sandbox.machines").status == "WARN"


def test_check_sandbox_warns_for_a_skill_linked_into_the_workspace(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check showed no row for a store skill that is a link into the workspace."""
    _force_profile(monkeypatch, "full")
    data = tmp_path / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = tmp_path / "repo"
    real = repo / "myskill"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\nbody\n", "utf-8")
    (store / "demo").symlink_to(real)
    monkeypatch.chdir(repo)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    warn = _row(checks, "sandbox.skills")
    assert warn.status == "WARN"
    assert warn.detail == (
        f"commands can write the skill in {store / 'demo'}, which resolves to {real} (it is"
        " inside the workspace): a command can rewrite it, and every later run loads it."
    )
    assert f"  ! {warn.detail}" in out


def test_check_sandbox_warns_for_a_workspace_inside_a_skills_folder(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check said nothing of a workspace inside a skills folder, whose skills commands write."""
    _force_profile(monkeypatch, "full")
    folder = tmp_path / "skills"
    repo = folder / "demo" / "work"
    repo.mkdir(parents=True)
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate({"skills": {"extra_dirs": [str(folder)]}})
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    warn = _row(checks, "sandbox.skills")
    assert warn.status == "WARN"
    assert warn.detail == (
        f"commands can write part of the skills in {folder} (the workspace lies inside it): a"
        f" command can rewrite a skill there, and every later run that lists `{folder}` in"
        " `skills.extra_dirs` loads it."
    )
    assert f"  ! {warn.detail}" in out


def test_check_sandbox_warns_for_a_machine_folder_commands_write(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check said nothing of a write grant on one installed machine, which commands rewrite."""
    _force_profile(monkeypatch, "full")
    data = tmp_path / "data"
    machines = data / "agent6" / "machines"
    (machines / "one").mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"extra_write_paths": [str(machines / "one")]}}
    )
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    warn = _row(checks, "sandbox.machines")
    assert warn.status == "WARN"
    assert warn.detail == (
        f"commands can write part of the machines in {machines} (`sandbox.extra_write_paths`"
        f" entry {machines / 'one'} lies inside it): a command can rewrite an installed machine"
        " there, and every later run of it runs what the command wrote."
    )
    assert f"  ! {warn.detail}" in out
    assert not [c for c in checks if c.name == "sandbox.skills"]


def test_check_sandbox_probes_the_isolation_the_config_selects(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The probes exercise the jail a run here would use."""
    _honour_request(monkeypatch)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(isolation="partial"))
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "PASS", out
    assert "isolation: partial  (sandbox.isolation = partial;" in out
    assert stub_jail and all(p.isolation == "partial" for p in stub_jail)


def test_check_sandbox_names_the_degrade_reason_only_for_auto(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`degrade_reason` answers why `auto` misses `full`; an explicit level is no degrade."""
    why = "unprivileged user namespaces are disabled (user.max_user_namespaces = 0)"
    _force_profile(monkeypatch, "partial", reason=why)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(isolation="partial"))
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert "isolation: partial  (sandbox.isolation = partial;" in out
    assert "'full' is unavailable" not in out


def test_check_names_a_jail_binary_it_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unusable AGENT6_JAIL_BIN is named as the binary's own refusal.

    It is not reported as a host that blocks user namespaces.
    """
    refusal = "agent6-jail at /opt/agent6-jail cannot be executed: Exec format error. Reinstall it"

    def _binary_refusal() -> object:
        raise jail_launcher.JailUnavailableError(refusal)

    monkeypatch.setattr(detect, "probed_environment", _binary_refusal)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert [(c.name, c.status, c.detail) for c in checks] == [
        ("sandbox.isolation", "FAIL", refusal)
    ]
    assert f"[FAIL] isolation selection: {refusal}" in out
    assert "user namespaces" not in out
    assert stub_jail == []


def test_check_sandbox_fails_on_an_isolation_this_host_refuses(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit level the host refuses is a FAIL naming it; nothing probes another level."""
    monkeypatch.setattr(detect, "probed_environment", lambda: _ENV)

    def _refuse(req: str, _env: object) -> str:
        raise detect.IsolationUnavailableError(
            f"sandbox.isolation = {req!r} requires user namespaces"
        )

    monkeypatch.setattr(detect, "resolve_isolation", _refuse)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(isolation="full"))
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert _row(checks, "sandbox.isolation").status == "FAIL"
    assert "requires user namespaces" in out
    assert stub_jail == []


def test_check_sandbox_names_which_opt_out_left_nothing_to_probe(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`none` from the config is the operator's opt-out: a WARN naming the setting, no FAIL."""
    _honour_request(monkeypatch)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(isolation="none"))
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "WARN", out
    assert "isolation: none  (sandbox.isolation = none;" in out
    assert "[WARN] jail: no jail to probe: sandbox.isolation = none; commands run unconfined" in out
    assert "no jail" in out and "this host has no jail" not in out
    assert stub_jail == []


def test_check_sandbox_fails_when_its_config_cannot_be_loaded(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sandbox probe under defaults cannot certify the unusable config a run would load."""
    bad = tmp_path / "bad.toml"
    bad.write_text("not = [valid", encoding="utf-8")

    rc = check_cmds._cmd_check((bad,), section="sandbox")

    out = capsys.readouterr().out
    assert rc == 1
    assert "== sandbox ==" not in out
    assert "[FAIL] config_load:" in out.split("== summary ==", 1)[1]


def test_check_sandbox_runs_the_refusal_ladder_a_run_applies(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The section fails on an explicit knob the isolation cannot honour, with the run's refusal.

    The case: partial plus network = session.
    """
    _honour_request(monkeypatch)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "partial", "network": "session"}}
    )
    checks = check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    refusal = _row(checks, "sandbox.refusal")
    assert refusal.status == "FAIL"
    assert "sandbox.network = 'session' requires sandbox.isolation = 'full'" in refusal.detail
    assert "[FAIL] a run would refuse" in out
    ok = config_model.Config.model_validate({"sandbox": {"isolation": "partial"}})
    checks = check_sandbox.check_sandbox_section(ok)
    assert _row(checks, "sandbox.refusal").status == "PASS"


def _one_container(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the inspection of the container a run would select."""

    def inspected(_cfg: object, _root: object) -> session_runtime.ContainerReport:
        return session_runtime.ContainerReport("box", "docker", ())

    monkeypatch.setattr(session_runtime, "describe_container", inspected)


@pytest.mark.usefixtures("stub_jail")
@pytest.mark.parametrize(
    ("level", "kept"),
    [
        ("full", "0600, never passed into a child's environment"),
        (
            "container",
            "0600, never passed into a child's environment, never copied into the container",
        ),
    ],
)
def test_check_sandbox_says_when_there_is_no_secrets_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
    kept: str,
) -> None:
    """The line gave the mode of a file that `agent6 config path` called not present."""
    _honour_request(monkeypatch)
    _one_container(monkeypatch)
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": level}})
    secrets = paths.secrets_path()
    assert not secrets.exists()
    for said in ("not present", kept):
        check_sandbox.check_sandbox_section(cfg)
        assert f"\n  secrets: {secrets}  ({said})\n" in capsys.readouterr().out
        secrets.parent.mkdir(parents=True, exist_ok=True)
        secrets.touch()


@pytest.mark.usefixtures("stub_jail")
@pytest.mark.parametrize("level", ["container", "full", "none", "partial"])
@pytest.mark.parametrize("protect", ["auto", "off", "on"])
@pytest.mark.parametrize("at", [".git", ".git/objects"])
def test_check_sandbox_fails_on_a_write_grant_in_the_git_dir_of_a_linked_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
    protect: str,
    at: str,
) -> None:
    """The section said `[PASS] sandbox.refusal` of a config that `agent6 run` refused."""
    _honour_request(monkeypatch)
    _one_container(monkeypatch)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.chdir(checkout)
    config = tmp_path / "check.toml"
    config.write_text(
        f'[sandbox]\nisolation = "{level}"\nprotect_git = "{protect}"\n'
        f'extra_write_paths = ["{repo / at}"]\n',
        encoding="utf-8",
    )
    assert check_cmds._cmd_check((config,), section="sandbox") == 1
    report, summary = capsys.readouterr().out.split("== summary ==", 1)
    said = linked_worktree_env.refused(repo / at, repo / ".git")
    assert f"[FAIL] a run would refuse: {said}\n" in report
    lead = "" if level == "container" else "a run would refuse: "
    failed = [line for line in summary.splitlines() if line.startswith("[FAIL]")]
    assert failed == [f"[FAIL] sandbox.refusal: {lead}{said}"]
    # The report goes on to its last block.
    assert "  secrets: " in report.split(said, 1)[1]


@pytest.mark.usefixtures("stub_jail")
def test_check_sandbox_fails_on_a_grant_of_the_repository_but_not_its_output_folder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`auto` resolved to full protection yet the check passed a grant covering `.git`."""
    _force_profile(monkeypatch, "full")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.chdir(checkout)
    config = tmp_path / "check.toml"
    config.write_text(f'[sandbox]\nextra_write_paths = ["{repo}"]\n', encoding="utf-8")
    assert check_cmds._cmd_check((config,), section="sandbox") == 1
    report, summary = capsys.readouterr().out.split("== summary ==", 1)
    said = linked_worktree_env.covered(repo)
    assert f"[FAIL] a run would refuse: {said}\n" in report
    assert f"[FAIL] sandbox.refusal: a run would refuse: {said}\n" in summary
    assert "  secrets: " in report.split(said, 1)[1]
    (repo / "out").mkdir()
    config.write_text(f'[sandbox]\nextra_write_paths = ["{repo}/out"]\n', encoding="utf-8")
    assert check_cmds._cmd_check((config,), section="sandbox") == 0
    assert "[PASS] sandbox.refusal:" in capsys.readouterr().out.split("== summary ==", 1)[1]


@pytest.mark.needs_namespaces
def test_check_sandbox_runs_its_probes_unstubbed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator's one "is my sandbox working" command runs its probes unstubbed once."""
    if landlock.landlock_abi() < 1:
        pytest.skip("no Landlock: the command's own landlock_abi row fails here")
    monkeypatch.chdir(tmp_path)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert all(c.status == "PASS" for c in checks), out
    assert "isolation: " in out


def test_a_root_grant_covers_the_default_rows() -> None:
    """`extra_read_paths = ["/"]` listed `ro /` over `-- / (refused ...)` and a refused home."""
    root = pathlib.Path("/")
    grant = sandbox_paths.Row("ro", root, "sandbox.extra_read_paths")
    defaults = (
        sandbox_paths.Row("--", root, "refused except the paths below"),
        sandbox_paths.Row("--", pathlib.Path("/home/op"), "refused, except the rows under it"),
    )
    assert sandbox_paths.with_defaults([grant], *defaults) == [grant]


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_policy_paths_merge_discovery_and_config_without_losing_access(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """Overlapping grants preserve each scope's access, including hidden children."""
    _force_profile(monkeypatch, isolation)
    root = pathlib.Path.cwd()
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": isolation,
                "extra_read_paths": ["/opt/tools/bin", "/opt/tools/bin", str(root / "vendor")],
                "extra_write_paths": ["/opt/tools/bin"],
                "hide_paths": ["/opt/tools/bin/private"],
                "extra_device_paths": ["/dev/random"],
            }
        }
    )
    check_sandbox.check_sandbox_section(cfg)
    out = capsys.readouterr().out
    for scope in ("in-process file tools", "jailed commands"):
        block = out.split(f"  {scope}", 1)[1].split("\n\n", 1)[0]
        rows = re.findall(
            r"^    (?:rw|ro|--|dev)\s+(?:(?:system|network|tool)\s+)?(/\S*)", block, re.M
        )
        assert rows and all(n == 1 for n in collections.Counter(rows).values()), block
        vendor = next(line for line in block.splitlines() if f"{root}/vendor  " in line)
        assert vendor.lstrip().startswith("rw  "), vendor
        if scope == "jailed commands" and isolation == "partial":
            assert (
                "    rw           /opt/tools/bin/private  ! "
                "(not hidden: partial cannot mask this grant)" in block
            ), block
        else:
            assert "    --           /opt/tools/bin/private  (hidden)" in block, block
    tool = next(line for line in _commands_block(out) if "/opt/tools/bin  " in line)
    assert tool.startswith("    rw  tool     "), tool
    assert "sandbox.tool_paths" in tool
    assert "sandbox.extra_read_paths" in tool and "sandbox.extra_write_paths" in tool
    assert "    rw  system   /dev/random  (sandbox.extra_device_paths)" in out


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_device_rows_use_each_nodes_policy_access(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """The five device grants are separate from shared memory, with distinct read/write rights."""
    _force_profile(monkeypatch, isolation)
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    for name, mode in (
        ("null", "rw"),
        ("zero", "rw"),
        ("urandom", "ro"),
        ("random", "ro"),
        ("full", "rw"),
    ):
        assert f"    {mode}  system   /dev/{name}" in rows
    shm = next(line for line in rows if " /dev/shm  " in line)
    assert shm.startswith(f"    {'rw' if isolation == 'full' else '--'}           /dev/shm")
    assert "shared memory" in shm and "multiprocessing" not in shm


@pytest.mark.parametrize(
    ("isolation", "protect", "mode", "detail"),
    [
        ("full", "auto", "ro", "configured auto, read-only under full"),
        ("partial", "on", "rw", "configured on, writable: protection requires full isolation"),
        ("full", "off", "rw", "configured off, writable"),
        ("none", "on", "rw", "configured on, writable: protection requires full isolation"),
    ],
)
def test_git_row_names_configuration_and_effective_protection(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
    protect: str,
    mode: str,
    detail: str,
) -> None:
    """Writable Git metadata does not imply that protection was disabled in configuration."""
    _force_profile(monkeypatch, isolation)
    cfg = config_model.Config.model_validate({"sandbox": {"protect_git": protect}})
    check_sandbox.check_sandbox_section(cfg)
    rows = _commands_block(capsys.readouterr().out)
    git = pathlib.Path.cwd() / ".git"
    row = next(line for line in rows if f" {git}  " in line)
    assert row.startswith(f"    {mode}           {git}  ")
    assert f"sandbox.protect_git: {detail}" in row


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_skipped_network_probe_keeps_the_commands_exit_code(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """A missing network namespace is a SKIP, not a successful network probe or a new failure."""
    _force_profile(monkeypatch, isolation)
    cfg = tmp_path / "check.toml"
    cfg.write_text(f'[sandbox]\nisolation = "{isolation}"\n', encoding="utf-8")
    rc = check_cmds._cmd_check((cfg,), section="sandbox")
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"[SKIP] jail_blocks_network: {isolation} has no network namespace" in out
    for name in ("landlock_abi", "jail_true", "jail_blocks_etc_write"):
        assert name in out
    assert not any(p.argv[0].endswith("getent") for p in stub_jail)


_PARTIAL_REACH = (
    "partial confines file content only: commands share your processes, unix sockets and"
    " network (docs/security.md, Threat model)"
)
_HOST_REACH = (
    "host network: commands reach 127.0.0.1 and the cloud metadata address 169.254.169.254"
)


@pytest.mark.parametrize(
    ("isolation", "network", "warned"),
    [
        ("partial", "auto", _PARTIAL_REACH),
        ("full", "host", _HOST_REACH),
        ("full", "auto", None),
        ("none", "auto", None),
    ],
)
def test_check_sandbox_warns_what_partial_and_the_host_network_share(
    isolation: str,
    network: str,
    warned: str | None,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The header named `partial` and the host network without what commands then reach."""
    _force_profile(monkeypatch, isolation)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "network": network}}
    )
    check_sandbox.check_sandbox_section(cfg)
    header = capsys.readouterr().out.split("\n\n", 1)[0]
    reach = [line for line in header.splitlines() if line.endswith((_PARTIAL_REACH, _HOST_REACH))]
    assert reach == ([f"  ! {warned}"] if warned else []), header


def test_check_sandbox_exits_0_on_partial_which_grants_no_proc(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`check sandbox` exited 1 on every `partial` host: its /proc probe cannot pass there."""
    _force_profile(monkeypatch, "partial")
    cfg = tmp_path / "check.toml"
    cfg.write_text('[sandbox]\nisolation = "partial"\n', encoding="utf-8")
    rc = check_cmds._cmd_check((cfg,), section="sandbox")
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[SKIP] jail_proc: partial grants no /proc; only full gives commands one" in out
    assert not any("/proc/" in " ".join(p.argv) for p in stub_jail)


def test_report_colours_and_plain_modes_carry_the_same_words(
    monkeypatch: pytest.MonkeyPatch,
    installed_tools: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Colour adds hierarchy without colouring permissions or hiding words in plain output."""
    _force_profile(monkeypatch, "partial", reason="user namespaces blocked: try unshare -U -r true")
    monkeypatch.setenv("COLUMNS", "4000")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    check_sandbox.check_sandbox_section(config_model.Config())
    coloured = capsys.readouterr().out
    assert "\x1b[1mpartial\x1b[0m" in coloured
    assert "\x1b[32m[PASS]\x1b[0m" in coloured
    assert "\x1b[2m[SKIP]\x1b[0m" in coloured
    assert "\x1b[33m!\x1b[0m" in coloured
    assert "    ro  \x1b[2msystem " in coloured
    plain = re.sub(r"\x1b\[[0-9;]*m", "", coloured)
    in_host_tmp = installed_tools.resolve().is_relative_to(pathlib.Path("/tmp").resolve())
    mode = "rw" if in_host_tmp else "ro"
    assert (
        f"    {mode}  tool     {installed_tools}/venvs  (sandbox.tool_paths)"
    ) in _commands_block(plain)
    assert not re.search(r"^  (?:sys|net|tool|skill): ", plain, re.M), "the rows say full words"
    assert "\n\n\n" not in plain
    # Each path starts in one column, whatever its purpose.
    rows = re.findall(r"^(    (?:ro|rw|--|  )  (?:system|network|tool)? *)/", plain, re.M)
    assert {len(prefix) for prefix in rows} == {17}
    for tty, no_color in ((True, True), (False, False)):
        monkeypatch.setattr(sys.stdout, "isatty", lambda tty=tty: tty)
        if no_color:
            monkeypatch.setenv("NO_COLOR", "1")
        else:
            monkeypatch.delenv("NO_COLOR", raising=False)
        check_sandbox.check_sandbox_section(config_model.Config())
        assert capsys.readouterr().out == plain


def test_a_tool_row_names_its_key_and_the_path_only_where_it_is_searched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A spelling with `..` can suppress a fixed folder but search elsewhere through a link."""
    fixed = tmp_path / "bin"
    fixed.mkdir()
    install = tmp_path / "install"
    (install / "sub").mkdir(parents=True)
    (install / "bin").mkdir()
    (tmp_path / "alias").symlink_to(install / "sub")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (fixed,))
    monkeypatch.setenv("PATH", f"{tmp_path}/alias/../bin:{install}")

    rows = sandbox_paths._tool_rows(policy.Grants(tools=((fixed, fixed), (install, install))))

    assert rows == [
        sandbox_paths.Row("ro", fixed, "sandbox.tool_paths", "tool"),
        sandbox_paths.Row("ro", install, "sandbox.tool_paths; on the jail's PATH", "tool"),
    ]
    check_render.rows(rows[1:])
    assert capsys.readouterr().out.strip() == (
        f"ro  tool     {install}  (sandbox.tool_paths; on the jail's PATH)"
    )


def test_a_tool_folder_below_a_system_root_has_a_row_without_a_mode() -> None:
    """The launcher binds nothing below `/usr`: the system rows say what commands see there."""
    folder = pathlib.Path("/usr/local/bin")
    rows = sandbox_paths._tool_rows(policy.Grants(tools=((folder, folder),)))
    assert [(row.mode, row.path, row.tag) for row in rows] == [("", folder, "tool")]


def test_a_default_tool_entry_left_out_for_a_link_has_a_row(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The folder a link of the user's stands for is named where an operator looks for it."""
    monkeypatch.setenv("HOME", "/home/you")
    link, leads_to = pathlib.Path("/home/you/.local/bin"), pathlib.Path("/home/you/dotfiles/bin")
    left_out = policy.StoppedGrant("sandbox.tool_paths", "~/.local/bin", link, leads_to, leads_to)

    check_render.rows(sandbox_paths._tool_rows(policy.Grants(skipped=(left_out,))))

    assert capsys.readouterr().out == (
        "    --  tool     /home/you/.local/bin  (sandbox.tool_paths: not granted, it goes through"
        " a link you can change, to /home/you/dotfiles/bin)\n"
    )


@pytest.mark.parametrize("shown", [False, True])
@pytest.mark.parametrize("key", ["extra_read_paths", "tool_paths"])
def test_a_grant_behind_a_link_inside_another_shows_the_access_of_its_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    key: str,
    shown: bool,
) -> None:
    """`full` mounts nothing at such a name, and the row read `ro` with `bound from`."""
    _force_profile(monkeypatch, "full")
    outer, target = tmp_path / "a", tmp_path / "b" / "bin"
    outer.mkdir()
    target.mkdir(parents=True)
    (outer / "link").symlink_to(target.parent, target_is_directory=True)
    link_env.system_links(monkeypatch, outer / "link")
    folder = outer / "link" / "bin"
    reads = [outer, target.parent] if shown else [outer]
    if key == "tool_paths":
        tool_env.tool_folders(monkeypatch, folder)
    else:
        reads.append(folder)
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_read_paths=tuple(map(str, reads)))
    )

    check_sandbox.check_sandbox_section(cfg)

    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {folder} " in line]
    mode = "ro" if shown else "--"
    assert rows == [
        f"    {mode}  tool     {folder}  (sandbox.tool_paths)"
        if key == "tool_paths"
        else f"    {mode}           {folder}  (sandbox.extra_read_paths, leads to {target})"
    ]


@pytest.mark.usefixtures("probed_jail")
@pytest.mark.parametrize("isolation", ["full", "partial"])
@pytest.mark.parametrize("key", ["extra_read_paths", "tool_paths"])
def test_an_entry_in_a_system_folder_that_leads_out_has_the_row_of_its_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    isolation: str,
) -> None:
    """The row named the entry's own path, `ro`, where the jail had no mount."""
    _force_profile(monkeypatch, isolation)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    usr, target = tmp_path / "usr", tmp_path / "var" / "bin"
    usr.mkdir()
    target.mkdir(parents=True)
    (usr / "local").symlink_to("../var", target_is_directory=True)
    link_env.system_links(monkeypatch, usr / "local")
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (usr,))
    entry = usr / "local" / "bin"
    cfg = config_model.Config.model_validate({"sandbox": {"tool_paths": [], key: [str(entry)]}})

    check_sandbox.check_sandbox_section(cfg)

    rows = _commands_block(capsys.readouterr().out)
    assert [line for line in rows if f" {entry} " in line or f" {target} " in line] == [
        f"    ro  tool     {target}  (sandbox.tool_paths; configured as {entry})"
        if key == "tool_paths"
        else f"    ro           {target}  (sandbox.extra_read_paths, configured as {entry})"
    ]


@pytest.mark.usefixtures("probed_jail")
@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_linked_write_grant_that_holds_the_workspace_has_the_row_of_its_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """The row named the link, where a `full` jail has no mount of that grant."""
    _force_profile(monkeypatch, isolation)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    disk, alias = tmp_path / "disk", tmp_path / "alias"
    (disk / "repo" / ".git").mkdir(parents=True)
    alias.symlink_to(disk, target_is_directory=True)
    link_env.system_links(monkeypatch, alias)
    monkeypatch.chdir(disk / "repo")
    cfg = config_model.Config.model_validate(
        {"sandbox": {"tool_paths": [], "extra_write_paths": [str(alias)]}}
    )

    check_sandbox.check_sandbox_section(cfg)

    rows = _commands_block(capsys.readouterr().out)
    assert [line for line in rows if f" {alias} " in line or f" {disk} " in line] == [
        f"    rw           {disk}  (sandbox.extra_write_paths, configured as {alias})"
    ]


@pytest.mark.parametrize(
    ("target", "advice"),
    [
        ("/srv/tools/mytool", "add its folder to sandbox.tool_paths"),
        ("/dev/shm/x/mytool", "add its folder to sandbox.extra_read_paths"),
        ("/snap/bin/mytool", "snap programs do not start in a jail"),
        ("/home/you/mytool", "move the target into its own subdirectory"),
    ],
)
def test_a_link_that_leads_out_of_the_jail_has_a_row(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], target: str, advice: str
) -> None:
    """A hand-made link is listed with what to add; no row says to add $HOME."""
    monkeypatch.setenv("HOME", "/home/you")
    tool = tool_paths.HiddenTool(pathlib.Path("/home/you/.local/bin/mytool"), pathlib.Path(target))

    check_render.rows(sandbox_paths._hidden_tool_rows([tool]))

    assert capsys.readouterr().out == (
        "    --  tool     /home/you/.local/bin/mytool  (not readable in the jail: leads to"
        f" {target}; {advice})\n"
    )


def test_resource_annotations_follow_explicit_grants(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit resource grant does not keep the default unavailable annotation."""
    _force_profile(monkeypatch, "partial")
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_read_paths=("/proc", "/dev/shm"))
    )
    check_sandbox.check_sandbox_section(cfg)
    rows = _commands_block(capsys.readouterr().out)
    for path in ("/proc", "/dev/shm"):
        row = next(line for line in rows if f" {path}  " in line)
        assert row.startswith(f"    ro           {path}  ")
        assert "unavailable" not in row
        assert "sandbox.extra_read_paths" in row


def test_network_provenance_does_not_override_a_write_grant(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A path discovered for network support keeps its configured write access."""
    from agent6.tools import policy

    _force_profile(monkeypatch, "full")
    path = tmp_path / "resolver"
    path.touch()
    monkeypatch.setattr(policy, "host_network_reads", lambda: (path,))
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network="host", extra_write_paths=(str(path),))
    )
    check_sandbox.check_sandbox_section(cfg)
    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {path}  " in line]
    assert rows == [f"    rw  network  {path}  (sandbox.extra_write_paths)"]


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_hidden_symlink_row_uses_the_resolved_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """A hidden symlink's target is masked under full and remains writable under partial."""
    _force_profile(monkeypatch, isolation)
    private = tmp_path / "private"
    private.mkdir()
    link = tmp_path / "link"
    link.symlink_to(private, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "hide_paths": [str(link)]}}
    )

    check_sandbox.check_sandbox_section(cfg)

    rows = _commands_block(capsys.readouterr().out)
    masked = [line for line in rows if f" {private}  " in line or f" {link}  " in line]
    expected = (
        f"    --           {private}  (hidden)"
        if isolation == "full"
        else f"    rw           {private}  ! (not hidden: partial cannot mask this grant)"
    )
    assert masked == [expected]


def test_git_symlink_row_uses_the_protected_metadata_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Git symlink resolves to the same metadata path that the jail protects."""
    _force_profile(monkeypatch, "full")
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (tmp_path / ".git").symlink_to(metadata, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    assert (
        f"    ro           {metadata}  (sandbox.protect_git: configured auto, read-only under full)"
        in rows
    )


def test_annotations_wrap_without_overflow_or_shortening_paths(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An annotation whose first word cannot fit beside its path starts on the next line."""
    path = pathlib.Path("/" + "x" * 50)
    monkeypatch.setenv("COLUMNS", "70")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    note = "annotations retain every word and the complete path"
    check_render.rows([sandbox_paths.Row("ro", path, note)])
    lines = capsys.readouterr().out.splitlines()
    assert all(len(line) <= 70 for line in lines), lines
    assert lines[0] == f"    ro           {path}"
    assert all(line.startswith(" " * 14) for line in lines[1:])
    assert " ".join(line.strip() for line in lines[1:]) == f"({note})"


def test_check_sandbox_reports_a_jail_whose_proc_mount_was_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A /proc the jail cannot read fails its probe with what was seen, and the row says so."""
    _force_profile(monkeypatch, "full")
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 8)
    tool_env.tool_folders(monkeypatch, *_TOOL_FOLDERS)

    def run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        if "/proc/self/status" in " ".join(policy.argv):
            return kinds.CommandResult(
                argv=policy.argv,
                returncode=1,
                stdout="",
                stderr="cat: /proc/self/status: No such file or directory",
                duration_s=0.0,
            )
        quiet = policy.argv == ("/usr/bin/true",)
        return kinds.CommandResult(
            argv=policy.argv,
            returncode=2 if policy.argv[0].endswith("getent") else 0,
            stdout="",
            stderr="agent6-jail: mount /proc: EPERM;\n continuing" if quiet else "",
            duration_s=0.0,
        )

    monkeypatch.setattr(jail, "run_in_jail", run)
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    out = capsys.readouterr().out
    assert _row(checks, "sandbox").status == "FAIL", out
    assert "the launcher reported: agent6-jail: mount /proc: EPERM; continuing" in out
    assert "did not answer: cat /proc/self/status exited 1 (cat: /proc/self/status: No such" in out
    assert any("did not answer the probe here" in line for line in _commands_block(out)), out
