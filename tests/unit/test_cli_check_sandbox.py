# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 check sandbox` reports the boundaries a run here gets, then probes that jail.

The jail is stubbed out, so these run on any host. On a host that can only run `partial` the
check passes rather than failing against a `full` jail the agent would never use.
"""

from __future__ import annotations

import collections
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
from agent6.app import sandbox_paths
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail, jail_launcher, landlock, tool_paths
from agent6.sessions import layout as sessions_layout
from agent6.sessions import shells as session_shells
from agent6.tools import background, policy
from agent6.ui.cli import check_cmds, check_render, check_sandbox
from agent6.vcs.git import upload_pack
from agent6.vcs.gitoxide import helper as gitoxide_helper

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
_MOUNTS = (
    tool_paths.ToolMount(pathlib.Path("/opt/tools/bin"), on_path=True),
    tool_paths.ToolMount(
        pathlib.Path("/opt/tools/lib/x"),
        links=(tool_paths.ToolLink(pathlib.Path("/opt/tools/bin/x")),),
    ),
)


def _fake_result(argv: tuple[str, ...], rc: int) -> kinds.CommandResult:
    return kinds.CommandResult(argv=argv, returncode=rc, stdout="", stderr="", duration_s=0.0)


@pytest.fixture
def stub_jail(monkeypatch: pytest.MonkeyPatch) -> list[kinds.JailPolicy]:
    """Stub landlock_abi, run_in_jail and the tool scan; record every policy the check builds."""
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
    monkeypatch.setattr(tool_paths, "operator_tool_mounts", lambda: _MOUNTS)
    return seen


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
def linked_install_roots(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Discover three sibling installs and one lone install through real tool links."""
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
    linked_install_roots: pathlib.Path,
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
    assert "    ro  tool     /opt/tools/bin  (on the jail's PATH)" in out
    assert (
        "    ro  tool     /opt/tools/lib/x  (/opt/tools/bin/x links into /opt/tools/lib/x)" in out
    )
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
            f"    --           {outside}  ! (sandbox.extra_read_paths adds it)",
            "    ro           /bin",
            f"    rw           {root}/tools",
            f"    rw           {root}",
            f"                 {root}/missing  (missing)",
            "    ro           /usr/bin  (added by agent6)",
        ]


def test_every_operator_tool_mount_is_a_row(
    monkeypatch: pytest.MonkeyPatch,
    stub_jail: list[kinds.JailPolicy],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report counted the links into home dirs; the bin dirs on PATH were named nowhere."""
    _force_profile(monkeypatch, "full")
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    assert "    ro  tool     /opt/tools/bin  (on the jail's PATH)" in rows
    assert (
        "    ro  tool     /opt/tools/lib/x  (/opt/tools/bin/x links into /opt/tools/lib/x)" in rows
    )


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_sibling_install_roots_each_have_a_row(
    monkeypatch: pytest.MonkeyPatch,
    linked_install_roots: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """Each sibling install root keeps its policy path and link provenance in its own row."""
    _force_profile(monkeypatch, isolation)
    base = linked_install_roots
    _, mounts_before = tool_paths.operator_tool_paths()

    check_sandbox.check_sandbox_section(config_model.Config())

    out = capsys.readouterr().out
    rows = [line for line in _commands_block(out) if f" {base}/venvs/" in line]
    in_host_tmp = base.resolve().is_relative_to(pathlib.Path("/tmp").resolve())
    mode = "rw" if isolation == "partial" and in_host_tmp else "ro"
    assert rows == [
        f"    {mode}  tool     {base}/venvs/bakabakabaka  "
        f"({base}/bin/baka links into {base}/venvs/bakabakabaka)",
        f"    {mode}  tool     {base}/venvs/pyxargs  "
        f"({base}/bin/pyxargs links into {base}/venvs/pyxargs, 1 more)",
        f"    {mode}  tool     {base}/venvs/uv  ({base}/bin/uv links into {base}/venvs/uv, 1 more)",
    ]
    files = out.split("  in-process file tools", 1)[1].split("\n\n", 1)[0]
    assert "install roots" not in files and "  tool  " not in files
    _, mounts_after = tool_paths.operator_tool_paths()
    assert mounts_after == mounts_before
    assert base / "venvs" not in mounts_after
    assert all(base / "venvs" / name in mounts_after for name in ("bakabakabaka", "pyxargs", "uv"))


def test_lone_install_root_stays_separate(
    linked_install_roots: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A root without a sibling keeps its path and single-root link annotation."""
    base = linked_install_roots
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {base}/tools/" in line]
    assert rows == [
        f"    ro  tool     {base}/tools/agent6  ({base}/bin/agent6 links into {base}/tools/agent6)"
    ]


def test_path_directory_beside_install_roots_stays_separate(
    monkeypatch: pytest.MonkeyPatch,
    linked_install_roots: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A sibling PATH directory keeps its own policy row and link provenance."""
    base = linked_install_roots
    path_dir = base / "venvs" / "bin"
    path_dir.mkdir()
    target = path_dir / "real"
    target.touch()
    (base / "bin" / "path-tool").symlink_to(target)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (base / "bin", path_dir))

    check_sandbox.check_sandbox_section(config_model.Config())

    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {base}/venvs/" in line]
    assert len(rows) == 4
    assert (
        f"    ro  tool     {path_dir}  (on the jail's PATH; "
        f"{base}/bin/path-tool links into {path_dir}; "
        f"install root not widened: {base}/venvs holds a PATH directory)"
    ) in rows


def test_install_roots_keep_distinct_access_modes(
    linked_install_roots: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each install root shows its effective access in the command table."""
    base = linked_install_roots
    writable = base / "venvs" / "uv"
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_write_paths=(str(writable),))
    )

    check_sandbox.check_sandbox_section(cfg)

    out = capsys.readouterr().out
    rows = [line for line in _commands_block(out) if f" {base}/venvs/" in line]
    assert rows == [
        f"    ro  tool     {base}/venvs/bakabakabaka  "
        f"({base}/bin/baka links into {base}/venvs/bakabakabaka)",
        f"    ro  tool     {base}/venvs/pyxargs  "
        f"({base}/bin/pyxargs links into {base}/venvs/pyxargs, 1 more)",
        f"    rw  tool     {writable}  "
        f"({base}/bin/uv links into {writable}, 1 more; sandbox.extra_write_paths)",
    ]
    files = out.split("  in-process file tools", 1)[1].split("\n\n", 1)[0]
    assert f"    rw           {writable}  (sandbox.extra_write_paths)" in files


def test_link_target_directories_beside_install_roots_stay_separate(
    linked_install_roots: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Links into ordinary directories do not make those directories install roots."""
    base = linked_install_roots
    for name in ("lib", "libexec"):
        directory = base / "venvs" / name
        directory.mkdir()
        target = directory / "real"
        target.touch()
        (base / "bin" / name).symlink_to(target)

    check_sandbox.check_sandbox_section(config_model.Config())

    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {base}/venvs/" in line]
    assert len(rows) == 5
    for name in ("lib", "libexec"):
        assert (
            f"    ro  tool     {base}/venvs/{name}  "
            f"({base}/bin/{name} links into {base}/venvs/{name})"
        ) in rows


def test_install_roots_keep_other_provenance(
    linked_install_roots: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An install root retains its configured grant beside its discovery annotation."""
    base = linked_install_roots
    root = base / "venvs" / "pyxargs"
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(root),)))

    check_sandbox.check_sandbox_section(cfg)

    rows = [line for line in _commands_block(capsys.readouterr().out) if f" {base}/venvs/" in line]
    assert len(rows) == 3
    assert (
        f"    ro  tool     {root}  "
        f"({base}/bin/pyxargs links into {root}, 1 more; sandbox.extra_read_paths)"
    ) in rows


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
    assert "on the jail's PATH" in tool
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
    linked_install_roots: pathlib.Path,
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
    in_host_tmp = linked_install_roots.resolve().is_relative_to(pathlib.Path("/tmp").resolve())
    mode = "rw" if in_host_tmp else "ro"
    assert (
        f"    {mode}  tool     {linked_install_roots}/venvs/uv  "
        f"({linked_install_roots}/bin/uv links into {linked_install_roots}/venvs/uv, 1 more)"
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


def test_tool_discovery_retains_links_beside_path_reason(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A containing directory keeps link provenance and counts even when it is also on PATH."""
    _force_profile(monkeypatch, "full")
    bins, runtime = tmp_path / "bins", tmp_path / "data" / "uv" / "python"
    bins.mkdir()
    runtime.mkdir(parents=True)
    for target in (bins / "real", runtime / "python"):
        target.touch()
    for name in ("a", "b"):
        (bins / name).symlink_to(bins / "real")
    (bins / "python").symlink_to(runtime / "python")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))
    monkeypatch.setattr(landlock, "landlock_abi", lambda: 5)

    def run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return _fake_result(policy.argv, 2 if policy.argv[0].endswith("getent") else 0)

    monkeypatch.setattr(jail, "run_in_jail", run)
    check_sandbox.check_sandbox_section(config_model.Config())
    rows = _commands_block(capsys.readouterr().out)
    bin_row = next(line for line in rows if f" {bins}  " in line)
    assert "on the jail's PATH" in bin_row
    assert f"{bins}/a links into {bins}, 1 more" in bin_row
    runtime_row = next(line for line in rows if f" {runtime}  " in line)
    assert "uv-managed interpreters" not in runtime_row
    assert f"{bins}/python links into {runtime}" in runtime_row


def test_tool_path_note_tracks_search_entries_not_the_scan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spelling with `..` can suppress a fixed folder but search elsewhere through a link."""
    scanned = tmp_path / "bin"
    scanned.mkdir()
    install = tmp_path / "install"
    (install / "sub").mkdir(parents=True)
    (install / "bin").mkdir()
    (install / "tool").touch()
    (scanned / "tool").symlink_to(install / "tool")
    (tmp_path / "alias").symlink_to(install / "sub")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (scanned,))
    monkeypatch.setenv("PATH", f"{tmp_path}/alias/../bin:{install}")

    rows = {row.path: row.note for row in sandbox_paths._tool_rows()}
    assert rows[scanned] == ""
    assert rows[install] == f"on the jail's PATH; {scanned}/tool links into {install}"


def test_regular_path_tools_have_no_install_root_row(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A regular PATH tool has no link annotation or row exposing sibling credentials."""
    root = tmp_path / "x"
    bins = root / "bin"
    bins.mkdir(parents=True)
    (bins / "tool").touch()
    (root / "credentials.toml").touch()
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    rows = sandbox_paths._tool_rows()

    assert rows == [sandbox_paths.Row("ro", bins, "on the jail's PATH", "tool")]
    check_render.rows(rows)
    assert capsys.readouterr().out.strip() == f"ro  tool     {bins}  (on the jail's PATH)"


@pytest.mark.parametrize("path_subdir", [".", "bin", "other/bin"])
def test_linked_tool_keeps_bin_when_the_install_root_holds_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path_subdir: str,
) -> None:
    """A PATH directory at or under the install root prevents widening and names the reason."""
    bins = tmp_path / "pathdir"
    bins.mkdir()
    root = tmp_path / "y"
    target = root / "bin" / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    link = bins / "py"
    link.symlink_to(target)
    path_dir = root / path_subdir
    path_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins, path_dir))

    rows = sandbox_paths._tool_rows()

    assert {r.path for r in rows} == {bins, path_dir, target.parent}
    bin_row = next(r for r in rows if r.path == target.parent)
    note = "on the jail's PATH; " if path_subdir == "bin" else ""
    note += (
        f"{link} links into {target.parent}; "
        f"install root not widened: {root} holds a PATH directory"
    )
    assert bin_row == sandbox_paths.Row("ro", target.parent, note, "tool")
    check_render.rows([bin_row])
    assert capsys.readouterr().out.strip() == f"ro  tool     {target.parent}  ({note})"


@pytest.mark.parametrize("plain_first", [False, True])
def test_linked_tool_row_names_the_directory_link(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plain_first: bool,
) -> None:
    """Name the directory link whose parent keeps a shim's target visible."""
    bins = tmp_path / "pathdir"
    bins.mkdir()
    pythons = tmp_path / "data" / "python"
    root = pythons / "cpython-3.12.13-linux"
    target = root / "bin" / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    directory = pythons / "cpython-3.12-linux"
    directory.symlink_to(root.name, target_is_directory=True)
    shim = bins / "py"
    shim.symlink_to(directory / "bin" / "py")
    if plain_first:
        plain = pythons / "bin" / "py"
        plain.parent.mkdir()
        plain.touch()
        (bins / "a").symlink_to(plain)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    rows = sandbox_paths._tool_rows()

    assert {r.path for r in rows} == {bins, pythons}
    row = next(r for r in rows if r.path == pythons)
    note = f"{shim} links into {pythons} through {directory}"
    if plain_first:
        note += ", 1 more"
    assert row == sandbox_paths.Row("ro", pythons, note, "tool")
    check_render.rows([row])
    assert capsys.readouterr().out.strip() == f"ro  tool     {pythons}  ({note})"


@pytest.mark.parametrize("parent_kind", ["ancestor", "home", "path", "private", "private-parent"])
def test_linked_tool_keeps_resolved_root_when_link_parent_is_unsafe(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    parent_kind: str,
) -> None:
    """Refuse an unsafe directory-link parent and report the resolved-root fallback."""
    home = tmp_path / "home"
    bins = home / ".local" / "bin"
    bins.mkdir(parents=True)
    root = tmp_path / "data" / "python" / "cpython-3.12.13-linux"
    target = root / "bin" / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    private_parent = tmp_path / "private-holder"
    private = private_parent / "agent6"
    private.mkdir(parents=True)
    parent = {
        "ancestor": tmp_path,
        "home": home,
        "path": root.parent,
        "private": private,
        "private-parent": private_parent,
    }[parent_kind]
    directory = parent / "cpython-3.12-linux"
    directory.symlink_to(root, target_is_directory=True)
    shim = bins / "py"
    shim.symlink_to(directory / "bin" / "py")
    path_dirs = [bins]
    if parent_kind == "path":
        path_dir = parent / "other" / "bin"
        path_dir.mkdir(parents=True)
        path_dirs.append(path_dir)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(private_parent))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: tuple(path_dirs))

    _, mounts = tool_paths.operator_tool_paths()

    assert mounts == tuple(sorted((*path_dirs, root)))
    rows = [r for r in sandbox_paths._tool_rows() if r.path == root]
    refusal = f"{parent} holds a PATH directory" if parent_kind == "path" else str(parent)
    note = f"{shim} links into {root}; install root not widened: {refusal}"
    assert rows == [sandbox_paths.Row("ro", root, note, "tool")]
    check_render.rows(rows)
    assert capsys.readouterr().out.strip() == f"ro  tool     {root}  ({note})"


@pytest.mark.parametrize("target_dir", ["bin", "libexec"])
def test_linked_tools_grant_the_install_root_only_for_bin_targets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target_dir: str,
) -> None:
    """Linked bin tools grant their install root; other targets grant only their directory."""
    home = tmp_path / "home"
    bins = home / ".local" / "bin"
    bins.mkdir(parents=True)
    root = tmp_path / "package"
    target = root / target_dir / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    for name in ("py", "python3"):
        (bins / name).symlink_to(target)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))
    grant = root if target_dir == "bin" else root / "libexec"

    _, mounts = tool_paths.operator_tool_paths()
    assert mounts == tuple(sorted((bins, grant)))
    rows = [r for r in sandbox_paths._tool_rows() if r.path == grant]
    assert rows == [sandbox_paths.Row("ro", grant, f"{bins}/py links into {grant}, 1 more", "tool")]
    check_render.rows(rows)
    assert capsys.readouterr().out.strip() == (
        f"ro  tool     {grant}  ({bins}/py links into {grant}, 1 more)"
    )


@pytest.mark.parametrize(
    "root_kind", ["ancestor", "filesystem", "home", "home-link", "private", "private-link"]
)
def test_linked_tool_keeps_bin_when_the_install_root_is_unsafe(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    root_kind: str,
) -> None:
    """A blocked install root keeps the bin grant and names the refusal in its annotation."""
    home = tmp_path / "home"
    bins = home / ".local" / "bin"
    bins.mkdir(parents=True)
    root = {
        "ancestor": tmp_path,
        "filesystem": pathlib.Path("/"),
        "home": home,
        "home-link": home,
        "private": tmp_path / "private-holder",
        "private-link": tmp_path / "private-holder",
    }[root_kind]
    target = root / "bin" / "sh"
    if root_kind != "filesystem":
        target.parent.mkdir(parents=True)
        target.touch()
    if root_kind.startswith("private"):
        config = root / "config"
        config.mkdir()
        if root_kind == "private-link":
            alias = tmp_path / "config-link"
            alias.symlink_to(config, target_is_directory=True)
            config = alias
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    link = bins / "sh"
    link.symlink_to(target)
    if root_kind == "filesystem":
        # Model an unmerged /bin on hosts where /bin resolves to /usr/bin.
        resolve = pathlib.Path.resolve

        def unmerged(path: pathlib.Path, strict: bool = False) -> pathlib.Path:
            return target if path == link else resolve(path, strict=strict)

        monkeypatch.setattr(pathlib.Path, "resolve", unmerged)
    if root_kind == "home-link":
        alias = tmp_path / "home-link"
        alias.symlink_to(home, target_is_directory=True)
        home = alias
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    _, mounts = tool_paths.operator_tool_paths()
    assert root not in mounts
    if root_kind != "filesystem":
        assert target.parent in mounts
    rows = [r for r in sandbox_paths._tool_rows() if r.path == target.parent]
    note = "on the jail's PATH; " if root_kind == "filesystem" else ""
    assert rows == [
        sandbox_paths.Row(
            # /bin is a system root: its own row, not a mount of the launcher, opens it.
            "" if root_kind == "filesystem" else "ro",
            target.parent,
            f"{note}{link} links into {target.parent}; install root not widened: {root}",
            "tool",
        )
    ]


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
    monkeypatch.setattr(tool_paths, "operator_tool_mounts", lambda: _MOUNTS)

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
