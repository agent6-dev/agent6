# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""List what the file tools, jailed commands and MCP servers can reach, then run the jail probes.

Grant tables list parents before children. PATH lists folders in search order.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Mapping
from typing import Literal

from agent6 import errors, evidence, host_path, kinds, path_safety
from agent6 import paths as agent6_paths
from agent6.app import confine, fork_worktrees, sandbox_paths
from agent6.app.machine import scriptcheck
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.context import memory, skills
from agent6.mcp import redaction
from agent6.sandbox import container, detect, jail, jail_launcher, jail_session, landlock, ripgrep
from agent6.tools import policy as tools_policy
from agent6.tools import skill_folders, skill_tools, target_policy
from agent6.ui import notify, spawn
from agent6.ui.cli import check_render, common, connect_oauth
from agent6.vcs.git import jailed, ref_read, upload_pack
from agent6.vcs.git import policy as git_policy
from agent6.vcs.gitoxide import helper as gitoxide_helper

_FILE_TOOLS = "read_file, apply_edit, apply_patch"


def _fork_git_grant(
    cfg: config_model.Config, ws: path_safety.Workspace, selected: kinds.IsolationLevel
) -> pathlib.Path | None:
    """Return the repository git dir a fork's worktree grants a jailed command, or None.

    Resolved through the execution's own policy builder, so the row matches the grant.

    Args:
        cfg: The config, passed to the policy builder.
        ws: The workspace, looked up among the worktrees the session manifests name.
        selected: The resolved isolation level.

    Returns:
        The git dir; None under `none`, outside a git repository, or when no session recorded
        one for this workspace.
    """
    if selected == "none":
        return None
    try:
        repo = ref_read.git_common_dir(ws.root).parent
    except errors.GitError:
        return None
    for worktree, sessions in fork_worktrees.worktree_owners(agent6_paths.state_dir(repo)).items():
        if worktree.resolve() != ws.root:
            continue
        git_dir = next((m.worktree_git_dir for _d, m in sessions if m.worktree_git_dir), None)
        if git_dir is not None:
            tools_policy.jail_policy(ws.root, cfg, selected, ("true",), worktree_git_dir=git_dir)
        return git_dir
    return None


def _mcp_lines(
    cfg: config_model.Config, root: pathlib.Path, selected: kinds.IsolationLevel
) -> None:
    """Print each MCP server's confinement and network."""
    if not cfg.mcp.enabled or not cfg.mcp.servers:
        cause = "[mcp].enabled = false" if not cfg.mcp.enabled else "no servers configured"
        check_render.line(f"  {common.sgr('mcp servers:', '1')} ", f"none run ({cause})")
        return
    check_render.line(
        f"  {common.sgr('mcp servers', '1')} ",
        f"({len(cfg.mcp.servers)} configured, approval per server):",
    )
    for name, srv in sorted(cfg.mcp.servers.items()):
        if not srv.enabled:
            check_render.line(f"    {name}: ", "disabled")
            continue
        sb = srv.sandbox
        if srv.url:
            where = f"http {redaction.display_url(srv.url)}"
            confinement = "network client only; no filesystem grant"
        elif selected == "none":
            where = "spawned UNCONFINED"
            confinement = "the whole filesystem and network (sandbox.isolation resolved to 'none')"
        elif (refusal := confine.mcp_network_refusal(name, srv, selected)) is not None:
            # A run refuses a network this level cannot give.
            check_render.line(f"    {name}: ", f"a run would refuse: {refusal}", warning=True)
            continue
        elif (policy := session_setup.mcp_server_policy(cfg, root, selected, srv)) is None:
            where = "spawned UNCONFINED"
            confinement = (
                "the whole filesystem and network, with your rights; a jailed command can change"
                " what it reads and runs in the workspace"
                f" (mcp.servers.{name}.sandbox.unconfined = true)"
            )
        else:
            where = "spawned in the jail"
            ro = len(sb.extra_read_paths) if sb else 0
            rw = len(sb.extra_write_paths) if sb else 0
            confinement = f"paths ro+{ro} rw+{rw}, network {policy.network}"
        check_render.line(
            f"    {name}: {common.sgr(where, '1')}  ",
            f"approve={srv.approve}  {confinement}",
            warning=where == "spawned UNCONFINED",
        )


def _header(
    cfg: config_model.Config, env: detect.Environment, selected: kinds.IsolationLevel
) -> None:
    """Print the resolved isolation and why, then the command, network and memory settings.

    Args:
        cfg: The config.
        env: The detected host.
        selected: The resolved isolation level.
    """
    abi = str(env.landlock_abi) if env.sandbox_available else "n/a (no Linux sandbox)"
    net = target_policy.resolve_network(cfg, selected)
    sockets = ""
    if selected == "partial" or (selected == "full" and net == "host"):
        # Only the Landlock scope keeps a command off a host daemon's abstract unix socket
        # and, under `partial`, from signalling a process outside the jail.
        scoped = (
            "abstract unix sockets and signals"
            if selected == "partial"
            else "abstract unix sockets"
        )
        sockets = (
            f" ({scoped} scoped)"
            if env.landlock_abi >= 6
            else f" ({scoped} unscoped: the scope needs ABI 6)"
        )
    check_render.line(
        f"  isolation: {common.sgr(selected, '1')}  ",
        f"(sandbox.isolation = {cfg.sandbox.isolation};"
        f" userns {'yes' if env.userns_supported else 'no'}, Landlock ABI {abi}{sockets},"
        f" kernel {env.kernel.raw})",
    )
    if selected == "none" and jail_launcher.macos_supervisor() is not None:
        check_render.line("  ", f"{detect.MACOS_NO_SANDBOX}. {detect.MACOS_ACCESS}", warning=True)
        check_render.line("  ", target_policy.host_git_warning(), warning=True)
    else:
        if selected == "none":
            check_render.line("  ", session_setup.no_jail_cause(cfg, env), warning=True)
        reason = detect.degrade_reason(env)
        if cfg.sandbox.isolation == "auto" and reason is not None:
            check_render.line("  ", f"'full' is unavailable because {reason}", warning=True)
    gate = {
        "allow": "auto-approved",
        "ask": "prompted per call",
        "deny": "withheld from the model",
    }[target_policy.resolve_run_commands(cfg, selected)]
    check_render.line(
        f"  commands:  {common.sgr(gate, '1')} ",
        f"(sandbox.run_commands = {cfg.sandbox.run_commands})",
    )
    net_line = {
        "session": "the run's own network, no route off this machine",
        "listed": "the run's own network; its one way out is https to sandbox.hosts through"
        " agent6's proxy",
        "host": "this machine's network, unconfined",
        "none": "no network at all",
    }.get(net, net)
    if net == "session" and cfg.sandbox.hosts:
        net_line += "; commands do not reach sandbox.hosts (sandbox.network = 'listed' lets them)"
    check_render.line(
        f"  network:   {common.sgr(net, '1')} ",
        f"(sandbox.network = {cfg.sandbox.network}): {net_line}",
    )
    if selected == "partial":
        check_render.line(
            "  ",
            "partial confines file content only: commands share your processes, unix sockets"
            " and network (docs/security.md, Threat model)",
            warning=True,
        )
    elif selected == "full" and net == "host":
        check_render.line(
            "  ",
            "host network: commands reach 127.0.0.1 and the cloud metadata address 169.254.169.254",
            warning=True,
        )
    mem = cfg.sandbox.memory_limit_mib
    if jail_launcher.local_memory_refusal(mem):
        effective = "unsupported on macOS"
    else:
        effective = f"{mem}MiB per-process data-segment cap" if mem > 0 else "no cap"
    check_render.line(
        f"  memory:    {common.sgr(effective, '1')} ", f"(sandbox.memory_limit_mib = {mem})"
    )
    _git_exposure(target_policy.effective_controls(cfg, selected))
    host = (host_path.skipped_warning(), host_path.install_warning(pathlib.Path.cwd()))
    for warning in filter(None, host):
        check_render.line("  ", warning, warning=True)


def _git_policy(cfg: config_model.Config, git: str) -> kinds.JailPolicy:
    """Return the policy agent6's own git gets in this checkout, to run `git --version` under.

    It is `git_jail.for_checkout`'s, less the two folders that one makes under agent6's state.

    Args:
        cfg: The config.
        git: The git to run.

    Returns:
        The policy.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The policy builder refused the checkout or a grant.
    """
    checkout = agent6_paths.checkout_root(pathlib.Path.cwd())
    commands = tools_policy.jail_policy(
        checkout,
        cfg,
        tools_policy.workspace_isolation(checkout, cfg),
        (git, "--version"),
        network="none",
        timeout_s=10.0,
    )
    return dataclasses.replace(commands, home_links=())


def _host_programs(cfg: config_model.Config, runtime: str | None = None) -> None:
    """Print the paths used to start programs, including the selected container prefix."""
    programs: list[tuple[str, str | pathlib.Path | None, str]] = [
        ("agent6-gitoxide", gitoxide_helper.helper_path(), 'git.backend = "gitoxide"')
        if cfg.git.backend == "gitoxide"
        else ("git", git_policy.git_path(), ""),
        ("agent6", spawn.agent6_path(), "child sessions"),
        ("ruff", scriptcheck.resolve_tool("ruff"), "machine script checks"),
        ("pyrefly", scriptcheck.resolve_tool("pyrefly"), "machine script checks"),
        ("rg", ripgrep.path(), "history search, read_session regex"),
        ("notify-send", notify.notify_send_path(), "desktop notifications"),
    ]
    native = jail_launcher.macos_supervisor()
    if native is None:
        programs.insert(1, ("agent6-jail", jail_launcher.locate_jail_binary(), "sandbox launcher"))
    elif cfg.sandbox.isolation != "container":
        programs.insert(1, ("agent6-launcher", native, "macOS command supervisor, no sandbox"))
    if runtime is not None:
        programs.append(
            (pathlib.Path(runtime).name, container.runtime_path(runtime), "container runtime")
        )
    if opener := connect_oauth.browser_opener():
        programs.append((*opener, "sign-in links"))
    if cfg.git.backend == "git" and (own := git_policy.git_path()) is not None:
        # Without a level there is no jail to look in, and the section says why.
        with contextlib.suppress(
            detect.IsolationUnavailableError, jail_launcher.JailUnavailableError
        ):
            sending = upload_pack.sending_git(_git_policy(cfg, own), own)
            if sending != own:
                programs.insert(1, ("git", sending, "imports, in the jail"))

    print()
    check_render.line(f"  {common.sgr('host programs:', '1')}")
    width = max(len(name) for name, _, _ in programs)
    for name, path, use in programs:
        prefix = f"    {name:<{width}}  {path or 'not found'}"
        check_render.line(prefix + ("  " if use else ""), f"({use})" if use else "", hang=width + 6)
    print()


def _probe(
    cfg: config_model.Config, isolation: kinds.IsolationLevel, env: detect.Environment
) -> list[kinds.SandboxReport]:
    """Run the jail's live probes under the selected isolation.

    Args:
        cfg: The config, whose network the network probe's detail names.
        isolation: The resolved isolation level; only `full` probes /proc and the network.
        env: The detected host, unused.

    Returns:
        One report per probe.
    """
    reports: list[kinds.SandboxReport] = []
    try:
        abi = landlock.landlock_abi()
        reports.append(
            kinds.SandboxReport(
                name="landlock_abi", status="PASS" if abi > 0 else "FAIL", detail=f"ABI {abi}"
            )
        )
    except landlock.LandlockError as exc:
        reports.append(kinds.SandboxReport(name="landlock_abi", status="FAIL", detail=str(exc)))

    def _jail(*argv: str) -> kinds.CommandResult:
        """Return the result of argv in the selected jail with no network."""
        return jail.run_in_jail(
            kinds.JailPolicy(
                cwd=pathlib.Path.cwd(),
                argv=argv,
                isolation=isolation,
                network="none",
                timeout_s=10.0,
            )
        )

    try:
        res = _jail("/usr/bin/true")
        reports.append(
            kinds.SandboxReport(
                name="jail_true",
                status="PASS" if res.ok else "FAIL",
                detail=f"/usr/bin/true exited {res.returncode}",
            )
        )
        # A quiet command's stderr is the launcher's own: what it could not set up (a refused
        # /proc mount, a hostname it could not set), the same words a run prints as degraded.
        notes = " ".join(res.stderr.split())
        reports.append(
            kinds.SandboxReport(
                name="jail_setup",
                status="WARN" if notes else "PASS",
                detail=f"the launcher reported: {notes}"
                if notes
                else "the launcher set up quietly",
            )
        )
    except jail_launcher.JailUnavailableError as exc:
        reports.append(kinds.SandboxReport(name="jail_true", status="FAIL", detail=str(exc)))

    # Only `full` gives commands a /proc; `partial` grants none.
    if isolation == "full":
        try:
            res = _jail("/bin/sh", "-c", "cat /proc/self/status >/dev/null")
            seen = " ".join(res.stderr.split())
            reports.append(
                kinds.SandboxReport(
                    name="jail_proc",
                    status="PASS" if res.ok else "FAIL",
                    detail=(
                        "the jail's /proc answers (cat /proc/self/status)"
                        if res.ok
                        else f"the jail's /proc did not answer: cat /proc/self/status exited"
                        f" {res.returncode}" + (f" ({seen})" if seen else "") + "; ps and every"
                        " tool reading /proc fail the same way in the run's commands"
                    ),
                )
            )
        except jail_launcher.JailUnavailableError as exc:
            reports.append(kinds.SandboxReport(name="jail_proc", status="FAIL", detail=str(exc)))
    else:
        reports.append(
            kinds.SandboxReport(
                name="jail_proc",
                status="SKIP",
                detail=f"{isolation} grants no /proc; only full gives commands one",
            )
        )

    reports.append(_git_report(cfg))

    # Only `full` has a network namespace to probe; `partial` shares this process's network.
    if isolation == "full":
        try:
            res = _jail("/usr/bin/getent", "hosts", "example.com")
            ok = res.returncode != 0
            # The probe's jail has no network whatever the config says.
            net = target_policy.resolve_network(cfg, isolation)
            gives = (
                "the host's network (sandbox.network)"
                if net == "host"
                else "their own network, whose one way out is agent6's proxy"
                if net == "listed"
                else "their own network, with no route off this machine"
            )
            reports.append(
                kinds.SandboxReport(
                    name="jail_blocks_network",
                    status="PASS" if ok else "FAIL",
                    detail=(
                        f"a DNS lookup failed (exit {res.returncode}) in a probe jail with no"
                        " network: the jail can block it; this config gives the run's commands"
                        f" {gives}"
                        if ok
                        else "a DNS lookup succeeded in a probe jail with no network: the"
                        " network is reachable"
                    ),
                )
            )
        except jail_launcher.JailUnavailableError as exc:
            reports.append(
                kinds.SandboxReport(name="jail_blocks_network", status="FAIL", detail=str(exc))
            )
    else:
        reports.append(
            kinds.SandboxReport(
                name="jail_blocks_network",
                status="SKIP",
                detail=(
                    f"{isolation} has no network namespace; only full can probe network blocking"
                ),
            )
        )

    try:
        res = _jail("/bin/sh", "-c", "echo x > /etc/agent6-escape || true")
        # /etc is read-only at both levels, so the file must not appear on the host.
        ok = not pathlib.Path("/etc/agent6-escape").exists()
        reports.append(
            kinds.SandboxReport(
                name="jail_blocks_etc_write",
                status="PASS" if ok else "FAIL",
                detail=(
                    "/etc/agent6-escape was not created"
                    if ok
                    else "/etc/agent6-escape was created on the host"
                ),
            )
        )
    except jail_launcher.JailUnavailableError as exc:
        reports.append(
            kinds.SandboxReport(name="jail_blocks_etc_write", status="FAIL", detail=str(exc))
        )
    return reports


def _git_report(cfg: config_model.Config) -> kinds.SandboxReport:
    """Run `git --version` in the jail agent6's own git gets in this checkout.

    Args:
        cfg: The config.

    Returns:
        The `jail_git` report: SKIP under a backend that starts no git.
    """

    def report(status: Literal["PASS", "FAIL", "SKIP"], detail: str) -> kinds.SandboxReport:
        return kinds.SandboxReport(name="jail_git", status=status, detail=detail)

    if cfg.git.backend != "git":
        return report("SKIP", f'agent6 starts no git under git.backend = "{cfg.git.backend}"')
    git = git_policy.git_path()
    if git is None:
        return report("FAIL", "git executable not found on PATH")
    try:
        policy = _git_policy(cfg, git)
        res = jail.run_in_jail(policy)
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
        return report("FAIL", str(exc))
    if res.ok:
        return report("PASS", f"{git} --version exited 0")
    said = " ".join(res.stderr.split()) or f"{git} --version exited {res.returncode}"
    return report("FAIL", jailed.refusal(policy.cwd, policy, git, said))


_PROBE_NAMES = (
    "landlock_abi",
    "jail_true",
    "jail_setup",
    "jail_proc",
    "jail_git",
    "jail_blocks_network",
    "jail_blocks_etc_write",
)


def _probe_checks(
    cfg: config_model.Config,
    env: detect.Environment,
    selected: kinds.IsolationLevel,
    reports: list[kinds.SandboxReport],
) -> list[kinds.DoctorCheck]:
    """Print the probe lines and return the one summary row they fold into.

    No jail means nothing to probe: an operator's `none` is a WARN naming the setting, a
    host that cannot sandbox is a FAIL.

    Args:
        cfg: The config.
        env: The detected host.
        selected: The resolved isolation level.
        reports: The probes' results; empty under `none`.

    Returns:
        The `sandbox` row.
    """
    if selected == "none":
        cause = session_setup.no_jail_cause(cfg, env)
        explicit = detect.sandbox_disabled_by_env() or cfg.sandbox.isolation == "none"
        status = "WARN" if explicit else "FAIL"
        detail = f"no jail to probe: {cause}; commands run unconfined"
        for name in _PROBE_NAMES:
            reason = "none has no network namespace" if name == "jail_blocks_network" else cause
            check_render.result("SKIP", name, reason)
        check_render.result(status, "jail", detail)
        return [kinds.DoctorCheck(name="sandbox", status=status, detail=detail)]
    for r in reports:
        check_render.result(r.status, r.name, r.detail)
    statuses = {r.status for r in reports}
    status = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    detail = {
        "PASS": "all jail probes passed",
        "WARN": "the jail runs degraded",
        "FAIL": "a jail probe failed",
    }[status]
    return [kinds.DoctorCheck(name="sandbox", status=status, detail=detail)]


def _git_exposure(controls: tuple[kinds.EffectiveControl, ...]) -> None:
    """Print the `.git` sentence where a run here grants the write, or one already did.

    Args:
        controls: The effective controls a run here gets.
    """
    checkout = agent6_paths.checkout_root(pathlib.Path.cwd())
    if evidence.git_writable(controls) or agent6_paths.git_exposure_record(checkout).exists():
        check_render.line("  ", evidence.GIT_WRITABLE, warning=True)


def _folder_rows(
    cfg: config_model.Config,
    regions: Mapping[pathlib.Path, tuple[str, str]],
    resolved_skills: skills.ResolvedSkills | None = None,
) -> list[kinds.DoctorCheck]:
    """Print the warning a run starts with for each skills or machines folder commands write.

    Args:
        cfg: The config.
        regions: What the commands write.
        resolved_skills: Skills discovered for the command grants, if any.

    Returns:
        A `sandbox.skills` or `sandbox.machines` row per warning.
    """
    out: list[kinds.DoctorCheck] = []
    for noun, warning in skill_folders.write_warnings(cfg, regions, resolved_skills):
        check_render.line("  ", warning, warning=True)
        out.append(kinds.DoctorCheck(name=f"sandbox.{noun}", status="WARN", detail=warning))
    return out


def _secrets_line(kept: str) -> None:
    """Print the secrets file's path and how agent6 keeps it, or that there is no such file."""
    path = agent6_paths.secrets_path()
    said = kept if path.is_file() else "not present"
    check_render.line(f"  {common.sgr('secrets:', '1')} {path}  ", f"({said})")


def _container_section(cfg: config_model.Config) -> list[kinds.DoctorCheck]:
    """Print the container a run would select, inspected and never started or stopped.

    Args:
        cfg: The config, with `sandbox.isolation = "container"`.

    Returns:
        The section's summary rows.
    """
    check_render.line(
        f"  isolation: {common.sgr('container', '1')}  ",
        "(sandbox.isolation = container; commands run inside the selected container, which the"
        " runtime bounds; agent6 adds no confinement there)",
    )
    _git_exposure(target_policy.container_controls(cfg))
    out: list[kinds.DoctorCheck] = []
    root = pathlib.Path.cwd()
    grants = tools_policy.resolve_grants(cfg, root)
    ws = tools_policy.workspace_for(
        cfg, root, memory_dir=memory.memory_dir(agent6_paths.state_dir(root)), grants=grants
    )
    writable: tuple[str, ...] | None = None
    try:
        report = session_runtime.describe_container(cfg, root)
    except jail_launcher.JailUnavailableError as exc:
        runtime = None if cfg.container.runtime == "auto" else cfg.container.runtime[0]
        check_render.result("FAIL", "container.discovery", str(exc))
        out.append(kinds.DoctorCheck(name="container.discovery", status="FAIL", detail=str(exc)))
    else:
        runtime = report.program
        writable = report.writable
        check_render.result("PASS", "container.discovery", report.detail)
        out.append(
            kinds.DoctorCheck(name="container.discovery", status="PASS", detail=report.detail)
        )
        for line in report.skipped:
            check_render.result("WARN", "container.runtime", line)
            out.append(kinds.DoctorCheck(name="container.runtime", status="WARN", detail=line))
        for line in report.exposures:
            check_render.line("  ", f"the container exposes a {line}", warning=True)
            out.append(kinds.DoctorCheck(name="container.exposure", status="WARN", detail=line))
    refusal = confine.startup_refusal(cfg, "none", root)
    if refusal is not None:
        check_render.result("FAIL", "a run would refuse", refusal)
        out.append(kinds.DoctorCheck(name="sandbox.refusal", status="FAIL", detail=refusal))
    else:
        detail = "every explicit setting works inside a container"
        out.append(kinds.DoctorCheck(name="sandbox.refusal", status="PASS", detail=detail))
    out += _folder_rows(cfg, skill_folders.container_regions(ws.root, writable))
    _host_programs(cfg, runtime)
    check_render.line(f"  {common.sgr('effective controls', '1')} ", "(as a run resolves them):")
    for control in target_policy.container_controls(cfg):
        reason = f"; {control.reason}" if control.reason else ""
        check_render.line(
            "  ", f"{control.leaf}: {control.behaviour} ({control.owner}, {control.probe}){reason}"
        )
    print()
    check_render.line(
        f"  {common.sgr('in-process file tools', '1')} ", f"({_FILE_TOOLS}; no approval):"
    )
    check_render.line("  ", "Filesystem enforcement: in-process path refusal, on the host.")
    check_render.rows(sandbox_paths.file_tool_rows(ws, grants))
    print()
    _secrets_line("0600, never passed into a child's environment, never copied into the container")
    print()
    return out


def _local_refusal(
    cfg: config_model.Config, selected: kinds.IsolationLevel, root: pathlib.Path
) -> str | None:
    """Return the startup refusal, testing the Mac handshake without running a command."""
    refusal = confine.startup_refusal(cfg, selected, root)
    if refusal is not None or selected != "none" or jail_launcher.macos_supervisor() is None:
        return refusal
    policy = kinds.JailPolicy(cwd=root, argv=(), isolation="none", network="host")
    try:
        return jail_session.JailSession.open(policy).close() or None
    except jail_launcher.JailUnavailableError as exc:
        return str(exc)


def _command_lines(
    cfg: config_model.Config,
    ws: path_safety.Workspace,
    grants: tools_policy.Grants,
    selected: kinds.IsolationLevel,
    abi: int,
    *,
    proc_ok: bool,
    resolved_skills: skills.ResolvedSkills | None,
) -> None:
    """Print the local command grants followed by the PATH they cover."""
    check_render.line(
        f"  {common.sgr('unconfined commands' if selected == 'none' else 'jailed commands', '1')} ",
        "(run_command, the verify gate, the metric command):",
    )
    enforcement = {
        "full": "mount namespace and read-only binds"
        + (", plus Landlock" if abi > 0 else "; Landlock unavailable"),
        "partial": "Landlock; no mount namespace",
        "none": "none; commands run unconfined",
    }[selected]
    check_render.line("  ", f"Filesystem enforcement: {enforcement}.")
    git_grant = _fork_git_grant(cfg, ws, selected)
    lookup = sandbox_paths.program_lookup(
        cfg, ws.root, grants, selected, git_grant=git_grant, resolved_skills=resolved_skills
    )
    if selected == "none":
        check_render.rows(sandbox_paths.unconfined_rows(cfg, ws.root))
    else:
        check_render.rows(
            sandbox_paths.command_rows(
                cfg,
                ws,
                grants,
                selected,
                git_grant,
                abi,
                proc_ok=proc_ok,
                resolved_skills=resolved_skills,
                hidden_tools=lookup.hidden_tools(),
            )
        )
    print()
    check_render.line(f"  {common.sgr('PATH', '1')} ", "(searched in order):")
    check_render.rows([*lookup.folders])
    print()


def check_sandbox_section(cfg: config_model.Config) -> list[kinds.DoctorCheck]:
    """Print what the file tools, jailed commands and MCP servers can reach, then probe the jail.

    A refusal a run would give is a FAIL row, and a grant of the home directory is a WARN row.

    Args:
        cfg: The config.

    Returns:
        The section's summary rows.
    """
    try:
        env = detect.probed_environment()
        selected = detect.resolve_isolation(cfg.sandbox.isolation, env)
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
        check_render.result("FAIL", "isolation selection", str(exc))
        _host_programs(cfg)
        return [kinds.DoctorCheck(name="sandbox.isolation", status="FAIL", detail=str(exc))]
    if cfg.sandbox.isolation == "container":
        return _container_section(cfg)
    _header(cfg, env, selected)
    out = [
        kinds.DoctorCheck(name="sandbox.isolation", status="PASS", detail=f"selected '{selected}'")
    ]
    # Probed before the rows, so the /proc row says what the jail here gets, not the policy.
    reports = _probe(cfg, selected, env) if selected != "none" else []
    proc_ok = all(r.status != "FAIL" for r in reports if r.name == "jail_proc")
    root = pathlib.Path.cwd()
    grants = tools_policy.resolve_grants(cfg, root)
    ws = tools_policy.workspace_for(
        cfg, root, memory_dir=memory.memory_dir(agent6_paths.state_dir(root)), grants=grants
    )
    # The same ladder every run applies: an explicit knob this host cannot honour refuses.
    if (refusal := _local_refusal(cfg, selected, ws.root)) is not None:
        detail = f"a run would refuse: {refusal}"
        check_render.result("FAIL", "a run would refuse", refusal)
        out.append(kinds.DoctorCheck(name="sandbox.refusal", status="FAIL", detail=detail))
    else:
        out.append(
            kinds.DoctorCheck(
                name="sandbox.refusal",
                status="PASS",
                detail=f"every explicit setting works on '{selected}'",
            )
        )
    for warning in confine.home_grant_warnings(cfg):
        check_render.line("  ", warning, warning=True)
        out.append(kinds.DoctorCheck(name="sandbox.grants", status="WARN", detail=warning))
    writes = tools_policy.write_grants(cfg, ws.root, grants)
    resolved_skills = None if selected == "none" else skill_tools.configured_skills(cfg)
    regions = skill_folders.jail_regions(ws.root, selected, writes)
    out += _folder_rows(cfg, regions, resolved_skills)
    _host_programs(cfg)
    check_render.line(
        f"  {common.sgr('in-process file tools', '1')} ", f"({_FILE_TOOLS}; no approval):"
    )
    check_render.line(
        "  ", "Filesystem enforcement: in-process path refusal, at every isolation level."
    )
    check_render.rows(sandbox_paths.file_tool_rows(ws, grants))
    print()
    try:
        _command_lines(
            cfg,
            ws,
            grants,
            selected,
            env.landlock_abi,
            proc_ok=proc_ok,
            resolved_skills=resolved_skills,
        )
        _mcp_lines(cfg, ws.root, selected)
    except jail_launcher.JailUnavailableError as exc:
        check_render.result("FAIL", "a run would refuse", str(exc))
        return [*out, kinds.DoctorCheck(name="sandbox.refusal", status="FAIL", detail=str(exc))]
    print()
    command_boundary = (
        "commands also run unconfined"
        if selected == "none"
        else "command files are confined; command egress is unbounded"
        if target_policy.resolve_network(cfg, selected) == "host"
        else "command files and egress are confined"
    )
    check_render.line(
        f"  {common.sgr('agent process:', '1')} ",
        f"its own egress is unbounded; {command_boundary}",
        warning=True,
    )
    _secrets_line("0600, never passed into a child's environment")
    print()
    return [*out, *_probe_checks(cfg, env, selected, reports)]
