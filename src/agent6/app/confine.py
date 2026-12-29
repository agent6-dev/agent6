# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Warn about, or refuse, what an isolation level does not confine.

The agent process itself is never confined: every boundary is the jail's, and the levels
differ only in which jail features the launcher enables (docs/security.md owns the model).
A half-measure reads as a guarantee it cannot keep, so these checks warn or refuse instead.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import stat
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

from agent6 import errors, host_path, kinds, pack, paths
from agent6.app import reporter as app_reporter
from agent6.app import role_providers, sandbox_paths, worktree_setup, worktrees
from agent6.app.parallel import launch
from agent6.app.session import setup as session_setup
from agent6.config import mcp_secrets, sandbox_config, secret_store
from agent6.config import model as config_model
from agent6.context import skills
from agent6.machine import installed
from agent6.models import registry
from agent6.sandbox import detect, jail_launcher, tool_paths
from agent6.tools import policy as tools_policy
from agent6.tools import skill_folders, skill_tools, target_policy
from agent6.vcs.git import read as git_read
from agent6.viewmodel import config_view

# How a text names the source of the persistent HOME, a folder that no config key grants.
_JAIL_HOME = "the jail's HOME"


def persistent_home_warning(isolation: kinds.IsolationLevel, persistent: pathlib.Path) -> str:
    """Return the start-of-run warning for a persistent HOME at this level.

    Args:
        isolation: The resolved isolation level.
        persistent: The persistent HOME the commands get.

    Returns:
        The warning naming the cost at this level.
    """
    if isolation == "none":
        return (
            f"sandbox.home = 'cache' under sandbox.isolation = 'none': HOME ({persistent}) is a"
            " private directory by convention only; nothing confines the commands, so a write by"
            " path reaches your real home. Set sandbox.home = 'auto' for your own HOME there."
        )
    cause, fix = (
        ("sandbox.home = 'cache'", "Set sandbox.home = 'tmp' for a HOME that goes with the run.")
        if isolation == "full"
        else (
            "sandbox.isolation = 'partial' has no private /tmp",
            "Set sandbox.isolation = 'full' for a HOME that goes with the run.",
        )
    )
    return (
        f"{cause}: HOME ({persistent}) persists across runs and is executable, so a cache"
        " poisoned by one run, or a ~/.gitconfig alias, reaches the next jailed run (never your"
        f" own tools). {fix}"
    )


def _confinement_warning(
    isolation: kinds.IsolationLevel, env: detect.Environment, cfg: config_model.Config
) -> str | None:
    """Return the one warning about what the resolved level does not confine, if any."""
    if cfg.sandbox.isolation == "container":
        return (
            "commands run inside the selected container with no confinement from agent6: the"
            " runtime and the container's mounts bound them, and whatever the container"
            " mounts from this host is theirs. The file tools stay on the host under the"
            " configured grants. The timeout and sandbox.memory_limit_mib still apply inside."
        )
    if isolation == "none":
        cause = session_setup.no_jail_cause(cfg, env)
        if sys.platform == "darwin":
            if cfg.sandbox.isolation == "none" or detect.sandbox_disabled_by_env():
                cause = f"{cause}; {detect.MACOS_NO_SANDBOX}"
            access = (
                f"{detect.MACOS_ACCESS} The timeout still applies. There is no memory cap."
                " Use sandbox.isolation = 'container' to run commands in a Linux container."
            )
        else:
            access = (
                "Every command runs as a plain subprocess, as you and with your HOME, with no "
                "filesystem, network, or syscall confinement: the LLM's run_command, the verify "
                "command, and any spawned MCP server. The timeout and sandbox.memory_limit_mib "
                "still apply. Only the surrounding environment, a container for instance, bounds "
                "what a command can reach. Use sandbox.isolation = 'auto', 'full', or 'partial' "
                "for kernel-enforced isolation."
            )
        if cfg.git.control == "agent6":
            access += (
                " git.control = 'agent6' is not enforced without the sandbox; "
                "a commit the model makes goes on the checkout's branch."
            )
        return f"running UNSANDBOXED ({cause}). {access}"
    if isolation == "full" and env.landlock_abi < 1:
        return (
            "sandbox.isolation = 'full' runs without Landlock, because this kernel has none."
            " Namespaces, the read-only root filesystem and seccomp still confine commands."
            " Landlock needs Linux 5.13+ with the Landlock LSM enabled."
        )
    return None


def warn_sandbox_gaps(
    isolation: kinds.IsolationLevel,
    env: detect.Environment,
    cfg: config_model.Config,
    *,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    cloned: bool = False,
    resolved_skills: skills.ResolvedSkills | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> None:
    """Warn once per run about gaps in confinement and command access.

    Every warning here is a degrade: a default the host cannot honor, an explicit widening
    (root, a persistent HOME, an agent6 installed in the workspace), a configured grant the
    run leaves out, or a PATH entry agent6 or its commands cannot use. An explicit setting the
    host cannot honor refuses earlier and never reaches here. The warnings are once per run
    rather than per spawn, since a stderr line in every tool result would prompt the model to
    fight the sandbox. A PATH folder is named once per command or ACP session.

    Args:
        isolation: The resolved isolation level.
        env: The detected host environment.
        cfg: The resolved config.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        cloned: The commands work in clones of the workspace, as a machine's states can. The
            machine's own check then names the write grants on what they clone.
        resolved_skills: Skills discovered for this execution, if any.
        reporter: Where the warnings go.
    """
    if cfg.sandbox.isolation == "auto" and not detect.sandbox_disabled_by_env():
        reason = detect.degrade_reason(env)
        if reason is not None:
            # `agent6 check sandbox` prints the same reason.
            reporter.warn(
                f"sandbox.isolation = 'auto' resolved to '{isolation}', not 'full',"
                f" because {reason}."
            )
    for warning in filter(
        None,
        (
            _confinement_warning(isolation, env, cfg),
            target_policy.host_git_warning(),
            host_path.skipped_warning(),
            host_path.install_warning(root),
            *_private_folder_warnings(cfg, isolation, root, worktree_git_dir),
        ),
    ):
        reporter.warn(warning)
    if cfg.sandbox.isolation == "container":
        # The container is not known yet; its commands write the workspace it mounts.
        regions = skill_folders.container_regions(root, None)
        _warn_folders(cfg, regions, reporter, resolved_skills)
        # Local-jail warnings follow; `sessions show` lists what a container does not enforce.
        return
    warn_unscoped(isolation, env, cfg, reporter=reporter)
    if isolation == "partial" and paths.is_root():
        # The root banner names running as root; this names what it costs at this level.
        reporter.warn(
            "running as root under sandbox.isolation = 'partial' lets a jailed command read the"
            " root-only files in the system dirs it is granted (/etc/shadow, /etc/sudoers, the"
            " host's ssh private keys). Run as your normal user."
        )
    commands = "commands" if isolation == "none" else "jailed commands"
    full = "sandbox.isolation = 'full'" + (" on Linux" if sys.platform == "darwin" else "")
    if cfg.protects_git and isolation != "full":
        reporter.warn(
            "sandbox.protect_git = 'auto': bind-remounting .git read-only needs"
            f" sandbox.isolation = 'full', but this run resolved to {isolation!r}, so {commands}"
            " can write .git (the edit tools still refuse). Set sandbox.protect_git ="
            f" 'off' to accept that silently, or {full}."
        )
    persistent = tools_policy.persistent_jail_home(cfg, isolation, root, worktree_git_dir)
    if persistent is not None:
        reporter.warn(persistent_home_warning(isolation, persistent))
    if isolation != "full" and cfg.sandbox.network == "auto":
        reporter.warn(
            "sandbox.network = 'auto' requires sandbox.isolation = 'full' to give the run its own"
            f" network, but this run resolved to {isolation!r}, so {commands} share this"
            " host's network, including 127.0.0.1 and the cloud metadata address"
            " 169.254.169.254. Set sandbox.network = 'session' to refuse the run instead, or"
            f" {full}."
        )
    if isolation == "partial" and env.landlock_abi < 3:
        reporter.warn(
            f"sandbox.isolation resolved to 'partial' on Landlock ABI {env.landlock_abi}, so a"
            " jailed command can truncate files outside its write grants; its other writes stay"
            " confined. Upgrade the kernel to Linux 6.2+ for Landlock ABI 3, or set"
            " sandbox.isolation = 'full'."
        )
    grants = tools_policy.resolve_grants(cfg, root)
    if isolation != "none":
        resolved_skills = skill_tools.configured_skills(cfg, resolved_skills)
    _warn_grants(cfg, root, grants, isolation, reporter, resolved_skills)
    for line in () if cloned else repository_warnings(cfg, isolation, root, worktree_git_dir):
        reporter.warn(line)
    if isolation in ("full", "partial"):
        lookup = sandbox_paths.program_lookup(
            cfg,
            root,
            grants,
            isolation,
            git_grant=worktree_git_dir,
            resolved_skills=resolved_skills,
        )
        named = {pathlib.Path(skipped.entry).expanduser() for skipped in grants.skipped}
        _warn_command_paths(lookup, reporter, named)


def _warn_command_paths(
    lookup: sandbox_paths.ProgramLookup,
    reporter: app_reporter.Reporter,
    named: Collection[pathlib.Path],
) -> None:
    """Name the PATH folders that a key adds, but for those a warning has named already."""
    for folder in lookup.folders:
        if folder.warning and folder.path not in named:
            reporter.warn_once(
                f"Commands cannot run programs from {folder.path} on PATH; add the folder of"
                f" their installation to {tool_paths.folder_advice(folder.path).key}."
            )


def warn_unscoped(
    isolation: kinds.IsolationLevel,
    env: detect.Environment,
    cfg: config_model.Config,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> None:
    """Warn when jailed commands reach host abstract sockets or processes with no Landlock scope.

    `partial`, and `full` on the host network, share the host's network namespace;
    `partial` also shares its PID namespace. The launcher scopes abstract sockets there,
    and signals under `partial`, on Landlock ABI 6; an older kernel enforces neither.

    Args:
        isolation: The resolved isolation level.
        env: The detected host environment.
        cfg: The resolved config.
        reporter: Where the warning goes.
    """
    shares_host_sockets = isolation == "partial" or (
        isolation == "full" and target_policy.resolve_network(cfg, isolation) == "host"
    )
    if not shares_host_sockets or env.landlock_abi >= 6:
        return
    signals = " and signal any process of yours" if isolation == "partial" else ""
    reporter.warn(
        "a jailed command can talk to a host daemon on an abstract unix socket (an X server,"
        f" a session D-Bus){signals}: this kernel's Landlock ABI {env.landlock_abi} has no"
        " such scope (ABI 6, Linux 6.12)."
    )


def exposure_warning(
    hidden: pathlib.Path, region: pathlib.Path, source: str, *, writes: bool
) -> str:
    """Return the warning for a private dir a granted region exposes.

    Args:
        hidden: The private dir.
        region: The granted region that overlaps it.
        source: The phrase naming where the grant comes from.
        writes: Whether commands write the region.

    Returns:
        The warning: what jailed commands can read or write, which of the two holds the other,
        what a write to the config dir costs, and the way out.
    """
    kept = "there (provider keys, transcripts, notes, run history)"
    hr, rr = hidden.resolve(), region.resolve()
    if rr == hr:
        exposed, remedy = f"{hidden} itself ({source})", f"Move it outside {hidden}."
    elif rr.is_relative_to(hr):
        exposed = f"{region}, which sits inside {hidden} ({source})"
        kept, remedy = "under it", f"Move it outside {hidden}."
    else:
        exposed = f"{hidden}, because it sits inside {region} ({source})"
        remedy = (
            "Hiding it under that grant requires sandbox.isolation = 'full', but this run"
            " resolved to 'partial'."
        )
    if not writes:
        return (
            f"jailed commands can read {exposed}. Every command this run starts can read what"
            f" agent6 keeps {kept}. {remedy}"
        )
    cost = ""
    if hr == paths.global_config_dir().resolve() and hr.is_relative_to(rr):
        cost = (
            " A command can change agent6's config, which every later run loads, hooks and MCP"
            " servers included."
        )
    return (
        f"jailed commands can read and write {exposed}. Every command this run starts can read"
        f" and change what agent6 keeps {kept}.{cost} {remedy}"
    )


def _warn_grants(
    cfg: config_model.Config,
    root: pathlib.Path,
    grants: tools_policy.Grants,
    isolation: kinds.IsolationLevel,
    reporter: app_reporter.Reporter,
    resolved_skills: skills.ResolvedSkills | None,
) -> None:
    """Name each dropped grant, each home-directory grant and each skills folder commands write.

    Under a jail, also each default `sandbox.tool_paths` entry left out for a link.

    Args:
        cfg: The resolved config.
        root: The workspace.
        grants: The run's resolved grants.
        isolation: The resolved isolation level.
        reporter: Where the warnings go.
        resolved_skills: Skills discovered for this execution, if any.
    """
    for dropped in grants.dropped:
        reporter.warn(dropped.line())
    if isolation != "none":
        for skipped in grants.skipped:
            reporter.warn(skipped.skip_line())
    for name, srv in cfg.mcp.enabled_servers.items():
        if not srv.jailed:
            continue
        for dropped in session_setup.mcp_server_grants(cfg, root, srv, name).dropped:
            if dropped.key.startswith("mcp."):
                reporter.warn(dropped.line())
    for line in home_grant_warnings(cfg):
        reporter.warn(line)
    writes = tools_policy.write_grants(cfg, root, grants)
    regions = skill_folders.jail_regions(root, isolation, writes)
    _warn_folders(cfg, regions, reporter, resolved_skills)


def _warn_folders(
    cfg: config_model.Config,
    regions: Mapping[pathlib.Path, tuple[str, str]],
    reporter: app_reporter.Reporter,
    resolved_skills: skills.ResolvedSkills | None,
) -> None:
    """Warn for each skills or machines folder the commands write, from their regions."""
    for _noun, line in skill_folders.write_warnings(cfg, regions, resolved_skills):
        reporter.warn(line)


def warn_cleartext_credential_endpoints(
    cfg: config_model.Config, *, reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER
) -> None:
    """Warn once per endpoint sending its credential over plaintext http to a non-loopback host.

    An explicit but discouraged config: it runs with the cost named, never a refusal, since an
    internal-network or VPN endpoint is a real case.

    Args:
        cfg: The config whose providers and MCP servers are checked.
        reporter: Where the warnings go.
    """
    with_headers: set[str] = set()
    for name, srv in cfg.mcp.enabled_servers.items():
        if srv.url and not srv.token_env and sandbox_config.is_cleartext_url(srv.url):
            try:
                if mcp_secrets.load(cfg, name).headers:
                    with_headers.add(name)
            except secret_store.SecretsError:
                continue  # The server refuses to start and reports the error there.
    for label in cfg.cleartext_credential_endpoints(with_headers=frozenset(with_headers)):
        reporter.warn(
            f"{label} sends its credential over plaintext http"
            " to a non-loopback host: anyone on the network path can read it."
            " Use https where you can."
        )


def home_grant_warnings(cfg: config_model.Config) -> tuple[str, ...]:
    """Return one warning per path grant that is the operator's home directory or above it.

    Such a grant reaches the credentials other tools keep under the home directory.
    The operator chooses the grant, so it runs with the cost named.

    Args:
        cfg: The config whose `sandbox.extra_read_paths`, `extra_write_paths` and `tool_paths`
            are checked.

    Returns:
        The warnings; a path in both grant lists warns once. A tool folder is the commands'
        alone.
    """
    home = paths.effective_user().home.resolve()
    sb = cfg.sandbox
    both = "the run's commands and file tools"
    grants = (
        *(("extra_write_paths", both, "read and write", p) for p in sb.extra_write_paths),
        # A write grant already reads: the same path granted both ways warns once.
        *(
            ("extra_read_paths", both, "read", p)
            for p in sb.extra_read_paths
            if p not in sb.extra_write_paths
        ),
        *(("tool_paths", "the run's commands", "read", p) for p in sb.tool_paths),
    )
    out: list[str] = []
    for key, who, access, grant in grants:
        real = pathlib.Path(grant).expanduser().resolve()
        if not home.is_relative_to(real):
            continue
        which = (
            "your home directory" if real == home else f"which holds your home directory ({home})"
        )
        out.append(
            f"sandbox.{key} grants {grant!r}, {which}: {who} can"
            f" {access} what is under it, the credentials other tools keep there included."
            " Under sandbox.isolation = 'full', sandbox.hide_paths hides the paths you list."
        )
    return tuple(out)


def check_grant_links(cfg: config_model.Config, root: pathlib.Path) -> str | None:
    """Return the refusal for a granted path that goes through a link the user can change.

    The file tools hold the same grants, so the refusal stands at every isolation level.

    Args:
        cfg: The resolved config.
        root: The workspace.

    Returns:
        The refusal for the first such entry of `[sandbox]`, else of the first jailed MCP
        server by name that has one; None when no granted path has such a link.
    """
    stopped = list(tools_policy.resolve_grants(cfg, root).stopped)
    for name, srv in sorted(cfg.mcp.enabled_servers.items()):
        if srv.jailed:
            own = session_setup.mcp_server_grants(cfg, root, srv, name).stopped
            stopped += [entry for entry in own if entry.key.startswith("mcp.")]
    return stopped[0].line() if stopped else None


def check_grant_mounts(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
) -> str | None:
    """Return the refusal for a grant that a link inside another one keeps out of a `full` jail.

    A write grant there fails the launch. A default tool folder is left out, and the start names
    it where it is on PATH.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        The refusal for the first such entry of the commands' jail, else of the first jailed MCP
        server's by name; None where each jail shows what its entries lead to.
    """
    if isolation != "full":
        return None
    sb = cfg.sandbox
    tools = tuple(p for p in sb.tool_paths if p not in sandbox_config.DEFAULT_TOOL_PATHS)
    shared = [("sandbox.tool_paths", tools), ("sandbox.extra_read_paths", sb.extra_read_paths)]
    jails = [(tools_policy.resolve_grants(cfg, root), shared)]
    for name, srv in sorted(cfg.mcp.enabled_servers.items()):
        if srv.jailed and srv.sandbox is not None:
            own = (f"mcp.servers.{name}.sandbox.extra_read_paths", srv.sandbox.extra_read_paths)
            grants = session_setup.mcp_server_grants(cfg, root, srv, name)
            jails.append((grants, [*shared, own]))
    for grants, listed in jails:
        reals = dict((*grants.read, *grants.tools))
        for key, entry in ((key, entry) for key, entries in listed for entry in entries):
            path = pathlib.Path(entry).expanduser()
            kept_out = sandbox_paths.link_in_grant(path, grants) if path in reals else None
            if kept_out is None:
                continue
            pair = path, reals[path]
            if sandbox_paths.shows_target(cfg, root, grants, pair, worktree_git_dir):
                continue
            stop, folder = kept_out
            return (
                f"{key} entry {entry} goes through a link inside the granted folder {folder}:"
                f" {stop.link} -> {stop.target}. A jail shows the link, and no mount goes through"
                f" one. Add the path it leads to: {reals[path]}."
            )
    return None


def check_workspace_outside_private_dirs(root: pathlib.Path) -> str | None:
    """Return the refusal when the workspace and a private dir overlap, or it holds a store.

    A workspace inside a private dir cannot read its own files; a private dir inside the
    workspace has its transcripts and keys readable by jailed commands and staged into commits.
    An install store inside it is writable by jailed commands at every level, since Landlock
    cannot make a folder inside a writable tree read-only.

    Args:
        root: The workspace.

    Returns:
        The refusal, or None when no private dir overlaps the workspace and it holds no store.
    """
    resolved = root.resolve()
    private = paths.private_dirs()
    remedy = "Start agent6 in a folder that does not hold it, such as a project's folder."
    for folder in (*private, paths.data_dir() / "skills", installed.root()):
        p = folder.resolve()
        if folder in private and (resolved == p or resolved.is_relative_to(p)):
            return (
                f"the workspace {str(resolved)!r} is inside agent6's own private"
                f" directory {str(p)!r}, which is hidden from every tool: the run"
                " could not read or write its own files. Work in a directory"
                " outside it."
            )
        if p.is_relative_to(resolved):
            if folder not in private:
                return (
                    f"agent6's installed {folder.name} folder {str(p)!r} is inside the"
                    f" workspace {str(resolved)!r}: jailed commands could rewrite what a"
                    f" later run or machine runs. {remedy}"
                )
            return (
                f"agent6's private directory {str(p)!r} is inside the workspace"
                f" {str(resolved)!r}: its transcripts and keys would be readable"
                f" by jailed commands and staged into commits. {remedy}"
            )
    return None


def check_workspace_outside_hidden_paths(
    cfg: config_model.Config, root: pathlib.Path
) -> str | None:
    """Return the refusal when the workspace is a `[sandbox].hide_paths` entry or under one.

    Such a workspace hides the run's files from its own tools; the launcher's rootfs setup
    fails under the mask, and a write grant on the workspace would bind it back through the
    mask, `.git` included.

    Args:
        cfg: The resolved config.
        root: The workspace.

    Returns:
        The refusal, or None otherwise; an entry inside the workspace is fine.
    """
    resolved = root.resolve()
    for entry in cfg.sandbox.hide_paths:
        if resolved.is_relative_to(pathlib.Path(entry).resolve()):
            return (
                f"the workspace {str(resolved)!r} is under {entry!r}, which"
                " sandbox.hide_paths hides from the run's tools and commands, so the run"
                " could not work on its own files. Drop the entry from sandbox.hide_paths,"
                " or work in a directory outside it."
            )
    return None


def git_file_names_no_worktree(checkout: pathlib.Path, git_dir: pathlib.Path | None) -> bool:
    """Return whether a checkout's `.git` is a file that names no linked worktree.

    `session.runtime.git_file_refusal` refuses a sandboxed start there that leaves `.git` writable.

    Args:
        checkout: The checkout.
        git_dir: Its repository git dir, as `paths.linked_worktree_git_dir` read it.

    Returns:
        True for a submodule and for a separate git dir; False for a subfolder of such a checkout.
    """
    return git_dir is None and (checkout / ".git").is_file()


def _off_step(workspace: pathlib.Path, *, cloned: bool = False) -> str:
    """Return the second step of a grant refusal, to set `off`, or "" where that is refused too.

    Args:
        workspace: The workspace.
        cloned: The commands work in clones of it, each with a `.git` directory.

    Returns:
        The end of the advice, without its period.
    """
    git_dir = paths.linked_worktree_git_dir(workspace)
    if not cloned and git_file_names_no_worktree(workspace, git_dir):
        return ""
    return ", or set sandbox.protect_git = 'off' to let commands write .git"


def check_protect_git_support(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    workspace: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    *,
    cloned: bool = False,
) -> str | None:
    """Return the refusal when a grant defeats git protection or `on` lacks full isolation.

    A protected start writes no new access record for agent6's own git. A read-only mount pins
    `.git` but not the folders above the workspace or a repository elsewhere.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        workspace: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        cloned: The commands work in clones of the workspace, as a machine's states can. A
            grant on the repository then refuses in the words of `repository_refusal` for
            what they clone, and both refusals keep the step to `off`: each clone has a
            `.git` directory.

    Returns:
        The refusal for a movable workspace before one for a grant on the repository, or None.
        Below `full` only `on` refuses, for the level.
    """
    if not cfg.protects_git:
        return None
    if isolation == "full":
        moves = folder_moves(workspace.resolve(), jail_writes(cfg, workspace, worktree_git_dir))
        if not moves:
            refusal = repository_refusal(cfg, isolation, workspace, worktree_git_dir)
            if refusal is None or not cloned:
                return refusal
            # Refused as for a session, and said as for the clones, which start with `off`.
            return repository_refusal(cfg, isolation, workspace, worktree_git_dir, cloned=True)
        folder, grant = moves[0]
        return (
            f"sandbox.protect_git = {cfg.sandbox.protect_git!r} requires a workspace that commands"
            f" cannot move, but {grant.key} entry {grant.path} holds it below a folder that"
            f" commands can rename: {folder}. Grant the folders below {grant.path} that commands"
            f" write{_off_step(workspace, cloned=cloned)}."
        )
    if cfg.sandbox.protect_git != "on":
        return None
    where = "'container'" if cfg.sandbox.isolation == "container" else repr(isolation)
    return (
        "sandbox.protect_git = 'on' requires sandbox.isolation = 'full' to bind-remount .git"
        f" read-only, but this run resolved to {where}. Set sandbox.protect_git = 'auto'"
        " to run without it where 'full' is unavailable, or sandbox.isolation = 'full'."
    )


# How a text names a session's checkout and its repository, then what a machine's states clone.
_OF_A_SESSION = ("this session's checkout", "the repository of this session's checkout")
_OF_A_MACHINE = (
    "the checkout that this machine's states clone",
    "the repository that this machine's states clone",
)


@dataclasses.dataclass(frozen=True, slots=True)
class _GitPlace:
    """A path through which a write changes what git on this host uses.

    Attributes:
        path: A checkout, its `.git` file or its git dir; resolved.
        called: What a text calls it.
        checkout: Whether it is a checkout: only a grant that covers one reaches its `.git`.
    """

    path: pathlib.Path
    called: str
    checkout: bool


def _git_dir(checkout: pathlib.Path) -> pathlib.Path | None:
    """Return the git dir that git on this host uses for a checkout, None where it finds none."""
    if (linked := paths.linked_worktree_git_dir(checkout)) is not None:
        return linked
    if not (checkout / ".git").is_file():
        return (checkout / ".git").resolve()
    try:
        return git_read.separate_git_dir(checkout)
    except errors.GitError:
        return None


def _git_places(
    root: pathlib.Path, worktree_git_dir: pathlib.Path | None, *, cloned: bool
) -> list[_GitPlace]:
    """Return the checkout that holds a folder, its repository and the `.git` of each.

    Args:
        root: The workspace, or the folder that a machine's states clone.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        cloned: Whether the folder is what a machine's states clone: their commands work elsewhere.

    Returns:
        Each path once, the checkouts first. Without what lies in the workspace: commands write
        that with no grant, all but what the jail protects (`tools_policy.git_protected`).
    """
    own, source = _OF_A_MACHINE if cloned else _OF_A_SESSION
    checkout, repository = paths.checkout_root(root), launch.repository(root)
    linked = worktree_git_dir or paths.linked_worktree_git_dir(checkout)
    # A checkout that is its own repository is called the repository; a linked worktree is not one.
    named = {checkout: own, repository: source}
    if linked is not None:
        named[checkout] = own
    found = [_GitPlace(tree, called, True) for tree, called in named.items()]
    for tree, called in named.items():
        git_dir = (linked if tree == checkout else None) or _git_dir(tree)
        pointer = (tree / ".git").resolve()
        if pointer.is_file():
            found.append(_GitPlace(pointer, f"the .git file of {called}", False))
        if git_dir is not None:
            # What a `.git` file names is the repository's, whichever checkout holds the file.
            whose = source if pointer.is_file() else called
            found.append(_GitPlace(git_dir, f"the git dir of {whose}", False))
    workspace = root.resolve()
    return [
        place
        for place in dict.fromkeys(found)
        if cloned or not place.path.is_relative_to(workspace)
    ]


def _git_writes(
    cfg: config_model.Config,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None,
    *,
    cloned: bool,
) -> list[tuple[tools_policy.WriteGrant, _GitPlace, bool]]:
    """Return each write grant that reaches a path of `_git_places`, in the order of the paths.

    A grant that covers a checkout is named for that alone, not for a git dir inside it too.

    Args:
        cfg: The resolved config.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        cloned: The commands work in clones of it, as a machine's states can. A machine starts
            no MCP server, so no server's own grant counts.

    Returns:
        The grant, the path, and whether the grant covers the path rather than lies at or in it.
    """
    grants = tools_policy.write_grants(cfg, root, tools_policy.resolve_grants(cfg, root))
    if cloned:
        grants = tuple(grant for grant in grants if not grant.key.startswith("mcp."))
    out: list[tuple[tools_policy.WriteGrant, _GitPlace, bool]] = []
    for place in _git_places(root, worktree_git_dir, cloned=cloned) if grants else ():
        for grant in grants:
            if not place.checkout and grant.real.is_relative_to(place.path):
                out.append((grant, place, False))
            elif place.path.is_relative_to(grant.real) and not any(
                named == grant and place.path.is_relative_to(around.path)
                for named, around, _covers in out
            ):
                out.append((grant, place, True))
    return out


def repository_refusal(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    *,
    cloned: bool = False,
) -> str | None:
    """Return the refusal for a write grant on a protected checkout or its repository.

    The jail protects paths under the workspace only. A grant that covers a checkout elsewhere, or
    the one that the workspace is a folder of, lets commands write its `.git`; a grant that covers
    a git dir, or lies at or in it, lets them write there. A git dir need not lie in its checkout:
    a `.git` file or a link can name it, and a bare repository is one.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        cloned: The commands work in clones of it, as a machine's states can.

    Returns:
        At `full`, the first grant covering a checkout or git dir takes priority over one inside.
        None below `full`, where `on` refuses for the level.
    """
    if not cfg.protects_git or isolation != "full":
        return None
    writes = _git_writes(cfg, root, worktree_git_dir, cloned=cloned)
    if not writes:
        return None
    # A server can cover a git dir that an earlier grant reaches only in part.
    grant, place, covers = next((write for write in writes if write[2]), writes[0])
    if covers:
        said = (
            f"covers {place.path}, {place.called}. Grant the folders below {grant.path} that"
            " commands write"
        )
    else:
        said = f"lets commands write in {place.path}, {place.called}. Remove the entry"
    return (
        f"sandbox.protect_git = {cfg.sandbox.protect_git!r} requires a repository that commands"
        f" cannot write, but {grant.key} entry {grant.path} {said}{_off_step(root, cloned=cloned)}."
    )


def repository_warnings(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    *,
    cloned: bool = False,
) -> list[str]:
    """Return one warning per write grant and path that `repository_refusal` judges.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        cloned: The commands work in clones of it, as a machine's states can.

    Returns:
        At `partial`, the warnings of the grants that cover a checkout or reach a git dir.
        None at other levels or where the config protects no `.git`.
    """
    if not cfg.protects_git or isolation != "partial":
        return []
    out: list[str] = []
    for grant, place, covers in _git_writes(cfg, root, worktree_git_dir, cloned=cloned):
        change = (
            "its files and its .git, which git on this host uses"
            if place.checkout
            else "what git on this host reads there"
        )
        if covers:
            out.append(
                f"jailed commands can write {place.path}, {place.called}, because {grant.path}"
                f" ({grant.key}) covers it. A command could change {change}. Grant the folders"
                f" below {grant.path} that commands write."
            )
        else:
            out.append(
                f"jailed commands can write in {place.path}, {place.called}, because of"
                f" {grant.path} ({grant.key}). A command could change {change}. Remove the entry."
            )
    return out


def check_protect_workspace_support(
    cfg: config_model.Config, isolation: kinds.IsolationLevel
) -> str | None:
    """Return the refusal when `protect_workspace = "on"` cannot be honored here, else None.

    `on` requires `full` `sandbox.isolation` to bind-remount the workspace read-only; `auto`
    leaves the workspace writable below it, and commands ask there.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.

    Returns:
        The refusal for `on` off `full`, in every mode, else None.
    """
    if isolation == "full" or cfg.sandbox.protect_workspace != "on":
        return None
    where = "'container'" if cfg.sandbox.isolation == "container" else repr(isolation)
    return (
        "sandbox.protect_workspace = 'on' requires sandbox.isolation = 'full' to bind-remount the"
        f" workspace read-only in ask and plan modes, but this run resolved to {where}. Set"
        " sandbox.protect_workspace = 'auto' to run without it where 'full' is unavailable, or"
        " sandbox.isolation = 'full'."
    )


# The covered entries a command opens at `partial`: devpts gives /dev/pts/ptmx mode 000 by default.
_OPENS_AT_PARTIAL = re.compile(r"/dev/(?:ptmx|pts/[0-9]+)")


def check_device_paths_support(
    cfg: config_model.Config, isolation: kinds.IsolationLevel
) -> str | None:
    """Return the refusal when a `full` jail covers a granted device with its own, else None.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.

    Returns:
        The refusal for the first such `sandbox.extra_device_paths` entry. None off `full`,
        and for an entry the host lacks, which the launcher refuses by name.
    """
    if isolation != "full":
        return None
    for path in map(pathlib.Path, cfg.sandbox.extra_device_paths):
        own = sandbox_paths.own_device(path)
        if own is None:
            continue
        try:
            mode = path.lstat().st_mode
        except OSError:
            continue
        change = "Remove the entry"
        # In a container /dev/ptmx is a link, and the launcher takes no link for a device.
        if stat.S_ISCHR(mode) and _OPENS_AT_PARTIAL.fullmatch(str(path)):
            change += ", or set sandbox.isolation = 'partial', which grants the host's device"
        return (
            f"sandbox.extra_device_paths: commands cannot open {path} at sandbox.isolation ="
            f" 'full', because the jail has its own {own}. {change}."
        )
    return None


def check_jail_home(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    workspace: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
) -> str | None:
    """Return the refusal when the jail's HOME cannot be what the config says, else None.

    `home = "tmp"` requires `full` `sandbox.isolation` to put HOME on a private /tmp and refuses
    under another level, where `auto` degrades with a warning; `home = "host"` is `none`'s and
    refuses under a jail. A
    persistent dir the policy builder could not make agent6's own refuses too, without creating
    anything.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        workspace: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        The refusal, or None.
    """
    if isolation != "none" and cfg.sandbox.home == "host":
        return (
            "sandbox.home = 'host' requires sandbox.isolation = 'none': the operator's own HOME"
            f" has no place inside a jail, but this run resolved to {isolation!r}. Set"
            " sandbox.home = 'auto' for the level's own HOME."
        )
    if cfg.sandbox.isolation == "container" and cfg.sandbox.home in ("tmp", "cache"):
        return (
            f"sandbox.home = {cfg.sandbox.home!r} has no place inside a container, whose"
            " toolchain lives under its user's HOME. Set sandbox.home = 'auto' or 'host' to"
            " inherit the container user's HOME."
        )
    if isolation != "full" and cfg.sandbox.home == "tmp":
        persistent = paths.jail_cache_home(paths.checkout_root(workspace))
        return (
            "sandbox.home = 'tmp' requires sandbox.isolation = 'full' to put HOME on a private"
            f" /tmp, but this run resolved to {isolation!r}. Set sandbox.home = 'auto' to use"
            f" the persistent HOME {str(persistent)!r} there, or sandbox.isolation = 'full'."
        )
    persistent = tools_policy.persistent_jail_home(cfg, isolation, workspace, worktree_git_dir)
    if persistent is None:
        return None
    return tools_policy.jail_home_refusal(persistent)


def _grant_regions(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    worktree_git_dir: pathlib.Path | None = None,
    extra_reads: Sequence[tuple[pathlib.Path, str]] = (),
) -> tuple[tuple[pathlib.Path, str, bool], ...]:
    """Return every region a jailed command is granted at this level, labeled by its source.

    Derived from the builders the run uses, so preflight and enforcement cannot drift. Under
    `partial` the fixed grants in jail/src/linux/plan.rs join the operator's; under
    `full` the launcher binds grants through a mask above them. The caller supplies the
    session's own read grants, including the skills it serves.

    Args:
        cfg: The resolved config.
        root: The workspace.
        isolation: The resolved isolation level, `partial` or `full`.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        extra_reads: Read grants the caller adds to the config's, each with its source.

    Returns:
        The (region, source, writes) triples; a source is the phrase a warning or refusal
        quotes, and writes says whether commands write the region.
    """
    grants = tools_policy.resolve_grants(cfg, root)
    policy = tools_policy.jail_policy(
        root, cfg, isolation, ("true",), worktree_git_dir=worktree_git_dir, grants=grants
    )
    regions: list[tuple[pathlib.Path, str, bool]] = []
    if isolation == "partial":
        regions.append((root, "the workspace", True))
        regions += [
            (pathlib.Path(p), f"the host's shared {p}", True)
            for p in sandbox_paths.PARTIAL_SYSTEM_RW
        ]
        regions += [
            (pathlib.Path(p), "a system dir every command is granted", False)
            for p in sandbox_paths.PARTIAL_SYSTEM_RO
        ]
        regions += [
            (pathlib.Path(p), "a device node every command is granted", False)
            for p in sandbox_paths.PARTIAL_DEVICE_NODES
        ]
        regions += [(p, "sandbox.extra_device_paths", False) for p in policy.extra_device_paths]
    network_reads = tools_policy.host_network_reads()
    resolving = "what name resolution and TLS verification read"
    for p in policy.extra_ro_paths:
        if pathlib.Path(p) == worktree_git_dir:
            source = "the repository's .git, which this linked worktree points into"
        elif p in network_reads:
            source = resolving
        else:
            source = "sandbox.extra_read_paths"
        regions.append((pathlib.Path(p), source, False))
    # The write grants of the commands and the servers, each under its key, as the skills
    # warning counts them; the jail's HOME is the other path the launcher grants for writes.
    regions += [(w.path, w.key, True) for w in tools_policy.write_grants(cfg, root, grants)]
    home = tools_policy.persistent_jail_home(cfg, isolation, root, worktree_git_dir)
    regions += [(pathlib.Path(p), _JAIL_HOME, True) for p in policy.extra_rw_paths if p == home]
    if isolation == "partial":
        listed = {path for path, _real in grants.tools}
        regions += [
            (
                pathlib.Path(p),
                "sandbox.tool_paths" if p in listed else "an operator tool dir (PATH mount)",
                False,
            )
            for p in policy.tool_paths
        ]
    for name, srv in cfg.mcp.enabled_servers.items():
        spol = session_setup.mcp_server_policy(cfg, root, isolation, srv)
        if spol is None:
            continue  # not jailed: a `url` or `unconfined` server
        regions += [
            (
                pathlib.Path(p),
                f"{resolving} for [mcp.servers.{name}]"
                if p in network_reads
                else f"mcp.servers.{name}.sandbox.extra_read_paths",
                False,
            )
            for p in spol.extra_ro_paths
        ]
        # The server's working dir is the workspace, which its jail writes.
        regions.append((pathlib.Path(spol.cwd), f"[mcp.servers.{name}]'s working dir", True))
    return (*regions, *((p, source, False) for p, source in extra_reads))


def unmaskable_exposures(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    extra_reads: Sequence[tuple[pathlib.Path, str]] = (),
) -> tuple[tuple[pathlib.Path, pathlib.Path, str, bool], ...]:
    """Return the (hidden path, granted region, source, writes) the isolation cannot mask.

    A grant inside a hidden path is bound through the mask at every jailed level. Under
    `partial`, which masks nothing, a hidden path inside a granted region is exposed too.
    Paths are resolved before containment so a `..` spelling cannot dodge the check.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        extra_reads: Read grants the caller adds to the config's, each with its source.

    Returns:
        At most one exposure per hidden path, a region commands write first; empty under
        `none`.
    """
    if isolation == "none":
        return ()
    regions = _grant_regions(cfg, root, isolation, worktree_git_dir, extra_reads)
    out: list[tuple[pathlib.Path, pathlib.Path, str, bool]] = []
    for h in paths.hidden_paths(pathlib.Path(p) for p in cfg.sandbox.hide_paths):
        hr = h.resolve()
        exposing = [
            (h, region, source, writes)
            for region, source, writes in regions
            if (rr := region.resolve()).is_relative_to(hr)
            or (isolation == "partial" and hr.is_relative_to(rr))
        ]
        # One exposing region per hidden path carries the point; a written one costs most.
        if exposing:
            out.append(next((e for e in exposing if e[3]), exposing[0]))
    return tuple(out)


def movable_folder(
    path: pathlib.Path, writable: Collection[pathlib.Path], pinned: Collection[pathlib.Path]
) -> tuple[pathlib.Path, pathlib.Path] | None:
    """Return the folder above a path that commands can rename, and the writable one it lies in.

    A mount pins its own name and no folder above it, and each writable folder is one mount. So a
    path keeps its name only directly below the writable folder that holds it, and that folder
    only directly below the next one outwards.

    Args:
        path: The path, resolved; it need not exist.
        writable: The resolved folders that the commands of one jail write.
        pinned: The resolved hidden and protected paths. Nothing inside one can be renamed, so
            the outermost that holds the path is judged in its place.

    Returns:
        The two folders, the outermost where there are several; None when the path keeps its name.
    """
    held = min((p for p in pinned if path.is_relative_to(p)), key=_depth, default=path)
    region = max((w for w in writable if w in held.parents), key=_depth, default=None)
    if region is None:
        return None
    folder = region / held.relative_to(region).parts[0]
    around = movable_folder(region, writable, pinned)
    return around or (None if folder == held else (folder, region))


def _depth(path: pathlib.Path) -> int:
    return len(path.parts)


def changeable_link(
    name: pathlib.Path, writable: Collection[pathlib.Path], pinned: Collection[pathlib.Path]
) -> tools_policy.LinkStop | None:
    """Return the first link on the way of a name that commands can change.

    Args:
        name: The absolute name. Its last part counts too.
        writable: The resolved folders that commands write.
        pinned: The resolved hidden and protected paths, inside which no command changes a link.

    Returns:
        The link and its target; None when no such link is on the way.
    """

    def theirs(link: pathlib.Path) -> bool:
        return any(map(link.is_relative_to, writable)) and not any(map(link.is_relative_to, pinned))

    end = tools_policy.walk_links(name, lambda _folder, link: not theirs(link))
    # The walk also stops at a chain of links that is too long.
    return end if isinstance(end, tools_policy.LinkStop) and theirs(end.link) else None


def jail_writes(
    cfg: config_model.Config, root: pathlib.Path, worktree_git_dir: pathlib.Path | None = None
) -> tuple[tuple[tools_policy.WriteGrant, ...], ...]:
    """Return the folders that each jail of a start at `full` writes, each with its source.

    Jail by jail, because a mount pins a name only in the jail that holds it: one server's grant
    can hold a folder that is a mount in the commands' jail and in no other.

    Args:
        cfg: The resolved config.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        The commands' jail, then one for each jailed MCP server with grants of its own. The
        workspace is the first of each, then the persistent HOME, when there is one.
    """
    home = tools_policy.persistent_jail_home(cfg, "full", root, worktree_git_dir)
    own = [tools_policy.WriteGrant("the workspace", root, root.resolve())]
    if home is not None:
        own.append(tools_policy.WriteGrant(_JAIL_HOME, home, home.resolve()))
    key = "sandbox.extra_write_paths"
    grants = tools_policy.resolve_grants(cfg, root)
    held = [
        tools_policy.WriteGrant(key, grants.configured(key, path), real)
        for path, real in grants.write
    ]
    jails = [(*own, *held)]
    for name, srv in sorted(cfg.mcp.enabled_servers.items()):
        if not srv.jailed or srv.sandbox is None:
            continue
        theirs = f"mcp.servers.{name}.{key}"
        listed = {pathlib.Path(p).expanduser() for p in srv.sandbox.extra_write_paths}
        grants = session_setup.mcp_server_grants(cfg, root, srv, name)
        held = []
        for path, real in grants.write:
            source = theirs if grants.configured(theirs, path) in listed else key
            held.append(tools_policy.WriteGrant(source, grants.configured(source, path), real))
        jails.append((*own, *held))
    return tuple(jails)


def pinned_paths(
    cfg: config_model.Config, root: pathlib.Path, protected: Iterable[pathlib.Path] = ()
) -> tuple[pathlib.Path, ...]:
    """Return the resolved paths that a jail at `full` hides or protects.

    Args:
        cfg: The resolved config.
        root: The workspace.
        protected: The paths protected beside `tools_policy.git_protected`.

    Returns:
        The hidden paths, `tools_policy.git_protected` where git is protected, and the others.
    """
    hidden = paths.hidden_paths(pathlib.Path(p) for p in cfg.sandbox.hide_paths)
    git = tools_policy.git_protected(root) if cfg.protects_git else ()
    return tuple(p.resolve() for p in (*hidden, *git, *protected))


def folder_moves(
    path: pathlib.Path,
    jails: Iterable[Collection[tools_policy.WriteGrant]],
    pinned: Collection[pathlib.Path] = (),
) -> list[tuple[pathlib.Path, tools_policy.WriteGrant]]:
    """Return each folder above a resolved path that the commands of a jail can rename.

    Args:
        path: The path, resolved.
        jails: What each jail writes, from `jail_writes`.
        pinned: The resolved hidden and protected paths.

    Returns:
        Each folder once per grant that lets commands rename it, the outermost folder first.
    """
    moves: dict[tuple[pathlib.Path, tools_policy.WriteGrant], None] = {}
    for jail in jails:
        move = movable_folder(path, [grant.real for grant in jail], pinned)
        if move is not None:
            moves |= dict.fromkeys((move[0], grant) for grant in jail if grant.real == move[1])
    return sorted(moves, key=lambda move: _depth(move[0]))


@dataclasses.dataclass(frozen=True, slots=True)
class _Copied:
    """The entry that a run hides again in a checkout of its own.

    Attributes:
        entry: The entry as the operator wrote it.
        root: The folder that has the entry's place in the checkout: the repository.
        checkout: The checkout.
    """

    entry: str
    root: pathlib.Path
    checkout: pathlib.Path


def _copied(cfg: config_model.Config, root: pathlib.Path, hidden: pathlib.Path) -> _Copied | None:
    """Return what a hidden path of a checkout elsewhere was copied from.

    Args:
        cfg: The config, with the copies after what the operator wrote.
        root: The workspace.
        hidden: The path of an entry.

    Returns:
        The first entry before it that ends in its place in the checkout; None for no copy.
    """
    checkout, real = paths.checkout_root(root), hidden.resolve()
    if checkout not in real.parents or launch.repository(root) == checkout:
        return None
    place = real.relative_to(checkout).parts
    for entry in cfg.sandbox.hide_paths:
        if pathlib.Path(entry) == hidden:
            break
        written = pathlib.Path(entry).resolve()
        if written.parts[-len(place) :] == place:
            return _Copied(entry, written.parents[len(place) - 1], checkout)
    return None


def _movable_entry_refusal(
    cfg: config_model.Config,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None,
    extra_reads: Sequence[tuple[pathlib.Path, str]],
) -> str | None:
    """Return the refusal for the first hidden entry that commands could give another meaning.

    Args:
        cfg: The resolved config.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        extra_reads: Read grants the caller adds to the config's, each with its source.

    Returns:
        The refusal, whose advice names an entry only where a start accepts it; else None.
    """
    if not cfg.sandbox.hide_paths:
        return None
    jails = jail_writes(cfg, root, worktree_git_dir)
    writable = {grant.real for jail in jails for grant in jail}
    pinned = pinned_paths(cfg, root)

    def settable(folder: pathlib.Path) -> bool:
        # A start refuses an entry that holds the workspace or a grant.
        regions = _grant_regions(cfg, root, "full", worktree_git_dir, extra_reads)
        granted = (root, *(region for region, _source, _writes in regions))
        return not any(region.resolve().is_relative_to(folder) for region in granted)

    def apart(real: pathlib.Path, region: pathlib.Path) -> str:
        return f"the {'folder' if tools_policy.is_folder(real) else 'file'} outside {region}."

    def of_copy(
        copied: _Copied, real: pathlib.Path, folder: pathlib.Path, grant: tools_policy.WriteGrant
    ) -> str:
        advice = f"Grant the folders below {grant.path} ({grant.key}) that commands write."
        if folder.is_relative_to(copied.checkout):
            # No grant is to blame: the repository gives the same advice for the entry itself.
            named = copied.root / folder.relative_to(copied.checkout)
            advice = f"Keep {apart(real, copied.root)}"
            if settable(folder) and settable(named):
                advice = f"Set the entry to {named}, or keep {apart(real, copied.root)}"
        return (
            f"sandbox.hide_paths entry {copied.entry} also covers this session's checkout, but its"
            f" copy {real} lies below a folder that commands can rename: {folder}. A renamed folder"
            f" would show the copy under a new name. {advice}"
        )

    for entry in cfg.sandbox.hide_paths:
        path = pathlib.Path(entry)
        real = path.resolve()
        moves = folder_moves(real, jails, pinned)
        link = changeable_link(path, writable, pinned)
        if link is not None:
            if not moves:
                advice = f"Set the entry to the path it leads to: {real}."
            elif settable(moves[0][0]):
                advice = f"Set the entry to the folder that holds what it leads to: {moves[0][0]}."
            else:
                advice = f"Keep {apart(real, moves[0][1].real)}"
            return (
                f"sandbox.hide_paths entry {entry} goes through a link that commands can change:"
                f" {link.link} -> {link.target}. A changed link would show the entry. {advice}"
            )
        if moves:
            folder, grant = moves[0]
            copied = _copied(cfg, root, path) if grant.key != _JAIL_HOME else None
            if copied is not None:
                return of_copy(copied, real, folder, grant)
            said = entry if real == path else f"{entry} ({real})"
            advice = f"Keep {apart(real, grant.real)}"
            if settable(folder):
                advice = f"Set the entry to {folder}, or keep {apart(real, grant.real)}"
            return (
                f"sandbox.hide_paths entry {said} lies below a folder that commands can rename:"
                f" {folder}. A renamed folder would show the entry under a new name. {advice}"
            )
    return None


def _private_folder_warnings(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None,
) -> list[str]:
    """Return the warnings for the private folders that commands can read, move or replace.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        One per exposed folder, and one per folder behind a link that commands can change in the
        workspace. Under `full` also one per folder and write grant that moves it.
    """
    out = [
        exposure_warning(hidden, region, source, writes=writes)
        for hidden, region, source, writes in unmaskable_exposures(
            cfg, isolation, root, worktree_git_dir
        )
    ]
    full, workspace = isolation == "full", root.resolve()
    # Below `full` nothing keeps commands from a hidden path or the git dirs in the workspace.
    pinned = pinned_paths(cfg, root) if full else ()
    # Without the workspace, the first of each: no grant is behind it, and its line comes first.
    jails = [jail[1:] for jail in jail_writes(cfg, root, worktree_git_dir)] if full else []
    commands = "commands" if isolation == "none" else "jailed commands"
    variables = ("XDG_CONFIG_HOME", "XDG_STATE_HOME")
    for private, variable in zip(paths.private_dirs(), variables, strict=True):
        real = private.resolve()
        link = changeable_link(private, (workspace,), pinned)
        if link is not None:
            out.append(
                f"{commands} can change the link {link.link} -> {link.target}, because it sits"
                f" inside the workspace {workspace}. A later run would then take what the link"
                f" leads to as agent6's folder. Set {variable} to a path that does not go through"
                " the workspace."
            )
        linked = set[tools_policy.WriteGrant]()
        for grant in dict.fromkeys(grant for jail in jails for grant in jail):
            link = changeable_link(private, (grant.real,), pinned)
            if link is not None:
                linked.add(grant)
                out.append(
                    f"jailed commands can change the link {link.link} -> {link.target}, because it"
                    f" sits inside {grant.path} ({grant.key}). A later run would then take what the"
                    f" link leads to as agent6's folder. Grant the folders below {grant.path} that"
                    " commands write."
                )
        cost = (
            " A command could also put another config in its place, which every later run loads,"
            " hooks and MCP servers included."
            if private == paths.global_config_dir()
            else ""
        )
        out += [
            f"jailed commands can rename {folder}, which holds {real}, because it sits inside"
            f" {grant.path} ({grant.key}). Every command a later run starts could then read what"
            " agent6 keeps there (provider keys, transcripts, notes, run history)."
            f"{cost} Grant the folders below {grant.path} that commands write."
            for folder, grant in folder_moves(real, jails, pinned)
            if grant not in linked
        ]
    return out


def check_hide_paths_support(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
    extra_reads: Sequence[tuple[pathlib.Path, str]] = (),
) -> str | None:
    """Return the refusal when a `[sandbox].hide_paths` entry cannot stay hidden here, else None.

    `hide_paths` is only ever explicit, so a listed entry a grant exposes refuses: at every
    jailed level an entry holding a grant, under `partial` also an entry inside one. Under `full`
    an entry that a command could move refuses too: a mask pins the name it lies on, and a later
    start looks for the entry at its old name. The always-hidden private dirs warn instead:
    granting a region holding them may be meant.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        extra_reads: Read grants the caller adds to the config's, each with its source.

    Returns:
        The refusal naming the first exposed entry and the region exposing it, else the first
        entry that commands could move; else None.
    """
    if isolation == "none":
        return None  # no jail masks anything; the file tools refuse alone
    listed = {pathlib.Path(p) for p in cfg.sandbox.hide_paths}
    exposures = unmaskable_exposures(cfg, isolation, root, worktree_git_dir, extra_reads)
    for hidden, region, source, _writes in exposures:
        if hidden not in listed:
            continue
        if region.resolve().is_relative_to(hidden.resolve()):
            return (
                f"sandbox.hide_paths lists {str(hidden)!r}, and {str(region)!r} ({source}) lies"
                " inside it: a grant inside a hidden path is bound through the mask and exposes"
                " that part of it. Drop the grant or the entry."
            )
        said = f"sandbox.hide_paths lists {str(hidden)!r}, which"
        copied = _copied(cfg, root, hidden) if source != _JAIL_HOME else None
        if copied is not None:
            said = (
                f"sandbox.hide_paths entry {copied.entry} also covers this session's checkout, and"
                f" its copy {hidden}"
            )
        return (
            f"{said} overlaps {str(region)!r} ({source}). Hiding a path that overlaps a grant"
            " requires sandbox.isolation = 'full', but this run resolved to 'partial'. Set"
            " sandbox.isolation = 'full', drop the entry, or move one of the two."
        )
    if isolation != "full":
        return None
    return _movable_entry_refusal(cfg, root, worktree_git_dir, extra_reads)


def check_skill_grants(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None,
    reach: skill_folders.SessionReach,
) -> None:
    """Check the session's read grants once the served skills and their files are known.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The linked worktree's git dir, when present.
        reach: The skill folders resolved for this command policy.

    Raises:
        JailUnavailableError: The grants expose a path the operator hid.
    """
    reads = tuple(
        (path, f"skill {name}") for name, skill in reach.listed.items() for path in skill.grants
    )
    if not reads:
        return
    refusal = check_hide_paths_support(cfg, isolation, root, worktree_git_dir, extra_reads=reads)
    if refusal is not None:
        raise jail_launcher.JailUnavailableError(refusal)


def mcp_network_refusal(
    name: str, srv: sandbox_config.MCPServerEntry, isolation: kinds.IsolationLevel
) -> str | None:
    """Return the refusal when the server named a network this host cannot give it, else None.

    A server's `none` or `session` network requires `full` `sandbox.isolation` and refuses
    below it, while `auto` degrades with a warning. The run's preflight and `agent6 check`
    both ask here, for each server a run starts.

    Args:
        name: The server's name under `[mcp.servers]`.
        srv: The server's config block.
        isolation: The resolved isolation level.

    Returns:
        The refusal for a `none` or `session` network below `full`, else None.
    """
    if isolation == "full" or srv.effective_network not in ("none", "session"):
        return None
    return (
        f"MCP server {name!r} sets sandbox.network = {srv.effective_network!r}. Keeping the"
        " server off the host network requires sandbox.isolation = 'full', but this host"
        f" resolved to {isolation!r}. Set its sandbox.network = 'auto' to run with a warning,"
        " or 'host' to accept the host network."
    )


def check_mcp_network_support(
    cfg: config_model.Config, isolation: kinds.IsolationLevel
) -> str | None:
    """Return the first network refusal among the servers a run starts, else None.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.

    Returns:
        The refusal, or None.
    """
    for name, srv in sorted(cfg.mcp.enabled_servers.items()):
        if (refusal := mcp_network_refusal(name, srv, isolation)) is not None:
            return refusal
    return None


# The way out a `container` refusal names besides a local level: agent6 installed in the container.
RUN_INSIDE_CONTAINER = "run agent6 inside the container"


def container_mcp_refusal(
    cfg: config_model.Config, name: str, srv: sandbox_config.MCPServerEntry
) -> str | None:
    """Return the refusal when a `container` run would start the server with no jail, else None.

    agent6 starts MCP servers on this host, and `container` resolves to `none` there.

    Args:
        cfg: The resolved config.
        name: The server's name under `[mcp.servers]`.
        srv: The server's config block.

    Returns:
        The refusal for a server agent6 would jail under `container`, else None.
    """
    if cfg.sandbox.isolation != "container" or not srv.jailed:
        return None
    return (
        f"MCP server {name!r} would run on this host with no sandbox: sandbox.isolation ="
        " 'container' confines commands in the container, and agent6 starts a spawned MCP"
        " server on this host. Set its sandbox.unconfined = true to accept that, or its"
        f" enabled = false, or {RUN_INSIDE_CONTAINER}."
    )


def check_container_mcp_servers(cfg: config_model.Config) -> str | None:
    """Return the first `container_mcp_refusal` among the servers a run starts, else None.

    Args:
        cfg: The resolved config.

    Returns:
        The refusal, or None.
    """
    for name, srv in sorted(cfg.mcp.enabled_servers.items()):
        if (refusal := container_mcp_refusal(cfg, name, srv)) is not None:
            return refusal
    return None


def check_workspace_packs(
    workspace: pathlib.Path, *, warn: Callable[[str], None] = app_reporter.STDIO_REPORTER.warn
) -> str | None:
    """Refuse a pack in the run's checkout or project before constructing its boundary.

    A pack that a session of the checkout wrote is set aside first (`pack.check_start`). A pack
    in a subfolder is the operator's to look after.

    Args:
        workspace: The run's workspace.
        warn: Receives the warning for each pack set aside.

    Returns:
        The refusal of the first pack that is left, or None.
    """
    try:
        pack.check_session_read(workspace, warn=warn)
    except errors.PackError as exc:
        return str(exc)
    return None


def below_top_refusal(workspace: pathlib.Path) -> str | None:
    """Return the refusal for a workspace that lies below the top of its checkout."""
    top = paths.checkout_root(workspace)
    if top == workspace.resolve():
        return None
    return (
        f"agent6 starts at the repository's top level, and this is a subdirectory of {top}."
        " Run it from there."
    )


def startup_refusal(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    workspace: pathlib.Path,
    *,
    worktree_git_dir: pathlib.Path | None = None,
    mcp_network: bool = True,
    cloned: bool = False,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> str | None:
    """Return the first workspace, network or config refusal a run applies before starting.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        workspace: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        mcp_network: Include per-server network checks; MCP diagnostics report them separately.
        cloned: The commands work in clones of the workspace, as a machine's states can.
        reporter: Receives the warning for a pack the checks set aside.

    Returns:
        The refusal, or None when the run may start.
    """
    return (
        below_top_refusal(workspace)
        or check_network_support(cfg, isolation)
        or config_refusal(
            cfg,
            isolation,
            workspace,
            worktree_git_dir=worktree_git_dir,
            mcp_network=mcp_network,
            cloned=cloned,
            reporter=reporter,
        )
    )


def config_refusal(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    workspace: pathlib.Path,
    *,
    worktree_git_dir: pathlib.Path | None = None,
    mcp_network: bool = True,
    cloned: bool = False,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> str | None:
    """Return the first refusal for a config this host cannot honor, else None.

    `startup_refusal` runs these checks after the run's network check.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        workspace: The workspace.
        worktree_git_dir: The linked worktree's git dir, when the session recorded one.
        mcp_network: Include each MCP server's network refusal; the MCP diagnostics leave
            it out, since they report that one per server.
        cloned: The commands work in clones of the workspace, as a machine's states can.
        reporter: Receives the warning for a pack the checks set aside.

    Returns:
        The refusal, or None when every check passes.
    """
    checks: tuple[Callable[[], str | None], ...] = (
        # The HOME check first: `check_hide_paths_support` builds the policy, which creates HOME.
        lambda: check_jail_home(cfg, isolation, workspace, worktree_git_dir),
        lambda: check_workspace_packs(workspace, warn=reporter.warn),
        lambda: check_container_mcp_servers(cfg),
        lambda: check_mcp_network_support(cfg, isolation) if mcp_network else None,
        lambda: (
            jail_launcher.local_memory_refusal(cfg.sandbox.memory_limit_mib)
            if cfg.sandbox.isolation != "container"
            else None
        ),
        # Before `check_hide_paths_support`, so a workspace under an entry gets its own refusal.
        lambda: check_workspace_outside_hidden_paths(cfg, workspace),
        # Before `check_hide_paths_support`, which builds a policy from the grants.
        lambda: check_grant_links(cfg, workspace),
        lambda: check_hide_paths_support(cfg, isolation, workspace, worktree_git_dir),
        lambda: check_grant_mounts(cfg, isolation, workspace, worktree_git_dir),
        lambda: check_write_grants_outside_git_dir(cfg, workspace, worktree_git_dir),
        lambda: check_workspace_outside_private_dirs(workspace),
        lambda: host_path.install_refusal(workspace),
        lambda: check_protect_git_support(
            cfg, isolation, workspace, worktree_git_dir, cloned=cloned
        ),
        lambda: check_protect_workspace_support(cfg, isolation),
        lambda: check_device_paths_support(cfg, isolation),
    )
    for check in checks:
        try:
            err = check()
        except jail_launcher.JailUnavailableError as exc:
            return str(exc)
        if err is not None:
            return err
    return None


def check_write_grants_outside_git_dir(
    cfg: config_model.Config, workspace: pathlib.Path, worktree_git_dir: pathlib.Path | None
) -> str | None:
    """Return the refusal for a write grant at or inside a linked worktree's git dir, else None.

    The jail protects paths under the workspace only, so the grant would let commands write there.
    A git dir found here serves this refusal alone: it grants no command a read.

    Args:
        cfg: The resolved config.
        workspace: The workspace, the linked worktree or a folder in it.
        worktree_git_dir: The git dir the session recorded; None finds the checkout's.

    Returns:
        The refusal naming the entry and the git dir; None also outside a linked worktree.
    """
    git_dir = worktree_git_dir or paths.linked_worktree_git_dir(paths.checkout_root(workspace))
    if git_dir is None:
        return None
    key, grants = "sandbox.extra_write_paths", tools_policy.resolve_grants(cfg, workspace)
    for path, real in grants.write:
        if real.is_relative_to(git_dir.resolve()):
            return (
                f"{key} entry {grants.configured(key, path)} lies inside the repository git dir"
                f" {git_dir}, which commands in a linked worktree must not write; remove the"
                " entry, or run from the repository itself."
            )
    return None


def check_network_support(cfg: config_model.Config, isolation: kinds.IsolationLevel) -> str | None:
    """Return the refusal when the network config needs what the isolation cannot give, else None.

    `session` and `listed` require `full` `sandbox.isolation` and refuse below it, while `auto`
    degrades with a warning.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.

    Returns:
        The refusal for `sandbox.network = "session"` or `"listed"` below `full`, else None.
    """
    if isolation == "full" or cfg.sandbox.network not in ("session", "listed"):
        return None
    if cfg.sandbox.network == "listed":
        shares = (
            "a container's network is the runtime's"
            if cfg.sandbox.isolation == "container"
            else f"under {isolation!r} a command shares this host's network"
        )
        return (
            f"sandbox.network = 'listed' requires sandbox.isolation = 'full': {shares}, so the"
            " proxy would be advice a command can skip. Set sandbox.isolation = 'full', or"
            " sandbox.network = 'auto' or 'host' to accept that network."
        )
    if cfg.sandbox.isolation == "container":
        return (
            "sandbox.network = 'session' requires sandbox.isolation = 'full': a container's"
            " network is the runtime's, not a run-private one. Set sandbox.network = 'auto' or"
            " 'host' to accept the container's network."
        )
    return (
        "sandbox.network = 'session' requires sandbox.isolation = 'full' to give the run its"
        f" own network, but this run resolved to {isolation!r}. Set sandbox.network = 'auto' to"
        " run with a warning, or 'host' to accept this host's network."
    )


def resolved_config_values(
    cfg: config_model.Config, cwd: pathlib.Path
) -> dict[str, config_view.Resolved]:
    """Return every config leaf whose effective value differs from its raw one.

    Args:
        cfg: The effective config.
        cwd: The folder a run would start in, whose AGENTS.md files and manifests are read.

    Returns:
        The values by leaf: the model settings a run works out, the verify and setup commands
        a run here reads with no model call, each with its file, the worktree base directory,
        and every `auto` sandbox leaf as this host resolves it. With no jail binary to probe,
        the sandbox leaves stay `auto`.
    """
    out = {
        leaf: config_view.Resolved(value)
        for leaf, value in registry.resolved_adaptive_values(cfg).items()
    }
    if (worker := cfg.models.resolve("worker")) is not None:
        limits = role_providers.resolve_compaction_thresholds(cfg, worker)
        out["compaction.drop_at_chars"] = config_view.Resolved(limits.drop_at_chars)
        out["compaction.summarize_at_chars"] = config_view.Resolved(limits.summarize_at_chars)
        out["compaction.keep_recent_chars"] = config_view.Resolved(limits.keep_recent_chars)
    if cfg.harness.verify.auto and (gate := worktree_setup.inferred_gate(cfg, cwd)).argv:
        out["harness.verify.command"] = config_view.Resolved(gate.argv, gate.source)
    if cfg.git.worktree.setup_command == "auto" and (
        stated := worktree_setup.stated_setup(cfg, cwd)
    ):
        out["git.worktree.setup_command"] = config_view.Resolved(*stated)
    out["git.worktree.base_dir"] = config_view.Resolved(str(worktrees.base_dir(cfg, cwd)))
    if cfg.sandbox.isolation == "container":
        return out  # nothing is probed or started for a listing; the start block says what runs
    try:
        selected = detect.resolve_isolation(cfg.sandbox.isolation, detect.probed_environment())
    except (jail_launcher.JailBinaryError, detect.IsolationUnavailableError):
        return out
    for control in target_policy.effective_controls(cfg, selected):
        if control.configured == "auto":
            out[control.leaf] = config_view.Resolved(control.effective)
    for name, srv in cfg.mcp.servers.items():
        if srv.jailed and srv.sandbox is not None and srv.sandbox.network == "auto":
            # A jail below `full` has no network of its own: the server shares the host's.
            leaf = f"mcp.servers.{name}.sandbox.network"
            out[leaf] = config_view.Resolved("none" if selected == "full" else "host")
    return out
