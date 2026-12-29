# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one description of what a confined child may do.

`dispatch` (commands) and `mcp_client` (servers) both build their policy here.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import stat
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from agent6 import child_env, kinds, path_safety, paths
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail_launcher, proxy, tool_paths
from agent6.tools import result_format, target_policy

# `full`'s default HOME: the launcher creates it inside the run's private /tmp tmpfs.
JAIL_TMP_HOME = pathlib.Path("/tmp/agent6-home")  # noqa: S108 - resolved inside the jail
# Commands write the host's /tmp at every level but `full`, so a link there can be re-pointed.
HOST_TMP = pathlib.Path("/tmp").resolve()  # noqa: S108
_TOOL_PATHS = "sandbox.tool_paths"
_READ_PATHS = "sandbox.extra_read_paths"
_WRITE_PATHS = "sandbox.extra_write_paths"

# What a TLS client reads to verify a server.
_CA_STORE = ("/etc/ssl", "/etc/pki", "/etc/ca-certificates")
# What a resolver and a TLS client read: the resolver settings and the CA store.
_HOST_NETWORK_FILES = ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", *_CA_STORE)
_PROXY_URL = f"http://127.0.0.1:{proxy.LISTEN_PORT}"
# A `listed` command's way out. Loopback stays direct, for a dev server another command started.
LISTED_ENV = {
    "HTTPS_PROXY": _PROXY_URL,
    "HTTP_PROXY": _PROXY_URL,
    "https_proxy": _PROXY_URL,
    "http_proxy": _PROXY_URL,
    "NO_PROXY": "127.0.0.1,localhost,::1",
    "no_proxy": "127.0.0.1,localhost,::1",
    # Without it Node ignores the proxy variables and looks names up itself.
    "NODE_USE_ENV_PROXY": "1",
}


def host_network_reads() -> tuple[pathlib.Path, ...]:
    """Return the files a child on the host network reads to resolve names and verify TLS.

    Returns:
        Those that exist on this host, each followed by the file it points to when it is a
        symlink (a resolver file often points into `/run`): `full` binds the name the resolver
        opens, and Landlock needs the real file.
    """
    return _existing(_HOST_NETWORK_FILES)


def ca_store_reads() -> tuple[pathlib.Path, ...]:
    """Return the CA store a `listed` command verifies a server with, as `host_network_reads`."""
    return _existing(_CA_STORE)


def _existing(names: tuple[str, ...]) -> tuple[pathlib.Path, ...]:
    """Return the names that exist on this host, each followed by its target when a symlink."""
    out: dict[pathlib.Path, None] = {}
    for name in names:
        path = pathlib.Path(name)
        if path.exists():
            out[path] = None
            out[path.resolve()] = None
    return tuple(out)


def persistent_jail_home(
    config: config_model.Config,
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    worktree_git_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the persistent HOME a jailed command gets, or None where `JAIL_TMP_HOME` applies.

    `partial` gets the repository's `agent6.paths.jail_cache_home`; `full` (a private /tmp) and
    `none` (the operator's own HOME) opt into it with `[sandbox].home = "cache"`. `jail_policy`
    creates it and grants it read-write at its real
    path. A working tree agent6 made for a repository (a worktree, a child's clone, a machine
    state's clone) gets that repository's HOME, so a warmed tool cache serves all of them.

    Args:
        config: The run's config.
        isolation: The resolved isolation level.
        root: The workspace.
        worktree_git_dir: The recorded repository git dir of a session in a linked worktree.
            It names the repository; the worktree's own `.git` pointer never does, since a
            jailed command can rewrite it under `partial` and aim HOME at another repository's.

    Returns:
        The repository's persistent HOME, or None.
    """
    if target_policy.jail_home_kind(config, isolation) != "cache":
        return None
    if worktree_git_dir is not None and worktree_git_dir.name == ".git":
        return paths.jail_cache_home(worktree_git_dir.parent)
    # Named by where agent6 put the tree, which no jailed command can move: the first
    # directory below the workspace base directory is the owning repository's id.
    base = paths.worktree_base(config.git.worktree.base_dir)
    try:
        owner = root.resolve().relative_to(base.resolve()).parts[:1]
    except ValueError:
        owner = ()
    if owner:
        return paths.jail_cache_home_of(owner[0])
    return paths.jail_cache_home(paths.checkout_root(root))


def jail_home_refusal(home: pathlib.Path) -> str | None:
    """Return why a path cannot be the jail's persistent HOME, or None when it can.

    An absent path is fine (`jail_policy` creates it). Refused: a symlink, a non-directory,
    another user's directory, a mode with any group or other bit (a jailed command may chmod
    the dir, and an open one lets another local user plant what the next run consumes; checked
    on every build, never restored), or a path inside an agent6-private dir, which the `full`
    mask would re-bind writable. Checked on resolved paths so a symlinked ancestor cannot dodge
    it; the config validator refuses the same for `extra_write_paths`.

    Args:
        home: The persistent HOME `persistent_jail_home` returned.

    Returns:
        The refusal, naming the path and the problem; None when the path can be the HOME.
    """
    real = home.resolve()
    for private in paths.private_dirs():
        if real.is_relative_to(private.resolve()):
            where = "" if real == home else f" (really {str(real)!r})"
            return (
                f"the jail's HOME {str(home)!r}{where} is inside agent6's private dir"
                f" {str(private)!r} (secrets/state). Point XDG_CACHE_HOME elsewhere."
            )
    try:
        st = os.lstat(home)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"the jail's HOME {str(home)!r} cannot be read: {exc}"
    uid = paths.effective_user().uid
    mode = stat.S_IMODE(st.st_mode)
    fix = "Remove it, or point XDG_CACHE_HOME at a directory of your own."
    if stat.S_ISLNK(st.st_mode):
        problem = (
            f"is a symlink (to {str(home.readlink())!r}): jailed commands would write through it"
        )
    elif not stat.S_ISDIR(st.st_mode):
        problem = "is not a directory"
    elif st.st_uid != uid:
        problem = (
            f"is owned by uid {st.st_uid}, not you (uid {uid}):"
            " another user's directory is never bound"
        )
    elif mode & 0o077:
        problem = (
            f"has mode {mode:04o}, open to other users, who could plant a ~/.gitconfig or"
            " cache content for the next jailed run"
        )
        fix = f"Run: chmod 700 {home}"
    else:
        return None
    return f"the jail's HOME {str(home)!r} {problem}. {fix}"


@dataclasses.dataclass(frozen=True, slots=True)
class LinkStop:
    """The link that stopped a walk.

    Attributes:
        link: The link, in the folder the walk met it in.
        target: The path it names, made absolute.
    """

    link: pathlib.Path
    target: pathlib.Path


def system_link(folder: pathlib.Path, link: pathlib.Path) -> bool:
    """Return whether the system keeps the user from changing a link.

    `os.access` is the kernel's own answer: it covers group membership, access lists and a
    read-only mount. It says root can write, so a run as root follows no link.

    Args:
        folder: The folder that holds the link, every link on its own path followed.
        link: The link.

    Returns:
        True when root owns the link and the folder, and the user cannot write the folder.
    """
    try:
        owners = (os.lstat(link).st_uid, os.lstat(folder).st_uid)
    except OSError:
        return False
    return owners == (0, 0) and not os.access(folder, os.W_OK)


def walk_links(
    path: pathlib.Path, follows: Callable[[pathlib.Path, pathlib.Path], bool] = system_link
) -> pathlib.Path | LinkStop:
    """Resolve a path from its root, part by part, through each link `follows` accepts.

    Args:
        path: The path, `~` expanded.
        follows: Whether to follow a link, asked with its folder and the link.

    Returns:
        The resolved path, a part that does not exist kept as spelled; or the first link that
        `follows` refuses, or the 41st link met.
    """
    at = pathlib.Path(path.anchor)
    ahead = [*reversed(path.parts[1:] if path.anchor else path.parts)]
    followed = 0
    while ahead:
        name = ahead.pop()
        if name == "..":
            at = at.parent
            continue
        step = at / name
        try:
            target = pathlib.PurePosixPath(step.readlink())
        except OSError:
            at = step  # no link
            continue
        # The kernel gives up after 40 links too.
        if followed == 40 or not follows(at, step):
            return LinkStop(step, pathlib.Path(os.path.normpath(at / target)))
        followed += 1
        if target.is_absolute():
            at = pathlib.Path(target.anchor)
        ahead += reversed(target.parts[1:] if target.is_absolute() else target.parts)
    return at


@dataclasses.dataclass(frozen=True, slots=True)
class StoppedGrant:
    """A configured path in no grant, because the user can change a link on its way.

    Attributes:
        key: The dotted config key that lists it.
        entry: The entry as configured.
        link: The link.
        target: The path the link names, made absolute.
        real: The path the whole entry resolves to.
    """

    key: str
    entry: str
    link: pathlib.Path
    target: pathlib.Path
    real: pathlib.Path

    def line(self) -> str:
        """Return the refusal a start gives for the entry."""
        return (
            f"{self.key} entry {self.entry} goes through a link you can change: {self.link} ->"
            f" {self.target}. A changed link would decide what commands reach. Set the entry to"
            f" the path it leads to: {self.real}."
        )

    def skip_line(self) -> str:
        """Return the warning a start gives for a default `sandbox.tool_paths` entry it leaves out.

        Returns:
            The warning; it says to add the folder to PATH where the fixed PATH names the entry.
        """
        fixed = tool_paths.fixed_path().split(os.pathsep)
        named = str(pathlib.Path(self.entry).expanduser()) in fixed
        return (
            f"{self.key} default entry {self.entry} is not granted: it goes through a link you"
            f" can change: {self.link} -> {self.target}. To run its programs in the jail, put"
            f" {self.real} in its place in {self.key}{', and add it to PATH' if named else ''}."
        )


@dataclasses.dataclass(frozen=True, slots=True)
class DroppedGrant:
    """A configured grant a run leaves out.

    Attributes:
        key: The dotted config key that lists it.
        path: The configured path.
        real: The path it resolves to.
        region: The writable region it sits inside, where a jailed command can re-point it.
        shared: The region is one another state of the machine writes, not this run's own.
    """

    key: str
    path: pathlib.Path
    real: pathlib.Path
    region: pathlib.Path
    shared: bool = False

    def line(self) -> str:
        """Return the sentence a run prints for the grant at its start."""
        where = "" if self.real == self.path else f" (it resolves to {self.real})"
        if self.shared:
            who = "the machine's jailed commands"
        else:
            who = "this run's commands" if self.region == HOST_TMP else "jailed commands"
        pin = " Set sandbox.isolation = 'full' to keep it." if self.region == HOST_TMP else ""
        if self.real == self.region:
            return (
                f"{self.key} entry {self.path}{where} is not granted on its own: it is"
                f" {self.region} itself, which the run already holds, and a second bind of it"
                " would lack the protections the first carries."
            )
        # A link inside the region that leads out: what it held is not part of the region.
        still = (
            f" What it holds stays reachable as part of {self.region}."
            if path_safety.path_within(self.real, self.region)
            else f" Grant {self.real} by its own path."
        )
        if self.shared:
            still = f" Grant {self.region} itself to this state instead."
        elif self.region == HOST_TMP and path_safety.path_within(self.real, self.region):
            still = f" Jailed commands still reach it through {self.region}; file tools do not."
        return (
            f"{self.key} entry {self.path}{where} is not granted on its own: it sits"
            f" inside {self.region}, which {who} write, so a command could point it"
            f" anywhere.{still}{pin}"
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Grants:
    """The config's path grants as one run holds them, resolved once.

    Every jail launch and the file tools bind these same directories for the whole run: a
    grant resolved per launch follows whatever a link on its way points to at that moment.

    Attributes:
        read: Each read grant kept, as (configured path, resolved path).
        write: Each write grant kept, the same way.
        tools: Each `sandbox.tool_paths` folder in use, the same way: commands read and run
            what it holds, and the file tools do not.
        dropped: The grants left out.
        stopped: The entries in no grant, which a start refuses.
        skipped: The default `sandbox.tool_paths` entries left out for a link the user can
            change, which a start warns of.
        names: For each entry in a system folder that leads out of these folders, and each linked
            write grant that holds the workspace, its key, its resolved path and its configured
            path. The pair of such a grant holds the resolved path twice.
    """

    read: tuple[tuple[pathlib.Path, pathlib.Path], ...] = ()
    write: tuple[tuple[pathlib.Path, pathlib.Path], ...] = ()
    tools: tuple[tuple[pathlib.Path, pathlib.Path], ...] = ()
    dropped: tuple[DroppedGrant, ...] = ()
    stopped: tuple[StoppedGrant, ...] = ()
    skipped: tuple[StoppedGrant, ...] = ()
    names: tuple[tuple[str, pathlib.Path, pathlib.Path], ...] = ()

    def configured(self, key: str, path: pathlib.Path) -> pathlib.Path:
        """Return the configured path of a grant.

        Args:
            key: The dotted config key that lists it.
            path: The first path of its pair.

        Returns:
            The path under which the key lists the grant.
        """
        return next((name for k, real, name in self.names if (k, real) == (key, path)), path)


@dataclasses.dataclass(frozen=True, slots=True)
class WriteGrant:
    """A folder a config key lets a session's commands, or one of its MCP servers, write.

    Attributes:
        key: The dotted config key that lists it.
        path: The configured path, `~` expanded.
        real: The path it resolves to.
    """

    key: str
    path: pathlib.Path
    real: pathlib.Path


def write_grants(
    config: config_model.Config, root: pathlib.Path, grants: Grants
) -> tuple[WriteGrant, ...]:
    """Return each write grant of a session, with the config key that grants it.

    A jailed MCP server's own grants count: the model drives the server through its calls.
    Each server's grants resolve by the rule its jail uses, so a grant it drops is left out.

    Args:
        config: The session's config, for `[mcp.servers]`.
        root: The workspace root.
        grants: The session's resolved grants.

    Returns:
        The `sandbox.extra_write_paths` grants, then each enabled jailed server's, by name.
    """
    out = [
        WriteGrant(_WRITE_PATHS, grants.configured(_WRITE_PATHS, path), real)
        for path, real in grants.write
    ]
    for name, srv in sorted(config.mcp.enabled_servers.items()):
        if not srv.jailed or srv.sandbox is None:
            continue
        sb = srv.sandbox
        listed = {pathlib.Path(p).expanduser() for p in sb.extra_write_paths}
        kept = resolve_grants(
            config, root, server=(name, sb.extra_read_paths, sb.extra_write_paths)
        )
        key = f"mcp.servers.{name}.{_WRITE_PATHS}"
        named = ((kept.configured(key, path), real) for path, real in kept.write)
        out += [WriteGrant(key, path, real) for path, real in named if path in listed]
    return tuple(dict.fromkeys(out))


def startup_isolation(requested: str) -> kinds.IsolationLevel | None:
    """Return the level a start resolves `sandbox.isolation` to on this host.

    A check that runs before a start selects its level reads it here: the same resolver over
    the same probe, which is cached for the process, so the two agree.

    Args:
        requested: `sandbox.isolation`, with the invocation's flags applied.

    Returns:
        The level; None where the host cannot provide it, and the start then refuses.
    """
    if requested in ("none", "container"):
        return "none"  # no host probe decides either, so a listing starts nothing
    try:
        return detect.resolve_isolation(requested, detect.probed_environment())
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError):
        return None


def resolved_isolation(requested: str) -> str:
    """Return the level the run would get on this host; an unhonourable one as requested."""
    return startup_isolation(requested) or requested


def resolve_grants(
    config: config_model.Config,
    root: pathlib.Path,
    *,
    server: tuple[str, Sequence[str], Sequence[str]] | None = None,
    shared_writes: Sequence[pathlib.Path] = (),
) -> Grants:
    """Resolve `sandbox.tool_paths`, `extra_read_paths` and `extra_write_paths`, once for a run.

    An entry resolves through `walk_links`. One that goes through a link the user can change is
    stopped, and is in no grant: whoever changes the link would decide what the grant names.
    A default `sandbox.tool_paths` entry with such a link is skipped instead.

    A tool folder that does not exist, or that lies in a region this run writes, is left out:
    the commands hold the region already.

    A grant spelled or resolving inside a region the run writes (the workspace root, a write
    grant), or that is one of them under another name, is dropped: a jailed command can swap a
    component there for a symlink out of every grant, and an alias of the workspace would be
    bound without its read-only `.git`. `/tmp` is such a region unless the run would be `full`
    on this host, where `/tmp` is private. Jailed commands still reach a dropped grant's
    contents through `/tmp`; file tools do not.

    A region another state of the same machine writes counts the same way, since that state's
    commands plant links there too; the region itself stays grantable, because replacing it
    needs a write on its parent.

    A jail shows a system folder as the host has it, links included, and nothing is mounted behind
    such a link. An entry spelled there that leads out of these folders is granted at its resolved
    path.

    A write grant above the workspace that is spelled through a link is granted at its resolved
    path too: at its configured one a jail would show the workspace a second time, without its
    read-only mounts.

    Args:
        config: The run's config.
        root: The workspace root.
        server: An MCP server's own grants, as (name, read paths, write paths), resolved with
            the config's by the same rule; its write paths are writable regions too.
        shared_writes: The write regions the machine's other states hold.

    Returns:
        The grants kept, each with its resolved path, the grants dropped and the entries stopped.
    """
    sb = config.sandbox
    # Each group: the dotted key that lists it, whether it grants writes, its entries.
    groups: list[tuple[str, bool, Sequence[str]]] = [
        (_READ_PATHS, False, sb.extra_read_paths),
        (_WRITE_PATHS, True, sb.extra_write_paths),
    ]
    if server is not None:
        name, reads, writes = server
        groups += [
            (f"mcp.servers.{name}.{_READ_PATHS}", False, reads),
            (f"mcp.servers.{name}.{_WRITE_PATHS}", True, writes),
        ]
    fixed = (root.resolve(),)
    if resolved_isolation(sb.isolation) != "full":
        fixed += (HOST_TMP,)
    walked, stopped, skipped = _walk_entries(((_TOOL_PATHS, False, sb.tool_paths), *groups))
    # Two passes: a write grant the fixed regions drop is no region for the others, so a
    # grant of its target's child is not shadowed by a region the run never holds.
    surviving = tuple(
        inside[0]
        for _key, writes, path, inside in walked
        if writes and dropped_by(path, inside, True, fixed) is None
    )
    own = (*fixed, *surviving)
    shared = tuple(s for s in (p.resolve() for p in shared_writes) if s not in own)
    regions = (*own, *shared)
    kept: dict[bool, list[tuple[pathlib.Path, pathlib.Path]]] = {False: [], True: []}
    tools: list[tuple[pathlib.Path, pathlib.Path]] = []
    dropped: list[DroppedGrant] = []
    names: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    for key, writes, path, inside in walked:
        real = inside[0]
        if key == _TOOL_PATHS:
            if not is_folder(real) or dropped_by(path, inside, False, own) is not None:
                continue
        elif (drop := dropped_by(path, inside, writes, regions, shared=shared)) is not None:
            dropped.append(dataclasses.replace(drop, key=key))
            continue
        leaves = tool_paths.in_system_bind(path) and not tool_paths.in_system_bind(real)
        holds = writes and path != real and fixed[0].is_relative_to(real)
        if leaves or holds:
            names.append((key, real, path))
        held = tools if key == _TOOL_PATHS else kept[writes]
        held.append((real if leaves or holds else path, real))
    return Grants(
        read=tuple(kept[False]),
        write=tuple(kept[True]),
        tools=tuple(dict.fromkeys(tools)),
        dropped=tuple(dropped),
        stopped=tuple(stopped),
        skipped=tuple(skipped),
        names=tuple(names),
    )


def _walk_entries(
    groups: Sequence[tuple[str, bool, Sequence[str]]],
) -> tuple[
    list[tuple[str, bool, pathlib.Path, tuple[pathlib.Path, ...]]],
    list[StoppedGrant],
    list[StoppedGrant],
]:
    """Walk each configured entry, and set aside those a link of the user's stops.

    Args:
        groups: Per config key: its dotted name, whether it grants writes, its entries.

    Returns:
        The entries that stand, each as its key, whether it grants writes, its path, and what
        the path and each folder above it resolve to; then the entries a start refuses; then
        the default `sandbox.tool_paths` entries that exist and are skipped.
    """
    walked: list[tuple[str, bool, pathlib.Path, tuple[pathlib.Path, ...]]] = []
    stopped: list[StoppedGrant] = []
    skipped: list[StoppedGrant] = []
    for key, writes, listed in groups:
        for entry in listed:
            path = pathlib.Path(entry).expanduser()
            ends = [walk_links(step) for step in (path, *path.parents)]
            if not isinstance(stop := ends[0], LinkStop):
                reals = tuple(end for end in ends if isinstance(end, pathlib.Path))
                walked.append((key, writes, path, reals))
                continue
            # The advice alone follows the link: the path to write in the entry's place.
            left_out = StoppedGrant(key, entry, stop.link, stop.target, path.resolve())
            if key != _TOOL_PATHS or entry not in sandbox_config.DEFAULT_TOOL_PATHS:
                stopped.append(left_out)
            elif left_out.real.exists():
                skipped.append(left_out)
    return walked, stopped, skipped


def is_folder(path: pathlib.Path) -> bool:
    """Return whether a resolved path is a folder, following no link."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def dropped_by(
    path: pathlib.Path,
    inside: Sequence[pathlib.Path],
    writes: bool,
    regions: tuple[pathlib.Path, ...],
    *,
    shared: tuple[pathlib.Path, ...] = (),
) -> DroppedGrant | None:
    """Return why a grant is dropped against the writable regions, or None when it is kept.

    Args:
        path: The configured grant, `~` expanded.
        inside: The path it resolves to, then the path each folder above it, as spelled,
            resolves to.
        writes: The grant is a write grant.
        regions: The resolved writable regions, the workspace root first.
        shared: The regions among them that other states write, not this run.

    Returns:
        The drop with an empty key, which the caller fills; None when the grant stands.
    """
    real = inside[0]
    # Inside a region by its spelling (an ancestor resolves into one) or by its target, or
    # the region itself under another name; a write grant is not inside itself, and a grant
    # of a region another state writes is that region.
    others = tuple(
        w for w in regions if not (w == real and w != regions[0] and (writes or w in shared))
    )
    region = next((w for w in others if any(path_safety.path_within(p, w) for p in inside)), None)
    if region is None:
        return None
    return DroppedGrant(key="", path=path, real=real, region=region, shared=region in shared)


def workspace_for(
    config: config_model.Config,
    root: pathlib.Path,
    *,
    memory_dir: pathlib.Path | None = None,
    grants: Grants | None = None,
) -> path_safety.Workspace:
    """Build the in-process file boundary for a run.

    The tools are the front door of the file axis (an untrusted model reaches files through
    them with no approval) and the jail is the fence that stops a command working around it.
    Both read the same hidden set (`agent6.paths.hidden_paths`), so the two cannot disagree.
    Derived from config values, never from the isolation level: a degradation must never widen
    what the tools may touch. A grant `resolve_grants` drops reads as outside the boundary, and
    `jail_policy` leaves it out of the mounts.

    Args:
        config: The run's config.
        root: The workspace root.
        memory_dir: The per-repo memory dir for the in-process tools; the jail never mounts it.
        grants: The run's resolved grants; resolved here when None.

    Returns:
        The workspace.
    """
    denied = paths.hidden_paths(pathlib.Path(p) for p in config.sandbox.hide_paths)
    if grants is None:
        grants = resolve_grants(config, root)
    readable = tuple(real for _path, real in grants.read)
    writable = tuple(real for _path, real in grants.write)
    mem = (
        (memory_dir.resolve(),) if memory_dir is not None and config.harness.memory != "off" else ()
    )
    return path_safety.Workspace(
        root=root.resolve(),
        denied=tuple(p.resolve() for p in denied),
        # Write implies read, matching the grants the jail mounts.
        read_roots=(*readable, *writable, *mem),
        write_roots=(*writable, *mem) if config.harness.memory == "write" else writable,
        exempt=mem,
    )


def _home_for(
    config: config_model.Config, isolation: kinds.IsolationLevel, persistent: pathlib.Path | None
) -> str:
    """Return the HOME a command gets: persistent, the operator's own, or the jail's tmpfs."""
    if persistent is not None:
        return str(persistent)
    if target_policy.jail_home_kind(config, isolation) == "host":
        return str(pathlib.Path.home())  # nothing confines the command: its HOME is the operator's
    return str(JAIL_TMP_HOME)


def command_temp(
    isolation: kinds.IsolationLevel, name: str = "exec"
) -> tempfile.TemporaryDirectory[str] | None:
    """Create caller-owned command storage; full isolation uses the jail's /tmp.

    Args:
        isolation: The resolved isolation level.
        name: The session name, or exec for an operator command.

    Returns:
        A temporary directory to clean up when its commands end, or None under full isolation.
    """
    if isolation == "full":
        return None
    root = tempfile.gettempdir()
    # The id's first 12 characters keep the directory recognisable; a root over 32 bytes (a
    # nested run's TMPDIR) would leave a socket name no room under the 108-byte Unix path limit.
    if len(os.fsencode(root)) > 32:
        root = "/tmp"  # noqa: S108 - TemporaryDirectory creates private, random storage here
    return tempfile.TemporaryDirectory(prefix=f"agent6-{name[:12]}-", dir=root)


def command_env(config: config_model.Config, isolation: kinds.IsolationLevel) -> dict[str, str]:
    """Build the environment the model's commands inherit before the policy sets its values.

    Args:
        config: The run's config.
        isolation: The resolved local isolation level.

    Returns:
        The unjailed environment at `none`, otherwise the allowed variables.
    """
    if isolation == "none":
        return child_env.unjailed_env({})
    env = result_format.passthrough_env()
    env.update({k: os.environ[k] for k in config.sandbox.pass_env if k in os.environ})
    return env


def grant_sources(
    paths: Iterable[pathlib.Path], resolved: Mapping[pathlib.Path, pathlib.Path]
) -> tuple[tuple[pathlib.Path, pathlib.Path], ...]:
    """Return the `JailPolicy.grant_sources` of the paths a jail grants.

    Args:
        paths: The granted paths.
        resolved: What each path that agent6 has checked resolved to. It is never resolved
            again, which would follow a link made since; the launcher refuses such a path.

    Returns:
        Each path that resolves to another one, once, with that one.
    """
    reals = {path: resolved[path] if path in resolved else path.resolve() for path in paths}
    return tuple((path, real) for path, real in reals.items() if path != real)


def _home_links(
    config: config_model.Config, isolation: kinds.IsolationLevel, grants: Grants
) -> tuple[tuple[pathlib.Path, pathlib.Path], ...]:
    """Return the `JailPolicy.home_links` of the config's grants below the operator's home.

    Args:
        config: The run's config. An MCP server's own grants are not in its two keys.
        isolation: The resolved isolation level.
        grants: The grants the jail holds.

    Returns:
        Per grant, its place below the home, found by its path in the jail or else by the path it
        resolved to, and its path in the jail. The home itself has none, nor has a grant below
        another one, which that one's link shows. Empty at `none` and in the operator's own HOME.
    """
    if isolation == "none" or target_policy.jail_home_kind(config, isolation) == "host":
        return ()
    sb = config.sandbox
    listed = {pathlib.Path(p) for p in (*sb.extra_read_paths, *sb.extra_write_paths)}
    home = pathlib.Path.home()
    real_home = home.resolve()
    places: dict[pathlib.Path, pathlib.Path] = {}
    keyed = ((_READ_PATHS, grants.read), (_WRITE_PATHS, grants.write))
    for key, path, real in ((key, *pair) for key, pairs in keyed for pair in pairs):
        if grants.configured(key, path) not in listed:
            continue
        if path.is_relative_to(home):
            places.setdefault(path.relative_to(home), path)
        elif real.is_relative_to(real_home):
            places.setdefault(real.relative_to(real_home), path)
    places.pop(pathlib.Path(), None)  # the home itself
    return tuple(
        (place, path) for place, path in places.items() if places.keys().isdisjoint(place.parents)
    )


def first_level(root: pathlib.Path, path: pathlib.Path) -> pathlib.Path:
    """Return what a `full` jail binds read-only so that a path in the workspace keeps its name.

    A mount pins its own name and no folder above it.

    Args:
        root: The workspace, resolved.
        path: The path in it, resolved.

    Returns:
        The path directly below the workspace that holds the path, or is it.
    """
    return root.joinpath(*path.relative_to(root).parts[:1])


def git_protected(root: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Return what a `full` jail binds read-only so that no command writes the git dirs.

    Args:
        root: The workspace.

    Returns:
        `.git`, which can be missing or a link, then the `first_level` of each of `paths.git_dirs`
        that lies in the workspace.
    """
    real = root.resolve()
    dirs = paths.git_dirs(paths.checkout_root(real))
    kept = [first_level(real, git_dir) for git_dir in dirs if real in git_dir.parents]
    return tuple(dict.fromkeys((real / ".git", *kept)))


def git_file_read_only(root: pathlib.Path, isolation: kinds.IsolationLevel | None) -> bool:
    """Return whether no command of a run writes the repository that a `.git` file names.

    Commands get a read grant on the repository of a linked worktree. Where it lies in the
    workspace, which they write, only the mount that `full` makes for the grant holds.

    Args:
        root: The workspace.
        isolation: The run's isolation level, one that has a jail.

    Returns:
        True where `.git` is such a file, whatever `sandbox.protect_git` resolves to.
    """
    real = root.resolve()
    inside = any(real in git_dir.parents for git_dir in paths.git_dirs(real))
    return (real / ".git").is_file() and (isolation == "full" or not inside)


def jail_policy(
    root: pathlib.Path,
    config: config_model.Config,
    isolation: kinds.IsolationLevel,
    argv: tuple[str, ...],
    *,
    timeout_s: float | None = None,
    extra_ro_paths: tuple[pathlib.Path, ...] = (),
    extra_rw_paths: tuple[pathlib.Path, ...] = (),
    extra_protect_paths: tuple[pathlib.Path, ...] = (),
    network: kinds.NetworkMode | None = None,
    env_base: dict[str, str] | None = None,
    search_path: str | None = None,
    temp_dir: pathlib.Path | None = None,
    worktree_git_dir: pathlib.Path | None = None,
    grants: Grants | None = None,
) -> kinds.JailPolicy:
    """Build the sandbox policy every LLM-influenced argv runs under.

    One owner, so a foreground command, a detached one, the baseline gate re-run and a spawned
    MCP server get the same protect paths, tool mounts and memory cap. Callers name only
    what is extra: the system dirs, the operator's tool dirs and a writable HOME are here.

    Args:
        root: The workspace root, the child's cwd.
        config: The run's config.
        isolation: The resolved isolation level.
        argv: The command.
        timeout_s: The child's wall-clock limit; the policy's default when None.
        extra_ro_paths: Real paths granted read-only beyond the config's. The launcher refuses
            one that became a link since the caller resolved it.
        extra_rw_paths: Paths granted read-write beyond the config's.
        extra_protect_paths: Paths re-bound read-only beyond `git_protected`.
        network: A caller's own network answer; see `resolve_network`.
        env_base: The child's env instead of the passthrough set; the jail defaults (PATH, HOME,
            the `[git.commit]` identity, the uv and bytecode settings) apply either way.
        search_path: The child's PATH. None keeps the fixed PATH for agent6 and MCP servers.
        temp_dir: The caller-owned temporary directory for command files.
        worktree_git_dir: The repository git dir recorded at session start or when agent6
            added the worktree, granted read-only while `paths.linked_worktree_git_dir` names
            it: the checkout's `.git` access record, else its `.git` file. A linked worktree
            with no record gets no grant.
        grants: The run's resolved grants, so every launch of the run binds the same
            directories; resolved here when None, for a policy built once.

    Returns:
        The policy.

    Raises:
        JailUnavailableError: The workspace or a write grant is `/` under a jail, the
            persistent HOME is refused or cannot be created, or `paths.linked_worktree_git_dir`
            names another git dir (a rewritten pointer grants nothing).
    """
    if grants is None:
        grants = resolve_grants(config, root)
    _refuse_whole_filesystem(
        isolation, root, (*grants.write, *((path, path.resolve()) for path in extra_rw_paths))
    )
    network = target_policy.resolve_network(config, isolation, override=network)
    protect_paths: list[pathlib.Path] = []
    # A writable `.git` lets a jailed command plant a clean filter that the auto-commit runs on
    # the host. `full` re-binds `.git` read-only, which needs a mount namespace; `partial` has only
    # Landlock, whose recursive root grant cannot exclude `.git` without costing every top-level
    # write. The in-process edit tools refuse `.git` writes at every level.
    if config.protects_git and isolation == "full":
        protect_paths.extend(git_protected(root))
    protect_paths.extend(extra_protect_paths)
    policy_kwargs: dict[str, Any] = {}
    if timeout_s is not None:
        policy_kwargs["timeout_s"] = timeout_s
    env = result_format.passthrough_env() if env_base is None else dict(env_base)
    # HOME is forced like PATH: the operator's HOME is not in the jail, and toolchains need a
    # writable cache root under it (go-build, CARGO_HOME, uv).
    persistent = persistent_jail_home(config, isolation, root, worktree_git_dir)
    if persistent is not None:
        # Created here so every policy builder gets a HOME that exists: the launcher skips a
        # missing rw path silently. Inspected before creation and again after it.
        refusal = jail_home_refusal(persistent)
        if refusal is None and not os.path.lexists(persistent):
            try:
                paths.mkdir_for_real_user(persistent)
            except OSError as exc:
                raise jail_launcher.JailUnavailableError(
                    f"the jail's HOME {str(persistent)!r} cannot be created: {exc}"
                ) from exc
            refusal = jail_home_refusal(persistent)
        if refusal is not None:
            raise jail_launcher.JailUnavailableError(refusal)
    if temp_dir is not None:
        env["TMPDIR"] = str(temp_dir)
    env["HOME"] = _home_for(config, isolation, persistent)
    # That HOME holds no git identity, so a `git commit` the model runs (`git.control = "model"`)
    # carries the operator's `[git.commit]` one; an unset field leaves the identity to git (a
    # repo-local user.name still serves). The trailer stays agent6's, added only where it commits.
    if config.git.commit.name:
        env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = config.git.commit.name
    if config.git.commit.email:
        env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = config.git.commit.email
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    # The jail is offline, so `uv run` must use the venv the operator already synced.
    env.setdefault("UV_NO_SYNC", "1")
    env.update(LISTED_ENV if network == "listed" else {})
    env["PATH"] = tool_paths.fixed_path() if search_path is None else search_path
    git_dir: pathlib.Path | None = None
    if worktree_git_dir is not None:
        pointed = paths.linked_worktree_git_dir(root)
        if pointed != worktree_git_dir:
            raise jail_launcher.JailUnavailableError(
                f"the worktree's .git at {root / '.git'} points at {pointed}, not the"
                f" repository git dir agent6 recorded for it ({worktree_git_dir});"
                " a rewritten pointer grants nothing. Restore the pointer, or fork again."
            )
        git_dir = worktree_git_dir
    reads = (
        *(path for path, _real in grants.read),
        *extra_ro_paths,
        *((git_dir,) if git_dir is not None else ()),
        # The host network needs these to resolve names and verify TLS; `listed` the CA store.
        *(host_network_reads() if network == "host" and isolation != "none" else ()),
        *(ca_store_reads() if network == "listed" else ()),
    )
    writes = (
        *(path for path, _real in grants.write),
        *extra_rw_paths,
        *((temp_dir,) if temp_dir is not None else ()),
        *(() if persistent is None else (persistent,)),
    )
    tools = tool_paths.bound(path for path, _real in grants.tools)
    checked = (*grants.read, *grants.write, *grants.tools, *((p, p) for p in extra_ro_paths))
    return kinds.JailPolicy(
        cwd=root,
        argv=argv,
        isolation=isolation,
        env=tuple(sorted(env.items())),
        network=network,
        extra_protect_paths=tuple(protect_paths),
        extra_ro_paths=reads,
        extra_rw_paths=writes,
        grant_sources=grant_sources((*reads, *writes, *tools), dict(checked)),
        home_links=_home_links(config, isolation, grants),
        extra_device_paths=tuple(pathlib.Path(p) for p in config.sandbox.extra_device_paths),
        tool_paths=tools,
        hide_paths=tuple(pathlib.Path(p) for p in config.sandbox.hide_paths),
        memory_limit_mib=config.sandbox.memory_limit_mib,
        **policy_kwargs,
    )


def commands_read(policy: kinds.JailPolicy, folder: pathlib.Path) -> bool:
    """Return whether a command under a policy can read a host folder at its own path.

    Args:
        policy: A session's resolved policy.
        folder: A folder outside the system directories, such as a child's clone.

    Returns:
        True where nothing confines the command. Under a jail, True inside the workspace or a
        path the policy binds, unless a mask hides it, and inside a `/tmp` shared with the host.
    """
    if policy.isolation == "none":
        return True
    bound = (policy.cwd, *policy.extra_ro_paths, *policy.extra_rw_paths, *policy.tool_paths)
    real = folder.resolve()
    if policy.isolation == "full":
        # A mount shows a linked grant at its configured name alone, and only mounts can mask.
        hidden = paths.hidden_paths(policy.hide_paths)
        return any(path_safety.path_within(folder, p) for p in bound) and not any(
            path_safety.path_within(real, p.resolve()) for p in hidden
        )
    return any(path_safety.path_within(real, p.resolve()) for p in (*bound, HOST_TMP))


def _refuse_whole_filesystem(
    isolation: kinds.IsolationLevel,
    root: pathlib.Path,
    writes: tuple[tuple[pathlib.Path, pathlib.Path], ...],
) -> None:
    """Refuse a jail whose workspace or a write grant is `/`, as the launcher does after it.

    Under `partial` such a jail makes every folder of the host writable.

    Args:
        isolation: The resolved isolation level; `none` is no jail.
        root: The workspace.
        writes: The write grants, each with the path it resolved to.

    Raises:
        JailUnavailableError: The workspace or a write grant resolves to `/` under a jail.
    """
    if isolation == "none":
        return
    whole = pathlib.Path("/")
    if root.resolve() == whole:
        raise jail_launcher.JailUnavailableError(
            f"workspace {root} is the whole filesystem; a jail needs a folder below it"
        )
    for path, real in writes:
        if real == whole:
            raise jail_launcher.JailUnavailableError(
                f"write grant {path} is the whole filesystem; grant the folders a command writes"
            )


# The local jail levels, weakest first.
_LEVELS: tuple[kinds.IsolationLevel, ...] = ("none", "partial", "full")


def _ran_under(level: str) -> tuple[str, str]:
    """Return a recorded level and the words that name it in a refusal."""
    return level, f"its commands ran under sandbox.isolation = {level!r}"


def _recorded(root: pathlib.Path) -> tuple[str, str]:
    """Return the level the workspace's `.git` access record names, and its refusal words.

    A record that names no level (an older agent6 wrote a time) counts as the strongest.

    Args:
        root: The workspace.

    Returns:
        The level and its refusal words; two empty strings when the workspace has no record.
    """
    held = paths.git_exposure(root)
    if held is None:
        return "", ""
    if held.level in (*_LEVELS, "container"):
        return _ran_under(held.level)
    return "full", "its commands ran under a level its record does not name, counted as 'full',"


def host_isolation(config: config_model.Config) -> kinds.IsolationLevel:
    """Resolve isolation on the host before checking a workspace's recorded floor.

    A container runs the workspace's commands, but the host runs the sender of a fetch.

    Args:
        config: The run's configuration.

    Returns:
        The host level, resolving `container` as `auto`.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The launcher cannot be executed.
    """
    requested = config.sandbox.isolation
    return detect.resolve_isolation(
        "auto" if requested == "container" else requested, detect.probed_environment()
    )


def workspace_isolation(
    root: pathlib.Path, config: config_model.Config, *, ran_under: str = ""
) -> kinds.IsolationLevel:
    """Return the level a caller about a workspace runs at, never weaker than its commands had.

    For a caller that runs no command there itself: a parent about a child's clone, or
    agent6's own git. The workspace's own commands could write what the caller reads there,
    so a level weaker than theirs would read it with more reach than they had. The floor is
    the stronger of `ran_under` and the workspace's `.git` access record.

    Args:
        root: The workspace root.
        config: The config the workspace's run loads; `container` resolves as `auto` does,
            since the caller runs on the host.
        ran_under: The level the workspace's own run recorded; any word that names none of
            the three levels (an empty record, `container`) sets no floor.

    Returns:
        The level.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The launcher cannot be executed, or the level resolved here
            is weaker than the floor.
    """
    isolation = host_isolation(config)
    recorded = _recorded(root)
    floors = [f for f in (_ran_under(ran_under), recorded) if f[0] in _LEVELS]
    floor, said = max(floors, key=lambda f: _LEVELS.index(f[0]), default=("none", ""))
    enough = _LEVELS[_LEVELS.index(floor) :]
    if isolation not in enough:
        remedy = (
            "unset AGENT6_DISABLE_SANDBOX"
            if detect.sandbox_disabled_by_env()
            else f"set sandbox.isolation = {floor!r}"
        )
        # A level that `ran_under` alone gives is not in the checkout's file, which may be missing.
        file = f" ({paths.git_exposure_record(root)})" if recorded[0] == floor else ""
        raise jail_launcher.JailUnavailableError(
            f"{said} and this command resolves {isolation!r}, which would read what they"
            f" wrote with more reach than they had. Run it again under {floor!r}: {remedy}."
            f" agent6's record of that level{file} does not expire: while it stands, the checkout"
            f" needs {' or '.join(map(repr, enough))}."
        )
    return isolation


def workspace_jail(
    root: pathlib.Path, config: config_model.Config, *, ran_under: str
) -> kinds.JailPolicy:
    """Return the policy a command gets in a workspace, at `workspace_isolation`'s level.

    Args:
        root: The workspace root.
        config: The config the workspace's run loads.
        ran_under: The level the workspace's own run recorded; see `workspace_isolation`.

    Returns:
        The policy, naming no command.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The launcher cannot be executed, `jail_policy` refused, or the
            level is weaker than the floor.
    """
    return jail_policy(root, config, workspace_isolation(root, config, ran_under=ran_under), ())
