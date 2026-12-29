# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Mirror the sandbox grants for run warnings and `agent6 check sandbox`."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence

from agent6 import host_path, kinds, path_safety
from agent6 import paths as agent6_paths
from agent6.config import model as config_model
from agent6.context import skills
from agent6.sandbox import detect, tool_paths
from agent6.sessions import layout as sessions_layout
from agent6.tools import policy as tools_policy
from agent6.tools import skill_folders, skill_tools, target_policy

# tests/security pins these grants to jail/src/linux/plan.rs.
PARTIAL_SYSTEM_RO = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc")
PARTIAL_SYSTEM_RW = ("/tmp",)  # noqa: S108 - a granted path, never opened
PARTIAL_DEVICE_NODES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/full")
DEVICE_WRITES = ("/dev/null", "/dev/zero", "/dev/full")
_TMP = pathlib.Path("/tmp")  # noqa: S108 - a policy path, never opened
_DEV_SHM = pathlib.Path("/dev/shm")  # noqa: S108 - a policy path, never opened
_DEV_PTS = pathlib.Path("/dev/pts")
# What `full` has of its own in /dev, over any device the launcher bound there first.
_OWN_DEVICES = (pathlib.Path("/dev/ptmx"), _DEV_PTS, _DEV_SHM)


@dataclasses.dataclass(frozen=True, slots=True)
class Row:
    """A report path with effective access, purpose tags and provenance.

    A rule with no mode opens nothing itself: its row stays only where another rule opens the path.
    A row with `leads_to` is no rule: it has the access of the first of these places commands see.
    """

    mode: str
    path: pathlib.Path
    note: str = ""
    tag: str = ""
    warning: bool = False
    exact_only: bool = False
    leads_to: tuple[pathlib.Path, ...] = ()


def own_device(path: pathlib.Path) -> pathlib.Path | None:
    """Return the device or folder of its own that a `full` jail has at or above a path, if any."""
    return next((own for own in _OWN_DEVICES if path.is_relative_to(own)), None)


def link_in_grant(
    path: pathlib.Path, grants: tools_policy.Grants
) -> tuple[tools_policy.LinkStop, pathlib.Path] | None:
    """Return the link that keeps the mount of a grant out of a `full` jail.

    The jail shows a granted folder as the host has it, links included, and no mount goes through
    a link. A mount made there first is covered by the folder's own.

    Args:
        path: The configured path of the grant. The launcher walks these names in the jail, so a
            link met elsewhere on disk, inside the target of another one, is not on the way.
        grants: The grants of the jail.

    Returns:
        The first name on the way, the last one included, that is a link inside another granted
        folder, and the nearest such folder; None where nothing keeps the mount out.
    """
    folders = [folder for folder, _real in (*grants.read, *grants.write)]
    folders += tool_paths.bound(folder for folder, _real in grants.tools)
    for name in (*reversed(path.parents), path):
        holding = [folder for folder in folders if folder in name.parents]
        if not holding:
            continue
        try:
            target = name.readlink()
        except OSError:
            continue  # no link
        absolute = os.path.normpath(name.parent.resolve() / target)
        nearest = max(holding, key=lambda folder: len(folder.parts))
        return tools_policy.LinkStop(name, pathlib.Path(absolute)), nearest
    return None


def _mounts(grants: tools_policy.Grants) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Return each grant that a `full` jail mounts: its name there and the path it shows."""
    bound = tool_paths.bound(path for path, _real in grants.tools)
    pairs = (*grants.read, *grants.write, *(pair for pair in grants.tools if pair[0] in bound))
    # A read grant below a system folder has none: the jail shows that folder, links included.
    return [
        (name, real)
        for name, real in pairs
        if link_in_grant(name, grants) is None
        and (name == real or not tool_paths.in_system_bind(name))
    ]


def _linked_names(grants: tools_policy.Grants) -> set[pathlib.Path]:
    """Return the names, links on the host, that a `full` jail makes as folders to mount grants."""
    return _with_parents(name for name, real in _mounts(grants) if name != real)


def _places(
    path: pathlib.Path, real: pathlib.Path, grants: tools_policy.Grants
) -> tuple[pathlib.Path, ...]:
    """Return where the path of a grant with no mount leads, in a `full` jail and on the host."""
    # They differ where the other grant is spelled through a link: the jail has its folder there.
    *_, end = _steps(path, "full", _linked_names(grants))
    return end, real


def _shown(places: Iterable[pathlib.Path], access: Callable[[pathlib.Path], str]) -> str:
    return next((mode for place in places if (mode := access(place)) != "--"), "--")


def _merge(rows: list[Row], access: Callable[[pathlib.Path], str]) -> list[Row]:
    grouped: dict[pathlib.Path, list[Row]] = {}
    for row in rows:
        grouped.setdefault(row.path, []).append(row)
    return [
        Row(
            _shown(next((r.leads_to for r in group if r.leads_to), (path,)), access),
            path,
            "; ".join(dict.fromkeys(r.note for r in group if r.note)),
            ",".join(dict.fromkeys(r.tag for r in group if r.tag)),
            any(r.warning for r in group),
        )
        for path, group in sorted(grouped.items(), key=lambda item: item[0].parts)
    ]


def with_defaults(rows: list[Row], *defaults: Row) -> list[Row]:
    """Return the rows plus boundary entries not already covered by a policy path."""
    return [
        *rows,
        *(d for d in defaults if not any(d.path.is_relative_to(r.path) for r in rows)),
    ]


def _grant_rows(grants: tools_policy.Grants, *, bound: bool = False) -> list[Row]:
    mounts = _mounts(grants) if bound else []
    rows: list[Row] = []
    for mode, key, entries in (
        ("ro", "extra_read_paths", grants.read),
        ("rw", "extra_write_paths", grants.write),
    ):
        for path, real in entries:
            note = f"sandbox.{key}"
            # A full jail binds a linked grant's target at its configured name; Landlock and the
            # file tools check the target itself.
            if path == real or not bound:
                name = grants.configured(note, path)
                note += f", configured as {name}" if name != real else ""
                rows.append(Row(mode, real, note))
            elif (path, real) in mounts:
                rows.append(Row(mode, path, f"{note}, bound from {real}"))
            else:
                places = _places(path, real, grants)
                rows.append(Row("--", path, f"{note}, leads to {real}", leads_to=places))
    rows += [
        Row(
            "--",
            d.path,
            f"{d.key}: not granted on its own because it sits inside {d.region},"
            " which jailed commands write",
        )
        for d in grants.dropped
    ]
    return rows


def _home_row(
    cfg: config_model.Config,
    selected: kinds.IsolationLevel,
    root: pathlib.Path,
    git_grant: pathlib.Path | None,
) -> Row:
    if target_policy.jail_home_kind(cfg, selected) == "host":
        return Row("rw", pathlib.Path.home().resolve(), "HOME", exact_only=True)
    persistent = tools_policy.persistent_jail_home(cfg, selected, root, git_grant)
    if persistent is None:
        return Row(
            "rw", tools_policy.JAIL_TMP_HOME, "HOME, inside the private /tmp", exact_only=True
        )
    why = (
        "sandbox.home = 'cache'"
        if selected == "full"
        else f"sandbox.isolation = '{selected}' has no private /tmp"
        if selected == "partial"
        else "a directory by convention only, sandbox.isolation = 'none' confines nothing"
    )
    return Row("rw", persistent, f"HOME, persists across runs: {why}", warning=True)


def _tool_rows(grants: tools_policy.Grants, *, bound: bool = False) -> list[Row]:
    """Return a row per tool folder in use, and per default entry left out for a link."""
    on_path = {pathlib.Path(p) for p in tool_paths.jail_search_path().split(os.pathsep)}
    listed = dict(grants.tools)
    launched = tool_paths.bound(listed)
    rows: list[Row] = []
    for folder in dict.fromkeys((*listed, *launched)):
        notes = ["sandbox.tool_paths"] if folder in listed else []
        name = grants.configured("sandbox.tool_paths", folder)
        notes += [f"configured as {name}"] if name != folder else []
        notes += ["on the jail's PATH"] if folder in on_path else []
        # No mode: the launcher binds nothing there, so the other rows say what commands see.
        row = Row("ro" if folder in launched else "", folder, "; ".join(notes), "tool")
        if bound and link_in_grant(folder, grants) is not None:
            places = _places(folder, listed.get(folder, folder), grants)
            row = dataclasses.replace(row, mode="--", leads_to=places)
        rows.append(row)
    rows += [
        Row(
            "--",
            pathlib.Path(left_out.entry).expanduser(),
            f"{left_out.key}: not granted, it goes through a link you can change, to"
            f" {left_out.real}",
            "tool",
            leads_to=(left_out.real,),
        )
        for left_out in grants.skipped
    ]
    return rows


def _hidden_tool_rows(hidden_tools: Sequence[tool_paths.HiddenTool]) -> list[Row]:
    """Return a row per link in a PATH folder that leads to a program the jail does not show."""
    rows: list[Row] = []
    for tool in hidden_tools:
        advice = tool.advice
        remedy = advice.reason or (f"add its folder to {advice.key}" if advice.key else "")
        note = f"not readable in the jail: leads to {tool.target}"
        rows.append(Row("--", tool.link, f"{note}; {remedy}" if remedy else note, "tool"))
    return rows


def _skill_rows(
    cfg: config_model.Config,
    root: pathlib.Path,
    grants: tools_policy.Grants,
    selected: kinds.IsolationLevel,
    resolved_skills: skills.ResolvedSkills | None,
) -> list[Row]:
    """Return a row per path the jail grants for a run's skills, and per skill it leaves out."""
    listed = skill_tools.served_skills(skill_tools.configured_skills(cfg, resolved_skills), "run")
    reach = skill_folders.resolve(cfg, root, selected, grants, listed)
    rows: list[Row] = []
    for skill in listed:
        found = reach.of(skill)
        rows += [Row("ro", path, f"skill {skill.name}", "skill") for path in found.grants]
        if found.dir is None:
            rows.append(Row("--", skill.dir.resolve(), f"skill {skill.name}: {found.note}"))
    return rows


def file_tool_rows(ws: path_safety.Workspace, grants: tools_policy.Grants) -> list[Row]:
    """Return the file tools' rows, including the memory exception to the private state dir."""

    def access(path: pathlib.Path) -> str:
        path = path.resolve()
        if ws.is_denied(path):
            return "--"
        for mode, roots in (("rw", ws.write_roots), ("ro", ws.read_roots)):
            if mode == "rw" and ws.is_denied(path, write=True):
                continue
            if any(path_safety.path_within(path, p) for p in (ws.root, *roots)):
                return mode
        return "--"

    rows = [Row("rw", ws.root, "workspace"), *_grant_rows(grants)]
    rows += [Row(access(p), p, "repo memory, inside the hidden state dir") for p in ws.exempt]
    rows += [Row("--", p, "hidden") for p in ws.denied]
    rows = with_defaults(
        rows,
        Row("--", pathlib.Path("/"), "refused except the paths below"),
        Row(
            "--",
            agent6_paths.effective_user().home.resolve(),
            "refused, except the rows under it below",
        ),
    )
    return _merge(rows, access)


def _git_rows(
    cfg: config_model.Config,
    root: pathlib.Path,
    selected: kinds.IsolationLevel,
    git_grant: pathlib.Path | None,
    access: Callable[[pathlib.Path], str],
) -> list[Row]:
    dirs = agent6_paths.git_dirs(agent6_paths.checkout_root(root))
    paths = [(root / ".git").resolve()] if (root / ".git").exists() else []
    # The entry of a linked worktree lies in its repository's git dir, whose row stands for both.
    paths += [d for d in dirs if root in d.parents and not any(o in d.parents for o in dirs)]
    if git_grant is not None:
        paths.append(git_grant)
    kept = tools_policy.git_protected(root) if selected == "full" and cfg.protects_git else ()
    around = [path for path in kept if any(path in d.parents for d in dirs)]
    rows: list[Row] = []
    for path in dict.fromkeys((*paths, *around)):
        mode = access(path)
        note = f"sandbox.protect_git: configured {cfg.sandbox.protect_git}, "
        if mode == "--":
            note += "inaccessible"
        elif path == git_grant and mode == "ro":
            note += "read-only: repository metadata grant for this linked worktree"
        elif mode == "ro":
            note += "read-only under full"
            note += ": it holds the repository's git dir" if path in around else ""
        else:
            note += "writable"
            if cfg.sandbox.protect_git != "off":
                note += (
                    ": protection requires full isolation"
                    if selected != "full"
                    else ": auto is off under git.control = 'model'"
                )
        rows.append(Row(mode, path, note, warning=mode == "rw" and cfg.protects_git))
    return rows


def unconfined_rows(cfg: config_model.Config, root: pathlib.Path) -> list[Row]:
    """Return the deliberate boundary entries for commands running without a jail."""
    user = agent6_paths.effective_user()
    rows = [
        Row(
            "rw",
            pathlib.Path("/"),
            f"sandbox disabled: the whole filesystem and network, as {user.name}"
            f" (uid {user.uid}), no syscall filter",
            warning=True,
        ),
        Row(
            "rw",
            user.home.resolve(),
            "your home: ~/.ssh, ~/.aws and every credential in it",
            warning=True,
        ),
        Row("rw", root, "workspace"),
        _home_row(cfg, "none", root, None),
        Row(
            "rw",
            agent6_paths.global_config_dir(),
            "not hidden: secrets.toml is readable",
            warning=True,
        ),
        Row(
            "rw",
            agent6_paths.state_base(),
            "not hidden: every session's records are writable",
            warning=True,
        ),
        *_git_rows(cfg, root, "none", None, lambda _p: "rw"),
    ]
    return _merge(rows, lambda _p: "rw")


def _system_rows(
    selected: kinds.IsolationLevel, net: kinds.NetworkMode, abi: int, *, proc_ok: bool = True
) -> list[Row]:
    if selected == "full":
        rows = [
            Row(
                "ro",
                p,
                "the rest of /etc is empty" if str(p) == "/etc/fonts" and net != "host" else "",
                "system",
            )
            for p in tool_paths.SYSTEM_BINDS
        ]
        rows += [
            Row(
                "rw",
                _TMP,
                "a private tmpfs the run's commands share, gone at teardown",
                exact_only=True,
            ),
            Row("rw", _DEV_SHM, "private shared memory, gone at teardown", exact_only=True),
            Row("rw", _DEV_PTS, "private pseudo-terminals, gone at teardown", exact_only=True),
            Row(
                "ro",
                pathlib.Path("/proc"),
                (
                    "private process filesystem; no execute"
                    if abi > 0
                    else "private process filesystem"
                )
                if proc_ok
                else "did not answer the probe here: commands have no working /proc",
                warning=not proc_ok,
            ),
        ]
    else:
        rows = [Row("ro", pathlib.Path(p), tag="system") for p in PARTIAL_SYSTEM_RO]
        rows += [
            Row(
                "rw",
                pathlib.Path(p),
                f"the host's {p}, shared with every process of yours",
                warning=True,
            )
            for p in PARTIAL_SYSTEM_RW
        ]
    rows += [
        Row(
            "rw" if p in DEVICE_WRITES or (selected == "full" and abi == 0) else "ro",
            pathlib.Path(p),
            tag="system",
        )
        for p in PARTIAL_DEVICE_NODES
    ]
    return rows


def _command_rules(
    cfg: config_model.Config,
    ws: path_safety.Workspace,
    grants: tools_policy.Grants,
    selected: kinds.IsolationLevel,
    git_grant: pathlib.Path | None,
    abi: int,
    *,
    proc_ok: bool = True,
    resolved_skills: skills.ResolvedSkills | None = None,
) -> tuple[list[Row], set[pathlib.Path], Callable[[pathlib.Path], str]]:
    """Return the policy rows, masks and access lookup in launcher order."""
    net = target_policy.resolve_network(cfg, selected)
    bound = selected == "full"
    configured = _grant_rows(grants, bound=bound)
    rows = [*_system_rows(selected, net, abi, proc_ok=proc_ok), *_tool_rows(grants, bound=bound)]
    rows += [r for r in configured if r.mode != "rw"]
    rows += _skill_rows(cfg, ws.root, grants, selected, resolved_skills)
    if net == "host":
        rows += [Row("ro", p, tag="network") for p in tools_policy.host_network_reads()]
    if net == "listed":
        rows += [Row("ro", p, tag="network") for p in tools_policy.ca_store_reads()]
    if git_grant is not None:
        rows.append(Row("ro", git_grant))
    # The launcher binds read grants before write grants, then the workspace and its protections.
    rows += [r for r in configured if r.mode == "rw"]
    rows += [Row("rw", ws.root, "workspace"), _home_row(cfg, selected, ws.root, git_grant)]
    rows += [
        Row(
            "" if selected == "full" and own_device(p) else "rw",
            p,
            "sandbox.extra_device_paths",
            "system",
        )
        for p in map(pathlib.Path, cfg.sandbox.extra_device_paths)
    ]
    rules = [r for r in rows if r.mode not in ("", "--")]
    if not bound:
        # Landlock checks the folder a tool folder's path leads to, and its row names the path.
        launched = tool_paths.bound(path for path, _real in grants.tools)
        rules += [Row("ro", real) for path, real in grants.tools if path in launched]
    if selected == "full":
        kept = tools_policy.git_protected(ws.root) if cfg.protects_git else ()
        # A run's read grant on the repository of a linked worktree, bound after the workspace.
        linked = agent6_paths.linked_worktree_git_dir(ws.root)
        real = (path.resolve() for path in (*kept, *((linked,) if linked is not None else ())))
        rules += [Row("ro", path) for path in real if path.is_relative_to(ws.root)]
    masked = {
        p.resolve()
        for p in agent6_paths.hidden_paths(pathlib.Path(p) for p in cfg.sandbox.hide_paths)
    }
    if selected == "full":
        # The launcher masks a hidden path at every name that a mount shows it by.
        names = {
            name / p.relative_to(real)
            for name, real in _mounts(grants)
            for p in masked
            if p.is_relative_to(real)
        }
        rules += [Row("--", p) for p in masked | names]
    logs = Row(
        "rw",
        sessions_layout.SessionLayout(agent6_paths.state_dir(ws.root), "<id>").session_dir
        / "shells"
        / "logs",
        "the run's background-command log dir",
    )
    rows.append(logs)
    rules.append(logs)
    # An exact_only row names a jail path, not a grant on the host files below the same name.
    by_path: dict[pathlib.Path, list[tuple[int, Row]]] = {}
    for order, rule in enumerate(rules):
        by_path.setdefault(rule.path, []).append((order, rule))

    def access(path: pathlib.Path) -> str:
        found = sorted(hit for p in (path, *path.parents) for hit in by_path.get(p, ()))
        matching = [r.mode for _order, r in found if not r.exact_only or r.path == path]
        if selected == "full":
            return matching[-1] if matching else "--"
        return "rw" if "rw" in matching else "ro" if "ro" in matching else "--"

    # Judged by what lies in it: the jail's own /dev/shm is not the host's folder.
    return [r for r in rows if r.mode or access(r.path / "*") != "--"], masked, access


def shows_target(
    cfg: config_model.Config,
    root: pathlib.Path,
    grants: tools_policy.Grants,
    pair: tuple[pathlib.Path, pathlib.Path],
    git_grant: pathlib.Path | None = None,
) -> bool:
    """Return whether a `full` jail shows what a grant with no mount at its path leads to.

    Args:
        cfg: The config.
        root: The workspace.
        grants: The grants of the jail.
        pair: The grant: its configured path and its resolved path.
        git_grant: A fork's read grant on its repository git dir, when there is one.

    Returns:
        True where another mount shows that folder, by its own path or by a link the jail shows.
    """
    ws = tools_policy.workspace_for(cfg, root, grants=grants)
    abi = detect.probe_landlock_abi()
    _rows, _masked, access = _command_rules(cfg, ws, grants, "full", git_grant, abi)
    return _shown(_places(*pair, grants), access) != "--"


def command_rows(
    cfg: config_model.Config,
    ws: path_safety.Workspace,
    grants: tools_policy.Grants,
    selected: kinds.IsolationLevel,
    git_grant: pathlib.Path | None,
    abi: int,
    *,
    proc_ok: bool = True,
    resolved_skills: skills.ResolvedSkills | None = None,
    hidden_tools: Sequence[tool_paths.HiddenTool] = (),
) -> list[Row]:
    """Return one command-policy row per path with its effective access and provenance.

    Args:
        cfg: The config.
        ws: The workspace.
        grants: The resolved grants.
        selected: The resolved isolation level.
        git_grant: A fork's read grant on its repository git dir, when there is one.
        abi: The Landlock ABI.
        proc_ok: Whether the jail's /proc answered its probe (`cat /proc/self/status`).
        resolved_skills: Skills discovered for this execution, if any.
        hidden_tools: The links `ProgramLookup.hidden_tools` found, each of which gets a row.

    Returns:
        The rows, parents before children.
    """
    rows, masked, access = _command_rules(
        cfg, ws, grants, selected, git_grant, abi, proc_ok=proc_ok, resolved_skills=resolved_skills
    )
    if selected == "partial":
        for path, resource in (
            (pathlib.Path("/proc"), "process filesystem"),
            (_DEV_SHM, "host shared memory"),
            (_DEV_PTS, "host terminals"),
        ):
            unavailable = access(path) == "--"
            note = resource + (" unavailable" if unavailable else " available")
            rows.append(Row(access(path), path, note, warning=unavailable))
    rows += _git_rows(cfg, ws.root, selected, git_grant, access)
    rows += [
        Row(
            "--",
            p,
            "hidden" if access(p) == "--" else "not hidden: partial cannot mask this grant",
            warning=access(p) != "--",
        )
        for p in sorted(masked)
    ]
    rows = with_defaults(
        rows,
        Row(
            "--",
            pathlib.Path("/"),
            "empty except /proc, /dev and the paths below"
            if selected == "full"
            else "denied except the paths below",
        ),
        Row(
            "--",
            agent6_paths.effective_user().home.resolve(),
            "not mounted, except the rows under it below"
            if selected == "full"
            else "denied, except the rows under it below",
        ),
    )
    # After the merge, which gives a row its path's access: the link is read, its target is not.
    merged = [*_merge(rows, access), *_hidden_tool_rows(hidden_tools)]
    return sorted(merged, key=lambda row: row.path.parts)


def _unconfined(_path: pathlib.Path) -> str:
    return ""


def _with_parents(paths: Iterable[pathlib.Path]) -> set[pathlib.Path]:
    return {folder for path in paths for folder in (path, *path.parents)}


def _steps(
    path: pathlib.Path, level: str, made: Collection[pathlib.Path]
) -> Iterator[pathlib.Path]:
    """Yield what a command has to see to get from a path to the file it leads to.

    Args:
        path: An absolute path.
        level: The isolation level. Off `full`, a command follows a link it cannot read.
        made: The folders a `full` jail makes to mount something there or below. None is a link
            in the jail, whatever the host has.

    Yields:
        Under `full` the path, each link followed and the file, by their names in the jail;
        elsewhere the file alone.
    """
    if level != "full":
        yield path.resolve()
        return
    yield path
    at, ahead, links = pathlib.Path("/"), [*reversed(path.parts)], 0
    # The kernel's limit on links: names that end on the host can loop in the jail.
    while ahead and links < 40:
        part = ahead.pop()
        if part == "..":
            at = at.parent
            continue
        at = pathlib.Path("/") if part.startswith("/") else at / part
        if at in made:
            continue
        try:
            target = at.readlink()
        except OSError:
            continue  # no link
        yield at
        links += 1
        ahead += reversed(target.parts)
        at = at.parent
    yield at


@dataclasses.dataclass(frozen=True, slots=True)
class ProgramLookup:
    """The programs commands find and start, answered from the host with no command run.

    Attributes:
        root: The workspace, where a relative path starts.
        search_path: The PATH commands search: without the folders their sandbox does not show.
        folders: Each folder of the PATH before that cut, once, in search order.
        hidden: Gives a program with the first path it leads to that commands cannot see: its own
            when they cannot see that. None when they start it.
    """

    root: pathlib.Path
    search_path: str
    folders: tuple[Row, ...]
    hidden: Callable[[pathlib.Path], tool_paths.HiddenTool | None]

    def find(self, word: str) -> str | tool_paths.HiddenTool | None:
        """Look a command's first word up as its launch does, past each entry it cannot start.

        Args:
            word: The program. One with a slash is a path from the workspace, not looked up on PATH.

        Returns:
            The program a command starts, as PATH spells it; else the first one found that leads
            out of the commands' sight; None when they find none.
        """
        first = None
        for folder in [""] if "/" in word else self.search_path.split(os.pathsep):
            spelled = os.path.join(folder, word)  # noqa: PTH118
            program = self.root / spelled
            if shutil.which(program) is None:
                continue
            tool = self.hidden(program)
            if tool is None:
                return spelled
            if first is None and tool.target != program:
                first = tool
        return first

    def starts(self, word: str) -> bool:
        """Return whether commands start a program; a word with a slash passes, as in a session."""
        return "/" in word or isinstance(self.find(word), str)

    def hidden_tools(self) -> list[tool_paths.HiddenTool]:
        """Return the linked tools of the PATH's tool dirs that commands find and cannot start."""
        unseen = {folder.path for folder in self.folders if folder.mode == "--"}
        return [
            tool
            for link in tool_paths.linked_tools()
            if link.parent not in unseen
            and (tool := self.hidden(link)) is not None
            and tool.target != link
        ]


def program_lookup(
    cfg: config_model.Config,
    root: pathlib.Path,
    grants: tools_policy.Grants | None = None,
    selected: kinds.IsolationLevel | None = None,
    *,
    git_grant: pathlib.Path | None = None,
    resolved_skills: skills.ResolvedSkills | None = None,
) -> ProgramLookup:
    """Work out, once for any number of lookups, what commands see of the programs on PATH.

    Args:
        cfg: The config.
        root: The workspace.
        grants: The resolved grants; resolved here when None, for a lookup with no command.
        selected: The resolved isolation level; `tools_policy.resolved_isolation` when None.
        git_grant: A fork's read grant on its repository git dir, when there is one.
        resolved_skills: Skills discovered for this execution, if any.

    Returns:
        The lookup; off `full` and `partial` it hides nothing and gives no folder a mode.
    """
    level = selected or tools_policy.resolved_isolation(cfg.sandbox.isolation)
    root = root.resolve()
    access = _unconfined
    linked: set[pathlib.Path] = set()
    made: set[pathlib.Path] = set()
    masked: set[pathlib.Path] = set()
    if level in ("full", "partial"):
        if grants is None:
            grants = tools_policy.resolve_grants(cfg, root)
        ws = tools_policy.workspace_for(cfg, root, grants=grants)
        abi = detect.probe_landlock_abi()
        rules, masked, access = _command_rules(
            cfg, ws, grants, level, git_grant, abi, resolved_skills=resolved_skills
        )
        # Names that are no links in a full jail: for a PATH folder the grants', else every mount's.
        linked = _linked_names(grants)
        made = _with_parents(r.path for r in rules if r.mode not in ("", "--"))

    def masks(path: pathlib.Path) -> bool:
        real = path.resolve()
        return any(real.is_relative_to(place) for place in masked)

    def hidden(path: pathlib.Path) -> tool_paths.HiddenTool | None:
        steps = [*_steps(path, level, made)]
        if level == "partial":
            # A command follows a link it cannot read, but no snap program starts in a jail.
            links = (step for step in _steps(path, "full", ()) if step.is_symlink())
            steps = [*(link for link in links if link.parent in tool_paths.SNAP_BINS), *steps]
        target = next((step for step in steps if access(step) == "--"), None)
        return None if target is None else tool_paths.HiddenTool(path, target, masks(target))

    start = host_path.operator_path()
    count = len(start.split(os.pathsep)) if start else 0
    entries = tool_paths.jail_search_path().split(os.pathsep)
    rows: dict[pathlib.Path, Row] = {}
    for index, entry in enumerate(entries):
        path = root / entry
        if path in rows:
            continue
        notes = ["added by agent6"] if index >= count else []
        mode, key = "", ""
        if not path.is_dir():
            notes.append("missing")
        else:
            # `full` needs the entry as searched, each link on its way and its target; `partial`
            # the target alone.
            modes = [access(step) for step in _steps(path, level, linked)]
            mode = "--" if "--" in modes else modes[-1]
            if mode == "--" and not masks(path):  # no key shows what the jail hides
                advice = tool_paths.folder_advice(path)
                key = advice.key
                notes.append(advice.reason or f"add the folder of its installation to {key}")
        rows[path] = Row(mode, path, "; ".join(notes), warning=bool(key))
    shown = os.pathsep.join(entry for entry in entries if rows[root / entry].mode != "--")
    return ProgramLookup(root, shown, tuple(rows.values()), hidden)


def command_search_path(
    cfg: config_model.Config,
    root: pathlib.Path,
    grants: tools_policy.Grants | None = None,
    selected: kinds.IsolationLevel | None = None,
    *,
    git_grant: pathlib.Path | None = None,
    resolved_skills: skills.ResolvedSkills | None = None,
) -> str:
    """Return the PATH a command searches, without the folders its sandbox does not show.

    Under `full` such a folder is absent, so only a lookup from the host finds a program there.
    Under `partial` Landlock leaves it searchable: a link there to a granted program runs it,
    and a virtualenv's interpreter then cannot read the `pyvenv.cfg` beside it.

    Args:
        cfg: The config.
        root: The workspace.
        grants: The resolved grants; resolved here when None, for a lookup with no command.
        selected: The resolved isolation level; `tools_policy.resolved_isolation` when None.
        git_grant: A fork's read grant on its repository git dir, when there is one.
        resolved_skills: Skills discovered for this execution, if any.

    Returns:
        `tool_paths.jail_search_path()`; under `full` and `partial`, less each folder
        `program_lookup` marks `--`.
    """
    return program_lookup(
        cfg, root, grants, selected, git_grant=git_grant, resolved_skills=resolved_skills
    ).search_path
