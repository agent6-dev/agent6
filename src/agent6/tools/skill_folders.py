# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a session's commands reach of a skill's folder: the files `use_skill` serves.

The jail takes its mounts and Landlock rules once, when the session opens, so every listed
skill is granted then. A grant names the skill's folder or a path inside it, never a parent
of it, and is read-only at every level.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Mapping, Sequence

from agent6 import kinds, path_safety, paths
from agent6.config import model as config_model
from agent6.context import skills
from agent6.machine import installed
from agent6.tools import policy

# A skill past either bound gets no grant: the walk and each bind cost the session its start.
MAX_ENTRIES = 4096
MAX_GRANTS = 64

_NO_REACH = "commands cannot reach this skill's folder: "


@dataclasses.dataclass(frozen=True, slots=True)
class Reach:
    """How a session's commands reach one skill's folder.

    Attributes:
        dir: The folder as commands see it; None when they cannot reach it.
        grants: The read-only paths the jail adds for it.
        note: Why commands cannot reach the folder; empty when they can.
    """

    dir: pathlib.Path | None = None
    grants: tuple[pathlib.Path, ...] = ()
    note: str = ""


# The jail takes its grants once, so a skill listed after that has none.
_UNLISTED = Reach(
    note="this session granted its commands nothing of this skill's folder: the skill was not"
    " listed when the commands were set up"
)


@dataclasses.dataclass(frozen=True, slots=True)
class SessionReach:
    """How one session's commands reach the folders of the skills `use_skill` serves.

    Attributes:
        listed: The reach of each skill listed when the commands were set up, by name.
        confined: False where nothing confines a command, which then reaches any folder.
    """

    listed: Mapping[str, Reach] = dataclasses.field(default_factory=dict)
    confined: bool = True

    @property
    def grants(self) -> tuple[pathlib.Path, ...]:
        """Return every read-only path the jail adds for the skills, in skill order."""
        return tuple(path for reach in self.listed.values() for path in reach.grants)

    def of(self, skill: skills.Skill) -> Reach:
        """Return one skill's reach, listed or not."""
        if not self.confined:
            return Reach(dir=skill.dir.resolve())
        return self.listed.get(skill.name, _UNLISTED)


def _cover(
    directory: pathlib.Path, skipped: Sequence[pathlib.Path], left: list[int]
) -> tuple[bool, list[pathlib.Path]]:
    """Return whether a directory holds only what one grant may cover, and its grants when not.

    Withheld: a name that starts with a dot or is not UTF-8, a skipped tree, an entry that is
    neither a regular file nor a directory. A link is never a grant, since a mount of one lands
    on its target; inside a granted directory it resolves in the jail's own view.

    Args:
        directory: A directory of the skill's folder, reached through no link.
        skipped: The resolved trees inside the skill's folder that get no grant: a path hidden
            from the run, and a region commands write, which keeps its own rule.
        left: The entries the walk may still scan, in one cell; it stops once negative.

    Returns:
        True when the directory stands for itself; else False, with the files and the whole
        directories under it that hold nothing withheld.
    """
    whole = not any(path_safety.path_within(tree, directory) for tree in skipped)
    grants: list[pathlib.Path] = []
    with os.scandir(directory) as entries:
        for entry in sorted(entries, key=lambda e: e.name):
            left[0] -= 1
            if left[0] < 0:
                break
            path = directory / entry.name
            if (
                entry.name.startswith(".")
                or not _utf8(entry.name)
                or any(path_safety.path_within(path, tree) for tree in skipped)
            ):
                whole = False
            elif entry.is_symlink():
                continue
            elif entry.is_dir(follow_symlinks=False):
                inner_whole, inner = _cover(path, skipped, left)
                whole = whole and inner_whole
                grants += [path] if inner_whole else inner
            elif entry.is_file(follow_symlinks=False):
                grants.append(path)
            else:
                whole = False
    return whole, grants


def _utf8(text: str) -> bool:
    """Return whether a path decoded from the filesystem is UTF-8: the launcher's policy is JSON."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


def _inside(folder: pathlib.Path, trees: Sequence[pathlib.Path]) -> list[pathlib.Path]:
    """Return the trees at or inside a resolved folder, in order."""
    return [tree for tree in trees if path_safety.path_within(tree, folder)]


def _granted(folder: pathlib.Path, skipped: Sequence[pathlib.Path]) -> Reach:
    """Return the grants that cover a folder no command writes, or why it gets none."""
    if not _utf8(str(folder)):
        return Reach(note=f"{_NO_REACH}its path is not UTF-8, which the jail's policy cannot hold")
    left = [MAX_ENTRIES]
    inside = _inside(folder, skipped)
    try:
        whole, inner = _cover(folder, inside, left)
    except OSError as exc:
        return Reach(note=f"{_NO_REACH}it cannot be listed ({exc})")
    if left[0] < 0:
        return Reach(note=f"{_NO_REACH}it holds more than {MAX_ENTRIES} files and folders")
    grants = (folder,) if whole else tuple(inner)
    if len(grants) > MAX_GRANTS:
        return Reach(
            note=f"{_NO_REACH}the entries it withholds split it into {len(grants)} grants,"
            f" more than {MAX_GRANTS}"
        )
    return Reach(dir=folder, grants=grants)


def _reach(
    spelled: pathlib.Path,
    denied: Sequence[pathlib.Path],
    regions: tuple[pathlib.Path, ...],
    shared: tuple[pathlib.Path, ...],
    root: pathlib.Path,
) -> Reach:
    """Return one skill's reach under a jail.

    Args:
        spelled: The skill's folder as discovery found it.
        denied: The resolved trees hidden from the run.
        regions: The resolved writable regions, the workspace first.
        shared: The regions among them that other states write, not this session.
        root: The workspace root.

    Returns:
        The folder and its grants, or the reason commands cannot reach it.
    """
    folder = spelled.resolve()
    if any(path_safety.path_within(folder, tree) for tree in denied):
        return Reach(note=_NO_REACH + "it is under a path hidden from this run")
    # A grant on a way commands can re-point follows the link they plant, as a config grant would.
    drop = policy.dropped_by(spelled, False, regions, root, shared=shared)
    if drop is None:
        # Under `full` a grant on a region inside the folder would bind it read-only.
        return _granted(folder, (*denied, *regions))
    if not (drop.via_link or drop.shared) and path_safety.path_within(folder, drop.region):
        # Part of a region the session's commands hold, under that region's own rule.
        return Reach(dir=folder)
    return Reach(
        note=f"{_NO_REACH}its path passes through {drop.region}, which commands write, so it"
        " gets no grant of its own"
    )


def resolve(
    config: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    grants: policy.Grants,
    listed: Sequence[skills.Skill],
    *,
    shared_writes: Sequence[pathlib.Path] = (),
) -> SessionReach:
    """Return how a local session's commands reach each listed skill's folder.

    Under `full` and `partial` the grants cover the files `use_skill` serves and nothing
    else of the folder. A folder inside a region the commands write (the workspace, a write
    grant, `/tmp` outside `full`) gets no grant: it is that region's, under that region's rule.
    Such a region inside the folder is left out of the folder's grants, for the same reason.
    Under `none` nothing confines a command, so the folder is reached whole and no grant is made.

    Args:
        config: The run's config, for `sandbox.hide_paths`.
        root: The workspace root.
        isolation: The resolved isolation level.
        grants: The run's resolved path grants.
        listed: The skills `use_skill` serves in this session.
        shared_writes: The write regions the machine's other states hold.

    Returns:
        The session's reach, with the grants its jail adds.
    """
    if isolation == "none":
        return SessionReach(confined=False)
    denied, regions, shared = _bounds(config, root, isolation, grants, shared_writes)
    return SessionReach(
        {skill.name: _reach(skill.dir, denied, regions, shared, root) for skill in listed}
    )


def _bounds(
    config: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    grants: policy.Grants,
    shared_writes: Sequence[pathlib.Path],
) -> tuple[tuple[pathlib.Path, ...], tuple[pathlib.Path, ...], tuple[pathlib.Path, ...]]:
    """Return the resolved hidden trees, the writable regions (workspace first) and the shared."""
    denied = tuple(
        p.resolve() for p in paths.hidden_paths(pathlib.Path(p) for p in config.sandbox.hide_paths)
    )
    own = (
        root.resolve(),
        *(() if isolation == "full" else (policy.HOST_TMP,)),
        *(real for _path, real in grants.write),
    )
    shared = tuple(s for s in (p.resolve() for p in shared_writes) if s not in own)
    return denied, (*own, *shared), shared


def write_warnings(
    config: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    grants: policy.Grants,
) -> tuple[tuple[str, str], ...]:
    """Return one warning per folder of operator-installed content a session's commands write.

    The folders are each `skills.extra_dirs` entry and the installed skill store, while
    `[skills].enabled` is on, and the installed machines folder. A later run loads what a
    command wrote there: a skill, or a machine that `machine run` runs with no approval.

    Args:
        config: The run's config: `[skills]` and `sandbox.hide_paths`.
        root: The workspace root.
        isolation: The resolved isolation level; `none` jails nothing and warns for itself.
        grants: The run's resolved path grants.

    Returns:
        Each warning with what its folder holds, `skills` or `machines`, in search order.
    """
    if isolation == "none":
        return ()
    denied, regions, _shared = _bounds(config, root, isolation, grants, ())
    written = {real for _path, real in grants.write}
    # Each folder: its path, what it holds, one item of that, and what a later run does.
    folders: list[tuple[str, str, str, str]] = []
    if config.skills.enabled:
        folders += [
            (
                d,
                "skills",
                "a skill",
                f"every later run that lists `{d}` in `skills.extra_dirs` loads it",
            )
            for d in config.skills.extra_dirs
        ]
        store = str(paths.data_dir() / "skills")
        folders.append((store, "skills", "a skill", "every later run loads it"))
    later_run = "every later run of it runs what the command wrote"
    folders.append((str(installed.root()), "machines", "an installed machine", later_run))
    out: list[tuple[str, str]] = []
    for spelled, noun, item, later in folders:
        folder = pathlib.Path(spelled).expanduser()
        if any(path_safety.path_within(folder.resolve(), tree) for tree in denied):
            continue
        if (reason := _written(folder, regions, written, root)) is None:
            continue
        whole, why = reason
        part, there = ("", "") if whole else ("part of ", " there")
        out.append(
            (
                noun,
                f"commands can write {part}the {noun} in {spelled} ({why}): a command can"
                f" rewrite {item}{there}, and {later}.",
            )
        )
    return tuple(out)


def _written(
    folder: pathlib.Path,
    regions: tuple[pathlib.Path, ...],
    written: set[pathlib.Path],
    root: pathlib.Path,
) -> tuple[bool, str] | None:
    """Return whether commands write a folder whole, and why; None when they write none of it.

    A folder is written whole by the test `_reach` puts to a skill's folder: inside a region
    commands write, or behind a link in one. Else it is written in part where such a region
    lies inside it, as `_granted` finds the regions it leaves out.

    Args:
        folder: The folder as configured, `~` expanded.
        regions: The resolved writable regions, the workspace first.
        written: The resolved write grants among them.
        root: The workspace root.

    Returns:
        True with the reason for a folder written whole, False with it for one written in part.
    """
    drop = policy.dropped_by(folder, False, regions, root)
    held = [drop.region] if drop is not None else _inside(folder.resolve(), regions)
    if not held:
        return None
    whole, region = drop is not None, held[0]
    partial = "which commands write under `partial` `sandbox.isolation`"
    if drop is not None and drop.via_link:
        why = f"a link on its way sits inside {region}"
    elif region == regions[0]:
        why = "it is inside the workspace" if whole else "the workspace lies inside it"
    elif region in written:
        why = (
            "`sandbox.extra_write_paths` covers it"
            if whole
            else f"`sandbox.extra_write_paths` entry {region} lies inside it"
        )
    else:
        why = (
            f"it is inside {region}, {partial}" if whole else f"{region}, {partial}, lies inside it"
        )
    return whole, why


def in_container(listed: Sequence[skills.Skill]) -> SessionReach:
    """Return the reach of each listed skill where commands run in the operator's container.

    Args:
        listed: The skills `use_skill` serves in this session.

    Returns:
        The session's reach: no folder for any skill, and the reason.
    """
    return SessionReach(
        {
            skill.name: Reach(
                note="commands run in a container, and agent6 adds no mount to one: this skill's"
                f" folder ({skill.dir.resolve()} on the host) is there only if the container"
                " mounts it"
            )
            for skill in listed
        }
    )
