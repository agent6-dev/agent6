# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve agent6's paths and the operator's identity.

The one owner of the global config and secrets directory, the per-repo config
path, the state directory and the real operator under `sudo`: there the
invoking user is read from `SUDO_UID`, `SUDO_GID` and `SUDO_USER` and what
agent6 creates is chowned back to them. Privileges are never dropped
in-process, since the jail is the boundary; see docs/security.md.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import pathlib
import pwd
import re
from collections.abc import Iterable

from agent6 import pack_manifest, portable

_ALLOW_ROOT_ENV = "AGENT6_ALLOW_ROOT"
# A uid or gid is a 32-bit count: at most 10 ASCII digits.
_ID = re.compile(r"[0-9]{1,10}")


@dataclasses.dataclass(frozen=True, slots=True)
class RealUser:
    """The operator agent6 acts for.

    Attributes:
        uid: The operator's uid; under `sudo`, the invoking user's, not root's.
        gid: The operator's gid.
        name: The operator's login name, or the uid as text.
        home: The operator's home.
        via_sudo: The process runs as root through `sudo`.
    """

    uid: int
    gid: int
    name: str
    home: pathlib.Path
    via_sudo: bool


def _passwd_entry(uid: int) -> pwd.struct_passwd | None:
    """Return the passwd entry for a uid, or None when there is none."""
    try:
        return pwd.getpwuid(uid)
    except KeyError:
        return None


def _passwd_home(uid: int) -> pathlib.Path | None:
    """Return the passwd home for a uid, or None when there is no entry."""
    entry = _passwd_entry(uid)
    return pathlib.Path(entry.pw_dir) if entry else None


def effective_user() -> RealUser:
    """Return the operator agent6 acts as: under `sudo` the invoking user, else the process user."""
    euid = os.geteuid()
    sudo_uid = os.environ.get("SUDO_UID")
    if euid == 0 and sudo_uid and _ID.fullmatch(sudo_uid):
        uid = int(sudo_uid)
        gid_raw = os.environ.get("SUDO_GID", "")
        gid = int(gid_raw) if _ID.fullmatch(gid_raw) else uid
        entry = _passwd_entry(uid)
        name = os.environ.get("SUDO_USER", "") or (entry.pw_name if entry else str(uid))
        home = (
            pathlib.Path(entry.pw_dir)
            if entry
            else pathlib.Path(os.environ.get("HOME", "/")).resolve()
        )
        return RealUser(uid=uid, gid=gid, name=name, home=home, via_sudo=True)
    uid = os.getuid()
    gid = os.getgid()
    home_env = os.environ.get("HOME")
    home = pathlib.Path(home_env) if home_env else (_passwd_home(uid) or pathlib.Path("/"))
    try:
        name = pwd.getpwuid(uid).pw_name
    except KeyError:
        name = str(uid)
    return RealUser(uid=uid, gid=gid, name=name, home=home, via_sudo=False)


def _user_dir(user: RealUser | None, xdg_env: str, *home_parts: str) -> pathlib.Path:
    """Return one agent6 user dir: the XDG variable's, else under the operator's home.

    Under `sudo` the XDG variable is root's and is skipped.

    Args:
        user: The operator; None resolves the effective one.
        xdg_env: The XDG variable's name.
        *home_parts: The path under the home when the variable is unset.

    Returns:
        The directory.
    """
    user = user or effective_user()
    if not user.via_sudo:
        xdg = os.environ.get(xdg_env)
        if xdg:
            return pathlib.Path(xdg) / "agent6"
    return user.home.joinpath(*home_parts) / "agent6"


def global_config_dir(user: RealUser | None = None) -> pathlib.Path:
    """Return the global config directory, `$XDG_CONFIG_HOME/agent6` or `~/.config/agent6`."""
    return _user_dir(user, "XDG_CONFIG_HOME", ".config")


def global_config_path(user: RealUser | None = None) -> pathlib.Path:
    """Return the global config file's path."""
    return global_config_dir(user) / "config.toml"


def secrets_path(user: RealUser | None = None) -> pathlib.Path:
    """Return the secrets file's path."""
    return global_config_dir(user) / "secrets.toml"


def ui_settings_path(user: RealUser | None = None) -> pathlib.Path:
    """Return the UI preferences file's path, beside the config.

    A theme is a viewer preference, not agent behaviour, so it never enters the
    config schema or the shareable config layers.

    Args:
        user: The operator; None resolves the effective one.

    Returns:
        `ui.toml` in the global config directory.
    """
    return global_config_dir(user) / "ui.toml"


def cache_dir(user: RealUser | None = None) -> pathlib.Path:
    """Return the cache directory, `$XDG_CACHE_HOME/agent6` or `~/.cache/agent6`.

    It holds regenerable data such as the provider model lists; safe to delete.

    Args:
        user: The operator; None resolves the effective one.

    Returns:
        The directory, which may not exist yet.
    """
    return _user_dir(user, "XDG_CACHE_HOME", ".cache")


def jail_cache_home(repo_root: pathlib.Path, user: RealUser | None = None) -> pathlib.Path:
    """Return the persistent HOME one repository's jailed commands get, `<cache>/homes/<repo-id>`.

    Used under `partial` and `none`, which have no private /tmp, and under `full`
    with `[sandbox].home = "cache"`. Model-writable across that repository's runs, 0700,
    never the operator's own home and never another repository's;
    `tools.policy.jail_policy` creates it and refuses a symlink or another user's
    directory there.

    Args:
        repo_root: The repository.
        user: The operator; None resolves the effective one.

    Returns:
        The directory, which may not exist yet.
    """
    return jail_cache_home_of(repo_id(repo_root), user)


def jail_cache_home_of(repo: str, user: RealUser | None = None) -> pathlib.Path:
    """Return the persistent HOME of the repository with this `repo_id`.

    Args:
        repo: The repository's `repo_id`.
        user: The operator; None resolves the effective one.

    Returns:
        `<cache>/homes/<repo>`, which may not exist yet.
    """
    return cache_dir(user) / "homes" / repo


def worktree_base(base_dir: str) -> pathlib.Path:
    """Return the base directory for the worktrees agent6 makes, every repository's.

    Each repository has one directory in it, named by its `repo_id`, for its worktrees, child
    clones and machine clones.

    Args:
        base_dir: The `[git.worktree].base_dir` setting.

    Returns:
        `base_dir` as an absolute path, or `<cache_dir>/worktrees` for `auto`.
    """
    return cache_dir() / "worktrees" if base_dir == "auto" else pathlib.Path(base_dir).resolve()


def home_contracted(path: str) -> str:
    """Return the path with `$HOME` shortened to `~`, only at a path boundary."""
    home = str(pathlib.Path.home())
    return "~" + path[len(home) :] if path == home or path.startswith(home + "/") else path


def data_dir(user: RealUser | None = None) -> pathlib.Path:
    """Return the data directory, `$XDG_DATA_HOME/agent6` or `~/.local/share/agent6`.

    It holds installed skills; unlike the cache it is not regenerable.

    Args:
        user: The operator; None resolves the effective one.

    Returns:
        The directory, which may not exist yet.
    """
    return _user_dir(user, "XDG_DATA_HOME", ".local", "share")


def state_base(user: RealUser | None = None) -> pathlib.Path:
    """Return the state base, `$XDG_STATE_HOME/agent6` or `~/.local/state/agent6`.

    Each repo gets `<base>/<repo-id>/`, out of the workspace; the jail masks the base.

    Args:
        user: The operator; None resolves the effective one.

    Returns:
        The directory, which may not exist yet.
    """
    return _user_dir(user, "XDG_STATE_HOME", ".local", "state")


def private_temp() -> pathlib.Path:
    """Return agent6's own temp folder, `<state base>/tmp`, making it if it is missing.

    The host's `/tmp` is writable to every `partial` jail; the jail masks the state base.

    Returns:
        The folder.

    Raises:
        OSError: The folder cannot be made.
    """
    folder = state_base() / "tmp"
    mkdir_for_real_user(folder)
    return folder


def private_dirs() -> tuple[pathlib.Path, ...]:
    """Return the directories a jailed command must never see: the config dir and the state base.

    One owner: the jail masks them, the tool-mount scan refuses them and the config
    validator rejects grants inside them. The data dir holds skills the model is meant
    to run and the cache holds regenerable lists, so neither is private. Read per call,
    since the XDG variables are per-process.

    Returns:
        The config dir, then the state base.
    """
    return (global_config_dir(), state_base())


def hidden_paths(extra: Iterable[pathlib.Path] = ()) -> tuple[pathlib.Path, ...]:
    """Return every hidden tree: the explicit entries and agent6's private dirs.

    One owner, because the jail and the in-process `Workspace` both enforce it, and a
    boundary they disagree about is a hole.

    Args:
        extra: The `[sandbox].hide_paths` entries.

    Returns:
        The hidden paths.
    """
    return tuple(dict.fromkeys((*extra, *private_dirs())))


# The filesystem limit is 255 bytes per component, and CJK or emoji run 3 to 4 bytes a character.
_ID_BYTES_MAX = 100
# Only the elided form needs a hash; 12 hex chars is 48 bits, past casual brute force.
_ID_HASH_LEN = 12


def repo_id(repo_root: pathlib.Path) -> str:
    """Return a directory name that identifies the repo root, and only it.

    `/` becomes `-`, and a trailing hex tag records which dashes were slashes, one
    bit per dash: `/a/b/c` is `a-b-c-3`, `/a/b-c` is `a-b-c-2`. The mapping is
    reversible, so nothing collides. Keyed on the resolved path, so a moved checkout
    gets a new id. A path too long for one component has its middle elided and a
    hash of the full path appended.

    Args:
        repo_root: The repository.

    Returns:
        The name, never empty.
    """
    real = str(repo_root.resolve()).strip("/")
    flat = real.replace("/", "-")
    if len(flat.encode()) > _ID_BYTES_MAX:
        digest = hashlib.sha256(real.encode("utf-8")).hexdigest()[:_ID_HASH_LEN]
        head, tail = _ID_BYTES_MAX // 3, _ID_BYTES_MAX - _ID_BYTES_MAX // 3 - 2
        return f"{_head_bytes(flat, head)}--{_tail_bytes(flat, tail)}-{digest}"
    marks = "".join("1" if ch == "/" else "0" for ch in real if ch in "/-")
    tag = f"{int(marks or '0', 2):x}"
    # `/` flattens to nothing; the bare tag cannot collide, since every other id carries a dash.
    return f"{flat}-{tag}" if flat else tag


def repo_root_of_id(state_dir_name: str) -> pathlib.Path | None:
    """Return the repo root a state-dir name encodes, `repo_id`'s inverse.

    The decoded candidate must re-encode to exactly the name, so a wrong read is
    impossible.

    Args:
        state_dir_name: The state directory's name.

    Returns:
        The root, or None for a name `repo_id` cannot have produced.
    """
    flat, _, tag = state_dir_name.rpartition("-")
    try:
        bits_val = int(tag, 16)
    except ValueError:
        return None
    dashes = flat.count("-")
    if bits_val >= (1 << dashes):
        return None
    marks = format(bits_val, f"0{dashes}b") if dashes else ""
    out: list[str] = []
    it = iter(marks)
    for ch in flat:
        out.append(("/" if next(it) == "1" else "-") if ch == "-" else ch)
    candidate = pathlib.Path("/" + "".join(out))
    return candidate if repo_id(candidate) == state_dir_name else None


def _head_bytes(s: str, limit: int) -> str:
    """Return the longest prefix fitting in the byte limit, never splitting a character."""
    return s.encode()[:limit].decode(errors="ignore")


def _tail_bytes(s: str, limit: int) -> str:
    """Return the longest suffix fitting in the byte limit, never splitting a character."""
    raw = s.encode()[-limit:]
    while raw:
        try:
            return raw.decode()
        except UnicodeDecodeError:
            raw = raw[1:]
    return ""


def project_root(start: pathlib.Path, *, allow_pack: bool = False) -> pathlib.Path:
    """Return the project the path is inside, or the path itself outside one.

    Walks for `.git` rather than asking git, since this is on every command's path.
    A linked worktree is its repository's project, and so is a session's clone
    (`session_clone_origin`); any other `.git` file makes its directory a project of its
    own. No stop at `$HOME`: under `git init $HOME` every directory is one repo, and
    splitting it would give two runs separate locks on one working tree.

    Args:
        start: The path, such as the cwd.
        allow_pack: Allow a pack while importing or replacing it.

    Returns:
        The project root, resolved.
    """
    root = checkout_root(start)
    if (root / ".git").is_file():
        git_dir = linked_worktree_git_dir(root)
        if git_dir is not None and git_dir.name == ".git":
            root = git_dir.parent
    elif (origin := session_clone_origin(root)) is not None:
        root = origin
    if not allow_pack:
        pack_manifest.check_origin(root)
    return root


def checkout_root(start: pathlib.Path) -> pathlib.Path:
    """Return the nearest directory holding a `.git`, or the path itself outside one."""
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


# Written into a session clone's own git dir, where no commit and no `git status` sees it.
SESSION_CLONE_ORIGIN = "agent6-origin"


def session_clone_origin(root: pathlib.Path) -> pathlib.Path | None:
    """Return the repository a session's clone was made from, or None for any other checkout.

    The link holds both ways, as a linked worktree's does: the clone names the repository
    and the repository's state names the clone (`session_clone_record`). A marker alone,
    in a directory someone else prepared or one a jailed command rewrote, names nothing, so
    it cannot give a directory another repository's state and config.

    Args:
        root: The checkout whose git dir is read.

    Returns:
        The repository, resolved, when both sides agree.
    """
    try:
        text = (root / ".git" / SESSION_CLONE_ORIGIN).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    origin = pathlib.Path(text)
    if not text or not origin.is_absolute() or not (origin / ".git").exists():
        return None
    origin = origin.resolve()
    return origin if session_clone_record(origin, root).is_file() else None


def session_clone_record(origin: pathlib.Path, clone: pathlib.Path) -> pathlib.Path:
    """Return the file in a repository's state that names one of its session clones.

    Args:
        origin: The repository, a checkout root.
        clone: The clone.

    Returns:
        `<state base>/<repository id>/worktrees/<clone id>`, which no jail can reach.
    """
    return state_base() / repo_id(origin.resolve()) / "worktrees" / repo_id(clone.resolve())


def _named_by(file: pathlib.Path, prefix: str = "") -> pathlib.Path | None:
    """Return the path that a `.git` or a `commondir` file holds, read as git reads it.

    A relative path starts at the file's folder. Of what follows the path only line ends go: a
    name can end in a space.

    Args:
        file: The file.
        prefix: What git requires before the path.

    Returns:
        The path, not resolved; None for a file that is missing, is not UTF-8 or holds no path.
    """
    try:
        # Not a FIFO: a command can put one there, and a read of it waits for a writer.
        text = file.read_bytes().decode() if file.is_file() else ""
    except (OSError, UnicodeDecodeError):
        return None
    named = text.removeprefix(prefix).rstrip("\r\n")
    if not text.startswith(prefix) or not named or "\0" in named:
        return None
    return file.parent / named


def git_dirs(checkout: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Return the folders that git reads a checkout's repository from, wherever they lie.

    No git runs: agent6's own git gets a jail that is built from the answer.

    Args:
        checkout: The folder that holds `.git`.

    Returns:
        What `git rev-parse` names as the git dir and the common dir, then the git dir that the
        checkout's `.git` access record holds; resolved, each once, without a missing one.
    """
    dot_git, held = checkout / ".git", git_exposure(checkout)
    git_dir = dot_git if dot_git.is_dir() else _named_by(dot_git, "gitdir: ")
    found = [held.git_dir if held is not None else None]
    # git takes no folder without a HEAD for a repository.
    if git_dir is not None and os.path.lexists(git_dir / "HEAD"):
        found = [git_dir, _named_by(git_dir / "commondir"), *found]
    return tuple(dict.fromkeys(d.resolve() for d in found if d is not None and d.is_dir()))


def linked_worktree_git_dir(root: pathlib.Path) -> pathlib.Path | None:
    """Return the repository git dir of a linked worktree, or None for any other checkout.

    The checkout's `.git` access record holds it once a start recorded it: commands there can
    rewrite or replace the `.git` file and the entry's `commondir`. Without a recorded dir, it
    is resolved as git does, from those two files.

    Args:
        root: The checkout.

    Returns:
        The git dir, resolved; without a recorded one, None when `.git` is not a file pointing
        at an entry with a readable `commondir`.
    """
    held = git_exposure(root)
    if held is not None and held.git_dir is not None:
        return held.git_dir
    entry = _named_by(root / ".git", "gitdir: ")
    common = _named_by(entry / "commondir") if entry is not None else None
    return common.resolve() if common is not None else None


def state_dir(repo_root: pathlib.Path, *, allow_pack: bool = False) -> pathlib.Path:
    """Return the per-repo state directory, keyed on the project rather than the cwd."""
    return state_base() / repo_id(project_root(repo_root, allow_pack=allow_pack))


def git_exposure_record(checkout: pathlib.Path) -> pathlib.Path:
    """Return the file that records a model's commands could write a checkout's `.git`.

    Keyed on the checkout itself, so a session's clone has its own, removed with its state.
    `git_exposure` reads it.

    Args:
        checkout: The workspace whose commands had the access.

    Returns:
        The record's path under the state base.
    """
    return state_base() / repo_id(checkout) / "git-writable"


@dataclasses.dataclass(frozen=True, slots=True)
class GitExposure:
    """What a checkout's `.git` access record holds.

    Attributes:
        level: Line 1: the `sandbox.isolation` the commands last ran under, or what an older
            agent6 wrote there (a time, nothing).
        git_dir: Line 2, for a linked worktree: its repository git dir, as the start that first
            recorded one held it; None where the record holds none.
    """

    level: str
    git_dir: pathlib.Path | None


def git_exposure(checkout: pathlib.Path) -> GitExposure | None:
    """Return what a checkout's `.git` access record holds, or None where it has none.

    Args:
        checkout: The workspace whose commands had the access.

    Returns:
        The level word and the git dir; a record that cannot be read holds no word and no dir,
        and a line 2 that is no absolute path, or runs past one line, holds no dir.
    """
    try:
        text = os.fsdecode(git_exposure_record(checkout).read_bytes())
    except FileNotFoundError:
        return None
    except OSError:
        return GitExposure("", None)
    level, _, rest = text.partition("\n")
    named = rest.removesuffix("\n")
    absolute = named.startswith("/") and "\n" not in named
    return GitExposure(level.strip(), pathlib.Path(named) if absolute else None)


def write_git_exposure(checkout: pathlib.Path, exposure: GitExposure) -> None:
    """Write a checkout's `.git` access record in one rename, so no reader sees half of it.

    Args:
        checkout: The workspace whose commands get the access.
        exposure: The level, and the git dir of a linked worktree.
    """
    record = git_exposure_record(checkout)
    mkdir_for_real_user(record.parent)
    line = "" if exposure.git_dir is None else f"{exposure.git_dir}\n"
    portable.atomic_write(record, os.fsencode(f"{exposure.level}\n{line}"))


def recorded_checkout(path: pathlib.Path) -> pathlib.Path | None:
    """Return the checkout at or above a path whose `.git` access record exists.

    The walk goes up from the path as written, then from its target: a link that leads out
    of a recorded checkout and a link that leads into one both find that checkout.

    Args:
        path: The directory git runs in, or the repository it works on.

    Returns:
        The first folder with a record, resolved; None where no folder has one.
    """
    written, target = path.absolute(), path.resolve()
    for folder in dict.fromkeys((written, *written.parents, target, *target.parents)):
        if git_exposure_record(folder).exists():
            return folder.resolve()
    return None


def repo_config_path(repo_root: pathlib.Path, *, allow_pack: bool = False) -> pathlib.Path:
    """Return the per-repo config file, `<state_dir>/config.toml`, out of the repo."""
    return state_dir(repo_root, allow_pack=allow_pack) / "config.toml"


def is_root() -> bool:
    """Return whether the process runs as root."""
    return os.geteuid() == 0


def root_optin_enabled(cli_flag: bool) -> bool:
    """Return whether the operator allowed root: `--allow-root` or `AGENT6_ALLOW_ROOT=1`."""
    return cli_flag or os.environ.get(_ALLOW_ROOT_ENV) == "1"


def mkdir_for_real_user(path: pathlib.Path, user: RealUser | None = None) -> None:
    """Create the directory and its missing ancestors, chowning what was created to the operator.

    Under `sudo` a root-owned base would block every later non-root sibling. The
    handover covers the topmost directory created, recursively; a pre-existing
    directory is never rechowned or rechmodded.

    Args:
        path: The directory.
        user: The operator; None resolves the effective one.
    """
    missing: list[pathlib.Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    # 0700: a non-traversable base shields the files inside whatever the umask.
    for d in reversed(missing):
        d.mkdir(mode=0o700, exist_ok=True)
    path.mkdir(parents=True, exist_ok=True)
    chown_to_real_user(missing[-1] if missing else path, user)


def chown_to_real_user(path: pathlib.Path, user: RealUser | None = None) -> None:
    """Chown a tree back to the operator, when the process is root through `sudo`.

    Every target is named relative to an open directory fd and no link is followed,
    so a jailed command holding write on the tree cannot swap a component between
    the walk and the call. Permission errors are swallowed; permissions are never
    weakened to compensate.

    Args:
        path: The tree's root.
        user: The operator; None resolves the effective one.
    """
    if os.geteuid() != 0:
        return
    user = user or effective_user()
    if not user.via_sudo:
        return
    with contextlib.suppress(OSError):
        os.lchown(path, user.uid, user.gid)
    if path.is_symlink() or not path.is_dir():
        return
    for _dirpath, dirnames, filenames, dir_fd in os.fwalk(path, follow_symlinks=False):
        for name in (*dirnames, *filenames):
            with contextlib.suppress(OSError):
                os.chown(name, user.uid, user.gid, dir_fd=dir_fd, follow_symlinks=False)
