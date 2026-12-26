# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The jail agent6's own git gets in a checkout whose commands could write its `.git`.

It is the jail a command in that checkout gets (`policy.workspace_jail`), with four
differences: `.git` is writable, there is no network, its HOME gets no link to a granted
folder, and it has two folders of its own under agent6's state. A linked worktree's recorded
git dir is the one more grant.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import dataclasses
import functools
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Generator, Sequence

from agent6 import kinds, path_safety, paths
from agent6.config import model as config_model
from agent6.sandbox import jail_launcher, jail_spawn
from agent6.tools import policy
from agent6.vcs.git import policy as git_policy

# The operator's keys the written config carries, each safe there for the reason given.
# Nothing else is copied: a URL with a token, a credential helper, an extra header, a signing
# key, an ssh command. A new key joins by decision.
CARRIED_KEYS: tuple[str, ...] = (
    r"user\.name",  # a string git writes into agent6's commits
    r"user\.email",  # a string git writes into agent6's commits
    r"core\.autocrlf",  # decides the line endings stored, as on the host
    r"core\.eol",  # decides the line endings written out, as on the host
    r"core\.safecrlf",  # refuses a line-ending change git cannot reverse, as on the host
    r"filter\..+\.clean",  # the operator's own driver: it runs inside this jail
    r"filter\..+\.smudge",  # the operator's own driver: it runs inside this jail
    r"filter\..+\.process",  # the operator's own driver: it runs inside this jail
    r"filter\..+\.required",  # makes the operator's driver fail loudly, never pass through
    r"merge\..+\.driver",  # the operator's own driver: it runs inside this jail
)
_CARRIED = re.compile("|".join(CARRIED_KEYS))


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorGitConfig:
    """The operator's git config as git on the host reads it with no repository.

    Attributes:
        entries: The system entries, then the global ones, as `git config --list` prints
            them; the value None for a key set with no `=`.
        ignore: The ignore file git on the host reads; None for none.
        attributes: The attributes file git on the host reads; None for none.
    """

    entries: tuple[tuple[str, str | None], ...]
    ignore: pathlib.Path | None
    attributes: pathlib.Path | None


@dataclasses.dataclass(frozen=True, slots=True)
class GitJail:
    """The jail agent6's git runs in for one checkout, and the folder it owns.

    Attributes:
        policy: The policy, naming no command.
        folder: The folder under agent6's state holding the jail's `tmp` (read-write: temp
            indexes and `TMPDIR`) and `config` (read-only: the git config agent6 wrote, and
            blame's work trees).
    """

    policy: kinds.JailPolicy
    folder: pathlib.Path

    def close(self) -> None:
        """Remove the folder; it follows no link a jailed git left in it."""
        shutil.rmtree(self.folder, ignore_errors=True)


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Open:
    """One open git jail and the serving launcher that starts each git process in it.

    Attributes:
        checkout: The recorded checkout.
        settings: The agent6 config the jail opened under.
        jail: The jail's policy and folder.
        spawner: The launcher.
    """

    checkout: pathlib.Path
    settings: config_model.Config
    jail: GitJail
    spawner: jail_spawn.Spawner

    @property
    def policy(self) -> kinds.JailPolicy:
        """The jail's policy, naming no command; the checkout's side of a transfer runs under it."""
        return self.jail.policy

    @property
    def temp(self) -> pathlib.Path:
        """The jail's own temp folder, read-write inside it, where agent6 makes git's."""
        return self.jail.folder / "tmp"

    @property
    def config(self) -> pathlib.Path:
        """The jail's config folder, read-only inside it, where agent6 makes blame's work tree."""
        return self.jail.folder / "config"

    def spawn(
        self, argv: Sequence[str], *, env: dict[str, str], cwd: pathlib.Path
    ) -> jail_spawn.SpawnedProcess:
        """Start one command in the jail, its environment the jail's and then `env`.

        Args:
            argv: The command.
            env: Variables set over the jail's environment.
            cwd: The directory it runs in, entered inside the jail.

        Returns:
            The running command.

        Raises:
            JailUnavailableError: The launcher is gone.
        """
        merged = {**dict(self.jail.policy.env), **env}
        with _opened_lock:
            holds = _retired if self in _retired else _opened
            if self not in holds:
                raise jail_launcher.JailUnavailableError("the spawner is closed")
            holds[self] += 1
        try:
            return self.spawner.spawn(
                argv,
                env=tuple(merged.items()),
                cwd=cwd,
                on_release=functools.partial(_release, self),
            )
        except BaseException:
            _release(self)
            raise

    def close(self) -> None:
        """Close the launcher, which kills what still runs, then remove the folder."""
        self.spawner.close()
        self.jail.close()


_MAX_OPEN = 8
# Hold counts in order of last lookup, oldest first. A process finalizer can run during a lookup.
_opened: collections.OrderedDict[Open, int] = collections.OrderedDict()
# A block can still spawn in its jail after the checkout leaves the lookup table.
_retired: dict[Open, int] = {}
_opened_lock = threading.RLock()


@contextlib.contextmanager
def _update() -> Generator[None]:
    closing: list[Open] = []
    with _opened_lock:
        yield
        for opened in tuple(_retired):
            if _retired.get(opened) == 0:
                del _retired[opened]
                closing.append(opened)
        limit = _MAX_OPEN - len(_retired)
        if len(_opened) > limit:
            for opened in tuple(_opened):
                if _opened.get(opened) == 0:
                    del _opened[opened]
                    closing.append(opened)
                    if len(_opened) <= limit:
                        break
    for opened in closing:
        opened.close()


def _release(opened: Open) -> None:
    with _update():
        holds = _retired if opened in _retired else _opened
        if opened in holds:  # close_all and a forked child forget even held jails.
            holds[opened] -= 1


def close_checkout(checkout: pathlib.Path) -> None:
    """Stop reusing a checkout's git jails and close each when its last hold ends.

    Args:
        checkout: The directory agent6 is about to remove or move.
    """
    with _update():
        if not _opened:
            return
        # A reserved name can already be a link to a different checkout.
        resolved = checkout.parent.resolve() / checkout.name
        for opened in tuple(_opened):
            if opened.checkout == resolved and opened in _opened:
                _retired[opened] = _opened.pop(opened)


def opener(
    config: config_model.Config,
) -> Callable[[pathlib.Path], contextlib.AbstractContextManager[Open | None]]:
    """Return a function that holds a recorded checkout's git jail under a config.

    A checkout shares one jail across equal agent6 configs. Under `git.backend = "git"`, each
    jail reads the operator's git config, including the commit identity, when it opens; under
    another backend no git runs in it, and it reads none. Each block, command and
    temporary folder holds its jail. Above eight open jails the process closes the least
    recently used jail without a hold, if any. When agent6 removes or moves a checkout,
    its jails close as soon as they have no holds.

    Args:
        config: The config of the process that runs git.

    Returns:
        A function whose block yields the jail, or None where git runs on the host.
    """
    return functools.partial(_open, config=config)


@contextlib.contextmanager
def _open(checkout: pathlib.Path, *, config: config_model.Config) -> Generator[Open | None]:
    """Hold a recorded checkout's git jail, opening it on first use.

    Args:
        checkout: The checkout, resolved.
        config: The config of the process that runs git.

    Yields:
        The jail; None where the level is `none`.

    Raises:
        JailUnavailableError: The checkout's `.git` is there and no directory and its record
            holds no git dir, the recorded git dir is stale, or the jail cannot open.
    """
    with _update():
        for entry in tuple(_opened):
            if (
                entry.checkout == checkout
                and (entry.settings is config or entry.settings == config)
                and entry in _opened
            ):
                opened = entry
                _opened.move_to_end(opened)
                _opened[opened] += 1
                break
        else:
            opened = _launch(checkout, config)
            if opened is not None:
                _opened[opened] = 1
    try:
        yield opened
    finally:
        if opened is not None:
            _release(opened)


def _launch(checkout: pathlib.Path, config: config_model.Config) -> Open | None:
    # Commands can rewrite a linked worktree's `.git` file: take the git dir from its record.
    held = paths.git_exposure(checkout)
    git_dir = held.git_dir if held is not None else None
    # Under another backend agent6 starts no git: only the fixed file commands run here.
    operator = (
        operator_config() if config.git.backend == "git" else OperatorGitConfig((), None, None)
    )
    made = for_checkout(checkout, config, operator, worktree_git_dir=git_dir)
    if made is None:
        return None
    try:
        dot_git = checkout / ".git"
        if git_dir is None and dot_git.exists(follow_symlinks=False) and not dot_git.is_dir():
            raise jail_launcher.JailUnavailableError(
                f"the .git of {checkout} is no directory, and its record"
                f" {paths.git_exposure_record(checkout)} holds no repository git dir."
                " A run that starts in a linked worktree records one. For a submodule or a"
                " separate git dir, check the .git file, which a command run there could"
                " have changed, then delete the record"
            )
        spawner = jail_spawn.Spawner.open(made.policy)
    except BaseException:
        made.close()
        raise
    return Open(checkout, config, made, spawner)


@atexit.register
def close_all() -> None:
    """Close every git jail this process opened."""
    with _opened_lock:
        opened = [*_opened, *_retired]
        _opened.clear()
        _retired.clear()
    for entry in opened:
        entry.close()


# A forked child shares its parent's launchers and folders: they stay the parent's to close.
os.register_at_fork(after_in_child=_opened.clear)
os.register_at_fork(after_in_child=_retired.clear)


def operator_config() -> OperatorGitConfig:
    """Return the operator's git config as git on the host reads it with no repository.

    Returns:
        The system entries, then the global ones, and the ignore and attributes files.

    Raises:
        JailUnavailableError: git on the host could not read it.
    """
    listed = _host_git("config", "--list", "--show-scope", "--includes", "-z")
    if listed.returncode != 0:
        raise jail_launcher.JailUnavailableError(
            f"git could not list your git config: {listed.stderr}"
        )
    entries: list[tuple[str, str | None]] = []
    fields = listed.stdout.split("\0")
    for scope, entry in zip(fields[::2], fields[1::2], strict=False):
        if scope in ("system", "global"):
            key, newline, value = entry.partition("\n")
            entries.append((key, value if newline else None))
    return OperatorGitConfig(
        tuple(entries),
        _named_file("core.excludesFile", "ignore"),
        _named_file("core.attributesFile", "attributes"),
    )


def _named_file(key: str, name: str) -> pathlib.Path | None:
    """Return the file a `core.*File` key names on the host, else git's default for it.

    Args:
        key: `core.excludesFile` or `core.attributesFile`.
        name: The default's name under `$XDG_CONFIG_HOME/git`.

    Returns:
        The file, which may not exist; None where git reads none.

    Raises:
        JailUnavailableError: git on the host could not read the key.
    """
    found = _host_git("config", "--type=path", "--get", key)
    if found.returncode == 0:
        return pathlib.Path(found.stdout.removesuffix("\n"))
    # git exits 1 for a key that is not set.
    if found.returncode != 1:
        raise jail_launcher.JailUnavailableError(f"git could not read {key}: {found.stderr}")
    if config_home := os.environ.get("XDG_CONFIG_HOME"):
        return pathlib.Path(config_home, "git", name)
    if home := os.environ.get("HOME"):
        return pathlib.Path(home, ".config", "git", name)
    return None


def _host_git(*args: str) -> subprocess.CompletedProcess[str]:
    """Run one git config query on the host from `/`, where no repository's config applies.

    Args:
        *args: git's arguments.

    Returns:
        The finished process.

    Raises:
        JailUnavailableError: git did not start or gave no answer.
    """
    try:
        # `-C /` with no cwd: no record routes it into a jail, which may be what it is reading for.
        argv = [git_policy.git(), "-C", "/", *args]
        return git_policy.fixed_query(argv, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise jail_launcher.JailUnavailableError(
            f"git could not read your git config: {exc}"
        ) from exc


def for_checkout(
    checkout: pathlib.Path,
    config: config_model.Config,
    operator: OperatorGitConfig,
    *,
    worktree_git_dir: pathlib.Path | None = None,
) -> GitJail | None:
    """Return the jail agent6's git gets in a checkout, at `policy.workspace_isolation`'s level.

    Args:
        checkout: The checkout whose `.git` access record agent6 found.
        config: The config of the process that runs git.
        operator: The operator's git config, which `write_config` carries from.
        worktree_git_dir: The repository git dir recorded for a linked worktree. git gets it
            and the worktree's entry in it read-write, and is told that entry by name, so a
            rewritten `.git` pointer is never followed.

    Returns:
        The jail; None where the level is `none` and git runs on the host.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The level is weaker than the checkout's commands had,
            `policy.jail_policy` refused, the folder could not be made, or an operator's file
            could not be copied.
    """
    isolation = policy.workspace_isolation(checkout, config)
    if isolation == "none":
        return None
    base = paths.state_base() / "git-jail"
    try:
        paths.mkdir_for_real_user(base)
        folder = pathlib.Path(tempfile.mkdtemp(prefix="agent6-git-jail-", dir=base)).resolve()
    except OSError as exc:
        raise jail_launcher.JailUnavailableError(
            f"cannot make a git jail folder in {base}: {exc}"
        ) from exc
    try:
        temp, own = folder / "tmp", folder / "config"
        temp.mkdir(mode=0o700)
        own.mkdir(mode=0o700)
        written = write_config(own, operator)
        env = {"GIT_CONFIG_GLOBAL": str(written), "GIT_CONFIG_NOSYSTEM": "1"}
        # A command's jail in the checkout, with no network and the two folders.
        commands = policy.jail_policy(
            checkout,
            config,
            isolation,
            (),
            network="none",
            temp_dir=temp,
            extra_ro_paths=(own,),
            worktree_git_dir=worktree_git_dir,
        )
        # A linked worktree's repository git dir turns read-write, and git gets its entry.
        git_dirs = () if worktree_git_dir is None else (worktree_git_dir,)
        if worktree_git_dir is not None:
            env["GIT_DIR"] = str(worktree_entry(checkout, worktree_git_dir))
            env["GIT_WORK_TREE"] = str(checkout)
        dot_git = (checkout / ".git").resolve()
        jailed = dataclasses.replace(
            commands,
            env=tuple(sorted({**dict(commands.env), **env}.items())),
            # `.git` turns writable where the commands' jail binds it read-only.
            extra_protect_paths=tuple(p for p in commands.extra_protect_paths if p != dot_git),
            extra_ro_paths=tuple(p for p in commands.extra_ro_paths if p not in git_dirs),
            extra_rw_paths=(*commands.extra_rw_paths, *git_dirs),
            home_links=(),
        )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return GitJail(jailed, folder)


# A `gitdir` file holds one path: PATH_MAX and its newline.
_GITDIR_LIMIT = 4097


def worktree_entry(checkout: pathlib.Path, git_dir: pathlib.Path) -> pathlib.Path:
    """Return the entry of a repository git dir that git keeps for one linked worktree.

    Found from the git dir's own `worktrees/*/gitdir` files, which commands in the worktree
    cannot write, never from the worktree's `.git` pointer, which they can. Commands of the
    main checkout can write those files where it has a record of its own: each is read through
    `path_safety`, which follows no link, takes a regular file only and stops at one path.

    Args:
        checkout: The linked worktree.
        git_dir: Its repository's git dir, as agent6 recorded it.

    Returns:
        The entry.

    Raises:
        JailUnavailableError: The git dir is gone or keeps no entry for the worktree, so its
            record is stale, or it keeps more than one.
    """
    here = checkout.resolve()
    found: list[pathlib.Path] = []
    names: list[str] = []
    try:
        listed = path_safety.list_contained(path_safety.contain(git_dir, "worktrees"))
        names = sorted(entry.name for entry in listed)
    except (OSError, path_safety.ContainmentError):
        pass  # no `worktrees` folder to list: no entry is found, and the refusal below says so
    for name in names:
        entry = git_dir / "worktrees" / name
        try:
            gitdir = path_safety.contain(git_dir, pathlib.Path("worktrees", name, "gitdir"))
            named = entry / path_safety.read_contained(gitdir, limit_chars=_GITDIR_LIMIT).strip()
            mine = named.name == ".git" and named.parent.resolve() == here
        except (OSError, ValueError, path_safety.ContainmentError):
            continue  # unreadable, not text, or a NUL in the path it names: not this checkout's
        if mine:
            found.append(entry)
    if len(found) == 1:
        return found[0]
    recorded = f"the repository git dir agent6 recorded for {checkout} ({git_dir})"
    if found:
        raise jail_launcher.JailUnavailableError(
            f"{recorded} keeps {len(found)} worktree entries for it, not one:"
            " run `git worktree prune` there"
        )
    what = "keeps no worktree entry for it" if git_dir.is_dir() else "is gone"
    raise jail_launcher.JailUnavailableError(
        f"{recorded} {what}: delete {paths.git_exposure_record(checkout)}, and the next start"
        " there reads the dir from its .git file, which a command run there could have changed"
    )


def write_config(folder: pathlib.Path, operator: OperatorGitConfig) -> pathlib.Path:
    """Write the operator's carried git config, and copies of the ignore and attributes files.

    The two files are always named, copied in or empty, so git never reads one under the
    jail's HOME.

    Args:
        folder: The jail's config folder.
        operator: The operator's git config.

    Returns:
        The written config file, for `GIT_CONFIG_GLOBAL`.

    Raises:
        JailUnavailableError: An operator's file could not be copied.
    """
    entries = [(key, value) for key, value in operator.entries if _CARRIED.fullmatch(key)]
    named = (
        ("core.excludesfile", "ignore", operator.ignore),
        ("core.attributesfile", "attributes", operator.attributes),
    )
    for key, name, source in named:
        copy = folder / name
        copy.write_bytes(b"")
        try:
            if source is not None:
                shutil.copyfile(source, copy)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            pass  # git reads no such file on the host either
        except OSError as exc:
            raise jail_launcher.JailUnavailableError(
                f"cannot copy {source} for agent6's git: {exc}"
            ) from exc
        entries.append((key, str(copy)))
    written = folder / "gitconfig"
    written.write_bytes(os.fsencode("".join(_config_line(k, v) for k, v in entries)))
    return written


def _config_line(key: str, value: str | None) -> str:
    """Return one config entry in git's file syntax, under a section header of its own."""
    section, _, rest = key.partition(".")
    subsection, _, name = rest.rpartition(".")
    if subsection:
        quoted = subsection.replace("\\", "\\\\").replace('"', '\\"')
        header = f'[{section} "{quoted}"]'
    else:
        header = f"[{section}]"
    if value is None:
        return f"{header}\n\t{name}\n"
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\b", "\\b")
    )
    return f'{header}\n\t{name} = "{escaped}"\n'
