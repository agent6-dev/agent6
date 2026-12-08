# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The jail agent6's own git gets in a checkout whose commands could write its `.git`.

It is the jail a command in that checkout gets (`policy.workspace_jail`), with three
differences: `.git` is writable, there is no network, and it has two folders of its own
under agent6's state. A linked worktree's recorded git dir is the one more grant.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shutil
import tempfile

from agent6 import kinds, paths
from agent6.config import model as config_model
from agent6.sandbox import jail
from agent6.tools import policy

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
            indexes and `TMPDIR`) and `config` (read-only: the git config agent6 wrote).
    """

    policy: kinds.JailPolicy
    folder: pathlib.Path

    def close(self) -> None:
        """Remove the folder; it follows no link a jailed git left in it."""
        shutil.rmtree(self.folder, ignore_errors=True)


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
        folder = pathlib.Path(tempfile.mkdtemp(prefix="agent6-git-jail-", dir=base))
    except OSError as exc:
        raise jail.JailUnavailableError(f"cannot make a git jail folder in {base}: {exc}") from exc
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
        )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return GitJail(jailed, folder)


def worktree_entry(checkout: pathlib.Path, git_dir: pathlib.Path) -> pathlib.Path:
    """Return the entry of a repository git dir that git keeps for one linked worktree.

    Found from the git dir's own `worktrees/*/gitdir` files, which commands in the worktree
    cannot write, never from the worktree's `.git` pointer, which they can.

    Args:
        checkout: The linked worktree.
        git_dir: Its repository's git dir, as agent6 recorded it.

    Returns:
        The entry.

    Raises:
        JailUnavailableError: No entry, or more than one, names the worktree.
    """
    here = checkout.resolve()
    found: list[pathlib.Path] = []
    for entry in sorted((git_dir / "worktrees").glob("*")):
        try:
            named = entry / (entry / "gitdir").read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if named.name == ".git" and named.parent.resolve() == here:
            found.append(entry)
    if len(found) != 1:
        raise jail.JailUnavailableError(
            f"the repository git dir agent6 recorded for {checkout} ({git_dir}) keeps"
            f" {len(found)} worktree entries for it, not one: run `git worktree prune` there"
        )
    return found[0]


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
            raise jail.JailUnavailableError(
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
