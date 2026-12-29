# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Workspaces whose repository lies in another folder than `.git`, each made with git."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable

from tests import child_env


@dataclasses.dataclass(frozen=True, slots=True)
class Layout:
    """A workspace, and the folders git reads its repository from.

    Attributes:
        workspace: The folder a session starts in.
        git_dir: What `git rev-parse --absolute-git-dir` answers there.
        common: What `git rev-parse --git-common-dir` answers there.
        kept: The folder of the workspace that a `full` jail binds read-only for them; None where
            they lie outside.
    """

    workspace: pathlib.Path
    git_dir: pathlib.Path
    common: pathlib.Path
    kept: pathlib.Path | None

    @property
    def dirs(self) -> tuple[pathlib.Path, ...]:
        """The two folders, or the one where they are the same."""
        return tuple(dict.fromkeys((self.git_dir, self.common)))


def _separate(base: pathlib.Path, store: str) -> pathlib.Path:
    ws = base / "ws"
    (ws / store).parent.mkdir(parents=True, exist_ok=True)
    child_env.git(base, "init", "-q", "--separate-git-dir", str(ws / store), str(ws))
    child_env.git(ws, "commit", "-q", "--allow-empty", "-m", "seed")
    return ws


def _relative(base: pathlib.Path) -> pathlib.Path:
    ws = _separate(base, "meta.git")
    (ws / ".git").write_text("gitdir: ./meta.git\n", encoding="utf-8")
    return ws


def _link(base: pathlib.Path) -> pathlib.Path:
    ws = _separate(base, "meta.git")
    (ws / ".git").unlink()
    (ws / ".git").symlink_to("meta.git")
    return ws


def _around(base: pathlib.Path) -> pathlib.Path:
    """Make a linked worktree, then move its repository into it."""
    main, ws = base / "main", base / "ws"
    child_env.init_repo(main)
    child_env.git(main, "worktree", "add", "-q", "--detach", str(ws))
    main.rename(ws / "main")
    child_env.git(ws / "main", "worktree", "repair", str(ws))
    return ws


def _beside(base: pathlib.Path) -> pathlib.Path:
    """Make a `.git` folder whose `commondir` file names a folder of the workspace."""
    ws = base / "ws"
    child_env.init_repo(ws)
    (ws / "store").mkdir()
    for name in ("config", "objects", "refs"):
        (ws / ".git" / name).rename(ws / "store" / name)
    (ws / ".git/commondir").write_text("../store\n", encoding="utf-8")
    return ws


def _submodule(base: pathlib.Path) -> pathlib.Path:
    child_env.init_repo(base / "source")
    child_env.init_repo(base / "super")
    add = ("-c", "protocol.file.allow=always", "submodule", "add", "-q")
    child_env.git(base / "super", *add, str(base / "source"), "sub")
    return base / "super/sub"


_MAKE: dict[str, Callable[[pathlib.Path], pathlib.Path]] = {
    "first level": lambda base: _separate(base, "meta.git"),
    "relative file": _relative,
    "several levels down": lambda base: _separate(base, "build/cache/a/repo.git"),
    "worktree around its repository": _around,
    "common dir beside .git": _beside,
    "link": _link,
    "subfolder of the checkout": lambda base: _separate(base, "sub/meta.git") / "sub",
    "submodule": _submodule,
    "elsewhere": lambda base: _separate(base, "../store/repo.git"),
}
# Each kind with its repository in the workspace, and the name of `Layout.kept` there.
INSIDE = {
    "first level": "meta.git",
    "relative file": "meta.git",
    "several levels down": "build",
    "worktree around its repository": "main",
    "common dir beside .git": "store",
    "link": "meta.git",
    "subfolder of the checkout": "meta.git",
}
OUTSIDE = ("submodule", "elsewhere")
# A `.git` file that names no repository.
BROKEN = {
    "missing folder": b"gitdir: src/gone.git\n",
    "no git dir": b"gitdir: src\n",
    "garbage": b"garbage\n",
    "NUL": b"gitdir: src\0x\n",
    "empty": b"",
}


def make(base: pathlib.Path, kind: str) -> Layout:
    """Make a layout of `INSIDE` or `OUTSIDE` in a folder, and ask git where the repository is."""
    ws = _MAKE[kind](base.resolve())
    git_dir = pathlib.Path(child_env.git(ws, "rev-parse", "--absolute-git-dir"))
    common = (ws / child_env.git(ws, "rev-parse", "--git-common-dir")).resolve()
    return Layout(ws, git_dir, common, ws / INSIDE[kind] if kind in INSIDE else None)


def broken(base: pathlib.Path, kind: str) -> pathlib.Path:
    """Make a workspace with a folder `src` and a `.git` file of `BROKEN`; return it."""
    ws = base.resolve() / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".git").write_bytes(BROKEN[kind])
    return ws
