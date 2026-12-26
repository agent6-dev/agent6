# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Answer `os.lstat` and `os.access` for a test's own paths, as a system folder would.

A test cannot make a link that root owns. agent6 follows a link in a granted path only where
root owns the link and its folder and `os.access` says the user cannot write the folder.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection

import pytest

type _Path = str | bytes | os.PathLike[str] | os.PathLike[bytes]


def own(
    monkeypatch: pytest.MonkeyPatch,
    *,
    root: Collection[pathlib.Path] = (),
    unwritable: Collection[pathlib.Path] = (),
    writable: Collection[pathlib.Path] = (),
) -> None:
    """Replace `os.lstat` and `os.access` for the named paths and no other.

    Args:
        monkeypatch: The test's patcher.
        root: The paths whose `os.lstat` names uid 0 as the owner.
        unwritable: The folders `os.access` calls not writable.
        writable: The folders `os.access` calls writable.
    """
    owned = {str(path) for path in root}
    answers = {str(path): False for path in unwritable}
    answers.update({str(path): True for path in writable})
    real_lstat, real_access = os.lstat, os.access

    def lstat(path: _Path, *, dir_fd: int | None = None) -> os.stat_result:
        found = real_lstat(path, dir_fd=dir_fd)
        if os.fsdecode(path) not in owned:
            return found
        fields = list(found)
        fields[4] = 0  # st_uid
        return os.stat_result(fields)

    def access(
        path: _Path,
        mode: int,
        *,
        dir_fd: int | None = None,
        effective_ids: bool = False,
        follow_symlinks: bool = True,
    ) -> bool:
        answer = answers.get(os.fsdecode(path)) if mode == os.W_OK else None
        if answer is not None:
            return answer
        return real_access(
            path, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks
        )

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "access", access)


def system_links(monkeypatch: pytest.MonkeyPatch, *links: pathlib.Path) -> None:
    """Make each link read as one the user cannot change: root's, in a folder of root's.

    Args:
        monkeypatch: The test's patcher.
        *links: The links, each named through its real folder.
    """
    folders = {link.parent for link in links}
    own(monkeypatch, root={*links, *folders}, unwritable=folders)
