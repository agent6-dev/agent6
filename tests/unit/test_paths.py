# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.paths (XDG resolution, sudo/root handling)."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from agent6 import paths
from tests import child_env, git_layouts


@pytest.mark.parametrize("kind", [*git_layouts.INSIDE, *git_layouts.OUTSIDE])
def test_the_git_dirs_of_a_checkout_are_the_folders_git_names(
    tmp_path: pathlib.Path, kind: str
) -> None:
    made = git_layouts.make(tmp_path, kind)
    assert paths.git_dirs(paths.checkout_root(made.workspace)) == made.dirs


@pytest.mark.parametrize(
    ("store", "text"),
    [
        ("meta.git ", "gitdir: meta.git \n"),
        ("meta.git", "gitdir: meta.git\r\n\r\n"),
        ("meta.git", "gitdir:meta.git\n"),
        ("meta.git", " gitdir: meta.git\n"),
        ("meta.git", "gitdir: meta.git\nmore\n"),
    ],
)
def test_a_git_file_is_read_as_git_reads_it(tmp_path: pathlib.Path, store: str, text: str) -> None:
    """A name that ends in a space lost it, and a file git refuses was read."""
    ws = tmp_path.resolve() / "ws"
    child_env.git(tmp_path, "init", "-q", "--separate-git-dir", str(ws / store), str(ws))
    (ws / ".git").write_bytes(text.encode())
    ask = ["git", "-C", str(ws), "rev-parse", "--absolute-git-dir"]
    said = subprocess.run(ask, capture_output=True, text=True, check=False)
    named = (pathlib.Path(said.stdout.removesuffix("\n")),) if said.returncode == 0 else ()
    assert paths.git_dirs(ws) == named


@pytest.mark.parametrize("kind", git_layouts.BROKEN)
def test_a_git_file_that_names_no_repository_has_no_git_dir(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Not even an existing folder that the file names, which git takes for no repository."""
    assert paths.git_dirs(git_layouts.broken(tmp_path, kind)) == ()


def test_a_nul_in_a_git_file_names_no_git_dir(tmp_path: pathlib.Path) -> None:
    """It ended every agent6 command there with `unexpected ValueError: embedded null byte`."""
    ws = tmp_path.resolve()
    (ws / ".git").write_bytes(b"gitdir: src\0x\n")
    assert paths.linked_worktree_git_dir(ws) is None
    assert paths.project_root(ws) == ws


@pytest.mark.parametrize("fifo", [".git", "entry/commondir"])
def test_a_fifo_in_the_place_of_a_git_file_is_never_read(tmp_path: pathlib.Path, fifo: str) -> None:
    """A command can put one there, and a start that read it waited for a writer."""
    ws = tmp_path.resolve()
    (ws / "entry").mkdir()
    (ws / "entry/HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    if fifo != ".git":
        (ws / ".git").write_text("gitdir: entry\n", encoding="utf-8")
    os.mkfifo(ws / fifo)
    assert paths.linked_worktree_git_dir(ws) is None
    assert paths.git_dirs(ws) == (() if fifo == ".git" else (ws / "entry",))


def test_the_git_dir_that_a_start_recorded_counts_beside_the_one_the_file_names_now(
    tmp_path: pathlib.Path,
) -> None:
    """agent6's own git keeps to the record, where a command has rewritten the file since."""
    made = git_layouts.make(tmp_path, "worktree around its repository")
    planted = made.workspace / "planted"
    child_env.git(tmp_path, "init", "-q", "--bare", str(planted))
    paths.write_git_exposure(made.workspace, paths.GitExposure("partial", made.common))
    (made.workspace / ".git").write_text("gitdir: planted\n", encoding="utf-8")
    assert paths.git_dirs(made.workspace) == (planted, made.common)
    # A record outlives the repository: a folder that is gone is none of git's.
    (made.workspace / "main").rename(tmp_path / "moved")
    assert paths.git_dirs(made.workspace) == (planted,)


def test_a_linked_worktree_pointer_with_an_undecodable_commondir_reads_as_none(
    tmp_path: pathlib.Path,
) -> None:
    """A `commondir` that is not UTF-8 raised UnicodeDecodeError past the OSError handler."""
    admin = tmp_path / "admin"
    admin.mkdir()
    (admin / "commondir").write_bytes(b"\xff\xfe")
    (tmp_path / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    assert paths.linked_worktree_git_dir(tmp_path) is None


def test_global_config_dir_follows_xdg_config_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)  # not root: XDG is honored
    assert paths.global_config_dir() == tmp_path / "g" / "agent6"
    assert paths.global_config_path() == tmp_path / "g" / "agent6" / "config.toml"
    assert paths.secrets_path() == tmp_path / "g" / "agent6" / "secrets.toml"


def test_state_dir_and_repo_config_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    repo = tmp_path / "myrepo"
    repo.mkdir()
    rid = paths.repo_id(repo)
    # The id names the workspace's whole path, so a state dir says where it came
    # from; the trailing tag is what keeps two workspaces apart.
    assert "myrepo" in rid
    assert rid.rsplit("-", 1)[1].strip("0123456789abcdef") == ""
    assert "/" not in rid
    assert paths.repo_id(repo) == rid  # deterministic
    assert paths.state_dir(repo) == base / "agent6" / rid
    assert paths.repo_config_path(repo) == base / "agent6" / rid / "config.toml"


def test_state_tree_dirs_are_created_private_0700(tmp_path: pathlib.Path) -> None:
    """State tree dirs are created private, 0700.

    agent6's state tree is single-user (transcripts, memory, run history, secrets), so it is created
    0700 and other local users cannot traverse in; the files inside then need no per-file mode. Only
    what agent6 creates: a pre-existing ancestor keeps its own mode.
    """
    outer = tmp_path / "pre"
    outer.mkdir(mode=0o755)
    leaf = outer / "state" / "agent6" / "repo-x" / "sessions" / "runs" / "s1"
    paths.mkdir_for_real_user(leaf)
    for d in (outer / "state" / "agent6", outer / "state" / "agent6" / "repo-x", leaf):
        assert (d.stat().st_mode & 0o777) == 0o700, d
    assert (outer.stat().st_mode & 0o777) == 0o755  # pre-existing, untouched


def test_repo_id_distinguishes_paths(tmp_path: pathlib.Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert paths.repo_id(a) != paths.repo_id(b)


def test_repo_id_separates_paths_that_flatten_alike(tmp_path: pathlib.Path) -> None:
    """`/a/b/c` and `/a/b-c` both flatten to `a-b-c`.

    Sharing one state dir between two real workspaces is worse than an unreadable name, so the hash
    has to separate them.
    """
    nested = tmp_path / "b" / "c"
    nested.mkdir(parents=True)
    dashed = tmp_path / "b-c"
    dashed.mkdir()
    assert paths.repo_id(nested) != paths.repo_id(dashed)


@pytest.mark.parametrize(
    "segment",
    [
        "segment",  # ASCII, 1 byte per char
        "日本語のディレクトリ名",  # 3 bytes per char
        "🚀🚀🚀🚀🚀",  # 4 bytes per char
        "ünïcödé-àccénts",  # 2 bytes per char
    ],
)
def test_repo_id_stays_a_usable_directory_name(tmp_path: pathlib.Path, segment: str) -> None:
    """The filesystem limit is 255 BYTES per component.

    Capping CHARACTERS gave a 271-byte name for a CJK path, and every state-dir command died with an
    unhandled ENAMETOOLONG.
    """
    # Rooted at `/`: under `tmp_path` the ASCII prefix would take the whole
    # head cut, leaving only the tail cut inside a multi-byte segment.
    deep = pathlib.Path("/", *[f"{segment}{i}" for i in range(30)])
    rid = paths.repo_id(deep)
    assert len(rid.encode()) < 255
    # Every kept character comes from the path, a separator or the hex tail:
    # a character split at the byte cut would decode to something else.
    assert set(rid) <= set(str(deep.resolve()) + "-0123456789abcdef")
    (tmp_path / rid).mkdir()  # the real filesystem accepts it


def test_state_base_uses_xdg_when_not_sudo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    assert paths.state_base() == tmp_path / "xdg" / "agent6"


def test_data_dir_follows_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    assert paths.data_dir() == tmp_path / "d" / "agent6"


def test_data_dir_falls_back_to_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    home = paths.effective_user().home
    assert paths.data_dir() == home / ".local" / "share" / "agent6"


def test_effective_user_resolves_sudo(monkeypatch: pytest.MonkeyPatch) -> None:
    real_uid = os.getuid()
    real_gid = os.getgid()
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(real_uid))
    monkeypatch.setenv("SUDO_GID", str(real_gid))
    monkeypatch.setenv("SUDO_USER", "alice")
    user = paths.effective_user()
    assert user.via_sudo is True
    assert user.uid == real_uid
    assert user.gid == real_gid
    assert user.name == "alice"


_LONG = "9" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    "raw",
    [_LONG, "\u00b2", "12345678901"],
    ids=["past the int digit limit", "a digit int does not read", "past 10 digits"],
)
def test_a_sudo_uid_that_is_not_a_uid_reads_as_no_sudo(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """A `SUDO_UID` `isdigit` passed and `int` refused raised ValueError out of every command."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", raw)
    user = paths.effective_user()
    assert (user.via_sudo, user.uid) == (False, os.getuid())


@pytest.mark.parametrize(
    "raw", [_LONG, "\u00b2"], ids=["past the int digit limit", "a digit int does not read"]
)
def test_a_sudo_gid_that_is_not_a_gid_reads_as_the_uid(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """A `SUDO_GID` `isdigit` passed and `int` refused raised ValueError out of every command."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(os.getuid()))
    monkeypatch.setenv("SUDO_GID", raw)
    user = paths.effective_user()
    assert (user.via_sudo, user.gid) == (True, os.getuid())


def test_effective_user_non_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.delenv("SUDO_UID", raising=False)
    user = paths.effective_user()
    assert user.via_sudo is False


def test_root_optin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT6_ALLOW_ROOT", raising=False)
    assert paths.root_optin_enabled(False) is False
    assert paths.root_optin_enabled(True) is True
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    assert paths.root_optin_enabled(False) is True
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "0")
    assert paths.root_optin_enabled(False) is False
    # "1" alone opts in, as the sandbox-disable variable takes it: any other
    # truthy-looking value ("yes", "x") opted in before.
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "yes")
    assert paths.root_optin_enabled(False) is False


def test_mkdir_for_real_user_hands_back_created_ancestors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Under sudo, every directory the call CREATES is handed back to the real operator.

    Chowning only the deepest one left a root-owned state/config BASE that no later non-root process
    could create a sibling in. Directories that already existed are never touched.
    """
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", "1234")
    monkeypatch.setenv("SUDO_GID", "1234")
    chowned: list[pathlib.Path] = []

    def _record(*a: object) -> None:
        chowned.append(pathlib.Path(str(a[0])))

    def _record_at(target: object, _uid: int, _gid: int, **kw: object) -> None:
        chowned.append(pathlib.Path(f"/proc/self/fd/{kw['dir_fd']}").readlink() / str(target))

    monkeypatch.setattr(os, "lchown", _record)
    monkeypatch.setattr(os, "chown", _record_at)
    base = tmp_path / "existing"
    base.mkdir()
    target = base / "agent6" / "repo-abc"
    paths.mkdir_for_real_user(target)
    assert target.is_dir()
    assert base / "agent6" in chowned  # the created ancestor is handed back
    assert target in chowned
    assert base not in chowned  # pre-existing dirs are never rechowned
    # Nothing missing: the handover still covers the path itself (the
    # behavior of the per-site mkdir+chown pairs this primitive replaces).
    chowned.clear()
    paths.mkdir_for_real_user(target)
    assert chowned == [target]


def test_chown_to_real_user_is_noop_when_not_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    f = tmp_path / "x"
    f.write_text("hi", encoding="utf-8")
    # Must not raise and must not attempt a chown.
    called: list[object] = []

    def _fake_lchown(*a: object) -> None:
        called.append(a)

    monkeypatch.setattr(os, "lchown", _fake_lchown)
    paths.chown_to_real_user(f)
    assert called == []


def test_a_chown_never_resolves_a_symlink_swapped_in_mid_walk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Under sudo this runs as root over trees a jailed command holds RW.

    The old walk listed paths then chowned them BY NAME, so swapping a parent directory for a
    symlink in between had root chown whatever it pointed at. The swap here is what a live escapee
    does; the assertion is on the inode each chown would actually land on.
    """
    tree = tmp_path / "state"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "file").write_text("x", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "file"
    secret.write_text("s", encoding="utf-8")
    secret_id = (secret.stat().st_dev, secret.stat().st_ino)

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        paths,
        "effective_user",
        lambda: paths.RealUser(1000, 1000, "op", pathlib.Path("/home/op"), True),
    )
    hit: list[tuple[int, int]] = []

    def _swap_then_record(st: os.stat_result) -> None:
        hit.append((st.st_dev, st.st_ino))
        if (tree / "sub").is_dir() and not (tree / "sub").is_symlink():
            shutil.rmtree(tree / "sub")
            (tree / "sub").symlink_to(outside, target_is_directory=True)

    def _fake_lchown(target: object, _uid: int, _gid: int) -> None:
        _swap_then_record(pathlib.Path(str(target)).lstat())

    def _fake_chown(target: object, _uid: int, _gid: int, **kw: object) -> None:
        assert kw.get("follow_symlinks") is False, "a chown that follows links is the bug"
        _swap_then_record(os.stat(str(target), dir_fd=kw["dir_fd"], follow_symlinks=False))  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(os, "lchown", _fake_lchown)
    monkeypatch.setattr(os, "chown", _fake_chown)
    paths.chown_to_real_user(tree)

    assert hit, "nothing was handed over at all"
    assert secret_id not in hit, "root chowned a file outside the tree"


def test_state_is_keyed_on_the_project_not_the_directory_you_stood_in(
    tmp_path: pathlib.Path,
) -> None:
    """The state dir is keyed on the project, not on the directory the command ran from.

    From a subdirectory, `runs`, `resume`, read_session and memory saw an empty history, silently,
    since an empty project and a new one look the same.
    """
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "src" / "deep").mkdir(parents=True)
    assert paths.state_dir(repo / "src" / "deep") == paths.state_dir(repo)


def test_one_repo_is_one_project_even_when_the_repo_is_your_home(tmp_path: pathlib.Path) -> None:
    """One repo is one project, even when the repo is your home.

    Stopping the walk at $HOME gives each subdirectory of a dotfiles repo its own state dir, and its
    own repo.lock, while `git -C` resolves every one of them to the same working tree; two runs then
    commit into it at once, which is exactly what the lock exists to prevent.
    """
    home = tmp_path / "home"
    (home / ".git").mkdir(parents=True)
    (home / ".config" / "nvim").mkdir(parents=True)
    (home / "bin").mkdir()
    dirs = {paths.state_dir(home / ".config" / "nvim"), paths.state_dir(home / "bin")}
    assert dirs == {paths.state_dir(home)}, "one working tree must be one lock"


def test_the_filesystem_root_is_not_a_directory_named_root(tmp_path: pathlib.Path) -> None:
    """`/` flattens to nothing, and the sentinel word for it was also a legal directory name.

    `/` and `/root` were one id, so a container with WORKDIR / shared config, runs and repo.lock
    with anything under /root.
    """
    assert paths.repo_id(pathlib.Path("/")) != paths.repo_id(pathlib.Path("/root"))


def test_a_worktree_is_the_project_it_is_a_worktree_of(tmp_path: pathlib.Path) -> None:
    """A worktree is the project it is a worktree of.

    A linked worktree's `.git` is a file, so an is_dir() walk would climb past it into whatever repo
    happens to be above.
    """
    tree = tmp_path / "wt"
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /elsewhere/.git/worktrees/wt\n", encoding="utf-8")
    (tree / "sub").mkdir()
    assert paths.project_root(tree / "sub") == tree.resolve()


def test_a_linked_worktree_is_the_repository_it_belongs_to(tmp_path: pathlib.Path) -> None:
    """`git worktree add` writes a `.git` FILE naming the repository's `.git/worktrees/<name>`.

    The worktree is that repository's project (one state dir, config and memory), the way a
    subdirectory is. A pointer at a directory that is gone (the pin above) keeps the worktree its
    own project.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(worktree), "HEAD")
    (worktree / "sub").mkdir()
    assert paths.project_root(worktree / "sub") == repo.resolve()
    assert paths.state_dir(worktree) == paths.state_dir(repo)


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_outside_a_repo_the_directory_is_the_project(tmp_path: pathlib.Path) -> None:
    plain = tmp_path / "notarepo"
    plain.mkdir()
    assert paths.project_root(plain) == plain.resolve()


@pytest.mark.parametrize(
    "path",
    ["/a/b/c", "/a/b-c", "/a-b/c", "/a-b-c", "/x/y", "/x-y", "/tmp", "/home/u/my-repo/sub"],
)
def test_the_id_decodes_back_to_the_path_it_names(path: str) -> None:
    """Two paths can never share a state dir, by CONSTRUCTION rather than by luck.

    The id is reversible. A flattened path plus a short hash separates paths that flatten alike by
    24 bits, brute-forced in 11 seconds, after which one project reads another's config, runs and
    transcripts.
    """
    rid = paths.repo_id(pathlib.Path(path))
    flat, tag = rid.rsplit("-", 1)
    # The name fixes the bit LENGTH, which is what makes leading zeros safe.
    marks = bin(int(tag, 16))[2:].zfill(flat.count("-"))
    out: list[str] = []
    seen = 0
    for ch in flat:
        if ch == "-":
            out.append("/" if marks[seen] == "1" else "-")
            seen += 1
        else:
            out.append(ch)
    assert "/" + "".join(out) == path
    assert seen == flat.count("-"), "the tag describes exactly the dashes in the name"


def test_the_common_case_carries_no_hash_at_all(tmp_path: pathlib.Path) -> None:
    """A hash is unreadable and, here, unnecessary: the 1-4 character tag means something."""
    assert paths.repo_id(pathlib.Path("/home/u/agent6")) == "home-u-agent6-3"
    assert paths.repo_id(pathlib.Path("/tmp")) == "tmp-0"


def test_repo_root_of_id_inverts_repo_id() -> None:
    """`agent6 ps` decodes state-dir names back to directories.

    The inverse must round-trip every dash/slash mix, reject junk names, and reject a candidate that
    does not re-encode identically (the elided-hash form).
    """
    for path in ("/a/b/c", "/a/b-c", "/a-b-c", "/x---y/z-", "/tmp/a--b", "/"):
        rid = paths.repo_id(pathlib.Path(path))
        assert paths.repo_root_of_id(rid) == pathlib.Path(path), path
    assert paths.repo_root_of_id("not-a-tag-zz") is None
    assert paths.repo_root_of_id("plain-file") is None
    long = "/" + "/".join(["seg"] * 80)
    assert (
        paths.repo_root_of_id(paths.repo_id(pathlib.Path(long))) is None
    )  # elided form: not reversible


def test_cmd_ps_lists_live_sessions_with_decoded_directory(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One row per LIVE session across every repo state dir.

    The decoded directory (so the operator can cd there and attach), id, mode, status, pid; a dead
    session never lists.
    """
    import json
    import os

    from agent6.ui.cli import ps_cmd

    base = tmp_path / "state"
    repo = short_repo
    live = base / paths.repo_id(repo) / "sessions" / "runs" / "brave-fox-AAAAAA"
    live.mkdir(parents=True)
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (live / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    dead = base / paths.repo_id(repo) / "sessions" / "runs" / "dead-oak-BBBBBB"
    dead.mkdir(parents=True)
    (dead / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paths, "state_base", lambda: base)
    assert ps_cmd.cmd_ps() == 0
    out = capsys.readouterr().out
    assert "brave-fox-AAAAAA" in out and str(repo) in out.replace("~", str(pathlib.Path.home()))
    assert "dead-oak-BBBBBB" not in out

    # An elided-hash id (a path past the byte budget) is not reversible: the
    # directory cell says so instead of offering a state-dir name to cd into.
    long_repo = tmp_path / ("q" * 200)
    long_repo.mkdir()
    elided = base / paths.repo_id(long_repo) / "sessions" / "runs" / "long-elm-EEEEEE"
    elided.mkdir(parents=True)
    (elided / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (elided / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    assert ps_cmd.cmd_ps() == 0
    out = capsys.readouterr().out
    assert f"unknown ({paths.repo_id(long_repo)})" in out

    monkeypatch.setattr(paths, "state_base", lambda: tmp_path / "empty")
    assert ps_cmd.cmd_ps() == 0
    assert "no live agent6 sessions." in capsys.readouterr().out
