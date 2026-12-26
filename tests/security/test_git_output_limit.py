# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A reader that keeps a part of git's output stops there, on the host and in a git jail."""

from __future__ import annotations

import pathlib
import selectors
import subprocess
import tracemalloc
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import errors
from agent6.app import merge_message
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.vcs.git import command as git_command
from agent6.vcs.git import history, tree_read
from agent6.vcs.git import policy as git_policy
from tests import jail_cases
from tests.security import test_git_jail

in_each_place = pytest.mark.parametrize("place", ["host", *jail_cases.CONFINED])


def _bytes(repo: pathlib.Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout


def _repo(root: pathlib.Path, place: str, content: bytes) -> tuple[pathlib.Path, str, str]:
    """Commit one file onto an empty commit; with a jail's level, record the checkout under it."""
    repo = root / "repo"
    repo.mkdir()
    _bytes(repo, "init", "-q", "-b", "main")
    who = ("-c", "user.name=t", "-c", "user.email=t@t")
    _bytes(repo, *who, "commit", "-q", "--allow-empty", "-m", "base")
    (repo / "big.txt").write_bytes(content)
    _bytes(repo, "add", "-A")
    _bytes(repo, *who, "commit", "-q", "-m", "big")
    if place != "host":
        test_git_jail._record(repo, place)
        raw = {"sandbox": {"isolation": place, "protect_git": "off"}}
        session_setup.apply_git_ops_policy(config_model.Config.model_validate(raw))
    base, tip = _bytes(repo, "rev-list", "--reverse", "main").decode().split()
    return repo, base, tip


def _whole_excerpt(repo: pathlib.Path, base: str, tip: str) -> str:
    """Return the squash message's diff as reading the whole output cut it."""
    whole = _bytes(repo, "diff", base, tip).decode(errors="replace").encode()
    if len(whole) <= 65_536:
        return whole.decode()
    kept = whole[:65_536].rpartition(b"\n")[0].decode()
    return f"{kept}\n[diff truncated after {len(kept.splitlines())} lines]"


def _file_patch(repo: pathlib.Path, base: str, tip: str, max_bytes: int | None) -> tuple[str, bool]:
    return history.file_patch(repo, base, tip, "big.txt", max_bytes=max_bytes)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[git_policy.Process]:
    """Record each git process the runner starts."""
    procs: list[git_policy.Process] = []
    start = git_policy.start

    def recorded(*args: Any, **kwargs: Any) -> git_policy.Process:
        procs.append(start(*args, **kwargs))
        return procs[-1]

    monkeypatch.setattr(git_policy, "start", recorded)
    return procs


@in_each_place
def test_a_large_output_is_read_to_the_limit_and_git_is_ended(
    tmp_path: pathlib.Path, place: str, started: list[git_policy.Process]
) -> None:
    """Each of the three held the whole 24 MB, and joined it into a second copy."""
    repo, base, tip = _repo(tmp_path, place, (b"x" * 79 + b"\n") * 300_000)
    readers: list[Callable[[], object]] = [
        lambda: len(tree_read.commit_diff(repo, tip, max_chars=8_001)),
        lambda: _file_patch(repo, base, tip, 65_536)[1],
        lambda: merge_message.diff_excerpt(repo, base, tip),
    ]
    kept = [8_001, True, _whole_excerpt(repo, base, tip)]
    for read, expected in zip(readers, kept, strict=True):
        started.clear()
        tracemalloc.start()
        try:
            assert read() == expected
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 2_000_000, f"{peak:,} bytes held"
        assert started[-1].returncode is not None, "git runs on"


# Two, three and four byte characters, a byte that is not UTF-8, and no newline at the end.
MIXED = "é漢😀 plain\n".encode() * 9 + b"caf\xe9\n" + "😀".encode() * 12 + b"\xf0\x9f"


@in_each_place
def test_the_kept_text_and_the_cut_are_those_of_the_whole_output(
    tmp_path: pathlib.Path, place: str
) -> None:
    """Below, at and above the limit, a cut inside a character included."""
    repo, base, tip = _repo(tmp_path, place, MIXED)
    whole = _bytes(repo, "show", "--format=", "--no-color", tip)
    text = whole.decode(errors="replace")
    for max_chars in (0, 1, 150, *range(len(text) - 16, len(text) + 2)):
        assert tree_read.commit_diff(repo, tip, max_chars=max_chars) == text[:max_chars], max_chars
    whole = _bytes(repo, "diff", base, tip)
    for max_bytes in (0, 1, 150, *range(len(whole) - 16, len(whole) + 2)):
        cut = len(whole) > max_bytes
        end = whole.rfind(b"\n", 0, max_bytes) + 1 if cut else len(whole)
        kept = whole[:end].decode(errors="replace")
        assert _file_patch(repo, base, tip, max_bytes) == (kept, cut), max_bytes
    assert _file_patch(repo, base, tip, None) == (whole.decode(errors="replace"), False)


@pytest.mark.parametrize("more", [-1, 0, 1, 2, 3, 4])
@pytest.mark.parametrize("tail", [b"x", "😀".encode(), b"\xe9"])
def test_the_squash_diff_is_cut_where_the_whole_one_was(
    tmp_path: pathlib.Path, more: int, tail: bytes
) -> None:
    """The bound counts the text's own bytes, where a byte that is not UTF-8 takes three."""
    repo, base, _tip = _repo(tmp_path, "host", b"")
    size, pad = 0, 1_000
    for _ in range(2):  # the second pass writes the size the first one missed
        pad += (65_536 + more - size) if size else 0
        body = b"line of text\n" * 4_000 + b"y" * pad + tail * 8
        (repo / "big.txt").write_bytes(body)
        _bytes(repo, "add", "-A")
        whole = _bytes(repo, "diff", "--cached", base).decode(errors="replace")
        size = len(whole.encode())
    assert size == 65_536 + more
    _bytes(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "more")

    excerpt = merge_message.diff_excerpt(repo, base, "main")
    assert excerpt == _whole_excerpt(repo, base, "main")


@in_each_place
def test_a_git_that_fails_before_the_limit_raises_with_its_stderr(
    tmp_path: pathlib.Path, place: str
) -> None:
    repo, base, _tip = _repo(tmp_path, place, b"x\n")
    with pytest.raises(errors.GitError, match=r"git show .*bad revision 'nope'"):
        tree_read.commit_diff(repo, "nope", check=True)
    assert tree_read.commit_diff(repo, "nope") == ""
    with pytest.raises(errors.GitError, match="nope"):
        _file_patch(repo, base, "nope", 10)


@in_each_place
def test_the_deadline_ends_a_git_that_stays_under_its_limit(
    tmp_path: pathlib.Path, place: str, started: list[git_policy.Process]
) -> None:
    repo, _base, _tip = _repo(tmp_path, place, b"x\n")
    hang = ("-c", "alias.hang=!echo out; exec sleep 60", "hang")
    with pytest.raises(errors.GitTimeoutError, match="timed out after 1s"):
        git_command.run(repo, *hang, timeout=1, stdout_limit=100, own_group=True)
    assert started[-1].returncode is not None


@in_each_place
def test_an_interrupted_read_ends_git(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    started: list[git_policy.Process],
) -> None:
    """Git leads its own session, so Ctrl-C reaches agent6 alone."""
    repo, _base, tip = _repo(tmp_path, place, b"x\n" * 200_000)

    def interrupted(*_args: object) -> list[object]:
        monkeypatch.undo()
        raise KeyboardInterrupt

    monkeypatch.setattr(selectors.DefaultSelector, "select", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tree_read.commit_diff(repo, tip)
    assert started[-1].returncode is not None


@in_each_place
def test_nothing_more_is_read_of_a_git_that_writes_on_after_the_limit(
    tmp_path: pathlib.Path, place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git that ignored SIGTERM went on writing, and agent6 held the other 40 MB."""
    repo, _base, _tip = _repo(tmp_path, place, b"x\n")
    after: list[int] = []
    start = git_policy.start

    def counted(*args: Any, **kwargs: Any) -> git_policy.Process:
        proc = start(*args, **kwargs)
        communicate = proc.communicate

        def count(*args: Any, **kwargs: Any) -> tuple[bytes, bytes]:
            out, err = communicate(*args, **kwargs)
            after.append(len(out) + len(err))
            return out, err

        monkeypatch.setattr(proc, "communicate", count)
        return proc

    monkeypatch.setattr(git_policy, "start", counted)
    flood = "!trap '' TERM; head -c 20000000 /dev/zero; head -c 20000000 /dev/zero >&2"
    args = ("-c", f"alias.flood={flood}", "flood")
    _argv, _code, out, _err = git_command.spawn(repo, args, None, None, stdout_limit=100)
    assert (len(out), after[-1:]) == (101, [0])


@in_each_place
def test_the_end_of_a_long_stderr_is_kept_beside_a_limited_stdout(
    tmp_path: pathlib.Path, place: str
) -> None:
    """A limit on stdout left stderr without one; git's reason stands at its end."""
    repo, _base, _tip = _repo(tmp_path, place, b"x\n")
    noise = "!head -c 5000000 /dev/zero >&2; echo last words >&2"
    args = ("-c", f"alias.noise={noise}", "noise")
    _argv, code, out, err = git_command.spawn(repo, args, None, None, stdout_limit=100)
    assert (code, out, len(err)) == (0, b"", 65_536)
    assert err.endswith(b"\0last words\n")
