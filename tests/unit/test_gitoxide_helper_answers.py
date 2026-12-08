# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The built agent6-gitoxide helper's answers against git's; skipped where it is not built."""

from __future__ import annotations

import itertools
import os
import pathlib
import subprocess

import pydantic
import pytest

from agent6 import errors
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

pytestmark = pytest.mark.skipif(
    not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
)

_LOG = pydantic.TypeAdapter(list[helper.Commit])
_REFS = pydantic.TypeAdapter(list[helper.Ref])
_SHA = pydantic.TypeAdapter(helper.Sha)
_BLOB = pydantic.TypeAdapter(helper.Blob)
_BYTES = pydantic.TypeAdapter(helper.Bytes)


def _git(root: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env={**os.environ, **(env or {})},
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def same_second(tmp_path: pathlib.Path) -> pathlib.Path:
    """A merge of a side branch, every commit made in the same second, and an annotated tag."""
    second = {"GIT_AUTHOR_DATE": "1700000000 +0000", "GIT_COMMITTER_DATE": "1700000000 +0000"}

    def git(*args: str) -> str:
        return _git(tmp_path, *args, env=second)

    git("init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-qm", "first")
    git("tag", "-a", "v1", "-m", "v1")
    git("switch", "-qc", "side")
    (tmp_path / "s.txt").write_text("s\n", encoding="utf-8")
    git("add", "s.txt")
    git("commit", "-qm", "side")
    git("switch", "-q", "main")
    (tmp_path / "a.txt").write_text("b\n", encoding="utf-8")
    git("commit", "-qam", "second")
    git("merge", "-q", "--no-ff", "-m", "merge side", "side")
    return tmp_path


@pytest.mark.parametrize("topo", [False, True], ids=["date", "topo"])
def test_a_log_hides_a_tip_its_hidden_side_reaches_in_the_same_second(
    same_second: pathlib.Path, topo: bool
) -> None:
    """The walk stopped once no shown commit was queued, so a popped tip stayed shown."""
    revs = ["main", "main~1", "main~2", "side", "v1"]
    order = ["--topo-order"] if topo else []
    for shown, hidden in itertools.permutations(revs, 2):
        rows = helper.run(
            same_second, "log", _LOG, tips=[shown.encode()], hidden=[hidden.encode()], topo=topo
        )
        want = _git(same_second, "rev-list", *order, shown, "--not", hidden).split()
        assert [row.sha for row in rows] == want, (shown, hidden)


def test_an_empty_ref_prefix_is_a_bad_request_not_a_crash(same_second: pathlib.Path) -> None:
    """The loose-ref walk of gix panicked on an empty prefix, which read as a crash."""
    with pytest.raises(errors.GitError, match="an empty ref prefix: null lists every ref"):
        helper.run(same_second, "refs", _REFS, prefix=b"")


@pytest.mark.parametrize("offset", [100 * 3600, -100 * 3600, 2**31 - 1])
def test_an_offset_a_commit_cannot_hold_is_a_bad_request_not_a_crash(
    same_second: pathlib.Path, offset: int
) -> None:
    """Writing an author offset past 99 hours panicked in gix, which read as a crash."""
    author = {"name": b"T", "email": b"t@e", "time": 0, "offset": offset}
    with pytest.raises(errors.GitError, match=f"a UTC offset of {offset}s does not fit"):
        helper.run(
            same_second,
            "commit_tree",
            _SHA,
            identity=(b"T", b"t@e"),
            tree_rev=b"HEAD",
            parents=[],
            message=b"m",
            author=author,
        )


def test_an_id_of_another_hash_is_no_answer_not_a_crash(same_second: pathlib.Path) -> None:
    """A SHA-256 id in a SHA-1 repository failed an assertion of gix, which a debug build aborts."""
    with pytest.raises(helper.NoAnswer, match="not a sha1 object id"):
        helper.run(same_second, "read_blob", _BLOB, sha="a" * 64, max_bytes=10)


def test_a_context_past_half_the_range_is_the_whole_file(same_second: pathlib.Path) -> None:
    """Twice the context wrapped, so the widest context merged no hunks and dropped lines."""
    root = same_second
    (root / "a.txt").write_bytes(b"".join(b"%d\n" % i for i in range(20)))
    _git(root, "commit", "-qam", "twenty")
    (root / "a.txt").write_bytes(
        b"".join(b"%d\n" % (i if i not in (3, 15) else -1) for i in range(20))
    )
    _git(root, "commit", "-qam", "two lines")
    whole = helper.run(root, "patch", _BYTES, base=b"HEAD~1", head=b"HEAD", context=2**31 - 1)
    assert b"@@ -1,20 +1,20 @@" in whole
    assert (
        helper.run(root, "patch", _BYTES, base=b"HEAD~1", head=b"HEAD", context=2**32 - 1) == whole
    )


def _names(root: pathlib.Path, *raw: bytes) -> None:
    for name in raw:
        pathlib.Path(os.fsdecode(root / os.fsdecode(name))).write_bytes(
            b"".join(b"line %d\n" % i for i in range(12))
        )


def test_a_patch_quotes_each_name_as_git_does(same_second: pathlib.Path) -> None:
    """A name that is not UTF-8 lost its byte, and a name with a space lost git's tab."""
    root = same_second
    _names(root, b"sp ace.txt", b"old\xe9.txt", b'q"uote.txt')
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "names")
    base = _git(root, "rev-parse", "HEAD").strip()
    (root / "sp ace.txt").write_text("changed\n", encoding="utf-8")
    _git(root, "mv", os.fsdecode(b"old\xe9.txt"), os.fsdecode(b"new\xe9 x.txt"))
    _names(root, b"caf\xe9.txt", b"uni\xc3\xa9.txt")
    patches = {}
    for backend in ("git", "gitoxide"):
        with git_policy.use(git_policy.GitPolicy(backend=backend)):
            patches[backend] = git_read.diff_since(root, base)
    assert '"b/caf\\351.txt"' in patches["git"]
    assert patches["gitoxide"] == patches["git"]


def test_a_combined_diff_quotes_its_name_as_git_does(same_second: pathlib.Path) -> None:
    """The combined diff of a merge printed a name that is not UTF-8 lossily."""
    root = same_second
    name = os.fsdecode(b"caf\xe9.txt")
    _names(root, b"caf\xe9.txt")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _git(root, "switch", "-qc", "other")
    (root / name).write_text("other\n", encoding="utf-8")
    _git(root, "commit", "-qam", "other")
    _git(root, "switch", "-q", "main")
    (root / name).write_text("main\n", encoding="utf-8")
    _git(root, "commit", "-qam", "main")
    subprocess.run(["git", "merge", "-q", "other"], cwd=root, capture_output=True, check=False)
    (root / name).write_text("resolved\n", encoding="utf-8")
    _git(root, "commit", "-qam", "merge")
    sha = _git(root, "rev-parse", "HEAD").strip()
    shown = {}
    for backend in ("git", "gitoxide"):
        with git_policy.use(git_policy.GitPolicy(backend=backend)):
            shown[backend] = git_read.commit_diff(root, sha)
    assert 'diff --cc "caf\\351.txt"' in shown["git"]
    assert shown["gitoxide"] == shown["git"]
