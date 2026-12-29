# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Git tab's `/api/git/*` endpoints over a repository the test builds.

Every revision and path arrives from the browser, so the pins here are the refusals as
much as the payloads: a flag-shaped rev or path, an unknown rev, a path in neither tree.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Generator, Iterator
from http import client
from typing import Any
from urllib import parse

import pytest

from agent6 import errors, paths
from agent6.app.session import setup as session_setup
from agent6.ui.cli import web_cmds
from agent6.ui.web import git_model, page
from agent6.ui.web import server as web_server
from agent6.vcs.git import diff as git_diff
from agent6.vcs.git import files as git_files
from agent6.vcs.git import history as git_history
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import tree_read
from agent6.vcs.gitoxide import helper as gitoxide_helper
from agent6.viewmodel import format
from tests.unit.test_git_history import (
    PNG_BLUE_2X2,
    PNG_RED_1X1,
    _git,
    add_submodule_pointer,
    build_history,
    make_dirty,
)
from tests.web import signin


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> tuple[pathlib.Path, dict[str, str]]:
    return tmp_path, build_history(tmp_path)


@pytest.fixture
def port(repo: tuple[pathlib.Path, dict[str, str]]) -> Iterator[int]:
    """A server reading the built repository."""
    yield from _serve(repo[0])


def _serve(cwd: pathlib.Path) -> Generator[int]:
    srv = web_server.WebServer(("127.0.0.1", 0), cwd, "", secret=signin.SECRET)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def _get(port: int, path: str) -> tuple[int, Any]:
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _raw(port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    """GET a path and return the status, the headers lower-cased, and the body bytes."""
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _ok(port: int, path: str) -> Any:
    status, body = _get(port, path)
    assert status == 200, body
    return body


def _refused(port: int, path: str) -> str:
    status, body = _get(port, path)
    assert status == 422, body
    return str(body["error"])


def test_refs_list_every_kind_and_head(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    _, shas = repo
    body = _ok(port, "/api/git/refs")
    assert body["head"] == {"sha": shas["merge"], "branch": "main"}
    by_name = {r["name"]: r for r in body["refs"]}
    assert by_name["main"] == {
        "name": "main",
        "full": "refs/heads/main",
        "kind": "branch",
        "sha": shas["merge"],
        "head": True,
    }
    assert by_name["v1"]["sha"] == shas["root"]  # the annotated tag, peeled
    assert by_name["origin/main"]["kind"] == "remote"
    assert by_name["agent6/run-2/head"]["kind"] == "agent6"


def test_graph_walks_the_default_refs_and_decorates(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Branches, remotes and tags are the default walk; a chain-only commit stays out of it."""
    _, shas = repo
    body = _ok(port, "/api/git/graph")
    commits = body["commits"]
    assert commits[0]["sha"] == shas["merge"]
    assert {c["sha"] for c in commits} == set(shas.values()) - {shas["chained"]}
    merge = commits[0]
    assert merge["is_merge"] is True
    assert merge["parents"] == [shas["main"], shas["feature"]]
    assert merge["short"] == shas["merge"][:7]
    assert {(r["name"], r["kind"]) for r in merge["refs"]} == {
        ("main", "branch"),
        ("origin/main", "remote"),
        ("v2", "tag"),
    }
    assert [r["head"] for r in merge["refs"] if r["name"] == "main"] == [True]
    assert merge["author"] == "t"
    assert merge["date"].startswith("2026-01-")
    epoch = datetime.datetime.fromisoformat(merge["date"]).timestamp()
    assert merge["when"] == format.format_when(epoch)
    assert merge["subject"] == "merge feature"
    assert (body["has_more"], body["skip"], body["limit"]) == (False, 0, git_model.GRAPH_PAGE)


def test_graph_takes_a_ref_list_and_pages(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    _, shas = repo
    only = _ok(port, "/api/git/graph?refs=refs/agent6/run-2/head")
    assert [c["sha"] for c in only["commits"]][:2] == [shas["chained"], shas["feature"]]
    assert only["commits"][0]["refs"] == [
        {"name": "agent6/run-2/head", "kind": "agent6", "head": False}
    ]
    two = _ok(port, "/api/git/graph?refs=refs/tags/v1&refs=refs/agent6/run-2/head")
    assert {c["sha"] for c in two["commits"]} == {shas["root"], shas["feature"], shas["chained"]}
    assert _ok(port, "/api/git/graph?refs=")["commits"] == []  # present and blank: nothing
    page = _ok(port, "/api/git/graph?refs=HEAD&limit=2")
    assert len(page["commits"]) == 2 and page["has_more"] is True
    rest = _ok(port, "/api/git/graph?refs=HEAD&limit=2&skip=2")
    whole = _ok(port, "/api/git/graph?refs=HEAD")["commits"]
    assert [c["sha"] for c in page["commits"] + rest["commits"]] == [c["sha"] for c in whole]
    assert rest["commits"][-1]["sha"] == shas["root"]
    assert rest["has_more"] is False and rest["skip"] == 2
    assert _ok(port, "/api/git/graph?limit=99999")["limit"] == git_model.GRAPH_PAGE_MAX
    assert "no such ref" in _refused(port, "/api/git/graph?refs=refs/heads/nope")
    assert "no such ref" in _refused(port, "/api/git/graph?refs=main")  # short names are not refs
    assert "whole number" in _refused(port, "/api/git/graph?limit=ten")


@pytest.mark.parametrize("name", ["limit", "skip"])
def test_a_graph_number_too_long_to_convert_is_refused(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, name: str
) -> None:
    """A number past `int`'s digit limit escaped as a 500 carrying the conversion error."""
    digits = "9" * (sys.get_int_max_str_digits() + 1)
    assert _refused(port, f"/api/git/graph?{name}={digits}") == f"{name} must be a whole number"


def _far_commit(path: pathlib.Path, seconds: str) -> str:
    """Return a commit `refs/heads/far` points at, authored at the raw time `seconds`."""
    tree = _git(path, "rev-parse", "HEAD^{tree}")
    ident = f"a <a@b> {seconds} +0000"
    body = f"tree {tree}\nauthor {ident}\ncommitter {ident}\n\nfar\n"
    sha = subprocess.run(
        ["git", "-C", str(path), "hash-object", "-t", "commit", "-w", "--literally", "--stdin"],
        input=body,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _git(path, "update-ref", "refs/heads/far", sha)
    return sha


@pytest.mark.parametrize("url", ["/api/git/graph?refs=refs/heads/far", "/api/git/search?q=far"])
def test_a_commit_time_too_long_to_convert_reads_as_git_reads_it(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, url: str
) -> None:
    """A commit whose author time is past `int`'s digit limit made the graph and search a 500."""
    sha = _far_commit(repo[0], "9" * (sys.get_int_max_str_digits() + 1))
    (row,) = [c for c in _ok(port, url)["commits"] if c["sha"] == sha]
    assert (row["date"], row["when"]) == ("1970-01-01T00:00:00Z", format.format_when(0))


@pytest.mark.parametrize("url", ["/api/git/graph?refs=refs/heads/far", "/api/git/search?q=far"])
def test_a_commit_of_an_earlier_year_shows_its_year(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, url: str
) -> None:
    """Three commits of three years each read `11-12 04:00` in the graph and a revision box."""
    year = time.localtime().tm_year - 1
    epoch = time.mktime((year, 11, 12, 4, 0, 0, 0, 0, -1))
    sha = _far_commit(repo[0], str(int(epoch)))
    (row,) = [c for c in _ok(port, url)["commits"] if c["sha"] == sha]
    assert row["when"] == f"{year}-11-12"


@pytest.mark.parametrize("url", ["/api/git/graph?refs=refs/heads/far", "/api/git/search?q=far"])
@pytest.mark.parametrize(
    "seconds",
    ["67767976233532800", "9223372036854775807"],
    ids=["past year 2147483647", "past time_t"],
)
def test_a_commit_time_the_platform_cannot_show_leaves_when_empty(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, url: str, seconds: str
) -> None:
    """A commit time `time.localtime` refuses made the graph and search a 500."""
    sha = _far_commit(repo[0], seconds)
    printed = _git(repo[0], "log", "-1", "--format=%aI", sha)
    (row,) = [c for c in _ok(port, url)["commits"] if c["sha"] == sha]
    assert (row["date"], row["when"]) == (printed, "")


def test_graph_pages_keep_the_original_tips_when_refs_move(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Paging resolved tips neither repeats nor loses a row after the branch gains a commit."""
    path, shas = repo
    expected = _ok(port, "/api/git/graph?refs=HEAD")["commits"]
    first = _ok(port, "/api/git/graph?refs=HEAD&limit=2")
    assert first["tips"] == [shas["merge"]]
    _git(path, "commit", "--allow-empty", "-m", "a new tip")
    query = "&".join("refs=" + tip for tip in first["tips"])
    rest = _ok(port, f"/api/git/graph?{query}&skip=2")
    assert [c["sha"] for c in first["commits"] + rest["commits"]] == [c["sha"] for c in expected]
    assert rest["tips"] == first["tips"]
    refreshed = _ok(port, "/api/git/graph?refs=HEAD")
    assert refreshed["tips"] == [_git(path, "rev-parse", "HEAD")]
    assert refreshed["commits"][0]["subject"] == "a new tip"
    assert "no such ref" in _refused(port, "/api/git/graph?refs=" + "f" * 40)
    assert "no such ref" in _refused(port, "/api/git/graph?refs=--all")


def test_commit_lists_its_files_against_the_first_parent(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A merge's files are its diff from the first parent; a root's base is the empty tree."""
    path, shas = repo
    merge = _ok(port, f"/api/git/commit/{shas['merge']}")
    assert merge["sha"] == shas["merge"] and merge["is_merge"] is True
    assert merge["base"] == shas["main"]
    assert merge["author"] == {"name": "t", "email": "t@t", "date": merge["author"]["date"]}
    assert merge["committer"]["name"] == "t"
    assert (merge["subject"], merge["body"]) == ("merge feature", "")
    assert {(f["status"], f["path"], f["old_path"]) for f in merge["files"]} == {
        ("R", "b.txt", "a.txt"),
        ("M", "img.bin", ""),
    }
    binary = next(f for f in merge["files"] if f["path"] == "img.bin")
    assert (binary["binary"], binary["additions"], binary["deletions"]) == (True, None, None)
    renamed = next(f for f in merge["files"] if f["path"] == "b.txt")
    assert (renamed["binary"], renamed["additions"], renamed["deletions"]) == (False, 1, 0)
    assert merge["truncated"] is False
    assert {r["name"] for r in merge["refs"]} == {"main", "origin/main", "v2"}

    root = _ok(port, f"/api/git/commit/{shas['root'][:8]}")
    assert root["base"] == tree_read.empty_tree(path) and root["parents"] == []
    assert sorted(f["path"] for f in root["files"]) == ["a.txt", "d.txt", "img.bin"]
    feature = _ok(port, "/api/git/commit/feature")
    assert feature["body"] == "A second paragraph."
    assert _ok(port, "/api/git/commit/v1")["sha"] == shas["root"]


def test_a_cut_list_of_changed_files_counts_them_all(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit of 60,000 files read `2000 files changed`: no payload held the total."""
    path, shas = repo
    make_dirty(path)
    totals = {
        f"/api/git/commit/{shas['root']}": 3,
        "/api/git/worktree": 5,
        "/api/git/compare?base=refs/tags/v1&head=refs/tags/v2": 5,
    }
    for route, total in totals.items():
        whole = _ok(port, route)
        assert (len(whole["files"]), whole["total"], whole["truncated"]) == (total, total, False)
    monkeypatch.setattr(git_model, "FILES_MAX", 2)
    for route, total in totals.items():
        cut = _ok(port, route)
        assert (len(cut["files"]), cut["total"], cut["truncated"]) == (2, total, True)


def test_compare_reads_like_the_commits_own_diff(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    path, shas = repo
    body = _ok(port, f"/api/git/compare?base={shas['root']}&head=feature")
    assert body["base"] == {
        "rev": shas["root"],
        "sha": shas["root"],
        "short": shas["root"][:7],
        "subject": "root commit",
    }
    assert body["head"]["sha"] == shas["feature"] and body["head"]["rev"] == "feature"
    assert body["worktree_dirty"] is False
    assert body["commit_range"] == {
        "base": shas["root"],
        "head": shas["feature"],
        "ahead": 1,
        "behind": 0,
    }
    own = _ok(port, f"/api/git/commit/{shas['feature']}")["files"]
    assert body["files"] == own
    across = _ok(port, "/api/git/compare?base=refs/tags/v1&head=refs/tags/v2")
    assert sorted(f["path"] for f in across["files"]) == [
        "b.txt",
        "d.txt",
        "dir/f.txt",
        "img.bin",
        "logo.png",
    ]
    empty = _ok(port, f"/api/git/compare?base={tree_read.empty_tree(path)}&head=v1")
    assert empty["base"]["subject"] == "(empty tree)"
    assert empty["commit_range"] is None
    assert len(empty["files"]) == 3
    assert _ok(port, "/api/git/compare?base=main&head=main")["files"] == []


def test_diff_returns_one_files_patch_with_its_flags(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, shas = repo
    q = f"base={shas['root']}&head={shas['feature']}"
    body = _ok(port, f"/api/git/diff?{q}&path=b.txt&old_path=a.txt")
    assert body["base"] == shas["root"] and body["head"] == shas["feature"]
    assert (body["path"], body["old_path"]) == ("b.txt", "a.txt")
    assert "rename from a.txt" in body["patch"] and "+three" in body["patch"]
    assert (body["binary"], body["truncated"]) == (False, False)
    binary = _ok(port, f"/api/git/diff?{q}&path=img.bin")
    assert binary["binary"] is True and "Binary files" in binary["patch"]
    deleted = _ok(port, f"/api/git/diff?base={shas['root']}&head={shas['main']}&path=d.txt")
    assert "-doomed" in deleted["patch"]
    monkeypatch.setattr(git_model, "DIFF_MAX_BYTES", 40)
    cut = _ok(port, f"/api/git/diff?{q}&path=b.txt&old_path=a.txt")
    assert cut["truncated"] is True and len(cut["patch"].encode()) <= 40
    assert cut["max_bytes"] == 40
    # The page is the one place that shows every byte: `whole=1` lifts the cap.
    whole = _ok(port, f"/api/git/diff?{q}&path=b.txt&old_path=a.txt&whole=1")
    assert whole["truncated"] is False and "+three" in whole["patch"]
    assert whole["max_bytes"] is None


@pytest.mark.parametrize("working", [False, True])
def test_full_context_includes_unchanged_lines_without_lifting_the_patch_cap(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    working: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full context changes Git's hunk range, not the independent byte cap."""
    path, _ = repo
    before = "".join(f"line {i}\n" for i in range(60))
    (path / "long.txt").write_text(before)
    _git(path, "add", "long.txt")
    _git(path, "commit", "-m", "long file")
    base = _git(path, "rev-parse", "HEAD")
    (path / "long.txt").write_text(before.replace("line 30\n", "changed\n"))
    if not working:
        _git(path, "commit", "-am", "change middle")
    head = "WORKTREE" if working else "HEAD"
    route = f"/api/git/diff?base={base}&head={head}&path=long.txt"
    assert " line 0\n" not in _ok(port, route)["patch"]
    full = _ok(port, route + "&full_context=1")
    assert " line 0\n" in full["patch"] and " line 59\n" in full["patch"]
    assert full["full_context"] is True
    monkeypatch.setattr(git_model, "DIFF_MAX_BYTES", 100)
    assert _ok(port, route + "&full_context=1")["truncated"] is True
    assert _ok(port, route + "&full_context=1&whole=1")["truncated"] is False


@pytest.mark.parametrize("change", ["rename", "mode"])
def test_full_context_provides_lines_for_changes_without_text_hunks(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    change: str,
) -> None:
    """Pure renames and mode changes carry context even though Git emits no hunk."""
    path, shas = repo
    name = "b.txt"
    if change == "rename":
        _git(path, "mv", name, "renamed.txt")
        name = "renamed.txt"
    else:
        (path / name).chmod(0o755)
    _git(path, "commit", "-am", change)
    old = "&old_path=b.txt" if change == "rename" else ""
    body = _ok(
        port, f"/api/git/diff?base={shas['merge']}&head=HEAD&path={name}{old}&full_context=1"
    )
    assert "@@" not in body["patch"]
    assert body["context"] == "one\ntwo\nthree\n"
    assert body["truncated"] is False


def test_diff_digests_identify_each_side_including_absent_sides(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
) -> None:
    """Rename digests address each path; a root or deleted side has no digest."""
    path, shas = repo
    body = _ok(port, f"/api/git/diff?base={shas['root']}&head=feature&path=b.txt&old_path=a.txt")
    assert body["base_digest"] == hashlib.sha256(b"one\ntwo\n").hexdigest()
    assert body["head_digest"] == hashlib.sha256(b"one\ntwo\nthree\n").hexdigest()
    root = _ok(port, f"/api/git/diff?base={tree_read.empty_tree(path)}&head=v1&path=a.txt")
    assert root["base_digest"] is None and root["head_digest"] == body["base_digest"]
    deleted = _ok(port, "/api/git/diff?base=v1&head=main&path=d.txt")
    assert deleted["base_digest"] == hashlib.sha256(b"doomed\n").hexdigest()
    assert deleted["head_digest"] is None


def test_a_worktree_diff_and_its_digest_describe_the_same_bytes(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file written between the first read and the diff is read again until the pair agrees."""
    path, _ = repo
    (path / "b.txt").write_bytes(b"one\ntwo\nthree\nfour\n")
    read = git_files.worktree_blob
    calls: list[str] = []

    def changing_read(
        root: pathlib.Path, name: str, *, max_bytes: int, ignored: bool = False
    ) -> git_files.Blob | None:
        blob = read(root, name, max_bytes=max_bytes, ignored=ignored)
        calls.append(name)
        if len(calls) == 1:
            (root / name).write_text("different bytes\n")
        return blob

    monkeypatch.setattr(git_files, "worktree_blob", changing_read)
    body = _ok(port, "/api/git/diff?base=HEAD&head=WORKTREE&path=b.txt&full_context=1")
    assert calls == ["b.txt"] * 4
    assert "+different bytes" in body["patch"] and "four" not in body["patch"]
    assert body["head_digest"] == hashlib.sha256(b"different bytes\n").hexdigest()
    blame = _ok(port, "/api/git/blame?rev=WORKTREE&path=b.txt&whole=1")
    assert blame["digest"] == body["head_digest"]


def test_a_worktree_file_that_keeps_changing_is_refused(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that differs at every read gets a refusal, never a patch with a digest it lacks."""
    read = git_files.worktree_blob
    calls: list[str] = []

    def changing_read(
        root: pathlib.Path, name: str, *, max_bytes: int, ignored: bool = False
    ) -> git_files.Blob | None:
        blob = read(root, name, max_bytes=max_bytes, ignored=ignored)
        calls.append(name)
        (root / name).write_text(f"write {len(calls)}\n")
        return blob

    monkeypatch.setattr(git_files, "worktree_blob", changing_read)
    error = _refused(port, "/api/git/diff?base=HEAD&head=WORKTREE&path=b.txt")
    assert "b.txt kept changing while its diff was read" in error
    assert len(calls) == 2 * git_diff.WORKTREE_READS


def test_a_write_undone_before_the_second_read_is_still_caught(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A to B to A around git's read moves the change time, so the pair is read again."""
    path, _ = repo
    original = (path / "b.txt").read_bytes()
    real_patch = git_history.worktree_patch

    def swapping_patch(*args: object, **kwargs: object) -> tuple[str, bool]:
        (path / "b.txt").write_bytes(b"B while git reads\n")
        try:
            return real_patch(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        finally:
            (path / "b.txt").write_bytes(original)

    monkeypatch.setattr(git_history, "worktree_patch", swapping_patch)
    error = _refused(port, "/api/git/diff?base=HEAD&head=WORKTREE&path=b.txt")
    assert "b.txt kept changing while its diff was read" in error


def test_a_worktree_diff_applies_the_repositorys_attributes(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A CRLF checkout under `eol=crlf` diffs by content, as git does, not line by line."""
    path, _ = repo
    (path / ".gitattributes").write_text("*.txt text eol=crlf\n")
    _git(path, "add", ".gitattributes")
    _git(path, "commit", "-m", "attributes")
    (path / "b.txt").write_bytes(b"one\r\ntwo\r\nthree\r\nfour\r\n")
    body = _ok(port, "/api/git/diff?base=HEAD&head=WORKTREE&path=b.txt")
    assert "+four" in body["patch"] and "-one" not in body["patch"]
    assert body["head_digest"] == hashlib.sha256(b"one\r\ntwo\r\nthree\r\nfour\r\n").hexdigest()


def test_worktree_lists_the_uncommitted_files_against_head(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A clean tree lists nothing; a dirty one lists tracked changes, then untracked files."""
    path, shas = repo
    assert _ok(port, "/api/git/worktree") == {
        "base": shas["merge"],
        "files": [],
        "staged": 0,
        "total": 0,
        "truncated": False,
    }
    make_dirty(path)
    body = _ok(port, "/api/git/worktree")
    assert body["base"] == shas["merge"] and body["truncated"] is False
    assert [(f["status"], f["path"], f["old_path"]) for f in body["files"]] == [
        ("M", "b.txt", ""),
        ("R", "dir/g.txt", "dir/f.txt"),
        ("M", "logo.png", ""),
        ("A", "blob.bin", ""),
        ("A", "new.txt", ""),
    ]
    by_path = {f["path"]: f for f in body["files"]}
    assert (by_path["new.txt"]["additions"], by_path["new.txt"]["deletions"]) == (2, 0)
    assert by_path["new.txt"]["binary"] is False
    assert (by_path["blob.bin"]["additions"], by_path["blob.bin"]["binary"]) == (None, True)
    assert (by_path["b.txt"]["additions"], by_path["b.txt"]["deletions"]) == (1, 0)


def test_a_cut_working_tree_counts_every_staged_file(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panel counted the staged rows of the list, and a file past the cap has no row."""
    path, _ = repo
    monkeypatch.setattr(git_model, "FILES_MAX", 1)
    for name in ("b.txt", "dir/f.txt", "untracked.txt"):
        (path / name).write_text("edited\n", encoding="utf-8")
    body = _ok(port, "/api/git/worktree")
    assert (body["staged"], body["total"], body["truncated"]) == (0, 3, True)
    _git(path, "add", "dir/f.txt")
    body = _ok(port, "/api/git/worktree")
    assert (body["staged"], body["total"], body["truncated"]) == (1, 3, True)
    assert [(f["path"], f["staged"]) for f in body["files"]] == [("b.txt", False)]


def test_a_staged_change_that_no_row_shows_is_counted(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A commit holds an edit that the disk has lost, and a removal that keeps the file there."""
    path, _ = repo
    before = (path / "b.txt").read_bytes()
    (path / "b.txt").write_text("edited\n", encoding="utf-8")
    _git(path, "add", "b.txt")
    (path / "b.txt").write_bytes(before)
    body = _ok(port, "/api/git/worktree")
    assert (body["staged"], body["files"]) == (1, [])
    _git(path, "rm", "-q", "--cached", "dir/f.txt")
    assert _ok(port, "/api/git/worktree")["staged"] == 2


def test_compare_and_diff_take_the_working_tree_as_head(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """`WORKTREE` is a head for compare and diff, never a base or a commit."""
    path, shas = repo
    make_dirty(path)
    cmp = _ok(port, "/api/git/compare?base=HEAD&head=WORKTREE")
    assert cmp["head"] == {
        "rev": "WORKTREE",
        "sha": "WORKTREE",
        "short": "WORKTREE",
        "subject": "(working tree)",
    }
    assert cmp["base"]["sha"] == shas["merge"]
    assert cmp["worktree_dirty"] is True
    assert cmp["commit_range"] == {
        "base": shas["merge"],
        "head": shas["merge"],
        "ahead": 0,
        "behind": 0,
    }
    assert cmp["files"] == _ok(port, "/api/git/worktree")["files"]
    q = f"base={shas['merge']}&head=WORKTREE"
    new = _ok(port, f"/api/git/diff?{q}&path=new.txt")
    assert (new["head"], new["binary"], new["truncated"]) == ("WORKTREE", False, False)
    assert "+++ b/new.txt" in new["patch"] and "+hello" in new["patch"]
    renamed = _ok(port, f"/api/git/diff?{q}&path=dir/g.txt&old_path=dir/f.txt")
    assert "rename from dir/f.txt" in renamed["patch"]
    assert "+four" in _ok(port, f"/api/git/diff?{q}&path=b.txt")["patch"]
    assert _ok(port, f"/api/git/diff?{q}&path=blob.bin")["binary"] is True
    # A deletion staged away is in neither the index nor the working tree, only the base.
    _git(path, "rm", "-q", "img.bin")
    gone = _ok(port, f"/api/git/diff?{q}&path=img.bin")
    assert gone["binary"] is True and "/dev/null" in gone["patch"]
    listed = [(f["status"], f["path"]) for f in _ok(port, "/api/git/worktree")["files"]]
    assert ("D", "img.bin") in listed
    assert "working tree" in _refused(port, "/api/git/compare?base=WORKTREE&head=main")
    assert "working tree" in _refused(port, "/api/git/diff?base=WORKTREE&head=main&path=b.txt")
    assert "working tree" in _refused(port, "/api/git/commit/WORKTREE")
    assert "no file" in _refused(port, f"/api/git/diff?{q}&path=junk.log")  # ignored
    assert "no file" in _refused(port, f"/api/git/diff?{q}&path=dir")  # a directory
    assert "not a repository path" in _refused(port, f"/api/git/diff?{q}&path=../outside")
    assert "not a repository path" in _refused(port, f"/api/git/diff?{q}&path=/etc/passwd")


def test_blob_serves_an_image_typed_and_sandboxed_and_the_rest_as_a_download(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An image's bytes come typed by extension; anything else is an untyped attachment.

    Every blob response is sandboxed and unsniffable, so a repository file opened directly
    (an SVG with a script) runs under no origin; over the cap answers 413.
    """
    path, _shas = repo
    status, headers, body = _raw(port, "/api/git/blob?rev=main&path=logo.png")
    assert (status, body, headers["content-type"]) == (200, PNG_RED_1X1, "image/png")
    csp = headers["content-security-policy"]
    assert "sandbox" in csp and "default-src 'none'" in csp
    assert headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in headers
    make_dirty(path)
    status, headers, body = _raw(port, "/api/git/blob?rev=WORKTREE&path=logo.png")
    assert (status, body, headers["content-type"]) == (200, PNG_BLUE_2X2, "image/png")
    status, headers, body = _raw(port, "/api/git/blob?rev=WORKTREE&path=new.txt")
    assert (status, body) == (200, b"hello\nworld\n")
    assert headers["content-type"] == "application/octet-stream"
    assert headers["content-disposition"] == "attachment"
    assert headers["x-content-type-options"] == "nosniff"
    monkeypatch.setattr(git_model, "BLOB_MAX_BYTES", 10)
    status, headers, body = _raw(port, "/api/git/blob?rev=main&path=logo.png")
    assert status == 413 and "the most served is 10 bytes" in json.loads(body)["error"]


def test_blob_refuses_what_is_not_a_file_of_the_revision(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    path, _shas = repo
    make_dirty(path)
    assert "unknown revision" in _refused(port, "/api/git/blob?rev=nope&path=logo.png")
    assert "a revision is required" in _refused(port, "/api/git/blob?rev=&path=logo.png")
    assert "cannot start with '-'" in _refused(port, "/api/git/blob?rev=main&path=-x")
    assert "a path is required" in _refused(port, "/api/git/blob?rev=main&path=")
    assert "not a repository path" in _refused(port, "/api/git/blob?rev=main&path=../x")
    assert "not a repository path" in _refused(port, "/api/git/blob?rev=WORKTREE&path=/etc/passwd")
    assert "no file" in _refused(port, "/api/git/blob?rev=main&path=dir")
    assert "no file" in _refused(port, "/api/git/blob?rev=v1&path=logo.png")
    assert "no file" in _refused(port, "/api/git/blob?rev=WORKTREE&path=junk.log")
    (path / "lnk").symlink_to("/etc/hostname")
    assert "no file" in _refused(port, "/api/git/blob?rev=WORKTREE&path=lnk")


@pytest.mark.needs_grammar(language="python")
def test_text_returns_a_files_lines_with_its_language_and_spans(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A Python file comes back with its line count, language and real highlight spans."""
    path, _ = repo
    (path / "tool.py").write_text('def f(x):\n    return "hi"\n', encoding="utf-8")
    py = _ok(port, "/api/git/text?rev=WORKTREE&path=tool.py")
    assert py["rev"] == "WORKTREE" and py["lines"] == 2 and py["language"] == "python"
    assert [0, 3, "keyword"] in py["spans"][0] and len(py["spans"]) == 2


def test_text_bounds_reads_and_refuses_invalid_paths(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binary files have no text; `whole=1` lifts the byte cap but not path checks."""
    path, shas = repo
    make_dirty(path)
    body = _ok(port, f"/api/git/text?rev={shas['merge']}&path=b.txt")
    assert body["rev"] == shas["merge"] and body["path"] == "b.txt"
    assert body["text"] == "one\ntwo\nthree\n" and body["lines"] == 3
    assert (body["binary"], body["truncated"], body["max_bytes"]) == (False, False, 1 << 20)
    assert (body["language"], body["spans"]) == ("", [])
    new = _ok(port, "/api/git/text?rev=WORKTREE&path=new.txt")
    assert new["text"] == "hello\nworld\n" and new["lines"] == 2
    binary = _ok(port, "/api/git/text?rev=HEAD&path=img.bin")
    assert (binary["binary"], binary["text"], binary["lines"], binary["spans"]) == (True, "", 0, [])
    monkeypatch.setattr(git_model, "TEXT_MAX_BYTES", 8)
    cut = _ok(port, "/api/git/text?rev=HEAD&path=b.txt")
    assert (cut["text"], cut["truncated"], cut["max_bytes"], cut["lines"]) == (
        "one\ntwo\n",
        True,
        8,
        2,
    )
    whole = _ok(port, "/api/git/text?rev=HEAD&path=b.txt&whole=1")
    assert (whole["text"], whole["truncated"], whole["max_bytes"]) == (
        "one\ntwo\nthree\n",
        False,
        None,
    )
    assert "no file" in _refused(port, "/api/git/text?rev=HEAD&path=nope.txt")
    assert "no file" in _refused(port, "/api/git/text?rev=HEAD&path=dir")
    assert "no file" in _refused(port, "/api/git/text?rev=WORKTREE&path=junk.log")
    assert "cannot start with '-'" in _refused(port, "/api/git/text?rev=HEAD&path=-x")
    assert "not a repository path" in _refused(port, "/api/git/text?rev=HEAD&path=../x")
    assert "unknown revision" in _refused(port, "/api/git/text?rev=nope&path=b.txt")


@pytest.mark.parametrize("extension", ["md", "markdown"])
def test_markdown_source_uses_the_resolved_revision(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, extension: str
) -> None:
    """The source route keeps markdown text separate from sandbox document rendering."""
    path, _ = repo
    name = f"README.{extension}"
    source = "# Read me\n\n[notes](dir/f.txt)\n"
    (path / name).write_text(source, encoding="utf-8")
    _git(path, "add", name)
    _git(path, "commit", "-m", "documentation")
    sha = _git(path, "rev-parse", "HEAD")
    (path / name).write_text("# Working copy\n", encoding="utf-8")
    body = _ok(port, f"/api/git/text?rev=HEAD&path={name}")
    assert body["text"] == source and body["rev"] == sha
    assert "rendered_html" not in body
    working = _ok(port, f"/api/git/text?rev=WORKTREE&path={name}")
    assert working["text"] == "# Working copy\n"


def test_markdown_source_retains_the_text_cap_and_binary_detection(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markdown source has the same size cap and whole-file option as other text."""
    path, _ = repo
    (path / "README.md").write_text("# Heading\n\nTail\n", encoding="utf-8")
    (path / "binary.md").write_bytes(b"\x00binary")
    (path / "empty.md").write_text("", encoding="utf-8")
    for name in ("b.txt", "binary.md"):
        body = _ok(port, f"/api/git/text?rev=WORKTREE&path={name}")
        assert "rendered_html" not in body
        assert body["binary"] is (name == "binary.md")
    assert _ok(port, "/api/git/text?rev=WORKTREE&path=empty.md")["text"] == ""
    monkeypatch.setattr(git_model, "TEXT_MAX_BYTES", 10)
    route = "/api/git/text?rev=WORKTREE&path=README.md"
    cut = _ok(port, route)
    assert cut["truncated"] is True
    assert cut["text"] == "# Heading\n" and cut["max_bytes"] == 10
    whole = _ok(port, route + "&whole=1")
    assert whole["truncated"] is False and whole["max_bytes"] is None
    assert whole["text"] == "# Heading\n\nTail\n"


@pytest.mark.parametrize("route", ["blob", "text", "blame"])
@pytest.mark.parametrize("hazard", ["ancestor", "ancestor_inside", "fifo", "device", "leaf"])
def test_worktree_reads_refuse_unsafe_files(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, route: str, hazard: str
) -> None:
    """A listed path cannot escape through an ancestor or open a special file."""
    path, _ = repo
    name = "dir/f.txt" if hazard.startswith("ancestor") else "b.txt"
    target = path / name
    target.unlink()
    if hazard.startswith("ancestor"):
        # Inside the repository, the containment check passes and only the descriptor
        # walk's no-follow refuses; outside, both would.
        inside = hazard == "ancestor_inside"
        other = path / "other" if inside else path.parent / f"{path.name}-outside"
        other.mkdir()
        (other / "f.txt").write_text("private\n", encoding="utf-8")
        (path / "dir").rmdir()
        (path / "dir").symlink_to(other, target_is_directory=True)
    elif hazard == "leaf":
        target.symlink_to("img.bin")
    elif hazard == "fifo":
        os.mkfifo(target)
    else:
        try:
            os.mknod(target, stat.S_IFCHR | 0o600, os.makedev(1, 3))
        except PermissionError:
            pytest.skip("the host does not allow device nodes")
    conn = signin.SignedIn(port, timeout=1)
    status, body = 0, b""
    try:
        conn.request("GET", f"/api/git/{route}?rev=WORKTREE&path={name}")
        response = conn.getresponse()
        status, body = response.status, response.read()
    except TimeoutError:
        pass
    finally:
        conn.close()
        if hazard == "fifo":
            # Release a reader stuck in open so a red pin leaves no blocked server thread.
            fd = os.open(target, os.O_RDWR | os.O_NONBLOCK)
            os.close(fd)
    assert status == 422, "read blocked" if not status else body
    assert "no file" in json.loads(body)["error"]


def test_a_missing_file_names_a_full_sha_by_its_short_form(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A missing file's error named the commit by its 40-character sha, beside a 7-character one."""
    _, shas = repo
    sha = shas["merge"]
    for route in ("text", "blob"):
        reason = _refused(port, f"/api/git/{route}?rev={sha}&path=missing.txt")
        assert reason == f"no file 'missing.txt' in {sha[:7]}"
    assert _refused(port, "/api/git/text?rev=HEAD&path=missing.txt") == (
        "no file 'missing.txt' in HEAD"
    )


def test_blame_attributes_lines_and_marks_uncommitted_content(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blame follows renames and shares the text reader's caps and refusals."""
    path, shas = repo
    body = _ok(port, "/api/git/blame?rev=HEAD&path=b.txt")
    assert body["rev"] == shas["merge"] and body["path"] == "b.txt"
    assert [line["sha"] for line in body["lines"]] == [shas["root"], shas["root"], shas["feature"]]
    assert [line["line"] for line in body["lines"]] == [1, 2, 3]
    assert [line["filename"] for line in body["lines"]] == ["a.txt", "a.txt", "b.txt"]
    assert [line["original_line"] for line in body["lines"]] == [1, 2, 3]
    root = _ok(port, f"/api/git/blame?rev={shas['root']}&path=a.txt")
    assert root["lines"] == body["lines"][:2]
    assert body["lines"][0]["author"] == "t"
    assert body["lines"][0]["date"].startswith("2026-01-")
    make_dirty(path)
    dirty = _ok(port, "/api/git/blame?rev=WORKTREE&path=b.txt")
    assert dirty["lines"][:3] == body["lines"]
    assert dirty["lines"][3] == {
        "line": 4,
        "sha": "",
        "author": "not committed",
        "date": "",
        "filename": "b.txt",
        "original_line": 4,
    }
    _git(path, "add", "b.txt")
    assert _ok(port, "/api/git/blame?rev=WORKTREE&path=b.txt")["lines"] == dirty["lines"]
    new = _ok(port, "/api/git/blame?rev=WORKTREE&path=new.txt")
    assert len(new["lines"]) == 2 and all(not line["sha"] for line in new["lines"])
    binary = _ok(port, "/api/git/blame?rev=HEAD&path=img.bin")
    assert binary["binary"] is True and binary["lines"] == []
    monkeypatch.setattr(git_model, "TEXT_MAX_BYTES", 8)
    cut = _ok(port, "/api/git/blame?rev=HEAD&path=b.txt")
    assert (len(cut["lines"]), cut["truncated"], cut["max_bytes"]) == (2, True, 8)
    whole = _ok(port, "/api/git/blame?rev=HEAD&path=b.txt&whole=1")
    assert (len(whole["lines"]), whole["truncated"], whole["max_bytes"]) == (3, False, None)
    for query in (
        "rev=nope&path=b.txt",
        "rev=HEAD&path=../x",
        "rev=HEAD&path=-x",
        "rev=HEAD&path=dir",
        "rev=HEAD&path=missing",
        "rev=WORKTREE&path=junk.log",
    ):
        assert _refused(port, "/api/git/blame?" + query)
    monkeypatch.setattr(git_model, "BLOB_MAX_BYTES", 1)
    assert _get(port, "/api/git/blame?rev=HEAD&path=b.txt")[0] == 413


def test_blame_dates_keep_the_authors_offset(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Blame dated each line in UTC, so a line could read a day after the commit it opens."""
    path, _ = repo
    (path / "late.txt").write_text("late\n", encoding="utf-8")
    _git(path, "add", "late.txt")
    _git(path, "commit", "-q", "-m", "late", "--date", "2026-09-05T21:52:37-04:00")
    body = _ok(port, "/api/git/blame?rev=HEAD&path=late.txt")
    assert body["lines"][0]["date"] == "2026-09-05T21:52:37-04:00"


def test_blame_preserves_quoted_historical_paths_and_original_lines(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A renamed UTF-8 path with a quote round-trips Git's C-quoted filename."""
    path, _ = repo
    old = ' old "é".txt '
    (path / old).write_text("first\nsecond\n", encoding="utf-8")
    _git(path, "add", "--", old)
    _git(path, "commit", "-m", "quoted path")
    before = _git(path, "rev-parse", "HEAD")
    _git(path, "mv", "--", old, "renamed.txt")
    (path / "renamed.txt").write_text("inserted\nfirst\nsecond\n", encoding="utf-8")
    _git(path, "commit", "-am", "rename and insert")
    body = _ok(port, "/api/git/blame?rev=HEAD&path=renamed.txt&whole=1")
    assert [
        (r["line"], r["original_line"], r["filename"], r["sha"]) for r in body["lines"][1:]
    ] == [
        (2, 1, old, before),
        (3, 2, old, before),
    ]


def test_blame_counts_newlines_not_other_text_separators(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A tab after a vertical tab is source text, not another porcelain line."""
    path, _ = repo
    (path / "b.txt").write_text("one\v\tstill one\nsecond\n", encoding="utf-8")
    _git(path, "add", "b.txt")
    _git(path, "commit", "-m", "text with separators")
    body = _ok(port, "/api/git/blame?rev=HEAD&path=b.txt")
    assert [line["line"] for line in body["lines"]] == [1, 2]


def test_tree_lists_the_files_at_a_revision_or_in_the_working_tree(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, shas = repo
    make_dirty(path)
    body = _ok(port, "/api/git/tree?rev=main")
    assert body["rev"] == shas["merge"] and body["truncated"] is False
    assert [f["path"] for f in body["files"]] == ["b.txt", "dir/f.txt", "img.bin", "logo.png"]
    assert body["files"][0] == {
        "path": "b.txt",
        "size": 14,
        "kind": "file",
        "state": "",
        "target": "",
    }
    (path / "lnk").symlink_to("/etc/hostname")
    wt = _ok(port, "/api/git/tree?rev=WORKTREE")
    assert wt["rev"] == "WORKTREE"
    assert [f["path"] for f in wt["files"]] == [
        "b.txt",
        "blob.bin",
        "dir/g.txt",
        "img.bin",
        "lnk",
        "logo.png",
        "new.txt",
    ]
    link = next(f for f in wt["files"] if f["path"] == "lnk")
    assert (link["kind"], link["target"]) == ("symlink", "/etc/hostname")
    _git(path, "add", "lnk")
    _git(path, "commit", "-q", "-m", "a committed link")
    committed = next(f for f in _ok(port, "/api/git/tree?rev=HEAD")["files"] if f["path"] == "lnk")
    assert (committed["kind"], committed["target"]) == ("symlink", "/etc/hostname")
    root = _ok(port, f"/api/git/tree?rev={shas['root'][:7]}")
    assert [f["path"] for f in root["files"]] == ["a.txt", "d.txt", "img.bin"]
    monkeypatch.setattr(git_model, "TREE_MAX", 2)
    cut = _ok(port, "/api/git/tree?rev=main")
    assert len(cut["files"]) == 2 and cut["truncated"] is True
    assert "unknown revision" in _refused(port, "/api/git/tree?rev=nope")
    assert "cannot start with '-'" in _refused(port, "/api/git/tree?rev=-x")
    assert "a revision is required" in _refused(port, "/api/git/tree?rev=")


@pytest.mark.parametrize("rev", ["main", "WORKTREE"])
def test_a_cut_tree_counts_every_file(port: int, monkeypatch: pytest.MonkeyPatch, rev: str) -> None:
    """A tree of 25,000 files read `20000+ files`: the payload did not hold the total."""
    whole = _ok(port, f"/api/git/tree?rev={rev}")
    assert (len(whole["files"]), whole["total"], whole["truncated"]) == (4, 4, False)
    monkeypatch.setattr(git_model, "TREE_MAX", 2)
    cut = _ok(port, f"/api/git/tree?rev={rev}")
    assert (len(cut["files"]), cut["total"], cut["truncated"]) == (2, 4, True)


def test_ignored_tree_and_file_routes_require_explicit_worktree_opt_in(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Ignored text and images use the same explicit working-tree permission."""
    path, _ = repo
    (path / ".git" / "info" / "exclude").write_text("plans/\n", encoding="utf-8")
    (path / "plans").mkdir()
    (path / "plans" / "plan.md").write_text("# Plan\n\n![logo](logo.png)\n", encoding="utf-8")
    (path / "plans" / "logo.png").write_bytes(PNG_RED_1X1)
    normal = _ok(port, "/api/git/tree?rev=WORKTREE")
    assert "plans/plan.md" not in {row["path"] for row in normal["files"]}
    shown = _ok(port, "/api/git/tree?rev=WORKTREE&ignored=1")
    assert shown.get("ignored") is True
    assert {row["path"]: row["state"] for row in shown["files"]}["plans/plan.md"] == "ignored"
    for flag in ("", "&ignored=0", "&ignored=true"):
        assert "no file" in _refused(port, "/api/git/text?rev=WORKTREE&path=plans/plan.md" + flag)
    body = _ok(port, "/api/git/text?rev=WORKTREE&path=plans/plan.md&ignored=1")
    assert body["text"] == "# Plan\n\n![logo](logo.png)\n"
    blame = _ok(port, "/api/git/blame?rev=WORKTREE&path=plans/plan.md&ignored=1")
    assert len(blame["lines"]) == 3 and all(row["sha"] == "" for row in blame["lines"])
    status, _, data = _raw(port, "/api/git/blob?rev=WORKTREE&path=plans/logo.png&ignored=1")
    assert (status, data) == (200, PNG_RED_1X1)
    assert _ok(port, "/api/git/tree?rev=HEAD&ignored=1") == _ok(port, "/api/git/tree?rev=HEAD")
    assert "no file" in _refused(port, "/api/git/text?rev=HEAD&path=plans/plan.md&ignored=1")
    assert "no file" in _refused(port, "/api/git/text?rev=WORKTREE&path=.git/config&ignored=1")


def test_tree_states_distinguish_clean_tracked_and_untracked(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Staged changes and disk changes are modified; committed trees have no state."""
    path, _ = repo
    make_dirty(path)
    states = {f["path"]: f["state"] for f in _ok(port, "/api/git/tree?rev=WORKTREE")["files"]}
    assert states == {
        "b.txt": "modified",
        "blob.bin": "untracked",
        "dir/g.txt": "modified",
        "img.bin": "tracked",
        "logo.png": "modified",
        "new.txt": "untracked",
    }
    assert all(not f["state"] for f in _ok(port, "/api/git/tree?rev=HEAD")["files"])


def test_diff_shows_a_submodule_pointer_move(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A gitlink is a path a diff can name; the text route still has no file there."""
    path, _shas = repo
    one, two = add_submodule_pointer(path)
    body = _ok(port, f"/api/git/diff?base={one}&head={two}&path=sub")
    assert "+Subproject commit" in body["patch"] and body["binary"] is False
    assert "no file" in _refused(port, f"/api/git/text?rev={two}&path=sub")


def test_a_rev_or_path_shaped_like_a_flag_is_refused(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    path, shas = repo
    assert "cannot start with '-'" in _refused(port, "/api/git/commit/-x")
    assert "cannot start with '-'" in _refused(port, "/api/git/compare?base=--all&head=main")
    assert "cannot start with '-'" in _refused(port, "/api/git/diff?base=v1&head=v2&path=-x")
    assert "cannot start with '-'" in _refused(
        port, "/api/git/diff?base=v1&head=v2&path=b.txt&old_path=-y"
    )
    assert "unknown revision 'nope'" in _refused(port, "/api/git/commit/nope")
    assert "unknown revision" in _refused(port, "/api/git/compare?base=main&head=nope")
    assert "a revision is required" in _refused(port, "/api/git/compare?base=&head=main")
    assert "not a commit" in _refused(
        port, f"/api/git/compare?base=main&head={tree_read.empty_tree(path)}"
    )
    assert "not a revision" in _refused(port, "/api/git/commit/a%0Ab")
    assert "no file" in _refused(port, "/api/git/diff?base=v1&head=v2&path=nope.txt")
    assert "no file" in _refused(port, "/api/git/diff?base=v1&head=v2&path=dir")  # a directory
    assert "no file" in _refused(port, "/api/git/diff?base=v1&head=v2&path=b.txt&old_path=nope.txt")
    assert "a path is required" in _refused(port, "/api/git/diff?base=v1&head=v2&path=")
    # A short sha is fine: the refusal is about shape, not length.
    assert _ok(port, f"/api/git/commit/{shas['root'][:7]}")["sha"] == shas["root"]


def test_search_finds_refs_and_messages(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    _, shas = repo
    body = _ok(port, "/api/git/search?q=feat")
    assert [r["name"] for r in body["refs"]] == ["feature"]
    # Newest first; the merge's "merge feature" matches too.
    assert [c["sha"] for c in body["commits"]] == [shas["merge"], shas["feature"]]
    assert body["commits"][1]["subject"] == "feature: rename a.txt and grow it"
    assert body["commits"][1]["short"] == shas["feature"][:7]
    assert body["truncated"] is False
    tags = _ok(port, "/api/git/search?q=V")
    assert [r["name"] for r in tags["refs"]] == ["v1", "v2"]
    everything = _ok(port, "/api/git/search?q=")
    assert len(everything["refs"]) == 7 and len(everything["commits"]) == 5
    by_sha = _ok(port, f"/api/git/search?q={shas['main'][:6]}")
    assert by_sha["commits"][0]["sha"] == shas["main"]
    assert _ok(port, "/api/git/search?q=-x") == {"refs": [], "commits": [], "truncated": False}


def test_search_takes_a_dash_led_query_as_text(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A query starting with a dash found nothing, though git takes it as `--grep=<text>`."""
    root, _ = repo
    _git(root, "commit", "-q", "--allow-empty", "-m", "refuse --force on a shared branch")
    body = _ok(port, "/api/git/search?q=--force")
    assert [c["subject"] for c in body["commits"]] == ["refuse --force on a shared branch"]


def test_a_commit_search_reads_a_pattern_only_with_regex_1(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """`regex=1` was ignored: a pattern found only its own characters."""
    root, shas = repo
    for subject in ("room 101", "add", "a.b", "axb", "call foo()"):
        _git(root, "commit", "-q", "--allow-empty", "-m", subject)

    def found(query: str, regex: str | None) -> tuple[list[str], list[str]]:
        """Return the names of the refs and the subjects of the commits."""
        asked = {"q": query} | ({} if regex is None else {"regex": regex})
        body = _ok(port, "/api/git/search?" + parse.urlencode(asked))
        return [r["name"] for r in body["refs"]], [c["subject"] for c in body["commits"]]

    renamed = "feature: rename a.txt and grow it"
    assert found(r"\d+", "1") == ([], ["room 101"])
    assert found("A.B", "1") == ([], ["axb", "a.b"])
    # A pattern searches the messages alone: no branch by its name, no commit by its sha.
    assert found("^FEAT", "1") == ([], [renamed])
    assert found(shas["main"][:8], "1") == ([], [])
    refs, newest = found("", "1")
    assert (refs, newest[:2], len(newest)) == ([], ["call foo()", "axb"], 10)
    for off in (None, "", "0", "true"):
        assert found(r"\d+", off) == ([], [])
        assert found("a.b", off) == ([], ["a.b"])
        assert found("foo(", off) == ([], ["call foo()"])
        assert found("FEAT", off) == (["feature"], ["merge feature", renamed])


def test_a_commit_pattern_git_cannot_read_answers_with_gits_message(port: int) -> None:
    """An unfinished pattern read as no match."""
    error = _refused(port, "/api/git/search?q=foo(&regex=1")
    assert error.startswith("git log: fatal: ") and "missing closing parenthesis" in error


def test_a_commit_search_git_fails_answers_with_gits_message(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A failed `git log` read as no match, and the picker offered the text as a revision."""
    root, shas = repo
    lost = shas["main"]  # no ref points at it, so the refs still list
    (root / ".git" / "objects" / lost[:2] / lost[2:]).unlink()
    failed = subprocess.run(
        ["git", "-C", str(root), "log", "--all"],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    assert failed.returncode != 0 and lost in failed.stderr
    assert _refused(port, "/api/git/search?q=feat") == f"git log: {failed.stderr.strip()}"


def test_a_commit_search_in_a_repository_without_commits_finds_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """An unborn branch is no failure: git prints nothing and exits 0."""
    _git(tmp_path, "init", "-q")
    for port in _serve(tmp_path):
        for query in ("", "feat"):
            assert _ok(port, f"/api/git/search?q={query}") == {
                "refs": [],
                "commits": [],
                "truncated": False,
            }


def test_search_caps_its_lists_and_says_so(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap cut refs in git's order: agent6 refs led a picker's list, ahead of branches."""
    monkeypatch.setattr(git_model, "SEARCH_MAX", 2)
    body = _ok(port, "/api/git/search?q=")
    assert (len(body["refs"]), len(body["commits"]), body["truncated"]) == (2, 2, True)
    assert [r["name"] for r in body["refs"]] == ["feature", "main"]


def test_outside_a_repository_every_git_route_says_so(tmp_path: pathlib.Path) -> None:
    for port in _serve(tmp_path):
        for path in (
            "/api/git/refs",
            "/api/git/graph",
            "/api/git/search?q=x",
            "/api/git/commit/x",
            "/api/git/worktree",
            "/api/git/tree?rev=HEAD",
        ):
            assert "not a git repository" in _refused(port, path)
        status, body = _get(port, "/api/git/nope")
        assert (status, body["error"]) == (404, "not found: /api/git/nope")


def test_git_routes_need_the_token(port: int) -> None:
    conn = client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/api/git/refs")
        resp = conn.getresponse()
        assert resp.status == 401
        assert json.loads(resp.read())["login"] is True
    finally:
        conn.close()


def test_the_page_has_a_git_tab_in_both_navs() -> None:
    """The rail and the phone tab bar both open the Git view, and its script is on the page."""
    assert page.PAGE_HTML.count('data-tab="git"') == 2
    assert 'href="#/git"' in page.PAGE_HTML
    assert "async function renderGit(" in page.CLIENT_JS
    assert "parts[0] === 'git'" in page.CLIENT_JS


def _client(*functions: str) -> str:
    """Return the page script's `GIT_WORKTREE` and the source of its named top-level functions."""
    start = page.CLIENT_JS.index("const GIT_WORKTREE = ")
    parts = [page.CLIENT_JS[start : page.CLIENT_JS.index("\n", start) + 1]]
    for name in functions:
        start = page.CLIENT_JS.index(f"function {name}(")
        parts.append(page.CLIENT_JS[start : page.CLIENT_JS.index("\n}\n", start) + 3])
    return "".join(parts)


def _node(script: str) -> Any:
    """Run a script in node and return the JSON it prints."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to run the web client")
    done = subprocess.run([node, "-"], input=script, check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def test_a_first_parent_keeps_its_column_past_a_side_branchs_fork() -> None:
    """Master keeps its column when a branch forked from an older commit is drawn above the fork.

    The layout ended master's column at the fork's child and moved master into the branch's column.
    """
    history: list[dict[str, Any]] = [
        {"sha": "m2", "parents": ["m1"]},
        {"sha": "s1", "parents": ["x"]},
        {"sha": "m1", "parents": ["x"]},
        {"sha": "x", "parents": ["w"]},
        {"sha": "w", "parents": []},
    ]
    rows = _node(
        _client("gitLayout")
        + f"console.log(JSON.stringify(gitLayout({json.dumps(history)})"
        + ".map(r => [r.column, r.joins])));"
    )
    assert rows == [[0, []], [1, []], [0, []], [0, [1]], [0, []]]


def test_the_working_tree_runs_a_column_of_its_own_down_to_head() -> None:
    """The working tree lays out as HEAD's child, its line in a slot no other edge shares.

    The working-tree row sat in column 0 with no line, above whatever commit was newest.
    """
    history: list[dict[str, Any]] = [
        {"sha": "WORKTREE", "parents": ["h"]},
        {"sha": "m", "parents": ["n", "h"]},
        {"sha": "n", "parents": ["h"]},
        {"sha": "h", "parents": ["r"]},
        {"sha": "r", "parents": []},
    ]
    rows = _node(
        _client("gitLayout")
        + f"console.log(JSON.stringify(gitLayout({json.dumps(history)})"
        + ".map(r => [r.column, r.joins, r.merges, r.wt])));"
    )
    assert rows == [
        [0, [], [], -1],
        [1, [], [2], 0],
        [1, [], [], 0],
        [0, [1, 2], [], 0],
        [0, [], [], -1],
    ]


def test_a_commit_body_rejoins_its_hard_wrapped_lines() -> None:
    """Each paragraph, list item and trailer is one block, and indented code keeps its lines."""
    body = (
        "- an item git\n  wrapped here.\n  A second sentence.\n- two\n\n"
        "A paragraph\nthat wraps.\n\n    code()\n    more()\n\n"
        "Signed-off-by: A <a@example.invalid>\nCo-authored-by: B <b@example.invalid>"
    )
    blocks = _node(
        _client("bodyBlocks") + f"console.log(JSON.stringify(bodyBlocks({json.dumps(body)})));"
    )
    assert [(b["marker"], b["text"], b["code"]) for b in blocks] == [
        ("- ", "an item git wrapped here. A second sentence.", False),
        ("- ", "two", False),
        ("", "", False),
        ("", "A paragraph that wraps.", False),
        ("", "", False),
        ("", "    code()", True),
        ("", "    more()", True),
        ("", "", False),
        ("", "Signed-off-by: A <a@example.invalid>", False),
        ("", "Co-authored-by: B <b@example.invalid>", False),
    ]


def test_text_and_blame_share_the_digest_of_the_bytes_read(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Both routes digest the same bytes, so blame rows attach only to the text shown."""
    path, _ = repo
    text = _ok(port, "/api/git/text?rev=WORKTREE&path=b.txt")
    blame = _ok(port, "/api/git/blame?rev=WORKTREE&path=b.txt")
    expected = hashlib.sha256((path / "b.txt").read_bytes()).hexdigest()
    assert text["digest"] == blame["digest"] == expected
    (path / "b.txt").write_text("changed\n", encoding="utf-8")
    assert _ok(port, "/api/git/text?rev=WORKTREE&path=b.txt")["digest"] != expected


def test_a_file_swapped_for_a_fifo_after_its_stat_is_not_waited_on(
    repo: tuple[pathlib.Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leaf opens nonblocking: a FIFO planted between the stat and the open is refused."""
    path, _ = repo
    target = path / "b.txt"
    real_stat = os.stat

    def swapping_stat(name: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_stat(name, *args, **kwargs)
        if kwargs.get("dir_fd") is not None and name == "b.txt":
            target.unlink()
            os.mkfifo(target)
        return st

    monkeypatch.setattr(os, "stat", swapping_stat)
    assert git_files.worktree_blob(path, "b.txt", max_bytes=1 << 20) is None


def _post(port: int, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _run_git(path: pathlib.Path, *args: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_fetch_brings_a_remotes_branches_and_a_pull_request_into_its_tracking_refs(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The page's fetch writes `refs/remotes/<name>/` only, and the refs list shows no token."""
    path, _shas = repo
    upstream = tmp_path_factory.mktemp("upstream")
    _run_git(upstream, "init", "-q", "-b", "main")
    (upstream / "u.txt").write_text("u\n", encoding="utf-8")
    _run_git(upstream, "add", "-A")
    _run_git(upstream, "commit", "-qm", "upstream")
    tip = _run_git(upstream, "rev-parse", "HEAD")
    _run_git(upstream, "update-ref", "refs/pull/3/head", "HEAD")
    _run_git(path, "remote", "add", "up", str(upstream))
    _run_git(path, "remote", "add", "web", "https://bot:s3cret@example.invalid/x.git")
    head = _run_git(path, "rev-parse", "HEAD")

    assert _ok(port, "/api/git/refs")["remotes"] == [
        {"name": "up", "url": str(upstream)},
        {"name": "web", "url": "https://example.invalid/x.git"},
    ]
    shown = {"remote": "up", "url": str(upstream)}
    assert _post(port, "/api/git/fetch", shown) == (
        200,
        {"ok": True, "message": "fetched up: main"},
    )
    assert _run_git(path, "rev-parse", "up/main") == tip
    assert _run_git(path, "rev-parse", "HEAD") == head
    assert _post(port, "/api/git/fetch", {**shown, "pull": 3}) == (
        200,
        {"ok": True, "message": f"fetched up/pr/3 at {tip[:12]}"},
    )
    kinds = {r["name"]: r["kind"] for r in _ok(port, "/api/git/refs")["refs"]}
    assert kinds["up/main"] == kinds["up/pr/3"] == "remote"
    assert _post(port, "/api/git/fetch", {"remote": "nope"}) == (
        422,
        {"ok": False, "error": "no remote 'nope'"},
    )
    status, _body = _post(port, "/api/git/fetch", {**shown, "pull": 0})
    assert status == 400  # the body's own refusal: a pull request number starts at 1


def test_a_fetch_request_without_the_remotes_url_is_refused(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """A page loaded before an upgrade sends the remote's name alone, and the server fetched."""
    path, _shas = repo
    _run_git(path, "remote", "add", "up", str(path))

    assert _post(port, "/api/git/fetch", {"remote": "up"}) == (
        409,
        {
            "ok": False,
            "error": f"the remote's URL was not in this request: it is {path}. Reload the page,"
            " check the URL, then press Fetch again.",
        },
    )

    assert _run_git(path, "for-each-ref", "refs/remotes/up") == ""


def _worktree_rows(port: int) -> dict[str, Any]:
    return {f["path"]: f for f in _ok(port, "/api/git/worktree")["files"]}


def test_the_worktree_panel_stages_unstages_and_commits_the_index_only(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Rows carry index and working-tree state; a commit records the index and nothing else."""
    path, shas = repo
    (path / "b.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    (path / "dir" / "f.txt").write_text("nested\nmore\n", encoding="utf-8")
    (path / "fresh.txt").write_text("new\n", encoding="utf-8")
    rows = _worktree_rows(port)
    assert (rows["b.txt"]["staged"], rows["b.txt"]["unstaged"], rows["b.txt"]["untracked"]) == (
        False,
        True,
        False,
    )
    assert rows["fresh.txt"]["untracked"] is True and rows["fresh.txt"]["staged"] is False
    status, body = _post(port, "/api/git/stage", {"paths": ["b.txt", "fresh.txt"]})
    assert (status, body) == (200, {"ok": True, "message": "staged 2 files"})
    rows = _worktree_rows(port)
    assert rows["b.txt"]["staged"] is True and rows["b.txt"]["unstaged"] is False
    assert rows["fresh.txt"]["staged"] is True and rows["fresh.txt"]["untracked"] is False
    assert rows["dir/f.txt"]["staged"] is False and rows["dir/f.txt"]["unstaged"] is True
    status, body = _post(port, "/api/git/unstage", {"paths": ["fresh.txt"]})
    assert (status, body) == (200, {"ok": True, "message": "unstaged 1 file"})
    assert _worktree_rows(port)["fresh.txt"]["untracked"] is True
    status, body = _post(port, "/api/git/commit", {"message": "grow b"})
    assert status == 200 and body["ok"] is True
    assert body["message"] == "committed " + body["sha"][:12]
    assert _run_git(path, "rev-parse", "HEAD") == body["sha"]
    assert _run_git(path, "rev-parse", "HEAD~1") == shas["merge"]
    assert _run_git(path, "show", "--stat", "--format=", "HEAD").count("|") == 1
    rows = _worktree_rows(port)
    assert set(rows) == {"dir/f.txt", "fresh.txt"}  # the unstaged edit and the untracked file stay
    status, body = _post(port, "/api/git/commit", {"message": "again"})
    assert status == 422 and "nothing is staged" in body["error"]
    status, body = _post(port, "/api/git/commit", {"message": "  "})
    assert status == 422 and "needs a message" in body["error"]
    status, body = _post(port, "/api/git/stage", {"paths": ["../etc/passwd"]})
    assert status == 422 and "not a repository path" in body["error"]


def test_discard_restores_one_tracked_file_and_deletes_nothing(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Discard puts one tracked file back as the index has it; an untracked file is refused."""
    path, _shas = repo
    (path / "b.txt").write_text("changed\n", encoding="utf-8")
    (path / "fresh.txt").write_text("new\n", encoding="utf-8")
    status, body = _post(port, "/api/git/discard", {"path": "fresh.txt"})
    assert status == 422 and "untracked" in body["error"]
    assert (path / "fresh.txt").exists()
    status, body = _post(port, "/api/git/discard", {"path": "b.txt"})
    assert (status, body) == (200, {"ok": True, "message": "restored b.txt"})
    assert (path / "b.txt").read_text(encoding="utf-8") == "one\ntwo\nthree\n"
    status, body = _post(port, "/api/git/discard", {"path": "b.txt"})
    assert status == 422 and "no unstaged change" in body["error"]


def test_branches_are_created_and_switched_unless_a_session_is_live_here(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """Create checks a new branch out at HEAD; Switch moves to one; a live session refuses both."""
    import os

    from agent6 import paths

    path, _shas = repo
    before = _ok(port, "/api/git/refs")["head"]
    status, body = _post(port, "/api/git/branch", {"name": "topic"})
    assert (status, body) == (200, {"ok": True, "message": "on new branch topic"})
    head = _ok(port, "/api/git/refs")["head"]
    assert head == {"sha": before["sha"], "branch": "topic"}
    status, body = _post(port, "/api/git/branch", {"name": "topic"})
    assert status == 422 and "exists" in body["error"]
    status, body = _post(port, "/api/git/branch", {"name": "-flag"})
    assert status == 422 and "not a branch name" in body["error"]
    status, body = _post(port, "/api/git/switch", {"name": before["branch"]})
    assert (status, body) == (200, {"ok": True, "message": f"on branch {before['branch']}"})
    assert _ok(port, "/api/git/refs")["head"]["branch"] == before["branch"]
    status, body = _post(port, "/api/git/switch", {"name": "nope"})
    assert status == 422 and "no branch" in body["error"]
    assert _ok(port, "/api/git/refusal") == {"refusal": ""}
    # A live session in this checkout owns the tree: every write waits for it.
    live = paths.state_dir(path) / "sessions" / "runs" / "busy-run-AAAAAA"
    live.mkdir(parents=True)
    (live / "logs.jsonl").write_text("", encoding="utf-8")
    (live / "manifest.json").write_text(
        json.dumps({"session_id": live.name, "mode": "ask"}), encoding="utf-8"
    )
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    status, body = _post(port, "/api/git/switch", {"name": "topic"})
    refusal = "session busy-run-AAAAAA is live in this checkout; wait for it or stop it first"
    assert (status, body) == (409, {"ok": False, "error": refusal})
    assert _ok(port, "/api/git/refusal") == {"refusal": refusal}  # the page says it beforehand
    (path / "b.txt").write_text("changed\n", encoding="utf-8")
    status, body = _post(port, "/api/git/stage", {"paths": ["b.txt"]})
    assert status == 409
    # A worktree run works elsewhere and blocks nothing here.
    (live / "manifest.json").write_text(
        json.dumps({"session_id": live.name, "mode": "run", "worktree": str(path / "wt")}),
        encoding="utf-8",
    )
    assert _ok(port, "/api/git/refusal") == {"refusal": ""}
    status, body = _post(port, "/api/git/stage", {"paths": ["b.txt"]})
    assert (status, body) == (200, {"ok": True, "message": "staged 1 file"})
    status, body = _post(port, "/api/git/bogus", {})
    assert status == 404


def _required_x(root: pathlib.Path) -> pathlib.Path:
    """Return a repository whose own config marks filter `x` required, `f.txt` edited."""
    root.mkdir()
    _run_git(root, "init", "-q")
    (root / ".gitattributes").write_text("*.txt filter=x\n", encoding="utf-8")
    (root / "f.txt").write_text("a\n", encoding="utf-8")
    _run_git(root, "add", "-A")
    _run_git(root, "commit", "-qm", "base")
    with (root / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write('[filter "x"]\n\tclean = cat\n\tsmudge = cat\n\trequired = true\n')
    (root / "f.txt").write_text("b\n", encoding="utf-8")  # same size: git reads it through x
    return root


def _repo_config(root: pathlib.Path, text: str) -> None:
    """Write the repository's agent6 config, as `agent6 config set --repo` does."""
    config = paths.repo_config_path(root)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text, encoding="utf-8")


def test_the_git_page_runs_git_under_the_policy_its_config_gives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`git.run_repo_drivers = true` left the page refusing: it ran under the process default."""
    monkeypatch.setattr(gitoxide_helper, "HELPER", tmp_path / "absent")
    root = _required_x(tmp_path / "r")
    served = _serve(root)
    port = next(served)
    try:
        status, answer = _get(port, "/api/git/worktree")
        assert status == 422 and "filter 'x' is marked required" in answer["error"]
        _repo_config(root, "[git]\nrun_repo_drivers = true\n")
        assert _get(port, "/api/git/worktree")[0] == 200
        assert _post(port, "/api/git/discard", {"path": "f.txt"}) == (
            200,
            {"ok": True, "message": "restored f.txt"},
        )
        _repo_config(root, '[git]\nbackend = "gitoxide"\n')
        assert "agent6-gitoxide helper" in _get(port, "/api/git/worktree")[1]["error"]
    finally:
        served.close()


@pytest.mark.parametrize("url", ["/api/git/grep?rev=HEAD&q=a", "/api/git/search?q=a"])
def test_the_gitoxide_backend_refuses_a_pattern_before_any_process_starts(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    """A pattern reached the helper, which matches literal text only."""
    _repo_config(repo[0], '[git]\nbackend = "gitoxide"\n')
    started: list[list[str]] = []

    def start(argv: list[str], **_kwargs: Any) -> subprocess.Popen[bytes]:
        # An earlier test's event stream can still start git for its own repository.
        if argv[0] == sys.executable or any(str(repo[0]) in part for part in argv):
            started.append(argv)
        raise OSError("no process starts here")

    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(gitoxide_helper, "HELPER", pathlib.Path(sys.executable))
    assert _refused(port, url + "&regex=1") == (
        'git.backend = "gitoxide" cannot search for a pattern: pattern search needs the git'
        ' backend; set git.backend = "git" to run git'
    )
    assert started == []
    assert "no process starts here" in _refused(port, url)  # a literal search starts the helper
    assert started == [[sys.executable]]


def test_a_composer_completes_paths_under_the_policy_its_config_gives(
    tmp_path: pathlib.Path,
) -> None:
    """The `@path` list stayed empty after the config came to trust the repository's drivers."""
    root = _required_x(tmp_path / "r")
    session_setup.defer_git_ops_policy(root, ())  # as `agent6 web` starts
    assert not git_policy.current_policy().honor_repo_drivers  # its first git operation
    _repo_config(root, "[git]\nrun_repo_drivers = true\n")
    served = _serve(root)
    port = next(served)
    try:
        status, answer = _get(port, "/api/path/completion?q=f")
        assert (status, answer["paths"]) == (200, ["f.txt"])
    finally:
        served.close()


def test_the_server_runs_its_other_git_under_the_config_it_started_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's first poll loaded the config for its git, and answered 500 once it broke."""
    root = _required_x(tmp_path / "r")
    _repo_config(root, "[git]\nrun_repo_drivers = true\n")
    monkeypatch.chdir(root)
    session_setup.defer_git_ops_policy(root, ())  # as `agent6` does for every command
    seen: list[git_policy.GitPolicy] = []

    def serve(*_args: object, **_kwargs: object) -> int:
        _repo_config(root, "[git]\nrun_repo_drivers = 3\n")
        seen.append(git_policy.current_policy())
        return 0

    monkeypatch.setattr(web_server, "run_web", serve)
    started = web_cmds._cmd_web(
        "", config_paths=(), host=None, port=None, allow_non_loopback=False, secret=signin.SECRET
    )
    # The policy also carries the config's git jails for a recorded checkout.
    unjailed = [dataclasses.replace(policy, jail=None) for policy in seen]
    assert (started, unjailed) == (0, [git_policy.GitPolicy(honor_repo_drivers=True)])
    assert all(policy.jail is not None for policy in seen)


def test_a_git_route_answers_422_with_the_error_of_a_config_that_does_not_load(
    tmp_path: pathlib.Path,
) -> None:
    """The Git page answered 500; the hub, whose git loads no config of its own, still answers."""
    root = _required_x(tmp_path / "r")
    _repo_config(root, "[git]\nrun_repo_drivers = 3\n")
    served = _serve(root)
    port = next(served)
    try:
        status, answer = _get(port, "/api/git/worktree")
        assert status == 422
        assert "git.run_repo_drivers: Input should be a valid boolean" in answer["error"]
        status, answer = _post(port, "/api/git/discard", {"path": "f.txt"})
        assert status == 422 and "valid boolean" in answer["error"]
        assert _get(port, "/api/hub")[0] == 200
        _repo_config(root, "[git]\nrun_repo_drivers = true\n")
        assert _get(port, "/api/git/worktree")[0] == 200
    finally:
        served.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_discard_that_cannot_set_the_file_aside_answers_422(tmp_path: pathlib.Path) -> None:
    """The restore's `PermissionError` escaped as HTTP 500."""
    root = tmp_path / "r"
    (root / "sub").mkdir(parents=True)
    _run_git(root, "init", "-q")
    (root / "sub" / "g.md").write_text("one\n", encoding="utf-8")
    _run_git(root, "add", "-A")
    _run_git(root, "commit", "-qm", "base")
    (root / "sub" / "g.md").write_text("two\n", encoding="utf-8")
    (root / "sub").chmod(0o555)
    served = _serve(root)
    port = next(served)
    try:
        assert _post(port, "/api/git/discard", {"path": "sub/g.md"}) == (
            422,
            {
                "ok": False,
                "error": "sub/g.md was not restored and is as it was.\n"
                "It could not be moved aside: Permission denied.",
            },
        )
    finally:
        served.close()
        (root / "sub").chmod(0o755)


def test_a_write_whose_first_read_git_refuses_answers_422(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discard, Create and Switch read git before the write's guard: its refusal answered 500.

    The dispatcher answers every write's git failure, so a handler that reads git before its
    guard is covered without a wrapper of its own: Stage's path check stands in for one.
    """
    path, _shas = repo

    def unreadable(*_args: object) -> str:
        raise errors.GitError("git rev-parse failed: x", safe_message="git rev-parse failed")

    for module, name, verb, body in (
        (git_model.git_history, "resolve_commit", "branch", {"name": "topic", "start_point": "x"}),
        (git_model, "_check_path", "stage", {"paths": ["b.txt"]}),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, unreadable)
            status, answer = _post(port, f"/api/git/{verb}", body)
        assert (status, answer) == (422, {"ok": False, "error": "git rev-parse failed"})
    (path / "b.txt").write_text("changed\n", encoding="utf-8")
    with (path / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write("[broken\n")
    for verb, body in (
        ("discard", {"path": "b.txt"}),
        ("branch", {"name": "topic"}),
        ("switch", {"name": "feature"}),
    ):
        status, answer = _post(port, f"/api/git/{verb}", body)
        assert (status, answer["error"]) == (
            422,
            f"agent6 runs no git in {path}: git could not list the repository's config",
        )
    # The branch-name check runs git outside any repository, under the global config.
    home = tmp_path_factory.mktemp("home")
    (home / ".gitconfig").write_text("[broken\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    status, answer = _post(port, "/api/git/branch", {"name": "topic"})
    assert (status, answer["error"]) == (
        422,
        "agent6 runs no git in /: git could not list the repository's config",
    )
