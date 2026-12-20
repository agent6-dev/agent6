from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
from http import client
from typing import Any

import pytest

from agent6 import paths
from tests.unit import test_git_history
from tests.web import test_files_edit, test_files_preview

served = test_files_edit.served


def submit(
    port: int,
    url: str,
    fields: str,
    *,
    origin: str = "null",
    destination: str = "iframe",
    mime: str = "application/x-www-form-urlencoded",
) -> int:
    conn = client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            url,
            fields,
            {"Sec-Fetch-Dest": destination, "Origin": origin, "Content-Type": mime},
        )
        response = conn.getresponse()
        assert response.getheader("Referrer-Policy") == "no-referrer"
        assert "sandbox" in (response.getheader("Content-Security-Policy") or "")
        response.read()
        return response.status
    finally:
        conn.close()


def test_form_submits_one_proposal_and_cannot_choose_its_destination(
    served: tuple[pathlib.Path, int],
) -> None:
    """A submission cannot write a file or replace the proposal the UI already picked up."""
    repo, port = served
    folder = repo / "forms"
    folder.mkdir()
    (folder / "choose.v2.html").write_text("<form method=post></form>")
    _, page = test_files_preview.api(port, rev="WORKTREE", path="forms/choose.v2.html")
    url, key = page["url"], page["key"]
    assert submit(port, url, "x=one", destination="document") == 403
    assert submit(port, url, "x=one", origin="https://elsewhere.test") == 403
    assert submit(port, url, "x=one", mime="application/json") == 415
    assert submit(port, url.replace("choose.v2.html", "other.html"), "x=one") == 403
    assert submit(port, url, "x=first") == 204
    assert submit(port, url, "pick=red&pick=green&blank=&path=other.txt") == 204
    answers = folder / "choose.v2.answers.json"
    assert not answers.exists()
    status, result = test_files_preview.api(port, "/answers", key=key)
    assert status == 200
    proposal = result["pending"]
    assert proposal["path"] == "forms/choose.v2.answers.json"
    assert proposal["digest"] is None
    assert proposal["dropped"] == []
    assert json.loads(proposal["text"]) == {
        "pick": ["red", "green"],
        "blank": "",
        "path": "other.txt",
    }
    assert test_files_preview.api(port, "/answers", key=key) == (
        200,
        {"pending": None, "shown": None},
    )
    answers.write_text("external change")
    edit = {name: proposal[name] for name in ("path", "text", "digest")}
    assert test_files_edit.request(port, "POST", body=edit)[0] == 409
    assert answers.read_text() == "external change"
    assert submit(port, url, "pick=last") == 204
    assert test_files_preview.api(port, "/close", key=key)[0] == 200
    assert test_files_preview.api(port, "/answers", key=key)[0] == 403
    assert submit(port, url, "x=one") == 403
    assert not (folder / "other.txt").exists()


@pytest.mark.parametrize(
    ("saved", "dropped"),
    [('{"a": "1", "b": "2", "z": "3"}', ["a", "z"]), ("[1]", []), ("not json", [])],
)
def test_a_proposal_names_the_saved_fields_it_drops(
    served: tuple[pathlib.Path, int], saved: str, dropped: list[str]
) -> None:
    """A second form's Save removed the first form's saved answers without saying so."""
    repo, port = served
    (repo / "two.html").write_text("<form method=post></form>")
    (repo / "two.answers.json").write_text(saved)
    _, page = test_files_preview.api(port, rev="WORKTREE", path="two.html")
    assert submit(port, page["url"], "b=4&c=5") == 204
    status, result = test_files_preview.api(port, "/answers", key=page["key"])
    assert status == 200
    assert result["pending"]["dropped"] == dropped


def live_run(repo: pathlib.Path, session_id: str, worktree: str = "") -> None:
    """Make a run this process keeps alive, in the checkout or in a worktree."""
    run = paths.state_dir(repo) / "sessions" / "runs" / session_id
    run.mkdir(parents=True)
    (run / "logs.jsonl").write_text("", encoding="utf-8")
    manifest = {
        "session_id": session_id,
        "mode": "run",
        **({"worktree": worktree} if worktree else {}),
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")


def test_a_proposal_names_the_live_sessions_in_this_checkout(
    served: tuple[pathlib.Path, int],
) -> None:
    """A Save could not offer to tell the session working in this checkout what it saved."""
    repo, port = served
    (repo / "tell.html").write_text("<form method=post></form>")
    _, page = test_files_preview.api(port, rev="WORKTREE", path="tell.html")
    proposals = []
    for session_id, worktree in (("", ""), ("here-run-AAAAAA", ""), ("away-run-BBBBBB", "wt")):
        if session_id:
            live_run(repo, session_id, str(repo / worktree) if worktree else "")
        assert submit(port, page["url"], "t=1") == 204
        proposals.append(test_files_preview.api(port, "/answers", key=page["key"])[1]["pending"])
    assert [proposal["sessions"] for proposal in proposals] == [
        [],
        ["here-run-AAAAAA"],
        ["here-run-AAAAAA"],
    ]


def test_form_refuses_markdown_and_history(served: tuple[pathlib.Path, int]) -> None:
    """Only the opened working-tree HTML file can submit answers."""
    repo, port = served
    (repo / "index.html").write_text("<h1>Guide</h1>")
    test_git_history._git(repo, "add", "index.html")
    test_git_history._git(repo, "commit", "-qm", "guide")
    for rev, path in (("HEAD", "index.html"), ("WORKTREE", "plan.md")):
        status, page = test_files_preview.api(
            port, rev=rev, path=path, digest=hashlib.sha256((repo / path).read_bytes()).hexdigest()
        )
        assert status == 200, page
        assert submit(port, page["url"], "x=one") == 403
        _, headers, _ = test_files_preview.get(port, page["url"], "iframe")
        assert "form-action 'none'" in headers["Content-Security-Policy"]


def frame(port: int, page: dict[str, Any]) -> tuple[bytes, dict[str, str], Any]:
    """Load the page as its frame does, then poll; return the body, headers and `shown`."""
    status, headers, body = test_files_preview.get(port, page["url"], "iframe")
    assert status == 200, body
    status, polled = test_files_preview.api(port, "/answers", key=page["key"])
    assert status == 200, polled
    return body, headers, polled["shown"]


def test_a_reopened_page_shows_its_saved_answers(served: tuple[pathlib.Path, int]) -> None:
    """A reopened page showed its own defaults, so a second Send could blank the first's answers."""
    repo, port = served
    (repo / "forms").mkdir()
    page_file, answers_file = repo / "forms" / "ask.html", repo / "forms" / "ask.answers.json"
    page_file.write_text('<form method="post"><input name="who" value="default"></form>')
    answers_file.write_text('{"who": "Ada"}')
    on_disk = page_file.read_bytes(), answers_file.read_bytes()
    _, page = test_files_preview.api(port, rev="WORKTREE", path="forms/ask.html")
    status, polled = test_files_preview.api(port, "/answers", key=page["key"])
    assert (status, polled) == (200, {"pending": None, "shown": None})  # not loaded yet
    body, _, shown = frame(port, page)
    assert body == b'<form method="post"><input name="who" value="Ada"></form>'
    assert shown == {"path": "forms/ask.answers.json", "reason": None}
    assert (page_file.read_bytes(), answers_file.read_bytes()) == on_disk
    assert test_files_preview.api(port, "/renew", key=page["key"])[1]["changed"] is False
    answers_file.write_text('{"who": "Grace"}')  # read at each load, never cached
    assert frame(port, page)[0] == b'<form method="post"><input name="who" value="Grace"></form>'
    answers_file.unlink()
    body, _, shown = frame(port, page)
    assert (body, shown) == (page_file.read_bytes(), None)


def test_the_fill_changes_neither_the_sandbox_nor_the_policy(
    served: tuple[pathlib.Path, int],
) -> None:
    """A filled page reaches the frame a page without saved answers reaches, scripts off or on."""
    repo, port = served
    (repo / "ask.html").write_text('<form method="post"><input name="who"></form>')
    _, page = test_files_preview.api(port, rev="WORKTREE", path="ask.html")
    for scripts in (False, True):
        if scripts:
            assert test_files_preview.api(port, "/scripts", key=page["key"])[0] == 200
        _, plain, shown = frame(port, page)
        assert shown is None
        (repo / "ask.answers.json").write_text('{"who": "Ada"}')
        body, headers, shown = frame(port, page)
        assert b'value="Ada"' in body and shown["reason"] is None
        assert headers["Content-Security-Policy"] == plain["Content-Security-Policy"]
        (repo / "ask.answers.json").unlink()


@pytest.mark.parametrize(
    ("page", "saved", "reason"),
    [
        (b'<form method="post"><input name="a"></form>', b"[1]", "the file is not a JSON object"),
        (
            b'<form method="post"><input name="a"></form>',
            b'{"a": 1}',
            "a value in the file is not text or a list of text",
        ),
        (
            b'<form method="post"><input name="a" value="\xff"></form>',
            b'{"a": "1"}',
            "the page is not UTF-8",
        ),
        (
            b'<form method="post"><select name="s"><option>x<textarea></textarea></select></form>',
            b'{"a": "1"}',
            "line 1 holds a <textarea> inside a <select>",
        ),
        (
            b'<form method="post"><input name="a" data-url="?id=1&section=2"></form>',
            b'{"a": "1"}',
            "line 1 holds a character reference without its semicolon",
        ),
        (
            b'<form method="post"><input name="a" data-url="a&#1;b"></form>',
            b'{"a": "1"}',
            "line 1 holds a reference to a character the fill cannot keep",
        ),
        pytest.param(
            b'<form method="post"><input name="a">\n<a title="&#'
            + b"9" * (sys.get_int_max_str_digits() + 1)
            + b';">a</a></form>',
            b'{"a": "1"}',
            "line 2 holds a numeric reference too long to read",
            id="a numeric reference too long to read",
        ),
        (
            b'<form method="get"><input name="a"></form>',
            b'{"a": "1"}',
            "no field on the page takes them",
        ),
        (
            b'<form method="post"><input name="a"></form>',
            b'{"a": "1"}\x00',
            "a binary file cannot be edited as text",
        ),
    ],
)
def test_a_page_whose_answers_cannot_be_shown_is_served_unchanged_with_why(
    served: tuple[pathlib.Path, int], page: bytes, saved: bytes, reason: str
) -> None:
    """A file the fill cannot use left the operator guessing why the saved answers were missing."""
    repo, port = served
    (repo / "ask.html").write_bytes(page)
    (repo / "ask.answers.json").write_bytes(saved)
    _, opened = test_files_preview.api(port, rev="WORKTREE", path="ask.html")
    body, _, shown = frame(port, opened)
    assert (body, shown) == (page, {"path": "ask.answers.json", "reason": reason})


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_the_answers_reader_refuses_links_as_a_save_does(
    served: tuple[pathlib.Path, int], link: str
) -> None:
    """The fill reads the answers file through the Edit route's reader, refusals included."""
    repo, port = served
    page = b'<form method="post"><input name="a"></form>'
    (repo / "ask.html").write_bytes(page)
    (repo / "elsewhere.json").write_text('{"a": "1"}')
    if link == "symlink":
        (repo / "ask.answers.json").symlink_to(repo / "elsewhere.json")
    else:
        os.link(repo / "elsewhere.json", repo / "ask.answers.json")
    _, opened = test_files_preview.api(port, rev="WORKTREE", path="ask.html")
    body, _, shown = frame(port, opened)
    assert body == page
    assert shown["path"] == "ask.answers.json"
    assert shown["reason"] == (
        "cannot open 'ask.answers.json' without following links: Too many levels of symbolic links"
        if link == "symlink"
        else "only regular files with one hard link can be edited"
    )


def test_only_the_open_working_tree_page_is_filled(served: tuple[pathlib.Path, int]) -> None:
    """A page at a commit, or read as a resource, is the file's own bytes."""
    repo, port = served
    page = b'<form method="post"><input name="a"></form>'
    (repo / "ask.html").write_bytes(page)
    test_git_history._git(repo, "add", "ask.html")
    test_git_history._git(repo, "commit", "-qm", "page")
    (repo / "ask.answers.json").write_text('{"a": "1"}')
    _, committed = test_files_preview.api(port, rev="HEAD", path="ask.html")
    body, _, shown = frame(port, committed)
    assert (body, shown) == (page, None)
    _, working = test_files_preview.api(port, rev="WORKTREE", path="ask.html")
    assert test_files_preview.get(port, working["url"], "empty")[2] == page


@pytest.mark.parametrize(("scripts", "filled"), [(False, True), (True, False)])
def test_noscript_fields_fill_only_while_scripts_are_off(
    served: tuple[pathlib.Path, int], scripts: bool, filled: bool
) -> None:
    """With scripts on, a browser reads `noscript` content as text, so the fill leaves it."""
    repo, port = served
    (repo / "ask.html").write_text(
        '<form method="post"><noscript><input name="a"></noscript></form>'
    )
    (repo / "ask.answers.json").write_text('{"a": "1"}')
    _, opened = test_files_preview.api(port, rev="WORKTREE", path="ask.html")
    if scripts:
        assert test_files_preview.api(port, "/scripts", key=opened["key"])[0] == 200
    body, _, shown = frame(port, opened)
    assert (b'value="1"' in body, shown["reason"]) == (
        (True, None) if filled else (False, "no field on the page takes them")
    )
