"""Pin the Files search command and its limits."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import signal
import subprocess
import sys
from typing import Any
from urllib import parse

import pytest

from agent6 import errors
from agent6.ui.web import git_model
from agent6.vcs.gitoxide import grep as gitoxide_grep
from agent6.vcs.gitoxide import helper as gitoxide_helper
from tests.unit import test_git_history
from tests.web import test_web_git

repo = test_web_git.repo
port = test_web_git.port


@pytest.mark.parametrize("regex", [False, True])
@pytest.mark.parametrize("revision", ["WORKTREE", "main"])
def test_git_grep_uses_one_pattern_and_a_verified_revision(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, revision: str, regex: bool
) -> None:
    """Even a flag-shaped pattern stays one argument after -e on the hardened git argv."""
    checkout = tmp_path / "repo"
    checkout.mkdir()
    shas = test_git_history.build_history(checkout)
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    pattern = "-- [a.*]"
    worktree = revision == "WORKTREE"
    name = "docs: draft.txt"
    (checkout / name).write_text(f"{pattern}\n-- a\n")
    line, text = (2, "-- a") if regex else (1, pattern)
    payload = git_model.grep_payload(checkout, revision, pattern, regex=regex)
    assert payload == {
        "rev": revision if worktree else shas["merge"],
        "hits": [{"path": name, "line": line, "text": text}] if worktree else [],
        "truncated": False,
    }
    events = map(json.loads, trace.read_text().splitlines())
    (argv,) = [row["argv"] for row in events if row["event"] == "start" and "grep" in row["argv"]]
    flags = argv[: argv.index("grep")]
    assert "core.fsmonitor=false" in flags and "core.hooksPath=/dev/null" in flags
    assert argv[argv.index("grep") :] == [
        "grep",
        "-P" if regex else "-F",
        "-n",
        "-H",
        "-z",
        "-I",
        "--no-color",
        "--column",
        "--no-full-name",
        "--no-textconv",
        "--threads=1",
        *(["--untracked", "--exclude-standard"] if worktree else []),
        "-e",
        pattern,
        "--end-of-options",
        *([] if worktree else [shas["merge"]]),
        "--",
    ]


def test_the_deadline_kills_and_reaps_a_silent_grep(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grep that never writes its first line cannot keep its worker alive after the deadline."""
    test_git_history.build_history(tmp_path)
    start = subprocess.Popen
    workers: list[subprocess.Popen[bytes] | subprocess.Popen[str]] = []

    def stall(argv: list[str], **kwargs: Any) -> subprocess.Popen[bytes] | subprocess.Popen[str]:
        if "grep" not in argv:
            return start(argv, **kwargs)
        proc = start([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        workers.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", stall)
    with pytest.raises(errors.GitError, match="git grep timed out after 3s"):
        git_model.grep_payload(tmp_path, "WORKTREE", "abc")
    assert [proc.returncode for proc in workers] == [-signal.SIGKILL]


def test_grep_marks_only_incomplete_results_and_skips_ignored_and_binary_files(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """The limit is global, and exactly a full page is not a cut search."""
    checkout, _ = repo
    route = "/api/git/grep?rev=WORKTREE&q=match"
    (checkout / ".git/info/exclude").write_text("ignored\n")
    (checkout / "ignored").write_text("match\n")
    (checkout / "image").write_bytes(b"\x00match")
    (checkout / "notes").write_text("match\n" * 100)
    (checkout / "link").symlink_to("notes")
    hits = [{"path": "notes", "line": i, "text": "match"} for i in range(1, 101)]
    assert test_web_git._ok(port, route) == {"rev": "WORKTREE", "hits": hits, "truncated": False}
    (checkout / "other").write_text("match\n")
    assert test_web_git._ok(port, route) == {"rev": "WORKTREE", "hits": hits, "truncated": True}
    (checkout / "notes").write_text("match" + "x" * (512 * 1024))
    large = test_web_git._ok(port, route)
    assert large["truncated"] and len(json.dumps(large)) < 300_000


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every directory")
def test_grep_keeps_its_hits_when_git_warns_about_an_unreadable_directory(
    tmp_path: pathlib.Path,
) -> None:
    """A warning on a good exit failed the search and dropped every hit."""
    test_git_history.build_history(tmp_path)
    (tmp_path / "notes.txt").write_text("needle here\n")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "x.txt").write_text("needle\n")
    locked.chmod(0)
    try:
        payload = git_model.grep_payload(tmp_path, "WORKTREE", "needle")
    finally:
        locked.chmod(0o755)
    assert payload["hits"] == [{"path": "notes.txt", "line": 1, "text": "needle here"}]
    assert payload["truncated"]


@pytest.mark.parametrize(
    "query", ["q=", "q=a%00b", "q=a%0Ab", "q=" + "x" * 4097], ids=["empty", "nul", "lf", "long"]
)
def test_invalid_patterns_have_a_search_refusal(port: int, query: str) -> None:
    """An empty, multiline or oversized pattern cannot start a match-all search."""
    assert "search text" in test_web_git._refused(port, "/api/git/grep?rev=HEAD&" + query)


def _lines(port: int, query: str, regex: str | None) -> list[str]:
    """Return the text of each hit the route finds in the working tree."""
    asked = {"rev": "WORKTREE", "q": query} | ({} if regex is None else {"regex": regex})
    body = test_web_git._ok(port, "/api/git/grep?" + parse.urlencode(asked))
    return [hit["text"] for hit in body["hits"]]


def test_a_file_search_reads_a_pattern_only_with_regex_1(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    """`regex=1` was ignored: a pattern found only its own characters."""
    (repo[0] / "notes").write_text("room 101\nadd\na.b\naxb\ncall foo()\n")
    assert _lines(port, r"\d+", "1") == ["room 101"]
    assert _lines(port, "a.b", "1") == ["a.b", "axb"]
    assert _lines(port, "ROOM", "1") == []
    assert _lines(port, "(?i)ROOM", "1") == ["room 101"]
    for off in (None, "", "0", "true"):
        assert _lines(port, r"\d+", off) == []
        assert _lines(port, "a.b", off) == ["a.b"]
        assert _lines(port, "foo(", off) == ["call foo()"]


# A line and what its excerpt reads, None for the line itself.
LINES = [
    pytest.param("a" * 26 + "needle", None, id="at 26"),
    pytest.param("ab" * 13 + "cneedle b", "…" + "ba" * 12 + "bcneedle b", id="at 27"),
    pytest.param("é" * 26 + "needle", None, id="at 26, bytes at 52"),
    pytest.param("é€" * 20 + "needle", "…" + "é€" * 13 + "needle", id="at 40, bytes at 100"),
    pytest.param("x" * 21_000 + "needle y", "…" + "x" * 26 + "needle y", id="at 21,000"),
]


@pytest.mark.parametrize("regex", [None, "1"])
@pytest.mark.parametrize(("line", "excerpt"), LINES)
def test_a_match_far_along_a_line_is_in_its_excerpt(
    repo: tuple[pathlib.Path, dict[str, str]],
    port: int,
    line: str,
    excerpt: str | None,
    regex: str | None,
) -> None:
    """A match 21,000 characters into its line was past the end of the one row a result shows."""
    (repo[0] / "notes").write_text(line + "\r\n", encoding="utf-8", newline="")
    assert _lines(port, "needle", regex) == [excerpt or line]


def test_a_match_in_a_file_whose_path_holds_a_newline_has_its_excerpt(
    repo: tuple[pathlib.Path, dict[str, str]], port: int
) -> None:
    (repo[0] / "a\nb").write_text("one\n" + "x" * 30 + "needle\n", encoding="utf-8")
    hit = {"path": "a\nb", "line": 2, "text": "…" + "x" * 26 + "needle"}
    assert test_web_git._ok(port, "/api/git/grep?rev=WORKTREE&q=needle")["hits"] == [hit]


@pytest.mark.parametrize(("line", "excerpt"), LINES)
def test_gitoxide_cuts_a_line_as_git_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, line: str, excerpt: str | None
) -> None:
    """The helper returns whole lines, and a result's one row did not reach the match."""
    path, text = (base64.b64encode(raw).decode() for raw in (b"notes", line.encode() + b"\r"))
    answer = {"hits": [{"path": path, "line": 1, "text": text}], "truncated": False}
    found = gitoxide_helper.Search.model_validate(answer)

    def run(*_args: object, **_fields: object) -> gitoxide_helper.Search:
        return found

    monkeypatch.setattr(gitoxide_helper, "run", run)
    (hit,), _cut = gitoxide_grep.search(tmp_path, "WORKTREE", "needle")
    assert hit.text == (excerpt or line)
    (other,), _cut = gitoxide_grep.search(tmp_path, "WORKTREE", "not on this line")
    assert other.text == line


@pytest.mark.parametrize(
    ("pattern", "reason"),
    [("foo(", "missing closing parenthesis"), ("(a+)+$", "match limit exceeded")],
)
def test_a_pattern_git_cannot_run_answers_with_gits_message(
    repo: tuple[pathlib.Path, dict[str, str]], port: int, pattern: str, reason: str
) -> None:
    """An unfinished pattern, or one that backtracks past git's limit, is no empty result."""
    (repo[0] / "long").write_text("a" * 5000 + "b\n")
    query = parse.urlencode({"rev": "WORKTREE", "q": pattern, "regex": "1"})
    error = test_web_git._refused(port, "/api/git/grep?" + query)
    assert error.startswith("git grep: fatal: ") and reason in error


def test_grep_refuses_a_flag_shaped_revision(port: int) -> None:
    assert "revision cannot start" in test_web_git._refused(port, "/api/git/grep?rev=-n&q=word")
