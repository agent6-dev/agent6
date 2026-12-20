# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 ask --from/--from-latest` digest + `--file` seed helpers."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import threading

import pytest

from agent6 import paths
from agent6.ui.cli import ask, entry, session_prompt
from tests.unit import test_operator_images, test_run_from_session


def _build_ask_session_digest(cwd: pathlib.Path, session_id: str, *, latest: bool) -> str | None:
    """The seed text for tests concerned with digest contents."""
    seed = ask.build_session_seed(cwd, session_id, latest=latest)
    return seed.text if seed is not None else None


def _git(cwd: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def _make_run(tmp_path: pathlib.Path) -> str:
    # A base commit, a run branch that changed a file, and a synthetic manifest and log.
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-qb", "agent6/run")
    (tmp_path / "m.py").write_text("x = 2  # changed by the run\n", encoding="utf-8")
    _git(tmp_path, "commit", "-aqm", "run change")
    rid = "sunny-otter-AAA111"
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {"user_task": "make x equal 2", "base_sha": base_sha, "run_branch": "agent6/run"}
        ),
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session.start", "user_task": "make x equal 2"}),
                json.dumps({"type": "tool.call", "name": "apply_edit", "args_preview": "m.py"}),
                json.dumps({"type": "verify.end", "exit_code": 0}),
                json.dumps({"type": "session.stop", "reason": "finish_session", "turns": 3}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return rid


def test_ask_run_digest_includes_task_diff_and_outcome(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid = _make_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "make x equal 2" in digest  # the run's task
    assert "changed by the run" in digest  # the diff
    assert "reason=finish_session" in digest  # the outcome
    assert rid in digest  # identifies the prior run
    # Run state is out of the workspace; the digest says so instead of naming unreachable paths.
    assert "outside the workspace" in digest


def test_ask_run_digest_continue_picks_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, "", latest=True)
    assert digest is not None and "make x equal 2" in digest


def test_ask_run_digest_unknown_run_returns_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (paths.state_dir(tmp_path) / "sessions" / "runs").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert _build_ask_session_digest(tmp_path, "nope", latest=False) is None


def test_ask_from_latest_no_sessions_names_the_flag(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The error names the flag the operator typed, `--from-latest`."""
    (paths.state_dir(tmp_path) / "sessions" / "runs").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    assert _build_ask_session_digest(tmp_path, "", latest=True) is None
    assert "--from-latest" in capsys.readouterr().err


def test_seed_files_wraps_each_file(tmp_path: pathlib.Path) -> None:
    (tmp_path / "a.py").write_text("print('a')\n", encoding="utf-8")
    out = ask.seed_files(tmp_path, ["a.py"])
    assert out is not None
    assert '<file path="a.py">' in out
    assert "print('a')" in out


@pytest.mark.parametrize(
    ("name", "raw", "reason"),
    [
        ("shot.png", test_operator_images.png(), "--file shot.png is an image; use --image"),
        ("notes.txt", "café\n".encode("latin-1"), "--file notes.txt is not UTF-8 text"),
        ("blob.bin", b"abc\x00def\n", "--file blob.bin is binary: it holds a NUL byte"),
    ],
    ids=["image", "latin-1", "nul"],
)
def test_ask_refuses_a_file_that_is_not_text(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    raw: bytes,
    reason: str,
) -> None:
    """`--file` sent undecodable bytes as replacement characters, and an image as noise."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    (repo / name).write_bytes(raw)

    assert entry.cli_main(["ask", "--file", name, "what is in this file?"]) == 2

    assert reason in capsys.readouterr().err
    assert provider.messages == []
    assert not (paths.state_dir(repo) / "sessions" / "asks").exists()


def test_ask_refuses_a_file_it_cannot_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing `--file` was skipped with a warning and the ask went on without it."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)

    assert entry.cli_main(["ask", "--file", "missing.py", "what is in this file?"]) == 2

    assert "--file missing.py: cannot read it: No such file or directory" in capsys.readouterr().err
    assert provider.messages == []
    assert not (paths.state_dir(repo) / "sessions" / "asks").exists()


def test_a_file_that_is_not_text_is_read_once(tmp_path: pathlib.Path) -> None:
    """The image check opened the path again, which waits forever on a pipe whose writer left."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)

    def write() -> None:
        with pipe.open("wb") as out:
            out.write("café\n".encode("latin-1"))

    threading.Thread(target=write, daemon=True).start()
    result: list[str | None] = []
    reader = threading.Thread(
        target=lambda: result.append(ask.seed_files(tmp_path, ["pipe"])), daemon=True
    )
    reader.start()
    reader.join(timeout=30)
    stuck = reader.is_alive()
    if stuck:
        # A writer that opens and closes ends the second open, so the thread finishes.
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(timeout=30)
    assert not stuck, "seed_files opened the pipe a second time"
    assert result == [None]


def test_ask_checks_the_question_before_the_file_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check read the file text placed before the question, so `/btw` went to the model."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    (repo / "notes.md").write_text("some notes\n", encoding="utf-8")

    assert entry.cli_main(["ask", "--file", "notes.md", "/btw what is this?"]) == 2

    assert "/btw is a composer command" in capsys.readouterr().err
    assert provider.messages == []


def test_ask_records_the_question_under_the_explicit_session_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = True

    assert entry.cli_main(["ask", "--session-id", "X", "q"]) == 0

    session = paths.state_dir(repo) / "sessions" / "asks" / "X"
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["session_id"] == "X"
    assert manifest["user_task"] == "q"


@pytest.mark.parametrize("flags", [["-i"], []], ids=["interactive", "bare"])
def test_ask_keeps_both_questions_in_the_named_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = True
    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)
    inputs = iter(["first question", "second question", "/quit"])

    def read_question(*_args: object) -> str:
        return next(inputs)

    monkeypatch.setattr("builtins.input", read_question)

    assert entry.cli_main(["ask", *flags, "--session-id", "X"]) == 0

    asks = paths.state_dir(repo) / "sessions" / "asks"
    assert [p.name for p in asks.iterdir() if p.is_dir()] == ["X"]
    transcript = (asks / "X" / "transcript.md").read_text(encoding="utf-8")
    assert "## Q1\n\nfirst question" in transcript
    assert "## Q2\n\nsecond question" in transcript


@pytest.mark.parametrize(
    ("session_id", "refusal"),
    [
        ("bad id", "invalid --session-id 'bad id'"),
        ("taken", "--session-id 'taken' already names a session under plans/"),
    ],
)
def test_ask_refuses_the_same_session_ids_as_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    session_id: str,
    refusal: str,
) -> None:
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    test_run_from_session._seed_source(repo, "plans", "taken")
    for command in ("run", "ask"):
        assert entry.cli_main([command, "--session-id", session_id, "q"]) == 2
        assert refusal in capsys.readouterr().err
    assert not provider.messages


def test_ask_does_not_overwrite_an_existing_ask_with_the_same_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = True
    test_run_from_session._seed_source(repo, "asks", "taken")

    assert entry.cli_main(["ask", "--session-id", "taken", "q"]) == 2
    assert "REFUSING: run 'taken' already exists." in capsys.readouterr().err
    assert not provider.messages


def test_ask_help_lists_the_new_session_id_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        entry.cli_main(["ask", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    expected = "--session-id SESSION_ID Use this id for the new session. Default: generate one."
    assert expected in help_text


def test_ask_transcript_snippet_skips_digest_tags() -> None:
    """The ask snippet is the question, past the headers and a seeded block."""
    from agent6.viewmodel.session import status as session_status

    t = (
        "# agent6 ask\n\n## Question\n\n"
        '<prior-run id="x">stuff</prior-run>\n\nwhy is the broker slow?\n\n'
        "## Answer\n\nbecause\n"
    )
    assert session_status.task_snippet(t) == "why is the broker slow?"
    # plain question (no tags)
    assert (
        session_status.task_snippet("## Question\n\nwhat does fib do?\n\n## Answer\n")
        == "what does fib do?"
    )
    with_file = (
        "# agent6 ask\n\n## Question\n\n"
        '<file path="a.py">\nprint("a")\n</file>\n\n'
        "what does this file do?\n\n## Answer\n\nprints a\n"
    )
    assert session_status.task_snippet(with_file) == "what does this file do?"
    with_answer_heading_in_file = (
        "# agent6 ask\n\n## Question\n\n"
        '<file path="notes.md">\n## Answer\nbody\n</file>\n\n'
        "what does this note say?\n\n## Answer\n\nbody\n"
    )
    assert session_status.task_snippet(with_answer_heading_in_file) == "what does this note say?"


def test_ask_repl_multi_turn_carries_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.harness import loop_snapshot, operator_bridge
    from agent6.sessions import layout as sessions_layout

    class _FakeWf:
        bridge = operator_bridge.OperatorBridge()

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.words: list[str] = []

        def run(self, q: str, *, operator_task: str) -> loop_snapshot.SessionResult:
            self.calls.append(q)
            self.words.append(operator_task)
            return loop_snapshot.SessionResult(
                completed=True,
                reason="silent_finish",
                summary=f"answer-{len(self.calls)}",
                turns=1,
                tool_calls=0,
            )

    class _FakeBudget:
        def is_exhausted(self) -> bool:
            return False

        def format_summary(self) -> str:
            return "cost: $0.00"

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="x", subdir="asks"
    )
    layout.session_dir.mkdir(parents=True)
    wf = _FakeWf()
    inputs = iter(["a follow-up", "/quit"])

    def _fake_input(*_a: object) -> str:
        return next(inputs)

    monkeypatch.setattr("builtins.input", _fake_input)

    result = ask.run_ask_repl(wf, _FakeBudget(), layout, first_question="first question")  # pyrefly: ignore[bad-argument-type]

    assert wf.calls[0] == "first question"  # turn 1 verbatim
    assert wf.words == ["first question", "a follow-up"]
    # turn 2 carried the prior Q&A as context
    assert "a follow-up" in wf.calls[1]
    assert "answer-1" in wf.calls[1]
    from agent6 import directive

    captured = capsys.readouterr()
    offered = captured.err.split("type a follow-up, or ")[1].split(" (Ctrl-D")[0].split()
    assert offered == [c.name for c in directive.commands_for("ask -i")]
    assert "answer-1" in captured.out and "answer-2" in captured.out
    assert result.summary == "answer-2"
    # cumulative transcript written
    assert "## Q2" in (layout.session_dir / "transcript.md").read_text(encoding="utf-8")


def test_ask_transcript_snippet_reads_interactive_transcripts(tmp_path: pathlib.Path) -> None:
    """The ask snippet skips the REPL headers `## Q1` and `## A1` too."""
    from agent6.sessions import layout as sessions_layout
    from agent6.viewmodel.session import status as session_status

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="ask-x")
    layout.ensure()
    ask.save_ask_repl_transcript(
        layout, [("why is the broker slow?", "because"), ("more?", "sure")]
    )
    text = (layout.session_dir / "transcript.md").read_text(encoding="utf-8")
    assert session_status.task_snippet(text) == "why is the broker slow?"


# `agent6 ask` runs in any directory; the context loader and prompt degrade instead of raising.


def test_load_repo_summary_outside_git(tmp_path: pathlib.Path) -> None:
    from agent6.harness.prompt import repo_context

    (tmp_path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    summary = repo_context.load_repo_summary(tmp_path)
    assert summary.is_git is False
    assert summary.branch == "" and summary.head_sha == ""
    assert summary.recent_log == "" and summary.repo_map == ""
    assert summary.file_count == 0
    assert "notes.txt" in summary.top_level and "sub/" in summary.top_level


def test_system_prompt_names_non_git_directory(tmp_path: pathlib.Path) -> None:
    from agent6 import kinds
    from agent6.config import model as config_model
    from agent6.harness.prompt import blocks as prompt_blocks

    cfg_path = tmp_path / "agent6.toml"
    cfg_path.write_text(
        "\n".join(
            (
                "[agent6]",
                "config_version = 1",
                "[providers.anthropic]",
                'backend = "anthropic"',
                'api_key_env = "ANTHROPIC_API_KEY"',
                "[models.worker]",
                'model = "anthropic/x"',
            )
        ),
        encoding="utf-8",
    )
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="",
        head_sha="",
        file_count=0,
        top_level=("notes.txt",),
        agents_md="",
        recent_log="",
        is_git=False,
    )
    prompt = prompt_blocks.build_system_prompt(
        config=config_model.load_config(cfg_path), repo=repo, mode="ask", skills=None
    )
    assert "not a git repository" in prompt
    assert "branch=" not in prompt  # no fake repo header


def test_ask_repl_prompt_uses_default_sigint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The idle ask> prompt runs under the default SIGINT handler, so one Ctrl-C exits.

    No step is in flight there; the run's escalating handler would print a pause banner and arm a
    phantom pause menu.
    """
    import signal
    from typing import Any, cast

    from agent6.harness import loop

    fired: list[object] = []

    def steer_style_handler(_signum: int, _frame: object) -> None:
        fired.append(True)  # swallows, like the escalation's stage-1 arm

    prev = signal.signal(signal.SIGINT, steer_style_handler)
    try:
        seen: list[object] = []

        def fake_input(prompt: str = "") -> str:
            seen.append(signal.getsignal(signal.SIGINT))
            raise KeyboardInterrupt  # the operator leaves the REPL

        monkeypatch.setattr("builtins.input", fake_input)
        result = ask.run_ask_repl(
            cast("loop.Harness", object()),
            cast("Any", object()),
            cast("Any", object()),
            first_question="",
        )
        assert result.reason == "ask_repl_empty"
        assert seen == [signal.default_int_handler]
        # and the surrounding run handler is back after the prompt
        assert signal.getsignal(signal.SIGINT) is steer_style_handler
    finally:
        signal.signal(signal.SIGINT, prev)


def test_ask_run_digest_survives_non_utf8_diff(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run digest survives a non-UTF-8 diff: bytes are decoded lossily."""
    rid = _make_run(tmp_path)
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9 r\xe9sum\xe9\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "latin-1 bytes")
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "latin.txt" in digest
    assert "changed by the run" in digest


def test_ask_run_digest_pruned_branch_falls_back_to_merge_stamp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a squash-merged run branch is pruned, the digest diffs the merge stamp's commit."""
    rid = _make_run(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    m = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    _git(tmp_path, "checkout", "-q", m["base_sha"])
    _git(tmp_path, "merge", "--squash", "agent6/run")
    _git(tmp_path, "commit", "-qm", "squash-merge run")
    merge_sha = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "branch", "-D", "agent6/run")
    m["merged"] = {"into": "master", "sha": merge_sha, "ts": "2026-07-24T00:00:00Z"}
    (session_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "changed by the run" in digest
    assert "run branch pruned" in digest


def test_ask_run_digest_fast_forward_merge_keeps_earlier_commits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fast-forwarded run's digest diffs base..merged, keeping every commit.

    The stamp's `tip` equals its sha there, and `sha^..sha` would keep only the last commit.
    """
    rid = _make_run(tmp_path)  # leaves one commit on agent6/run
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    m = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    (tmp_path / "second.py").write_text("y = 3  # second run commit\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "second run change")
    tip = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "-b", "main-line", m["base_sha"])
    _git(tmp_path, "merge", "-q", "--ff-only", "agent6/run")
    assert _git(tmp_path, "rev-parse", "HEAD") == tip  # a true fast-forward
    _git(tmp_path, "branch", "-D", "agent6/run")
    m["merged"] = {"into": "main-line", "sha": tip, "tip": tip, "ts": "2026-07-26T00:00:00Z"}
    (session_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "second run commit" in digest
    assert "changed by the run" in digest  # the FIRST commit is not dropped
    assert "fast-forward" in digest  # the label says what the range is


def test_ask_run_digest_does_not_call_a_present_branch_pruned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed diff with the branch present is not reported as "run branch pruned".

    A base_sha that no longer resolves fails the diff with the branch still there.
    """
    rid = _make_run(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    m = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    _git(tmp_path, "checkout", "-q", m["base_sha"])
    _git(tmp_path, "merge", "--squash", "agent6/run")
    _git(tmp_path, "commit", "-qm", "squash-merge run")
    m["merged"] = {"into": "master", "sha": _git(tmp_path, "rev-parse", "HEAD"), "ts": "2026-07"}
    m["base_sha"] = "deadbeef" * 5  # unreachable base, branch untouched
    (session_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "changed by the run" in digest  # still falls back to the merge commit
    assert "run branch pruned" not in digest  # ...without lying about why


def test_ask_run_digest_reports_unavailable_diff(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A diff the repo cannot produce is reported as unavailable, never as an empty diff."""
    rid = _make_run(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    m = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    _git(tmp_path, "checkout", "-q", m["base_sha"])
    _git(tmp_path, "branch", "-D", "agent6/run")
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "diff unavailable" in digest


def test_ask_run_digest_of_a_run_with_no_commit_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `/btw` beside a run that had not committed yet got git's unknown-revision error."""
    rid = _make_run(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / rid
    m = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    _git(tmp_path, "checkout", "-q", m["base_sha"])
    _git(tmp_path, "branch", "-D", "agent6/run")
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "make x equal 2"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    digest = _build_ask_session_digest(tmp_path, rid, latest=False)
    assert digest is not None
    assert "(no diff: the run has made no commit yet)" in digest
    assert "unknown revision" not in digest


def _session(
    tmp_path: pathlib.Path, bucket: str, sid: str, mode: str, *, run_branch: str | None
) -> None:
    d = paths.state_dir(tmp_path) / "sessions" / bucket / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": sid,
                "mode": mode,
                "user_task": f"the {mode} task",
                "base_sha": "0" * 40,
                "run_branch": run_branch,
            }
        ),
        encoding="utf-8",
    )
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )


def test_a_session_that_wrote_no_code_shows_no_diff(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan and an ask cut no branch, so their digest shows no diff."""
    _make_run(tmp_path)  # a repo with real, unrelated commits on HEAD
    _session(tmp_path, "runs", "plan-only-BBB222", "plan", run_branch=None)
    monkeypatch.chdir(tmp_path)

    digest = _build_ask_session_digest(tmp_path, "plan-only-BBB222", latest=False)

    assert digest is not None
    assert "the plan task" in digest
    assert "wrote no code" in digest
    assert "changed by the run" not in digest, "an unrelated diff was attributed to the plan"


def test_from_latest_skips_a_machine_draft(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--from-latest skips a machine draft.

    A draft is an authoring log, not a session with a task and an outcome.
    """
    rid = _make_run(tmp_path)
    # A real draft, newer than the run: a husk with no manifest is skipped by every listing anyway.
    _session(tmp_path, "machines", "draft-CCC333", "machine", run_branch=None)
    monkeypatch.chdir(tmp_path)

    digest = _build_ask_session_digest(tmp_path, "", latest=True)

    assert digest is not None and rid in digest
