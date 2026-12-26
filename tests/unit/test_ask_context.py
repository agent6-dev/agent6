# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 ask --from/--from-latest` digest + `--file` seed helpers."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import threading
from typing import Any

import pytest

from agent6 import budget, errors, kinds, paths
from agent6.sessions import ipc
from agent6.ui.cli import ask, entry, session_prompt
from tests import launch_env
from tests.unit import test_ask_followup, test_operator_images, test_run_from_session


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
                json.dumps({"type": "session.stop", "reason": "finish_session", "last_turn": 3}),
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
    assert "## Question\n\nfirst question" in transcript
    assert "## Question (continued)\n\nsecond question" in transcript


def test_the_answer_file_holds_only_answers_each_under_its_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ask saved its provider error or its stop as the answer, and said so.

    A bare resume answers the last question asked, and saved that answer under the first one.
    """
    session, failed = "kept-AAAAAA", "failed-AAAAAA"
    replies: list[launch_env.Reply] = [400, "It says alpha.", 400, "too late", "One."]

    def reply(_body: dict[str, Any]) -> launch_env.Reply:
        got = replies.pop(0)
        if got == "too late":
            assert ipc.request_live_stop(asks / session, now=True)
        return got

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        asks = test_ask_followup._prepare(tmp_path, monkeypatch, url)
        saved = asks / session / "transcript.md"
        assert entry.cli_main(["ask", "--session-id", failed, "What does notes.txt say?"]) == 1
        assert not (asks / failed / "transcript.md").exists()
        assert "answer saved" not in capsys.readouterr().err

        assert entry.cli_main(["ask", "--session-id", session, "What does notes.txt say?"]) == 0
        assert f"answer saved to {saved}" in capsys.readouterr().err
        answered = saved.read_text(encoding="utf-8")
        for question, reason, code in (
            ("How long is it?", "provider error at turn 2 (HTTP 400)", 1),
            ("How many lines?", "operator stopped the run during turn 2", 130),
        ):
            assert entry.cli_main(["resume", session, "--steer", question]) == code
            told = capsys.readouterr()
            assert told.out.startswith(reason)
            assert "answer saved" not in told.err
            assert saved.read_text(encoding="utf-8") == answered

        assert entry.cli_main(["resume", session]) == 0
        assert saved.read_text(encoding="utf-8") == (
            f"{answered}\n## Question (continued)\n\nHow many lines?\n\n## Answer\n\nOne.\n"
        )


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


class _Commands:
    """Stand in for the start and resume commands, keeping what the ask prompt asked of each."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, repo: pathlib.Path) -> None:
        self.asks = paths.state_dir(repo) / "sessions" / "asks"
        self.calls: list[tuple[str, ...]] = []
        self.starts: list[int | Exception] = []  # each start's exit code, or what it raises
        monkeypatch.chdir(repo)
        monkeypatch.setattr(session_prompt.run, "_cmd_run", self.start)
        monkeypatch.setattr(session_prompt.resume, "_cmd_resume", self.resume)

    def typed(self, monkeypatch: pytest.MonkeyPatch, *lines: str) -> None:
        """Answer the prompt with each line in turn."""
        typed = iter(lines)

        def read(*_prompt: object) -> str:
            return next(typed)

        monkeypatch.setattr("builtins.input", read)

    def start(self, _config: object, task: str, **flags: Any) -> int:
        self.calls.append(("start", task, flags["session_id"], flags["context"]))
        assert flags["mode"] == "ask" and flags["interactive"]
        outcome = self.starts.pop(0) if self.starts else 0
        if isinstance(outcome, Exception):
            raise outcome
        if outcome == 0:
            # A start that ran leaves the snapshot a resume reads.
            (self.asks / flags["session_id"]).mkdir(parents=True)
            (self.asks / flags["session_id"] / "loop_state.json").write_text("{}")
            flags["budget_settled"](self.spent(1))
        return outcome

    def resume(self, _config: object, session_id: str, **flags: Any) -> int:
        self.calls.append(("resume", flags["steer"], session_id))
        assert flags["from_next_prompt"] and flags["interactive"] and not flags["force"]
        flags["budget_settled"](self.spent(2))
        return 0

    @staticmethod
    def spent(calls: int) -> budget.BudgetTracker:
        """Return a tracker that recorded this many one-cent calls."""
        tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
        for _ in range(calls):
            tracker.record(
                route=kinds.ModelRoute("p", "m"),
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                cost_usd=0.01,
            )
        return tracker


def test_one_input_with_newlines_is_one_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first line of `/exit` or `/reset` in a longer question does not run the command."""
    commands = _Commands(monkeypatch, tmp_path)
    commands.typed(monkeypatch, "  /exit\n/stop\nExplain both.  ", "/reset\nAnd this?", "/exit")
    assert session_prompt.ask_prompt((), None, session_id="X") == 0
    assert commands.calls == [
        ("start", "/exit\n/stop\nExplain both.", "X", ""),
        ("resume", "/reset\nAnd this?", "X"),
    ]


def test_the_ask_prompt_starts_a_session_then_resumes_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each follow-up re-entered one harness with the earlier answers pasted into its task.

    The first question starts the session with the command line's id and context, a
    follow-up resumes it with the question as its steer, and `/reset` makes the next
    question a start under a new id. `/cost` prints the latest question's summary.
    """
    commands = _Commands(monkeypatch, tmp_path)
    commands.typed(
        monkeypatch, "/cost", "a follow-up", "/cost", "/reset", "/cost", "another", "/quit"
    )

    assert session_prompt.ask_prompt((), "first question", session_id="X", context="CTX") == 0

    first, follow_up, second = commands.calls
    assert first == ("start", "first question", "X", "CTX")
    assert follow_up == ("resume", "a follow-up", "X")
    assert second[:2] == ("start", "another") and second[3] == ""
    assert second[2] not in ("", "X")
    shown = capsys.readouterr().err
    takes = "/review /model /effort /preset /exit /cost /quit /reset"
    note = f"type a question, or {takes} (Ctrl-D exits)."
    assert f"{note} A follow-up also takes /pin and /undo." in shown
    after_first, after_follow_up, after_reset = shown.split("Token + cost summary:")[1:]
    assert "calls=1 $0.01" in after_first
    assert "calls=2 $0.02" in after_follow_up
    assert "[agent6] the next question starts a new session." in after_follow_up
    assert "calls=2 $0.02" in after_reset


@pytest.mark.parametrize("earlier", [False, True], ids=["refused", "refused-on-a-taken-id"])
def test_the_ask_prompt_starts_again_after_a_start_that_did_not_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, earlier: bool
) -> None:
    """A start refused on a taken `--session-id` read as started, by that session's snapshot.

    Until a start writes its own snapshot, the next question is a start with the same id
    and context.
    """
    commands = _Commands(monkeypatch, tmp_path)
    commands.starts = [2, 2]
    if earlier:
        (commands.asks / "X").mkdir(parents=True)
        (commands.asks / "X" / "loop_state.json").write_text("{}")
        (commands.asks / "X" / "manifest.json").write_text("{}")
    commands.typed(monkeypatch, "again", "/cost", "/quit")

    assert session_prompt.ask_prompt((), "first question", session_id="X", context="CTX") == 2

    assert commands.calls == [
        ("start", "first question", "X", "CTX"),
        ("start", "again", "X", "CTX"),
    ]


@pytest.mark.parametrize(
    "end", [1, errors.OperatorError("no sandbox here")], ids=["failed", "raised"]
)
def test_the_ask_prompt_leaves_an_id_to_the_start_that_died_under_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, end: int | Exception
) -> None:
    """Each later question was refused, since the dead start's record held the id.

    The next question is a start under a new id, with the same context and images: nothing ran.
    """
    commands = _Commands(monkeypatch, tmp_path)
    commands.starts = [end]
    commands.typed(monkeypatch, "again", "a follow-up", "/quit")
    image = tmp_path / "shot.png"
    sent: list[object] = []
    start = commands.start

    def recorded(config: object, task: str, **flags: Any) -> int:
        sent.append(flags["images"])
        record = commands.asks / flags["session_id"]
        try:
            return start(config, task, **flags)
        finally:
            record.mkdir(parents=True, exist_ok=True)
            (record / "manifest.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(session_prompt.run, "_cmd_run", recorded)

    session_prompt.ask_prompt((), "first", session_id="X", context="CTX", images=(image,))

    first, second, follow_up = commands.calls
    assert first == ("start", "first", "X", "CTX")
    assert second[:2] == ("start", "again") and second[3] == "CTX"
    assert second[2] not in ("", "X")
    assert follow_up == ("resume", "a follow-up", second[2])
    assert sent == [(image,), (image,)]


def test_the_ask_prompt_stays_after_a_start_the_operators_input_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A config that does not load at a start prints its reason, and the prompt stays."""
    commands = _Commands(monkeypatch, tmp_path)
    commands.starts = [errors.OperatorError("the config does not load")]
    commands.typed(monkeypatch, "/cost", "again", "/quit")

    assert session_prompt.ask_prompt((), "first question") == 0

    assert [call[:2] for call in commands.calls] == [
        ("start", "first question"),
        ("start", "again"),
    ]
    shown = capsys.readouterr().err
    assert "ERROR: the config does not load\n[agent6] no question has run yet.\n" in shown


def test_ask_transcript_snippet_reads_interactive_transcripts() -> None:
    """The ask snippet skips the `## Q1` and `## A1` headers an earlier ask REPL wrote."""
    from agent6.viewmodel.session import status as session_status

    text = (
        "# agent6 ask (interactive)\n\n## Q1\n\nwhy is the broker slow?\n\n## A1\n\nbecause\n"
        "\n## Q2\n\nmore?\n\n## A2\n\nsure\n"
    )
    assert session_status.task_snippet(text) == "why is the broker slow?"


# `agent6 ask` runs in any directory; the context loader and prompt degrade instead of raising.


def test_load_repo_summary_outside_git(tmp_path: pathlib.Path) -> None:
    from agent6.harness.prompt import repo_context

    (tmp_path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    summary = repo_context.load_repo_summary(tmp_path)
    assert summary.is_git is False
    assert summary.branch == "" and summary.head_sha == ""
    assert summary.recent_log == ""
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
    assert "\nDirectory (not a git repository; no branch or history).\n" in prompt
    assert "branch=" not in prompt  # no fake repo header


def test_ask_repl_prompt_uses_default_sigint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The idle ask> prompt runs under the default SIGINT handler, so one Ctrl-C exits.

    No step is in flight there; the run's escalating handler would print a pause banner and arm a
    phantom pause menu.
    """
    import signal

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
        assert session_prompt.ask_prompt((), None) == 0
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
