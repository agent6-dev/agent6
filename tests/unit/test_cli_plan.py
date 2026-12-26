# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 plan show/edit` and `agent6 run --from` CLI smoke."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import errors, paths
from agent6.ui.cli import entry, entry_work
from agent6.viewmodel.session import status as session_status


def _seed_plan(tmp_path: pathlib.Path, session_id: str, body: str) -> pathlib.Path:
    plan_dir = paths.state_dir(tmp_path) / "sessions" / "plans" / session_id
    plan_dir.mkdir(parents=True)
    plan = plan_dir / "plan.md"
    plan.write_text(body, encoding="utf-8")
    return plan


def test_plan_show_prints_plan(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: foo\n\nbody\n")
    rc = entry.main(["plan", "show", "happy-tree-abcd"])
    assert rc == 0
    assert "# Plan: foo" in capsys.readouterr().out


def test_plan_show_resolves_prefix(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: foo\n")
    rc = entry.main(["plan", "show", "happy"])
    assert rc == 0
    assert "# Plan: foo" in capsys.readouterr().out


def test_plan_show_prefix_ignores_a_run_of_the_same_prefix(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`plan show` resolves inside plans/: a run sharing the prefix is not a second match."""
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: foo\n")
    (paths.state_dir(tmp_path) / "sessions" / "runs" / "happy-tree-zzzz").mkdir(parents=True)
    assert entry.main(["plan", "show", "happy"]) == 0
    assert "# Plan: foo" in capsys.readouterr().out


def test_plan_show_omit_id_uses_most_recent_plan(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Matches the omit-for-latest convention of the runs commands.
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "only-plan-abcd", "# Plan: the latest\n\nsteps\n")
    rc = entry.main(["plan", "show"])
    assert rc == 0
    assert "# Plan: the latest" in capsys.readouterr().out


@pytest.mark.parametrize("length", [80, 100])
def test_from_plan_title_strips_the_prefix_before_marking_a_cut(length: int) -> None:
    """The Plan prefix consumes no title space and a clipped title carries an ellipsis."""
    title = "x" * length
    plan = f"# Plan: {title}\n\n1. implement"
    task = entry_work.from_plan_task(plan, "plan-id")
    assert task.splitlines()[0] == "Execute the prepared plan: " + title
    assert entry_work.plan_title(plan) == session_status.task_snippet(title, max_chars=80)
    assert plan in task


@pytest.mark.parametrize("newline", ["", "\n"])
def test_plan_show_ends_with_one_newline(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    newline: str,
) -> None:
    """Plan output terminates its last line without adding a blank line to terminated files."""
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: foo\n\nbody" + newline)
    assert entry.main(["plan", "show", "happy-tree-abcd"]) == 0
    assert capsys.readouterr().out == "# Plan: foo\n\nbody\n"


def test_from_plan_task_leads_with_the_plan_title() -> None:
    # The run's task reads as the plan, not the 'The following plan was prepared...' boilerplate.
    from agent6 import task_text

    task = entry_work.from_plan_task("# Plan: Add a --count flag\n\n1. do it", "serene-geyser-NP20")
    assert task.startswith("Execute the prepared plan: Add a --count flag")
    assert "1. do it" in task  # the full plan is still fed to the agent
    # The recorded task is the headline alone; no session id or plan text reaches a listing.
    assert task_text.operator_task_text(task) == "Execute the prepared plan: Add a --count flag"


def test_plan_show_omit_id_with_no_plans_says_so(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No plan yet is no fault for `show`; `edit` has nothing to open."""
    monkeypatch.chdir(tmp_path)
    assert entry.main(["plan", "show"]) == 0
    assert capsys.readouterr() == ("no plans yet. Start one with `agent6 plan`.\n", "")
    assert entry.main(["plan", "edit"]) == 2
    assert capsys.readouterr() == ("", "ERROR: no plans yet (start one with `agent6 plan`).\n")


def test_plan_show_missing_run_errors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (paths.state_dir(tmp_path) / "sessions" / "plans").mkdir(parents=True)
    rc = entry.main(["plan", "show", "nonexistent"])
    assert rc == 2
    assert "ERROR" in capsys.readouterr().err


def test_plan_show_no_plan_md_names_the_next_step(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (paths.state_dir(tmp_path) / "sessions" / "plans" / "happy-tree-abcd").mkdir(parents=True)
    step = "`agent6 resume happy-tree-abcd` continues it"
    assert entry.main(["plan", "show", "happy-tree-abcd"]) == 0
    assert capsys.readouterr() == (f"no plan.md from happy-tree-abcd yet; {step}.\n", "")
    assert entry.main(["plan", "edit", "happy-tree-abcd"]) == 2
    assert capsys.readouterr() == (
        "",
        f"ERROR: happy-tree-abcd has not written its plan.md yet; {step}\n",
    )


def test_plan_requires_task_or_show(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    # Bare `plan` injects the `run` verb and reports the missing task.
    rc = entry.main(["plan"])
    assert rc == 2
    assert "ERROR" in capsys.readouterr().err


def test_plan_edit_invokes_editor(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    plan = _seed_plan(tmp_path, "happy-tree-abcd", "original\n")
    marker = tmp_path / "editor_ran"
    script = tmp_path / "fake_editor.sh"
    script.write_text(f"#!/bin/sh\necho edited >> $1\ntouch {marker}\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("EDITOR", str(script))
    rc = entry.main(["plan", "edit", "happy-tree-abcd"])
    assert rc == 0
    assert marker.exists()
    assert "edited" in plan.read_text(encoding="utf-8")


def test_plan_edit_honors_a_multi_word_editor(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan edit splits a multi-word $EDITOR ("code --wait") as the steer editor does."""
    monkeypatch.chdir(tmp_path)
    plan = _seed_plan(tmp_path, "happy-tree-efgh", "original\n")
    marker = tmp_path / "editor_ran"
    script = tmp_path / "fake_editor.sh"
    script.write_text(
        f'#!/bin/sh\n[ "$1" = --wait ] || exit 3\nshift\necho edited >> $1\ntouch {marker}\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("EDITOR", f"{script} --wait")
    rc = entry.main(["plan", "edit", "happy-tree-efgh"])
    assert rc == 0
    assert marker.exists()
    assert "edited" in plan.read_text(encoding="utf-8")


def test_run_from_a_plan_with_no_task_runs_that_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run --from <plan>` with no task runs the plan's own text, without digesting it twice."""
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: do it\n\n1. step\n")
    seen: dict[str, object] = {}

    def _fake_run(_cfg: object, task: str, **kw: object) -> int:
        seen.update(kw, task=task)
        return 0

    def _no_prompt(_args: object, rc: int, _sid: str) -> int:
        return rc

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _fake_run)
    monkeypatch.setattr(entry_work, "prompt_for_the_next_input", _no_prompt)
    assert entry.main(["run", "--from", "happy-tree-abcd"]) == 0
    assert "do it" in str(seen["context"]) and "1. step" in str(seen["context"])
    assert seen["task"] == ""
    assert seen["seed_from"] == ""


_PLAN_WITH_QUESTIONS = """# Plan: improve the cache

## Tasks
1. do it

## Open questions
> **Q:** Should we add a max-size limit or TTL eviction policy?
> **A:**
> **Q:** Keep the old API?
> **A:** yes, keep it

> **Q:** Which backend?
> **A:**
> redis, as today

## Verification approach
pytest
"""


def _run_from_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, plan_md: str
) -> dict[str, object]:
    """Run `run --from` over a seeded plan with the run itself stubbed; return what it got."""
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-abcd", plan_md)
    seen: dict[str, object] = {}

    def _fake_run(_cfg: object, task: str, **kw: object) -> int:
        seen.update(kw, task=task)
        return 0

    def _no_prompt(_args: object, rc: int, _sid: str) -> int:
        return rc

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _fake_run)
    monkeypatch.setattr(entry_work, "prompt_for_the_next_input", _no_prompt)
    assert entry.main(["run", "--from", "happy-tree-abcd"]) == 0
    return seen


def test_run_from_a_plan_with_unanswered_questions_warns_and_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run --from PLAN` ran a plan whose open questions were unanswered, with no warning.

    One line names each blank question and how to answer first; the plan still runs.
    """
    seen = _run_from_plan(tmp_path, monkeypatch, _PLAN_WITH_QUESTIONS)
    assert "improve the cache" in str(seen["context"])
    warnings = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(warnings) == 1, warnings
    assert "plan happy-tree-abcd has 1 unanswered open question:" in warnings[0]
    assert '"Should we add a max-size limit or TTL eviction policy?"' in warnings[0]
    assert "Keep the old API?" not in warnings[0] and "Which backend?" not in warnings[0]
    assert "agent6 plan edit happy-tree-abcd" in warnings[0]


def test_run_from_a_plan_with_every_question_answered_prints_no_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan whose every open question is answered runs with no warning."""
    answered = _PLAN_WITH_QUESTIONS.replace(
        "TTL eviction policy?\n> **A:**", "TTL eviction policy?\n> **A:** TTL"
    )
    _run_from_plan(tmp_path, monkeypatch, answered)
    assert "WARNING" not in capsys.readouterr().err


def test_unanswered_questions_are_the_ones_with_no_answer_text() -> None:
    """A question is unanswered when its `**A:**` line is blank, or missing, with no text below."""
    assert entry_work.unanswered_questions(_PLAN_WITH_QUESTIONS) == [
        "Should we add a max-size limit or TTL eviction policy?"
    ]
    assert entry_work.unanswered_questions(
        "## Open questions\n> **Q:** one?\n> **Q:** two?\n> **A:**\n\n## Verification\nrun it\n"
    ) == ["one?", "two?"]
    assert entry_work.unanswered_questions("# Plan: x\n\n1. step\n") == []


def test_run_from_a_run_with_no_task_names_what_it_needs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "busy-fox-abcd"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text('{"mode": "run"}', encoding="utf-8")
    assert entry.main(["run", "--from", "busy-fox-abcd"]) == 2
    assert "needs a task" in capsys.readouterr().err


def test_run_from_a_plan_missing_plan_md_names_the_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    session_id = "empty-fox-abcd"
    (paths.state_dir(tmp_path) / "sessions" / "plans" / session_id).mkdir(parents=True)

    assert entry.cli_main(["run", "--from", session_id]) == 2

    err = capsys.readouterr().err
    assert session_id in err
    assert "plan.md" in err


def test_run_from_a_plan_with_empty_plan_md_names_the_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    session_id = "blank-owl-abcd"
    _seed_plan(tmp_path, session_id, " \n\t")

    assert entry.cli_main(["run", "--from", session_id]) == 2

    err = capsys.readouterr().err
    assert session_id in err
    assert "empty plan.md" in err


def test_seeding_from_a_plan_carries_its_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a task, `--from <plan>` digests the plan session, plan.md included."""
    import json

    from agent6.ui.cli import ask

    monkeypatch.chdir(tmp_path)
    plan = _seed_plan(tmp_path, "happy-tree-abcd", "# Plan: do it\n\n1. step\n")
    (plan.parent / "manifest.json").write_text(
        json.dumps({"mode": "plan", "user_task": "plan it"}), encoding="utf-8"
    )
    seed = ask.build_session_seed(tmp_path, "happy-tree-abcd", latest=False)
    assert seed is not None and "## Plan" in seed.text and "1. step" in seed.text


def test_an_unreadable_plan_refuses_rather_than_crashing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unreadable plan file raises OperatorError; cli_main turns it into `ERROR:` and exit 2."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT6_DEBUG", raising=False)
    plan = _seed_plan(tmp_path, "quiet-fox-abcd", "# Plan: do it\n")
    plan.chmod(0o000)
    try:
        with pytest.raises(errors.OperatorError, match="could not read"):
            entry.main(["run", "--from", "quiet-fox-abcd"])
        assert entry.cli_main(["run", "--from", "quiet-fox-abcd"]) == 2
        err = capsys.readouterr().err
        assert "could not read" in err
        assert str(plan) in err
        assert "report this" not in err
        assert "full traceback" not in err
    finally:
        plan.chmod(0o600)


def test_an_unreadable_plan_refuses_in_plan_show_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`plan show` refuses an unreadable plan through the same shared reader `--from` uses."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT6_DEBUG", raising=False)
    plan = _seed_plan(tmp_path, "quiet-owl-abcd", "# Plan: do it\n")
    plan.chmod(0o000)
    try:
        assert entry.cli_main(["plan", "show", "quiet-owl-abcd"]) == 2
        err = capsys.readouterr().err
        assert "could not read" in err
        assert "report this" not in err
    finally:
        plan.chmod(0o600)


def test_plan_takes_tui_like_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """`agent6 plan --tui "<task>"` opens the TUI on the planning run as `run --tui` does."""
    seen: dict[str, object] = {}

    def _fake_run(_cfg: object, task: str, **kw: object) -> int:
        seen.update(kw, task=task)
        return 0

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _fake_run)

    def _no_prompt(_args: object, rc: int, _sid: str) -> int:
        return rc

    monkeypatch.setattr(entry_work, "prompt_for_the_next_input", _no_prompt)
    assert entry.main(["plan", "--tui", "lay out the work"]) == 0
    assert seen["task"] == "lay out the work"
    assert seen["mode"] == "plan" and seen["tui"] is True


def test_plan_edit_reports_an_editor_that_failed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Plan edit reports an editor that exited non-zero instead of returning its bare code."""
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-ijkl", "original\n")
    script = tmp_path / "failing_editor.sh"
    script.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("EDITOR", str(script))
    assert entry.main(["plan", "edit", "happy-tree-ijkl"]) == 1
    assert "exited 3" in capsys.readouterr().err


def test_plan_edit_refuses_a_malformed_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An $EDITOR shlex cannot tokenize is refused naming the setting, not crash-reported."""
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-mnop", "original\n")
    monkeypatch.setenv("EDITOR", "'oops")
    rc = entry.main(["plan", "edit", "happy-tree-mnop"])
    assert rc == 1
    assert "$EDITOR" in capsys.readouterr().err


def test_a_bare_run_names_the_plan_the_way_its_execution_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `agent6 run` names the most recent plan by its title.

    The `# Plan:` line is stripped, as the execution prompt strips it.
    """
    monkeypatch.chdir(tmp_path)
    _seed_plan(tmp_path, "happy-tree-qrst", "# Plan: Do the thing\n\n1. step\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert entry.main(["run"]) == 2
    err = capsys.readouterr().err
    assert "happy-tree-qrst (Do the thing)" in err
    assert "Plan: Do the thing" not in err


@pytest.mark.parametrize("bucket", ["asks", "runs"])
def test_plan_show_names_a_session_that_is_not_a_plan(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bucket: str,
) -> None:
    """A plan verb given an ask or a run names it as what it is, not "no session matches"."""
    monkeypatch.chdir(tmp_path)
    session_id = f"existing-{bucket}-abcd"
    session_dir = paths.state_dir(tmp_path) / "sessions" / bucket / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("{}\n", encoding="utf-8")

    assert entry.main(["plan", "show", session_id]) == 2
    err = capsys.readouterr().err
    assert f"{session_id} is a session under {bucket}/, not a plan" in err
    assert "no session matches" not in err
