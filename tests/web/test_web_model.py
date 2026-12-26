# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Unit tests for the pure web payload builders (no HTTP)."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import installs, paths
from agent6.app import confine
from agent6.config import layer
from agent6.machine import installed
from agent6.models import cache as models_cache
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.sessions import process
from agent6.ui.web import model
from agent6.viewmodel import config_view, wire
from agent6.viewmodel.session import status as session_status
from tests import marker_rows


def _bucket(cwd: pathlib.Path, sub: str) -> pathlib.Path:
    return sessions_layout.bucket_dir(paths.state_dir(cwd), sub)


def _run(cwd: pathlib.Path, session_id: str, events: list[dict[str, object]]) -> pathlib.Path:
    d = _bucket(cwd, "runs") / session_id
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return d


def test_run_summary_captures_cost_and_status(tmp_path: pathlib.Path) -> None:
    _run(
        tmp_path,
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "the task"},
            {"type": "budget.update", "usd_total": 0.0123},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (s,) = model.hub_payload(tmp_path)["sessions"]
    assert s["mode"] == "run"
    assert s["task"] == "the task"
    assert s["status"] == "passed"
    assert s["cost_usd"] == 0.0123
    assert s["usd_partial"] is False
    assert s["status_label"] == "passed"  # the one shared human label, rendered verbatim


@pytest.mark.parametrize(
    ("reason", "label"),
    [
        ("silent_finish", "finished · no finish call"),
        ("metric_plateau", "finished · metric plateau"),
    ],
)
@pytest.mark.parametrize("verification", ["passed", None])
def test_harness_ends_keep_their_labels_in_the_hub_and_run_view(
    tmp_path: pathlib.Path, reason: str, label: str, verification: str | None
) -> None:
    """The hub and run page must not flatten a harness-declared end to passed or finished."""
    d = _run(
        tmp_path,
        reason,
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "reason": reason, "verification": verification},
        ],
    )
    (row,) = model.hub_payload(tmp_path)["sessions"]
    assert (row["status"], row["status_label"]) == ("finished", label)
    snapshot = wire.session_snapshot(d)
    assert (snapshot["status"], snapshot["status_label"]) == ("finished", label)
    done = next(item for item in model.conversation_payload(d)["items"] if item["kind"] == "done")
    assert label in "".join(text for line in done["lines"] for text, _style in line)


def test_run_summary_uses_plan_points_for_a_plan_metered_run(tmp_path: pathlib.Path) -> None:
    _run(
        tmp_path,
        "plan-metered",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "budget.update",
                "usd_total": 0.0,
                "plan_observed_points": 2.5,
                "plan_cap": 6.0,
            },
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (row,) = model.hub_payload(tmp_path)["sessions"]
    assert (row["plan_observed_points"], row["plan_cap"], row["usage"]) == (2.5, 6.0, "2.5pt")


def test_run_summary_carries_the_partial_cost_marker(tmp_path: pathlib.Path) -> None:
    # The hub row renders the same lower-bound marker as the run page.
    _run(
        tmp_path,
        "r1p",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.0123, "usd_partial": True},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (s,) = model.hub_payload(tmp_path)["sessions"]
    assert s["usd_partial"] is True


def test_driverless_prestart_hub_row_matches_the_cli_status_and_label(
    tmp_path: pathlib.Path,
) -> None:
    from agent6.viewmodel import listing

    d = _bucket(tmp_path, "runs") / "starting"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "t"}), encoding="utf-8"
    )
    process.write_worker_pid(d, os.getpid())

    cli_row = listing.summary_row(listing.summarize_session_dir(d))
    (web_row,) = model.hub_payload(tmp_path)["sessions"]
    assert (web_row["status"], web_row["status_label"]) == ("starting", "starting")
    assert (web_row["status"], web_row["status_label"]) == (
        cli_row["status"],
        cli_row["status_label"],
    )


def test_run_summary_survives_torn_utf8_tail(tmp_path: pathlib.Path) -> None:
    # A live writer can leave the last line torn mid multibyte sequence; the fold keeps whole lines.
    d = _bucket(tmp_path, "runs") / "torn"
    d.mkdir(parents=True)
    full = json.dumps({"type": "model.text_delta", "text": "café"}, ensure_ascii=False).encode()
    cut = full.rindex(b"\xc3\xa9") + 1  # keep only the first byte of the é
    head = json.dumps({"type": "session.start", "mode": "run", "user_task": "torn tail"}).encode()
    (d / "logs.jsonl").write_bytes(head + b"\n" + full[:cut])
    (s,) = model.hub_payload(tmp_path)["sessions"]
    assert s["task"] == "torn tail"


def test_an_item_carries_full_only_when_it_shows_more() -> None:
    """A task, steer or call with nothing more to show carries no `full`; a longer one does.

    Every task, steer and call carried one, so each looked expandable: a click changed nothing,
    or added `arguments: (none)` or the head's own path.
    """
    words = "script " * 900 + "LAST SCRIPT BYTE"
    calls: tuple[tuple[str, dict[str, Any], bool], ...] = (
        ("read_file", {"path": "a.py"}, False),
        ("run_command", {"argv": ["make", "test"]}, False),
        ("run_verify_command", {}, False),
        ("read_file", {"path": "a.py", "start_line": 40}, True),
        ("run_command", {"argv": ["python", "-c", words], "background": True}, True),
        ("apply_edit", {"path": "a.py", "edits": [{"new_string": words}]}, True),
    )
    for name, args, more in calls:
        for settled in (False, True):
            events: list[dict[str, object]] = [
                {"type": "tool.call", "name": name, "args_preview": args}
            ]
            if settled:
                events.append({"type": "tool.result", "name": name, "ok": True, "summary": "ok"})
            (item,) = model.conversation_items(events)
            assert item["kind"] == "tool"
            assert ("full" in item) is more, (name, args, settled)
            full = "\n".join("".join(text for text, _ in line) for line in item.get("full", []))
            assert (words in full) is (words in str(args))
    for text, more in (("Parse CSV rows", False), ("Parse CSV rows\nwith quotes", True)):
        said = [
            {"type": "session.start", "user_task": text},
            {"type": "steer.injected", "text": text},
        ]
        assert [("full" in item) for item in model.conversation_items(said)] == [more, more]


def test_an_expanded_edit_prints_its_strings_as_lines() -> None:
    """An expanded edit shows each old and new string as its own lines under its key.

    It printed the edit list's repr, its newlines escaped, in one long run.
    """
    edit = {"old_string": "if a:\n    b()", "new_string": "if a:\n    c()"}
    events: list[dict[str, object]] = [
        {
            "type": "tool.call",
            "name": "apply_edit",
            "args_preview": {"path": "a.py", "edits": [edit]},
        },
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "applied"},
    ]
    (item,) = model.conversation_items(events)
    full = ["".join(text for text, _ in line) for line in item["full"]]
    assert full[1:9] == [
        "  arguments:",
        "    path=a.py",
        "    edits:",
        "      - old_string:",
        "          if a:",
        "              b()",
        "        new_string:",
        "          if a:",
    ]
    assert not any("\\n" in line for line in full)


def test_conversation_payload_folds_the_event_log(tmp_path: pathlib.Path) -> None:
    # A multi-line result is clipped to its first line plus a note; the full text rides beside.
    dump = "3 validation errors for ApplyEditInput\npath\n  Field required"
    d = _run(
        tmp_path,
        "r2",
        [
            {"type": "session.start", "user_task": "x"},
            {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "a.py"}},
            {"type": "tool.result", "name": "apply_edit", "ok": False, "summary": dump},
        ],
    )
    payload = model.conversation_payload(d)
    assert set(payload) == {"items", "operator_inputs"}
    (headline, item) = payload["items"]
    assert headline["kind"] == "task"
    assert item["kind"] == "tool"
    flat = "".join(text for line in item["lines"] for text, _style in line)
    assert "(+2 more lines)" in flat
    assert "Field required" not in flat  # clipped in the collapsed rendering
    full = "".join(text for line in item["full"] for text, _style in line)
    assert "Field required" in full  # the expanded rendering carries it


def test_a_forks_conversation_starts_with_its_sources_turns(tmp_path: pathlib.Path) -> None:
    """An unstarted fork's page was empty, though its model holds the source's turns.

    Its counts stay its own: the source's tokens, spend and commits are not the fork's.
    """

    def worked(said: str, tokens: int, sha: str) -> list[dict[str, object]]:
        return [
            {"type": "model.call", "actor": "worker", "provider": "p", "model": "m"},
            {"type": "model.result", "actor": "worker", "text": said, "input_tokens": tokens},
            {"type": "budget.update", "usd_total": tokens / 10, "input_total": tokens},
            {"type": "checkpoint.committed", "turn": 1, "sha": sha * 40, "subject": said},
        ]

    held: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "add ten()"},
        *worked("I added ten().", 20, "a"),
        {"type": "steer.injected", "text": "and a test"},
    ]
    later: dict[str, object] = {"type": "steer.injected", "text": "taken back"}
    _run(tmp_path, "source", [*held, later])
    fork = _run(tmp_path, "fork", [])
    size = sum(len(json.dumps(row)) + 1 for row in held)
    lineage = {"forked_from_session_id": "source", "forked_from_journal_size": size}
    (fork / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "add ten()", **lineage}), encoding="utf-8"
    )

    def shown() -> tuple[list[str], list[str]]:
        payload = model.conversation_payload(fork)
        lines = [[text for text, _style in line] for i in payload["items"] for line in i["lines"]]
        return ["".join(line) for line in lines], payload["operator_inputs"]

    def counted() -> tuple[int, float, int]:
        (row,) = [r for r in model.hub_payload(tmp_path)["sessions"] if r["session_id"] == "fork"]
        snap = wire.session_snapshot(fork)
        tokens = snap["budget"]["tracker"]["input_tokens"] or 0
        return tokens, row["cost_usd"], len(snap["commits"])

    lines, inputs = shown()
    assert inputs == ["add ten()", "and a test"]
    assert "add ten()" in lines[0] and "I added ten()." in lines
    assert "and a test" in lines[-1] and not any("taken back" in line for line in lines)
    assert counted() == (0, 0.0, 0)
    assert model.commit_diff_payload(tmp_path, fork, "", cumulative=False) == (
        None,
        "no commit yet",
    )
    assert model.recent_conversation(fork)["text"] == ""
    assert wire.session_snapshot(fork)["dead_state"] == "the session has not started"

    own = [
        {"type": "session.resume", "mode": "run", "steer": "and nine()"},
        {"type": "steer.injected", "text": "and nine()"},
        *worked("I added nine().", 7, "b"),
    ]
    (fork / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in own), encoding="utf-8")
    lines, inputs = shown()
    assert inputs == ["add ten()", "and a test", "and nine()"]
    said = [line for line in lines if "I added" in line]
    assert said == ["I added ten().", "I added nine()."]
    assert counted() == (7, 0.7, 1)


def test_run_snapshot_embeds_the_compare_outcome(tmp_path: pathlib.Path) -> None:
    """A child snapshot reads its rationale and cost from the parent's record."""
    d = _run(tmp_path, "child1", [{"type": "session.start", "user_task": "x"}])
    (d / "manifest.json").write_text(
        json.dumps(
            {"placement": {"group": "fan", "rank": 1, "of": 2, "winner": True,
                         }}
        ),
        encoding="utf-8",
    )  # fmt: skip
    owner = _run(tmp_path, "fan", [])
    (owner / "manifest.json").write_text(
        json.dumps(
            {
                "comparison": {
                    "group": "fan",
                    "ranking": ["child1", "child2"],
                    "ranked_by": "judge",
                    "rationale": "cleanest diff",
                    "judge_cost_usd": 0.01,
                }
            }
        ),
        encoding="utf-8",
    )
    snap = wire.session_snapshot(d)
    assert snap["comparison"]["rationale"] == "cleanest diff"
    assert snap["comparison"]["judge_cost_usd"] == 0.01
    assert snap["placement"]["group"] == "fan"
    assert snap["placement"]["winner"] is True and snap["placement"]["rank"] == 1
    assert "rationale" not in snap["placement"]
    assert "judge_cost_usd" not in snap["placement"]
    # A run with no compare block carries no `compare` key (non-child runs).
    plain = _run(tmp_path, "plain", [{"type": "session.start", "user_task": "y"}])
    assert "placement" not in wire.session_snapshot(plain)


def test_run_snapshot_resolves_the_task_from_the_manifest(tmp_path: pathlib.Path) -> None:
    """The wire's `task` is filled from the manifest when the fold has no session.start.

    One task field; the client coalesces nothing.
    """
    d = _bucket(tmp_path, "runs") / "parked1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "queued work", "parked": {"task": "queued work"}}),
        encoding="utf-8",
    )
    snap = wire.session_snapshot(d)
    assert snap["task"] == "queued work"
    assert "fallback_task" not in snap


def test_run_snapshot_carries_the_one_line_task_the_listings_show(tmp_path: pathlib.Path) -> None:
    """The run card's title is the task line the hub rows read, not the raw first line.

    The raw first line of a resumed or TASK.md task showed a seed block's opener or a heading mark.
    """
    d = _bucket(tmp_path, "runs") / "titled1"
    d.mkdir(parents=True)
    task = '<prior-run id="agile-echo-H2EWX5">\ndigest\n</prior-run>\n\n# Fix the parser\n\nbody'
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": task}), encoding="utf-8"
    )
    snap = wire.session_snapshot(d)
    assert snap["task"] == "# Fix the parser\n\nbody"
    assert snap["task_line"] == "Fix the parser"


def test_plan_snapshot_carries_the_plan_md(tmp_path: pathlib.Path) -> None:
    """A planning run's deliverable rides the snapshot as `plan_md`; a run carries no such key."""
    d = _bucket(tmp_path, "plans") / "plan1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"mode": "plan", "user_task": "lay it out"}), encoding="utf-8"
    )
    assert "plan_md" not in wire.session_snapshot(d)
    (d / "plan.md").write_text("# Plan: lay it out\n\n1. do\n", encoding="utf-8")
    assert wire.session_snapshot(d)["plan_md"].startswith("# Plan: lay it out")
    run = _bucket(tmp_path, "runs") / "run1"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "t"}), encoding="utf-8"
    )
    (run / "plan.md").write_text("stray\n", encoding="utf-8")
    assert "plan_md" not in wire.session_snapshot(run)


def test_hub_marks_the_group_winner(tmp_path: pathlib.Path) -> None:
    d = _run(tmp_path, "child-win", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    (d / "manifest.json").write_text(
        json.dumps({"placement": {"rank": 1, "of": 2, "winner": True}}), encoding="utf-8"
    )
    (s,) = model.hub_payload(tmp_path)["sessions"]
    assert s["winner"] is True


def test_conversation_payload_carries_operator_inputs(tmp_path: pathlib.Path) -> None:
    """`operator_inputs` carries the task, then every steer, raw text in journal order.

    The composer's Ctrl+R history search reads it; the client flattens and reverses for display.
    """
    d = _run(
        tmp_path,
        "r2h",
        [
            {"type": "session.start", "mode": "run", "user_task": "polish the web"},
            {"type": "steer.injected", "chars": 14, "text": "focus on tests"},
            {"type": "steer.injected", "chars": 8, "text": "ship\nit"},
        ],
    )
    payload = model.conversation_payload(d)
    assert payload["operator_inputs"] == ["polish the web", "focus on tests", "ship\nit"]


def test_conversation_payload_empty_without_log(tmp_path: pathlib.Path) -> None:
    d = _bucket(tmp_path, "runs") / "r2b"
    d.mkdir(parents=True)
    assert model.conversation_payload(d) == {"items": [], "operator_inputs": []}


def test_machine_conversation_payload_uses_newest_state_log(tmp_path: pathlib.Path) -> None:
    md = sessions_layout.machines_root(paths.state_dir(tmp_path)) / "m2"
    (md / "states" / "0001-work").mkdir(parents=True)
    (md / "states" / "0001-work" / "logs.jsonl").write_text(
        json.dumps({"type": "steer.injected", "text": "hello"}) + "\n", encoding="utf-8"
    )
    payload = model.machine_conversation_payload(md)
    assert set(payload) == {"items"}
    (item,) = payload["items"]
    assert item["kind"] == "operator"
    assert model.machine_conversation_payload(
        sessions_layout.machines_root(paths.state_dir(tmp_path)) / "nope"
    ) == {"items": []}


TINY_MACHINE = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[states.route]
kind = "branch"
when = [{ else = true, goto = "done" }]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


def test_machine_snapshot_carries_the_dir_status_word(tmp_path: pathlib.Path) -> None:
    """The machine wire payload stamps `status`, so a client can gate Steer and the prompts on it.

    With only `ended` a client cannot tell a parked machine from a running one.
    """
    md = sessions_layout.machines_root(paths.state_dir(tmp_path)) / "m3"
    md.mkdir(parents=True)
    (md / "machine.asm.toml").write_text(TINY_MACHINE, encoding="utf-8")
    (md / "journal.jsonl").write_text("", encoding="utf-8")
    assert wire.machine_snapshot(md, repo=tmp_path)["status"] == "stopped"  # no wait, no worker
    (md / "wait.json").write_text('{"state":"route","wake_epoch":9999999999.0}\n', encoding="utf-8")
    assert wire.machine_snapshot(md, repo=tmp_path)["status"] == "waiting"  # parked


def test_the_hub_lists_an_installed_machine_by_name_and_origin(tmp_path: pathlib.Path) -> None:
    """The hub shows the rows `agent6 machine` prints, named by machine, not by file."""
    (tmp_path / "renamed.asm.toml").write_text(TINY_MACHINE)
    home = installed.root() / "other"
    staging = installed.root() / ".staging-other"
    staging.mkdir(parents=True)
    (staging / installed.FILE).write_text(TINY_MACHINE.replace('"tiny"', '"other"'))
    installs.publish_staged(
        staging, home, url="https://example.com/m.git", kind="git", source_sha="", sha256=""
    )
    rows = {row["name"]: row for row in model.hub_payload(tmp_path)["machine_files"]}
    assert rows["tiny"]["file_label"] == "renamed.asm.toml"
    assert rows["other"] == {
        "path": str(home / installed.FILE),
        "name": "other",
        "file_label": "installed: example.com/m",
        "actions": ["Run"],
    }


def test_an_unparsable_machine_file_offers_no_start(tmp_path: pathlib.Path) -> None:
    """The hub offered Run on a file that does not parse, a start that could only fail."""
    (tmp_path / "broken.asm.toml").write_text("this is not toml {{{", encoding="utf-8")
    assert model.hub_payload(tmp_path)["machine_files"] == [
        {
            "path": str(tmp_path / "broken.asm.toml"),
            "name": "-",
            "file_label": "broken.asm.toml",
            "actions": [],
        }
    ]


def test_machine_file_actions_follow_the_declared_machine(tmp_path: pathlib.Path) -> None:
    """A parked wait with no worker can restart. A live wait cannot."""
    (tmp_path / "renamed.asm.toml").write_text(TINY_MACHINE)

    def actions() -> list[str]:
        (file,) = model.hub_payload(tmp_path)["machine_files"]
        return file["actions"]

    assert actions() == ["Run"]
    instance = sessions_layout.machines_root(paths.state_dir(tmp_path)) / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY_MACHINE)
    log = instance / "journal.jsonl"
    log.write_text('{"type":"machine.begin","ts":"t","machine":"tiny","version":1}\n')
    (instance / "wait.json").write_text('{"state":"route","wake_epoch":9999999999.0}\n')
    assert actions() == ["Resume", "Restart"]
    process.write_worker_pid(instance, os.getpid())
    assert not actions()
    (instance / "worker.pid").unlink()
    with log.open("a") as out:
        out.write(
            '{"type":"machine.end","ts":"t","status":"ok","reason":"done","state":"done","transitions":1}\n'
        )
    assert actions() == ["Restart"]


def test_hub_machine_pill_keeps_the_failure_reason(tmp_path: pathlib.Path) -> None:
    """A failed machine's hub entry carries the reason label, like run and draft rows."""
    md = sessions_layout.machines_root(paths.state_dir(tmp_path)) / "m-fail"
    md.mkdir(parents=True)
    (md / "machine.asm.toml").write_text(TINY_MACHINE, encoding="utf-8")
    (md / "journal.jsonl").write_text(
        json.dumps({"type": "machine.begin", "ts": "t", "machine": "tiny", "version": 1})
        + "\n"
        + json.dumps(
            {
                "type": "machine.end",
                "ts": "t",
                "status": "failed",
                "reason": "boom",
                "state": "route",
                "transitions": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (m,) = model.hub_payload(tmp_path)["machines"]
    assert m["status"] == "failed"
    assert m["status_label"] == "failed · boom"


def test_machine_session_snapshot_empty_without_state_log(tmp_path: pathlib.Path) -> None:
    # A machine dir with no states/ subtree has no agent session to fold.
    md = sessions_layout.machines_root(paths.state_dir(tmp_path)) / "m1"
    md.mkdir(parents=True)
    assert model.machine_session_snapshot(md) == {}


def test_an_id_in_two_buckets_resolves_to_neither(tmp_path: pathlib.Path) -> None:
    """An id found in two buckets resolves to None, a 404, never to whichever bucket iterates first.

    State from before ids were one namespace can hold the same id twice.
    """
    _run(tmp_path, "twin", [{"type": "session.start"}])
    assert model.session_dir_for(tmp_path, "twin") is not None
    d = _bucket(tmp_path, "plans") / "twin"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text('{"type": "session.start"}\n', encoding="utf-8")
    assert model.session_dir_for(tmp_path, "twin") is None


def test_run_dir_for_rejects_traversal(tmp_path: pathlib.Path) -> None:
    _run(tmp_path, "good-run", [{"type": "session.start"}])
    assert model.session_dir_for(tmp_path, "good-run") is not None
    for bad in ("..", ".", "", "../good-run", "a/b", "..\\x"):
        assert model.session_dir_for(tmp_path, bad) is None


def test_machine_dir_for_rejects_traversal(tmp_path: pathlib.Path) -> None:
    (sessions_layout.machines_root(paths.state_dir(tmp_path)) / "m1").mkdir(parents=True)
    assert model.machine_dir_for(tmp_path, "m1") is not None
    for bad in ("..", "../m1", "a/b", ""):
        assert model.machine_dir_for(tmp_path, bad) is None


def test_hub_payload_shape(tmp_path: pathlib.Path) -> None:
    _run(tmp_path, "r3", [{"type": "session.start", "mode": "plan"}])
    hub = model.hub_payload(tmp_path)
    assert [r["session_id"] for r in hub["sessions"]] == ["r3"]
    assert hub["machines"] == []


def test_hub_payload_lists_machine_drafts(tmp_path: pathlib.Path) -> None:
    draft = paths.state_dir(tmp_path) / "sessions" / "machines" / "breezy-fern-AB12CD"
    draft.mkdir(parents=True)
    (draft / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "author a triage machine"})
        + "\n",
        encoding="utf-8",
    )
    hub = model.hub_payload(tmp_path)
    (s,) = hub["drafts"]
    assert s["session_id"] == "breezy-fern-AB12CD"
    assert s["task"] == "author a triage machine"


def test_hub_and_lookup_skip_husk_run_dirs(tmp_path: pathlib.Path) -> None:
    # A husk (neither manifest nor logs) is not listed and does not shadow a real ask with its id.
    (_bucket(tmp_path, "runs") / "echo-fern-AA11BB").mkdir(parents=True)
    ask = _bucket(tmp_path, "asks") / "echo-fern-AA11BB"
    ask.mkdir(parents=True)
    (ask / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "ask", "user_task": "q"}) + "\n",
        encoding="utf-8",
    )
    hub = model.hub_payload(tmp_path)
    assert [r["mode"] for r in hub["sessions"]] == ["ask"]
    assert model.session_dir_for(tmp_path, "echo-fern-AA11BB") == ask


def test_hub_skips_husk_machine_draft_dirs(tmp_path: pathlib.Path) -> None:
    """A draft with neither manifest nor log is absent like a session husk."""
    draft = _bucket(tmp_path, "machines") / "empty-draft-AAAAAA"
    draft.mkdir(parents=True)

    assert model.hub_payload(tmp_path)["drafts"] == []
    assert model.draft_dir_for(tmp_path, draft.name) is None


def test_config_payload_prints_worked_out_values_like_config_show(tmp_path: pathlib.Path) -> None:
    """The config page shows each worked-out value beside the written one, as `config show` does.

    They resolve from the worker model at runtime; `config show` prints the same.
    """
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/claude-haiku-4-5"\n',
        encoding="utf-8",
    )
    payload = model.config_payload(tmp_path, (cfg,))
    eff = layer.load_effective(tmp_path, (cfg,))
    resolved = confine.resolved_config_values(eff.config, tmp_path)
    shown = json.loads(config_view.render_show(eff, as_json=True, resolved=resolved))
    for key in (
        "compaction.drop_at_chars",
        "compaction.summarize_at_chars",
    ):
        shared = {name: value for name, value in payload[key].items() if name != "input"}
        assert shared == shown[key]
        assert payload[key]["effective"] != payload[key]["value"]
    assert payload["models.default.decompose"]["display"] == "false"
    assert shown["models.default.decompose"]["display"] == "false"
    assert isinstance(payload["compaction.drop_at_chars"]["effective"], int)


def test_config_payload_carries_round_trippable_editor_values(tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[harness]\nverify.command = ["uv", "run", "pytest"]\n[skills.state]\nalpha = "always"\n',
        encoding="utf-8",
    )

    payload = model.config_payload(tmp_path, (cfg,))

    assert payload["harness.verify.command"]["input"] == '["uv", "run", "pytest"]'
    assert payload["skills.state.alpha"]["input"] == "always"
    assert payload["skills.state.alpha"]["choices"] == ["enabled", "disabled", "always"]
    assert payload["skills.state.alpha"]["type"] == "choice"
    assert payload["skills.state.alpha"]["display"] == '"always"'
    assert "skills.state" not in payload


def test_config_payload_masks_provider_mapping_entries(tmp_path: pathlib.Path) -> None:
    """Provider entries keep their provenance without exposing values in any wire field."""
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[providers.demo]\nbackend = "openai"\n'
        'extra_headers = { token = "header-s3kr1t" }\n'
        'extra_query = { token = "query-s3kr1t" }\n'
        'extra_body = { token = "body-s3kr1t", nested = { token = "nested-s3kr1t" } }\n',
        encoding="utf-8",
    )
    payload = model.config_payload(tmp_path, (cfg,))
    assert "s3kr1t" not in json.dumps(payload)
    for field in ("extra_body", "extra_headers", "extra_query"):
        assert f"providers.demo.{field}" not in payload
        setting = payload[f"providers.demo.{field}.token"]
        assert setting["source"] == f"flag ({cfg})"
        assert setting["type"] == "str"
        assert setting["value"] == setting["effective"] == setting["input"] == "***"
        assert setting["display"] == '"***"'
    assert payload["providers.demo.extra_body.nested"]["value"] == "***"


def test_config_entry_rows_name_the_whole_entrys_highest_layer(tmp_path: pathlib.Path) -> None:
    """Removal targets the entry's layer even from a default leaf or a nested sandbox row."""
    global_config = paths.global_config_path()
    global_config.parent.mkdir(parents=True, exist_ok=True)
    global_config.write_text(
        '[providers.o]\nbackend = "openai"\n[skills.state]\nalpha = "always"\nbeta = "enabled"\n',
        encoding="utf-8",
    )
    repo_config = paths.repo_config_path(tmp_path)
    repo_config.parent.mkdir(parents=True, exist_ok=True)
    repo_config.write_text(
        '[providers.o]\nbase_url = "https://example.com/v1"\n'
        '[mcp.servers.local]\ncommand = ["server"]\n'
        '[mcp.servers.local.sandbox]\nnetwork = "none"\n'
        '[skills.state]\nalpha = "disabled"\n',
        encoding="utf-8",
    )
    payload = model.config_payload(tmp_path)
    assert payload["providers.o.http_timeout_s"]["source"] == "default"
    assert payload["providers.o.http_timeout_s"]["entry"] == {
        "table": "providers",
        "name": "o",
        "source": "repo",
    }
    assert payload["mcp.servers.local.sandbox.network"]["entry"] == {
        "table": "mcp.servers",
        "name": "local",
        "source": "repo",
    }
    assert payload["skills.state.alpha"]["source"] == "repo"
    assert payload["skills.state.alpha"]["entry"] == {
        "table": "skills.state",
        "name": "alpha",
        "source": "repo",
    }
    assert payload["skills.state.beta"]["source"] == "global"
    assert payload["skills.state.beta"]["entry"] == {
        "table": "skills.state",
        "name": "beta",
        "source": "global",
    }
    assert "entry" not in payload["sandbox.network"]


def test_config_completions_providers_and_models(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model completions are qualified routes; the payload has no provider leaf."""
    cfg_home = paths.global_config_dir()
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "config.toml").write_text(
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/kimi"\n',
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def _fake_list(
        provider: str,
        entry: object,
        api_key: object,
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> list[str]:
        assert on_error is None
        seen["provider"] = provider
        return ["kimi", "qwen3"]

    monkeypatch.setattr(models_cache, "list_models", _fake_list)
    payload = model.config_payload(tmp_path)
    assert "models.worker.provider" not in payload
    assert payload["agent6.preset"]["choices"] == ["deep_review", "no_review", "none", "review"]
    assert model.config_completions(tmp_path, "models.worker.provider") == []
    assert model.config_completions(tmp_path, "models.worker.model") == [
        "openrouter/kimi",
        "openrouter/qwen3",
    ]
    assert seen["provider"] == "openrouter"
    assert model.config_completions(tmp_path, "agent6.preset") == [
        "deep_review",
        "no_review",
        "none",
        "review",
    ]
    # an open value and a name no role can have offer no completions
    assert model.config_completions(tmp_path, "web.port") == []
    assert model.config_completions(tmp_path, "models.all.model") == []


def test_model_completions_use_the_unsaved_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model editor lists the selected provider without first writing it."""
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[providers.b]\nbackend = "openai"\nbase_url = "http://localhost:2"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    before = cfg.read_text()

    def listing(
        provider: str, *_: object, on_error: Callable[[str], None] | None = None
    ) -> list[str]:
        assert on_error is None
        return [provider + "-live"]

    monkeypatch.setattr(models_cache, "list_models", listing)
    assert model.config_completions(tmp_path, "models.worker.model", provider="b") == ["b/b-live"]
    assert model.config_completions(tmp_path, "models.planner.model", provider="b") == ["b/b-live"]
    assert model.config_completions(tmp_path, "models.worker.model", provider="unknown") == []
    assert cfg.read_text() == before


def test_a_reviewers_model_completes_the_added_roles_then_the_models(
    tmp_path: pathlib.Path,
) -> None:
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[providers.claude]\nbackend = "claude_code"\n[models.default]\nmodel = "claude/m"\n'
        '[models.small]\nmodel = "claude/tiny"\n[models.deep]\neffort = "high"\n',
        encoding="utf-8",
    )
    offered = model.config_completions(tmp_path, "review.reviewers.model")
    assert offered[:2] == ["deep", "small"]
    assert offered[2:] == model.config_completions(tmp_path, "models.reviewer.model")
    assert {"claude/m", "claude/tiny"} <= set(offered[2:])


def test_config_completions_parallel_models_pseudo_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # /parallel lists the roles, then every provider's routes, cache-only so it never blocks.
    cfg_home = paths.global_config_dir()
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "config.toml").write_text(
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/role-only-model"\n[models.small]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache = tmp_path / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "openrouter.json").write_text(
        json.dumps({"models": ["moonshotai/kimi-k2.6", "z-ai/glm-4.6"]}), encoding="utf-8"
    )
    out = model.config_completions(tmp_path, "parallel.models")
    assert out == [
        *("default", "helper", "planner", "reviewer", "small", "worker"),
        "openrouter/moonshotai/kimi-k2.6",
        "openrouter/role-only-model",
        "openrouter/z-ai/glm-4.6",
    ]


def test_parallel_models_completions_span_every_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A child names its provider, so a sibling provider's catalog is offered too.
    cfg_home = paths.global_config_dir()
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "config.toml").write_text(
        '[providers.w]\nbackend = "openai"\nbase_url = "https://w.example/v1"\n'
        '[providers.s]\nbackend = "openai"\nbase_url = "https://s.example/v1"\n'
        '[models.worker]\nmodel = "w/base-model"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache = tmp_path / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "w.json").write_text(json.dumps({"models": ["model-a"]}), encoding="utf-8")
    (cache / "s.json").write_text(json.dumps({"models": ["only-model"]}), encoding="utf-8")
    assert model.config_completions(tmp_path, "parallel.models") == [
        *("default", "helper", "planner", "reviewer", "worker"),
        "s/only-model",
        "w/base-model",
        "w/model-a",
    ]


def test_run_snapshot_labels_a_parked_submission(tmp_path: pathlib.Path) -> None:
    """A parked run reads parked on the run page, as on the hub.

    It has no events, so the event fold alone reads it as running.
    """
    d = _bucket(tmp_path, "runs") / "parked1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "session_id": "parked1",
                "parked": {"task": "do the thing", "reason": "checkout busy"},
            }
        ),
        encoding="utf-8",
    )
    assert wire.session_snapshot(d)["status_label"] == "parked · checkout busy"
    (hub_row,) = model.hub_payload(tmp_path)["sessions"]
    assert hub_row["status"] == "parked"  # the two surfaces lead with one word


def test_a_parked_runs_policy_names_the_configured_gates_origin(tmp_path: pathlib.Path) -> None:
    """A run parked before its execution shows the verify command without an unknown origin.

    A fresh manifest carries the configured command with no origin until the execution pins it.
    """
    from agent6.app import stamps
    from agent6.config import model as config_model

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="parked-two-AAAAAA"
    )
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id=layout.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config.model_validate(
            {
                "harness": {
                    "verify": {"command": ["python3", "-m", "pytest"]},
                }
            }
        ),
    )
    parked = sessions_manifest.ParkedStamp(task="t", reason="checkout busy")
    stamps.stamp_parked(layout.session_dir, parked)
    snap = wire.session_snapshot(layout.session_dir)
    assert snap["status_label"] == "parked · checkout busy"
    assert snap["policy"].endswith("· gate python3 -m pytest (configured, pending)")
    # A gateless config's run infers its gate at the start; parked, it has not yet.
    stamps.write_session_manifest(
        layout,
        session_id=layout.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),
    )
    assert wire.session_snapshot(layout.session_dir)["policy"].endswith(
        "verify gate not settled yet"
    )


def test_run_snapshot_labels_a_dead_worker_dead(tmp_path: pathlib.Path) -> None:
    """A run whose recorded worker is gone and that never logged session.stop folds to "running".

    The hub calls it dead off the same pid probe; the one-shot payload the page first paints from
    has to say so too, not only the SSE frame.
    """
    d = _run(tmp_path, "crashed1", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    (d / "worker.pid").write_text("999999 12345678", encoding="utf-8")  # dead pid
    assert wire.session_snapshot(d)["status_label"] == "dead"


def test_run_snapshot_labels_waiting_starting_created(tmp_path: pathlib.Path) -> None:
    """The run page speaks every listing word: waiting, starting, created, parked, dead.

    A run blocked on an operator answer read "running", sending the operator off to wait on the
    model while the run waited on them.
    """
    import os

    d = _run(
        tmp_path,
        "blocked1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "approval.prompt", "id": "approval-1", "prompt": "rm -rf?"},
        ],
    )
    process.write_worker_pid(d, os.getpid())
    assert wire.session_snapshot(d)["status_label"] == "waiting · needs answer"

    e = _bucket(tmp_path, "runs") / "fresh1"
    e.mkdir(parents=True)
    (e / "manifest.json").write_text(json.dumps({"session_id": "fresh1"}), encoding="utf-8")
    process.write_worker_pid(e, os.getpid())
    assert wire.session_snapshot(e)["status_label"] == "starting"
    (e / "worker.pid").unlink()
    assert wire.session_snapshot(e)["status_label"] == "created"


def test_run_snapshot_leaves_a_finished_run_alone(tmp_path: pathlib.Path) -> None:
    """The dir-derived relabels never touch a run that ended on its own terms."""
    d = _run(
        tmp_path,
        "done1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "session.stop",
                "reason": "finish_session",
                "last_turn": 1,
                "verification": "passed",
            },
        ],
    )
    (d / "worker.pid").write_text("999999 12345678", encoding="utf-8")
    assert wire.session_snapshot(d)["status_label"] == "passed"


def test_run_snapshot_marks_a_parked_run_not_live(tmp_path: pathlib.Path) -> None:
    """The page keys its composer and Stop/Compact buttons on liveness.

    The fold calls every unfinished run "running", so a parked run offered a steer composer and a
    Stop button that both dead-ended while resume, the one action that works, was unreachable.
    `live` is the dir-aware answer.
    """
    import os

    parked = _bucket(tmp_path, "runs") / "parked2"
    parked.mkdir(parents=True)
    (parked / "manifest.json").write_text(
        json.dumps({"session_id": "parked2", "parked": {"task": "do the thing"}}), encoding="utf-8"
    )
    assert wire.session_snapshot(parked)["live"] is False

    crashed = _run(
        tmp_path, "crashed2", [{"type": "session.start", "mode": "run", "user_task": "t"}]
    )
    (crashed / "worker.pid").write_text("999999999", encoding="utf-8")
    assert wire.session_snapshot(crashed)["live"] is False

    alive = _run(tmp_path, "alive2", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    process.write_worker_pid(alive, os.getpid())
    assert wire.session_snapshot(alive)["live"] is True

    done = _run(
        tmp_path,
        "done2",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "session.stop",
                "reason": "finish_session",
                "last_turn": 1,
                "verification": "passed",
            },
        ],
    )
    assert wire.session_snapshot(done)["live"] is False


def test_the_states_that_offer_resume_are_not_live(tmp_path: pathlib.Path) -> None:
    """The composer's resume-takeover poll waits for the run to come alive.

    It polled `finished === false`, which is ALREADY true for the parked and dead runs it routes
    into resume mode, so takeover was declared on the first poll and a resume that died on spawn was
    reported as success: the spawn's stderr goes to DEVNULL, so nothing else could surface it.
    `live` is what separates the two, and both these states must read false.
    """
    parked = _bucket(tmp_path, "runs") / "parked-live"
    parked.mkdir(parents=True)
    (parked / "manifest.json").write_text(
        json.dumps({"session_id": "parked-live", "parked": {"task": "t"}}), encoding="utf-8"
    )
    dead = _run(tmp_path, "dead-live", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    (dead / "worker.pid").write_text("999999 12345678", encoding="utf-8")  # dead pid

    for d in (parked, dead):
        snap = wire.session_snapshot(d)
        assert snap["finished"] is False, d.name  # why the old poll fired at once
        assert snap["live"] is False, d.name  # ...and what actually distinguishes them


def test_conversation_payload_carries_an_in_flight_call(tmp_path: pathlib.Path) -> None:
    """A call the fold reports in flight shows as running until its result replaces it."""
    call = {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sleep", "60"]}}
    d = _run(tmp_path, "r3", [{"type": "session.start", "user_task": "x"}, {**call, "call_id": 1}])
    # a live worker: the call is in flight
    process.write_worker_pid(d, os.getpid())

    def flat_items() -> list[str]:
        items = model.conversation_payload(d)["items"]
        return ["".join(t for line in it["lines"] for t, _s in line) for it in items]

    assert flat_items() == ["● x", "→ run_command  sleep 60  · running"]
    result = {"type": "tool.result", "name": "run_command", "ok": True, "summary": "exit 0"}
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({**result, "call_id": 1}) + "\n")
    (_headline, settled) = flat_items()
    assert "exit 0" in settled and "running" not in settled


def test_a_dead_workers_open_call_reads_dead_not_running(tmp_path: pathlib.Path) -> None:
    """The payload probes the worker and settles a call it left open; /restate agrees."""
    call = {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sleep", "60"]}}
    d = _run(tmp_path, "r4", [{"type": "session.start", "user_task": "x"}, {**call, "call_id": 1}])
    (d / "worker.pid").write_text("4194304", encoding="utf-8")  # past pid_max: gone
    (headline, item) = model.conversation_payload(d)["items"]
    assert headline["kind"] == "task"
    flat = "".join(t for line in item["lines"] for t, _s in line)
    assert "no result (the execution died)" in flat and "running" not in flat
    assert "no result (the execution died)" in model.restate_payload(d)["text"]


def test_the_hub_row_and_the_cli_json_row_are_one_shape(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The hub and CLI share the journal task and its display clipping."""
    from agent6.ui.cli import sessions_list

    monkeypatch.chdir(tmp_path)
    task = "a task whose full text must survive both JSON surfaces\n" + "x" * 5000
    _run(
        tmp_path,
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": task},
            {"type": "session.stop", "verification": "passed"},
        ],
    )

    (hub_row,) = model.hub_payload(tmp_path)["sessions"]
    assert sessions_list.cmd_list(as_json=True) == 0
    (cli_row,) = json.loads(capsys.readouterr().out)

    assert hub_row == cli_row


def test_the_hub_row_carries_the_one_line_task_the_cli_table_shows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card title is the task's first user-authored line, with the composed task beside it."""
    monkeypatch.chdir(tmp_path)
    task = "Fix the parser\n\nSeeded context the card must not show " + "z" * 80
    _run(tmp_path, "r2", [{"type": "session.start", "mode": "run", "user_task": task}])

    (row,) = model.hub_payload(tmp_path)["sessions"]
    assert row["task"] == task
    assert row["task_line"] == session_status.task_snippet(task) == "Fix the parser"


def test_the_draft_hub_row_keeps_the_cli_json_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import sessions_list

    monkeypatch.chdir(tmp_path)
    task = "author a machine from this complete description " + "y" * 100
    draft = _bucket(tmp_path, "machines") / "draft-AAAAAAAA"
    draft.mkdir(parents=True)
    (draft / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "machine", "user_task": task}) + "\n",
        encoding="utf-8",
    )

    (hub_row,) = model.hub_payload(tmp_path)["drafts"]
    assert sessions_list.cmd_list(as_json=True) == 0
    (cli_row,) = json.loads(capsys.readouterr().out)

    assert hub_row == cli_row


def test_a_waiting_machine_is_not_labelled_failed(tmp_path: pathlib.Path) -> None:
    """A live machine blocked on a prompt reads as waiting, not as failed.

    `reason` is set for a blocked machine as well as a failed end.
    """
    from agent6.viewmodel.machine import state as machine_state

    row = model._machine_row(
        machine_state.MachineSummary(
            name="inst",
            machine="m",
            status="waiting",
            reason="on an answer in 0001-work",
            current="work",
            mtime=0.0,
        )
    )

    assert row["status_label"] == "waiting · on an answer in 0001-work"
    assert row["status_level"] == "warn"


def test_the_web_machine_header_does_not_hide_a_zero_cost(tmp_path: pathlib.Path) -> None:
    """The web header appends the cost while it is zero, as `machine status` and the watch do."""
    from agent6.machine import journal
    from agent6.ui.web import page

    (tmp_path / "machine.asm.toml").write_text(
        """machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [{ if = "n == 0", goto = "done" }, { else = true, goto = "done" }]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
""",
        encoding="utf-8",
    )
    j = journal.MachineJournal(tmp_path)
    j.ensure_dirs()
    j.begin(machine="tiny", version=1)
    j.append(
        journal.StepEvent(
            ts="t",
            seq=0,
            state="route",
            label="n == 0",
            goto="done",
            fact=journal.BranchFact(clause_index=0),
        )
    )
    snap = wire.machine_snapshot(tmp_path, repo=tmp_path)
    assert snap["spend"]["cost_usd"] == 0.0
    assert "usd" not in snap["spend"]

    start = page.CLIENT_JS.index("const sp = m.spend || {};")
    line = page.CLIENT_JS[
        start : page.CLIENT_JS.index("\n", page.CLIENT_JS.index("const cost", start))
    ]
    assert "sp.usd ||" not in line, f"a clean $0 is falsy and drops the figure: {line!r}"


def test_hub_folds_a_groups_children_under_its_row(tmp_path: pathlib.Path) -> None:
    """The hub's session rows nest a group's children under it, as `sessions list --json` prints."""
    start: dict[str, object] = {"type": "session.start", "mode": "run", "user_task": "t"}
    end: dict[str, object] = {"type": "session.stop", "verification": "passed"}
    fan = _run(tmp_path, "fan", [start, end])
    (fan / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    child = _run(tmp_path, "fan-l1", [start, end])
    (child / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "models": {
                    "driver": {"provider": "openrouter", "model": "moonshotai/kimi-k2.6"},
                    "driver_role": "small",
                },
                "parallel": {"group": "fan", "number": 1, "parent": "fan"},
            }
        ),
        encoding="utf-8",
    )
    (row,) = model.hub_payload(tmp_path)["sessions"]
    assert row["session_id"] == "fan"
    assert [ln["session_id"] for ln in row["children"]] == ["fan-l1"]
    assert row["children"][0]["model"] == "openrouter/moonshotai/kimi-k2.6"
    assert row["children"][0]["role"] == "small"


def test_hub_continuation_keeps_original_task(tmp_path: pathlib.Path) -> None:
    """The hub JSON labels two executions with the original task and latest steer."""
    d = _run(
        tmp_path,
        "continued-run",
        [
            {"type": "session.start", "mode": "run", "user_task": "original task"},
            {"type": "session.stop", "verification": "passed"},
            {"type": "session.resume", "steer": "do more"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "run", "user_task": "do more"})
    )
    (row,) = model.hub_payload(tmp_path)["sessions"]
    assert row["task"] == "original task"
    assert row["task_line"] == "original task\ncontinued: do more"


@pytest.mark.parametrize(("row", "line"), marker_rows.ROWS, ids=marker_rows.IDS)
def test_the_conversation_of_the_server_holds_each_line_whole(
    tmp_path: pathlib.Path, row: dict[str, Any], line: str
) -> None:
    """The rows were pinned through the shared fold alone, not as the web sends them."""
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    (tmp_path / "logs.jsonl").write_text(f"{json.dumps(start)}\n{json.dumps(row)}\n")
    items = model.conversation_payload(tmp_path)["items"]
    ((shown,),) = [item["lines"] for item in items if item["kind"] == "marker"]
    assert "".join(text for text, _style in shown) == f"── {line} ──"
