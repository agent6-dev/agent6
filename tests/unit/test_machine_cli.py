# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""CLI tests for Phase 4 machine ergonomics: status, poke, run --exit-on-wait."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable

import pytest

from agent6 import errors, paths
from agent6.app.machine import agent
from agent6.machine import installed
from agent6.machine import journal as machine_journal
from agent6.sandbox import detect, jail
from agent6.sessions import ipc_approvals, lock, process
from agent6.ui import notify
from agent6.ui.cli import entry
from tests import provider_endpoint


def _git_init(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)


WAITER_DELAYED = """
machine = "waiter-delayed"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
secs = { type = "int", value = 3600 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""


def _write_machine(tmp_path: pathlib.Path) -> pathlib.Path:
    f = tmp_path / "waiter.asm.toml"
    f.write_text(WAITER_DELAYED, encoding="utf-8")
    return f


def test_run_exit_on_wait_yields_waiting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    code = entry.main(["machine", "run", str(f), "--exit-on-wait"])
    assert code == 0
    out = capsys.readouterr().out
    assert "WAITING" in out
    # The wait was armed and persisted.
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    pending = machine_journal.MachineJournal(root).read_pending_wait()
    assert pending is not None
    assert pending.state == "poll"


def test_a_foreground_wait_says_where_it_parked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A foreground wait says so on the terminal, so a parked `machine run` never looks hung."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "waiter.asm.toml"
    ticks_at_once = WAITER_DELAYED.replace(
        'secs = { type = "int", value = 3600 }', 'secs = { type = "int", value = 1 }'
    )
    f.write_text(ticks_at_once, encoding="utf-8")

    assert entry.main(["machine", "run", str(f)]) == 0

    captured = capsys.readouterr()
    assert "waiting in 'poll': wakes at " in captured.err
    assert "agent6 machine poke waiter-delayed" in captured.err
    assert "OK: waiter-delayed ended in 'done'" in captured.out


def test_a_polling_run_prints_the_poke_hint_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Polling prints each wake time but the same poke command only once per invocation."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "poller.asm.toml"
    f.write_text(
        'machine = "poller"\nversion = 1\ninitial = "poll"\n'
        "[budget]\nmax_transitions = 2\n"
        '[states.poll]\nkind = "wait"\ndelay_s = "1"\n'
        'on = { tick = "poll", signal = "done" }\n'
        '[states.done]\nkind = "terminal"\nstatus = "ok"\nreason = "poked"\n',
        encoding="utf-8",
    )
    assert entry.main(["machine", "run", str(f)]) == 1
    captured = capsys.readouterr()
    assert captured.err.count("wakes at") == 2
    assert captured.err.count("agent6 machine poke poller") == 1


def test_the_waiting_line_names_its_state_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The WAITING ending does not repeat its state inside the engine's reason."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    out = capsys.readouterr().out
    assert "WAITING: waiter-delayed paused in 'poll'" in out
    assert out.count("'poll'") == 1
    assert "until " in out


def test_run_prints_a_notify_on_the_foreground_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The foreground run is its own watcher, so a notify must land on the terminal too.
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "waiter.asm.toml"
    f.write_text(
        WAITER_DELAYED.replace(
            'kind = "wait"',
            'kind = "wait"\nnotify = { message = "parked, awaiting a poke", level = "warn" }',
        ),
        encoding="utf-8",
    )
    code = entry.main(["machine", "run", str(f), "--exit-on-wait"])
    assert code == 0
    err = capsys.readouterr().err
    assert "[agent6] notify [warn] 'poll': parked, awaiting a poke" in err


def test_status_reports_waiting_state_and_spend(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output
    # `--exit-on-wait` exits the process; in-process the pid is this pytest, so clear it.
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    process.clear_worker_pid(root)
    code = entry.main(["machine", "status", "waiter-delayed"])
    assert code == 0
    out = capsys.readouterr().out
    assert "waiter-delayed" in out
    # A parked instance reads "waiting", not the engine's raw "incomplete".
    assert "status: waiting" in out
    assert "spend: $0 (in=0 tok, out=0 tok)" in out


def test_status_of_a_parked_instance_with_no_worker_names_the_resume_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no worker alive, status names `machine run` and never says a poke wakes it now."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert not process.worker_is_alive(root)

    assert entry.main(["machine", "status", "waiter-delayed"]) == 0

    out = capsys.readouterr().out
    assert "wakes it now" not in out
    assert "parked in 'poll' with no worker running (due at " in out
    assert "resume with `agent6 machine run waiter-delayed`" in out
    assert "a poke wakes it on that run: agent6 machine poke waiter-delayed" in out
    # The command as printed resumes the instance: `machine run` takes the name.
    assert entry.main(["machine", "run", "waiter-delayed", "--exit-on-wait"]) == 0
    assert "WAITING: waiter-delayed paused in 'poll'" in capsys.readouterr().out


def test_status_after_an_operator_stop_names_the_resume_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run stopped inside its wait leaves no worker: status says so, with the resume command."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"

    def stop_once_parked() -> None:
        deadline = time.monotonic() + 30
        while (
            not machine_journal.MachineJournal(root).wait_path.is_file()
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        machine_journal.write_stop_request(root)

    stopper = threading.Thread(target=stop_once_parked)
    stopper.start()
    try:
        assert entry.main(["machine", "run", str(f)]) == 0
    finally:
        stopper.join()
    stopped = capsys.readouterr().out
    assert "STOPPED: waiter-delayed parked in 'poll'" in stopped
    assert "resume with `agent6 machine run waiter-delayed`." in stopped

    assert entry.main(["machine", "status", "waiter-delayed"]) == 0

    out = capsys.readouterr().out
    assert "wakes it now" not in out
    assert "parked in 'poll' with no worker running (due at " in out
    assert "resume with `agent6 machine run waiter-delayed`" in out


def test_attach_to_a_parked_instance_with_no_worker_names_the_resume_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no worker alive, the watch's exit line names `machine run`, not a poke that resumes."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output

    assert entry.main(["attach", "waiter-delayed"]) == 0

    out = capsys.readouterr().out
    assert "poke to resume" not in out
    assert (
        "WAITING in 'poll' with no worker running: resume with"
        " `agent6 machine run waiter-delayed`" in out
    )


def test_status_hints_poke_for_a_live_foreground_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A foreground `machine run` persists its wait record before sleeping; the poke line shows."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert machine_journal.MachineJournal(root).read_pending_wait() is not None
    # The run cleared its own pid on exit; re-stamp a live worker (this pytest).
    process.write_worker_pid(root, os.getpid())
    code = entry.main(["machine", "status", "waiter-delayed"])
    assert code == 0
    out = capsys.readouterr().out
    assert "status: waiting" in out
    assert "waiting in 'poll': wakes at " in out
    assert "a poke wakes it now: agent6 machine poke waiter-delayed" in out


def test_status_names_a_poke_only_for_an_armed_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The poke line comes from the wait record, never from the fold's guess."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    machine_journal.MachineJournal(root).clear_pending_wait()
    process.write_worker_pid(root, os.getpid())

    assert entry.main(["machine", "status", "waiter-delayed"]) == 0

    out = capsys.readouterr().out
    assert "machine poke" not in out
    assert "waiting in" not in out


def test_status_prints_the_blackboard_and_a_poke_as_json(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status printed Python repr (`True`, `None`, single quotes) where reasons print JSON."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "waiter.asm.toml"
    extra = (
        'secs = { type = "int", value = 3600 }\n'
        'loud = { type = "bool", value = true }\n'
        'who = { type = "str", value = "ops" }\n'
        'tags = { type = "list[str]", value = ["a"] }\n'
    )
    # A branch first, so a snapshot holds the blackboard by the time the wait parks.
    start = 'initial = "start"\n'
    branch = '[states.start]\nkind = "branch"\nwhen = [ { else = true, goto = "poll" } ]\n\n'
    body = WAITER_DELAYED.replace('secs = { type = "int", value = 3600 }\n', extra)
    body = body.replace('initial = "poll"\n', start)
    body = body.replace("[states.poll]", branch + "[states.poll]")
    f.write_text(body, "utf-8")
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    process.clear_worker_pid(root)
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", '{"k": null}']) == 0
    capsys.readouterr()
    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    out = capsys.readouterr().out
    for line in ("loud = true", 'who = "ops"', 'tags = ["a"]', 'poke pending: {"k": null}'):
        assert line in out, out


def test_status_shows_a_pending_poke_until_it_is_acked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A poke the machine has not acted on shows its payload until the wake's step is acked."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    process.clear_worker_pid(root)
    assert entry.main(["machine", "poke", "waiter-delayed", "--message", "go"]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    assert 'poke pending: "go"' in capsys.readouterr().out
    journal = machine_journal.MachineJournal(root)
    assert journal.take_signal() == (True, "go")  # claimed, the step not yet durable
    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    assert 'poke pending: "go"' in capsys.readouterr().out
    journal.ack_signal()
    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    assert "poke pending" not in capsys.readouterr().out


def test_status_of_an_alive_but_parked_instance_reads_waiting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """machine_word_for_dir checks `parked` before `alive`: alive-but-parked reads "waiting"."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    # a LIVE worker alongside the persisted wait
    process.write_worker_pid(root, os.getpid())

    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    out = capsys.readouterr().out
    assert "status: waiting" in out  # parked wins over alive
    assert "status: running" not in out


def test_status_tolerates_a_corrupt_pending_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt wait.json does not abort the readout: status reads parked and notes the file."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()  # drop run output
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    process.clear_worker_pid(root)
    machine_journal.MachineJournal(root).wait_path.write_text("{ not valid json", encoding="utf-8")

    code = entry.main(["machine", "status", "waiter-delayed"])
    assert code == 0  # not aborted
    out = capsys.readouterr().out
    assert "pending wait: unreadable" in out  # truthful, not silently swallowed
    assert "state:" in out  # the rest of the readout still prints


CRASHER = """
machine = "crasher"
version = 1
initial = "one"

[budget]
max_transitions = 100

[states.one]
kind = "tool"
command = ["true"]
timeout_s = 60
on = { ok = "two", nonzero = "bad", timeout = "bad" }

[states.two]
kind = "tool"
command = ["true"]
timeout_s = 60
on = { ok = "done", nonzero = "bad", timeout = "bad" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"

[states.bad]
kind = "terminal"
status = "failed"
reason = "bad"
"""


def _crasher_in_its_second_state(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write a `crasher` instance that made one transition and has no end; return its dir."""
    root = paths.state_dir(tmp_path) / "machines" / "crasher"
    root.mkdir(parents=True)
    (root / "machine.asm.toml").write_text(CRASHER, encoding="utf-8")
    journal = machine_journal.MachineJournal(root)
    journal.ensure_dirs()
    journal.begin(machine="crasher", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="one",
            label="ok",
            goto="two",
            fact=machine_journal.ToolFact(exit_code=0, stdout="", timed_out=False),
        )
    )
    return root


def test_status_reports_stopped_for_a_worker_that_left_cleanly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A worker removes its worker.pid on the way out: no file, no wait and no end is "stopped".
    monkeypatch.chdir(tmp_path)
    _crasher_in_its_second_state(tmp_path)
    assert entry.main(["machine", "status", "crasher"]) == 0
    assert "  status: stopped\n" in capsys.readouterr().out


def test_status_and_list_report_dead_for_a_worker_that_died(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A killed worker's machine read `stopped`, the word for one stopped on purpose."""
    monkeypatch.chdir(tmp_path)
    root = _crasher_in_its_second_state(tmp_path)
    worker = subprocess.Popen(["sleep", "60"])
    process.write_worker_pid(root, worker.pid)
    worker.kill()
    worker.wait()
    assert entry.main(["machine", "status", "crasher"]) == 0
    assert "  status: dead\n" in capsys.readouterr().out
    assert entry.main(["machine", "list"]) == 0
    _heading, row = capsys.readouterr().out.splitlines()
    assert row.split()[2:5] == ["dead", "two", "crasher"]


def test_status_missing_instance_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    code = entry.main(["machine", "status", "nope"])
    assert code == 2
    assert "no machine instance" in capsys.readouterr().err


@pytest.mark.parametrize("verb", ["status", "replay", "poke", "stop"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_missing_instance_names_available_instances_and_the_run_command(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
    existing: bool,
) -> None:
    """A missing id names this repo and the list/start commands, never its internal state path."""
    monkeypatch.chdir(tmp_path)
    if existing:
        f = _write_machine(tmp_path)
        assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
        capsys.readouterr()
    assert entry.main(["machine", verb, "nosuch"]) == 2
    err = capsys.readouterr().err
    assert "no machine instance 'nosuch'" in err
    assert str(tmp_path) in err
    assert str(paths.state_dir(tmp_path)) not in err
    if existing:
        assert "Existing instances: 'waiter-delayed'" in err
    else:
        assert "No instances exist yet" in err
    assert "`agent6 machine` lists them" in err
    assert "`agent6 machine run <file>` starts one" in err


def test_uncommitted_refusal_logs_a_git_error_instead_of_silently_failing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The dirty-file gate fails open on a GitError but never silently.
    from agent6.app.machine import run as machine_run
    from agent6.vcs.git import status_read

    _git_init(tmp_path)
    f = tmp_path / "m.asm.toml"
    f.write_text('machine="m"\nversion=1\ninitial="s"\n[states.s]\nkind="terminal"\n')

    def _boom(*_a: object, **_k: object) -> bool:
        raise errors.GitError("git index is corrupt")

    monkeypatch.setattr(status_read, "paths_dirty", _boom)
    assert machine_run.uncommitted_refusal(f, tmp_path) is None  # fail-open preserved
    err = capsys.readouterr().err
    assert "could not check" in err and "git index is corrupt" in err


def test_status_asm_file_path_hints_the_instance_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # `machine run` takes a file; the other verbs take the instance id and suggest it for a file.
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)  # machine = "waiter-delayed"
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    process.clear_worker_pid(paths.state_dir(tmp_path) / "machines" / "waiter-delayed")
    code = entry.main(["machine", "status", "waiter.asm.toml"])
    assert code == 2
    err = capsys.readouterr().err
    assert "no machine instance" in err
    assert "waiter-delayed" in err  # the did-you-mean names the real instance id


def test_status_on_an_invalid_machine_file_names_it_as_a_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unparsable .asm.toml where an id belongs is still a file, and the hint says so."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bad.asm.toml").write_text('machine = "bad"\n', encoding="utf-8")
    assert entry.main(["machine", "status", "bad.asm.toml"]) == 2
    err = capsys.readouterr().err
    assert "no machine instance" in err
    assert "machine file" in err, err
    assert "agent6 machine check bad.asm.toml" in err, err  # `machine run` would refuse it too


# A no-I/O machine that reaches a terminal at once, so `attach` takes the finished path.
TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


def test_watch_finished_instance_shows_overview_and_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()  # drop run output
    # A finished instance has a MachineEnd, so `attach` prints the overview and returns.
    code = entry.main(["attach", "tiny"])
    assert code == 0
    out = capsys.readouterr().out
    assert "machine: tiny" in out
    assert "▸ done" in out  # current state marked (machine_state_mark)
    assert "· route" in out  # a visited state marked
    assert "OK: ended in 'done'" in out


def _stalled_instance(tmp_path: pathlib.Path, *, parked: bool) -> None:
    """Return an instance whose journal has begun but not ended, with a dead worker pid.

    An armed pending wait when *parked*.
    """
    from agent6.machine import journal as machine_journal

    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    inst.mkdir(parents=True)
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "journal.jsonl").write_text(
        '{"type":"machine.begin","ts":"2026-07-12T00:00:00+00:00","machine":"tiny","version":1}\n',
        encoding="utf-8",
    )
    (inst / "worker.pid").write_text("999999", encoding="utf-8")
    if parked:
        machine_journal.MachineJournal(inst).write_pending_wait(
            machine_journal.PendingWait(state="route", wake_epoch=None)
        )


def _watch_in_thread(timeout_s: float) -> tuple[list[int], bool]:
    import threading

    result: list[int] = []
    t = threading.Thread(target=lambda: result.append(entry.main(["attach", "tiny"])), daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    return result, t.is_alive()


def test_watch_exits_on_a_parked_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The watch exits on a parked (--exit-on-wait) machine, as its docstring promises."""
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=True)
    result, still_running = _watch_in_thread(5.0)
    assert not still_running, "watch loop failed to terminate on a parked machine"
    assert result == [0]
    out = capsys.readouterr().out
    assert "WAITING" in out and "machine poke tiny" in out


def test_watch_follows_a_live_machine_in_a_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live worker blocked in a foreground wait is followed; attach exits once it is gone."""
    import threading

    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=True)
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    process.write_worker_pid(inst, os.getpid())
    result: list[int] = []
    t = threading.Thread(target=lambda: result.append(entry.main(["attach", "tiny"])), daemon=True)
    t.start()
    t.join(timeout=2.0)
    assert t.is_alive(), f"attach left a live machine: exit {result}"
    # the worker goes: the parked instance has nothing to follow
    process.clear_worker_pid(inst)
    t.join(timeout=5.0)
    assert result == [0]
    assert "WAITING" in capsys.readouterr().out


def test_attach_names_the_poke_command_once_and_only_in_a_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every watch began with the poke command, also of a machine that never waits."""
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=False)
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    process.write_worker_pid(inst, os.getpid())
    journal = machine_journal.MachineJournal(inst)
    wait = machine_journal.PendingWait(state="route", wake_epoch=None)
    hint = "poke a waiting machine from another shell: agent6 machine poke tiny [--message TEXT]"
    polls: list[int] = []

    def poll(_seconds: float) -> None:
        polls.append(capsys.readouterr().err.count(hint))
        if len(polls) in (2, 5):
            journal.write_pending_wait(wait)
        elif len(polls) == 4:
            journal.clear_pending_wait()
        elif len(polls) == 7:
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", poll)
    assert entry.main(["attach", "tiny"]) == 0
    assert polls == [0, 0, 1, 0, 0, 0, 0]


def test_attach_shows_each_agent_state_as_a_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It printed one line per journal event, and dropped what a state said last.

    A state's last words come before the transition they led to. A prompt is named with the
    command that answers it; `agent6 answer` takes no machine. A state's end sends no notice.
    """
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=False)
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    process.write_worker_pid(inst, os.getpid())
    first, second = inst / "states" / "0000-route", inst / "states" / "0001-work"
    notices: list[str] = []

    def noticed(title: str, _body: str) -> None:
        notices.append(title)

    monkeypatch.setattr(notify, "desktop_notify", noticed)

    def log(state: pathlib.Path, *events: dict[str, object]) -> None:
        state.mkdir(parents=True, exist_ok=True)
        with (state / "logs.jsonl").open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"ts": time.time(), **e}) + "\n" for e in events)

    def one_ends_and_the_next_asks() -> None:
        log(
            first,
            {"type": "model.result", "text": "Both routes hold."},
            {"type": "session.stop", "reason": "finish_session"},
        )
        fact = machine_journal.ToolFact(exit_code=0, stdout="", timed_out=False)
        machine_journal.MachineJournal(inst).append(
            machine_journal.StepEvent(
                ts="t", seq=0, state="route", label="ok", goto="work", fact=fact
            )
        )
        process.write_worker_pid(second, os.getpid())
        answers = ["yes", "no"]
        asked = {"id": "approval-1", "prompt": "Allow run_command: make", "answers": answers}
        log(
            second,
            {"type": "session.start", "mode": "run", "user_task": "Build it."},
            {"type": "approval.prompt", **asked},
        )

    def the_answer_and_a_queued_question() -> None:
        questions = [{"question": "Keep the cache?"}]
        log(
            second,
            {"type": "approval.answer", "id": "approval-1", "approved": True, "source": "stdin"},
            {"type": "question.prompt", "id": "question-1", "questions": questions, "wait": False},
        )

    def next_poll(_delay: float) -> None:
        next(polls)()

    call = {"name": "read_file", "call_id": 1}
    answered = {"id": "approval-0", "ts": 1.0}
    log(
        first,
        {"type": "session.start", "mode": "run", "user_task": "Check the routes."},
        {"type": "approval.prompt", **answered, "prompt": "Allow x", "answers": ["no"]},
        {"type": "approval.answer", **answered, "approved": False, "source": "stdin"},
        {"type": "tool.call", **call, "args": {"path": "routes.py"}},
        {"type": "tool.result", **call, "ok": True, "summary": "read"},
    )
    process.write_worker_pid(first, os.getpid())
    polls = iter(
        [
            one_ends_and_the_next_asks,
            the_answer_and_a_queued_question,
            lambda: process.clear_worker_pid(inst),
        ]
    )
    monkeypatch.setattr(time, "sleep", next_poll)

    assert entry.main(["attach", "tiny"]) == 1
    shown = capsys.readouterr()
    assert "session.start" not in shown.out and "tool.call" not in shown.out
    assert "Allow x" not in shown.out, "an answered prompt waits for nobody"
    said = (
        "Check the routes.",
        "read_file",
        "Both routes hold.",
        "[0] route",
        "Build it.",
        "machine tiny · state work approval-1 (approval): Allow run_command: make\n"
        "  options: yes (allow), no (deny)\n"
        "  answer with: agent6 attach --tui tiny\n",
        "machine tiny · state work question-1 (queued): 1 question\n"
        "  1. Keep the cache?\n"
        "  answer with: agent6 attach --tui tiny\n",
    )
    places = [shown.out.find(text) for text in said]
    assert -1 not in places and places == sorted(places), shown.out
    assert [n for n in shown.err.splitlines() if "agent state" in n] == [
        "  -- agent state: 0000-route --",
        "  -- agent state: 0001-work --",
    ]
    assert notices == ["agent6: tiny · work needs you"]


@pytest.mark.parametrize("tty", [False, True])
def test_watch_rings_only_on_a_terminal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tty: bool,
) -> None:
    """Only a terminal gets the bell before a new machine notice."""
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=True)
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    process.write_worker_pid(inst, os.getpid())

    def notify_and_park(_delay: float) -> None:
        machine_journal.MachineJournal(inst).append(
            machine_journal.MachineNotify(
                ts="t", state="route", level="warn", message="Choose\x07."
            )
        )
        process.clear_worker_pid(inst)

    monkeypatch.setattr(time, "sleep", notify_and_park)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    assert entry.main(["attach", "tiny"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert ("\a" if tty else "") + r"  [warn] route: Choose\x07." in lines


def test_watch_exits_on_a_crashed_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A crashed worker reads crashed in watch, never "watching..." forever.

    The line was the one of a machine stopped on purpose.
    """
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=False)
    result, still_running = _watch_in_thread(5.0)
    assert not still_running, "watch loop failed to terminate on a crashed machine"
    assert result == [1]
    assert capsys.readouterr().err == (
        "\nDEAD in 'route': worker exited without finishing (crashed or killed);"
        " resume with `agent6 machine run tiny`\n"
    )


def test_watch_exits_on_a_stopped_machine_without_a_pid_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worker that cleared its pid while unwinding has no possible writer."""
    monkeypatch.chdir(tmp_path)
    _stalled_instance(tmp_path, parked=False)
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    (root / "worker.pid").unlink()

    result, still_running = _watch_in_thread(5.0)

    assert not still_running, "watch followed a stopped machine with no worker"
    assert result == [1]
    # An operator's `machine stop` leaves the same dir as an error that unwound: no cause is named.
    assert capsys.readouterr().err == (
        "\nSTOPPED in 'route': no worker is running and the machine has not ended;"
        " resume with `agent6 machine run tiny`\n"
    )


def test_replay_pluralizes_the_transition_count(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine replay` counts "1 transition" (singular), matching `machine run`."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "replay", "tiny"]) == 0
    out = capsys.readouterr().out
    assert "after 1 transition (" in out and "1 transitions" not in out


def test_run_refuses_uncommitted_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # `machine run` only accepts a committed machine; an untracked file is refused first.
    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    code = entry.main(["machine", "run", str(f)])
    assert code == 2  # a refusal, like every REFUSING
    err = capsys.readouterr().err
    assert "uncommitted" in err and "committed machine" in err
    # Refused before touching the state dir: no instance journal was created.
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    assert not (root / "journal.jsonl").exists()


def test_uncommitted_refusal_tracks_git_state(tmp_path: pathlib.Path) -> None:
    from agent6.app.machine import run as machine_run

    # Outside a git repo the gate never fires (nothing to commit against).
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert machine_run.uncommitted_refusal(f, tmp_path) is None
    _git_init(tmp_path)
    assert machine_run.uncommitted_refusal(f, tmp_path) is not None  # untracked
    subprocess.run(["git", "-C", str(tmp_path), "add", "tiny.asm.toml"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)
    assert machine_run.uncommitted_refusal(f, tmp_path) is None  # committed clean
    f.write_text(TINY + "\n", encoding="utf-8")
    assert machine_run.uncommitted_refusal(f, tmp_path) is not None  # modified again


@pytest.mark.parametrize("dirty_piece", ["machine", "scripts"])
def test_run_checks_the_whole_repository_from_a_subdirectory(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dirty_piece: str,
) -> None:
    """A dirty sibling bundle refuses from a subdirectory just as it does from the root."""
    _git_init(tmp_path)
    bundle = tmp_path / "machines"
    scripts = bundle / "scripts"
    scripts.mkdir(parents=True)
    machine = bundle / "tiny.asm.toml"
    machine.write_text(TINY, encoding="utf-8")
    helper = scripts / "helper.py"
    helper.write_text("# helper\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "machines"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "bundle"], check=True)
    changed = machine if dirty_piece == "machine" else helper
    changed.write_text(changed.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    assert entry.main(["machine", "run", "../machines/tiny.asm.toml"]) == 2
    assert "has uncommitted changes" in capsys.readouterr().err
    assert not (paths.state_dir(subdir) / "machines" / "tiny" / "journal.jsonl").exists()


def test_uncommitted_refusal_checks_the_machine_symlink_not_its_target(
    tmp_path: pathlib.Path,
) -> None:
    """Retargeting a tracked machine symlink is an uncommitted bundle edit."""
    from agent6.app.machine import run as machine_run

    _git_init(tmp_path)
    first = tmp_path / "first.asm.toml"
    second = tmp_path / "second.asm.toml"
    first.write_text(TINY, encoding="utf-8")
    second.write_text(TINY, encoding="utf-8")
    machine = tmp_path / "machine.asm.toml"
    machine.symlink_to(first.name)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)

    machine.unlink()
    machine.symlink_to(second.name)

    assert machine_run.uncommitted_refusal(machine, tmp_path) is not None


def test_uncommitted_refusal_follows_a_symlinked_repo_path(tmp_path: pathlib.Path) -> None:
    """A repo reached through a symlinked prefix keeps its committed-bundle gate."""
    from agent6.app.machine import run as machine_run

    real = tmp_path / "real"
    real.mkdir()
    _git_init(real)
    machine = real / "machine.asm.toml"
    machine.write_text(TINY, encoding="utf-8")
    subprocess.run(["git", "-C", str(real), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(real), "commit", "-q", "-m", "add"], check=True)
    machine.write_text(TINY + "\n# edited\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(real)

    assert machine_run.uncommitted_refusal(link / "machine.asm.toml", link) is not None


def test_uncommitted_refusal_covers_the_scripts_bundle(tmp_path: pathlib.Path) -> None:
    """A dirty bundle refuses `machine run`; `machine test` stays the ungated iteration loop.

    A tool executes `scripts/` as trusted logic exactly like the .asm.toml.
    """
    from agent6.app.machine import run as machine_run

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "do.py").write_text("print('hi')\n", encoding="utf-8")
    # No git repo: no gate (nothing to commit against).
    assert machine_run.uncommitted_refusal(f, tmp_path) is None
    _git_init(tmp_path)
    assert machine_run.uncommitted_refusal(f, tmp_path) is not None  # untracked bundle
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)
    assert machine_run.uncommitted_refusal(f, tmp_path) is None  # committed clean
    (scripts / "do.py").write_text("print('changed')\n", encoding="utf-8")
    refusal = machine_run.uncommitted_refusal(f, tmp_path)
    assert refusal is not None and "scripts" in refusal  # modified script refuses


def test_first_run_records_the_bundle_and_drift_refuses_continuation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live instance runs the bundle it recorded; an edited script refuses continuation."""
    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    f = _write_machine(tmp_path)  # waiter: parks WAITING under --exit-on-wait
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "do.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)

    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    assert "WAITING" in capsys.readouterr().out
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    recorded = root / "scripts" / "do.py"
    assert recorded.read_text(encoding="utf-8") == "print('hi')\n"

    (scripts / "do.py").write_text("print('changed')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qam", "edit"], check=True)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 2  # a refusal
    err = capsys.readouterr().err
    assert "scripts/do.py" in err and "archive the instance" in err

    (scripts / "do.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qam", "restore"], check=True)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    assert "WAITING" in capsys.readouterr().out


def test_continuation_refuses_an_edited_machine_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An edited machine file with the same name and version refuses continuation."""
    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    f = _write_machine(tmp_path)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    f.write_text(WAITER_DELAYED.replace('reason = "ticked"', 'reason = "changed"'), "utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qam", "edit"], check=True)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 2  # a refusal
    err = capsys.readouterr().err
    assert "differs from the recorded" in err and "archive the instance" in err


def test_an_instance_recorded_with_old_output_keys_names_archive_and_restart(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status, replay, attach, a resume and the listing give one refusal for a recorded key."""
    from agent6.viewmodel.machine import state as machine_state

    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    f = _write_machine(tmp_path)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add"], check=True)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    recorded = root / "machine.asm.toml"
    edge = 'on = { tick = "done", signal = "woken" }'
    recorded.write_text(
        WAITER_DELAYED.replace(edge, edge + '\ncapture = { stdout_json = "secs" }'), "utf-8"
    )
    lead = "machine instance 'waiter-delayed' was recorded with `capture` or `output_schema`"
    restart = "`agent6 machine run waiter-delayed --restart`"
    for argv in (
        ["machine", "status", "waiter-delayed"],
        ["machine", "replay", "waiter-delayed"],
        ["attach", "waiter-delayed"],
        ["machine", "run", str(f), "--exit-on-wait"],
    ):
        assert entry.main(argv) == 2, argv
        err = capsys.readouterr().err
        assert lead in err and f"`mv -- {root} " in err and restart in err, (argv, err)
    # The listing row stays one short line: the row carried both paths of the `mv` command.
    short = "recorded with `capture` or `output_schema`; see `agent6 machine status waiter-delayed`"
    row = machine_state.summarize_machine_dir(root)
    assert (row.status, row.reason) == ("unreadable", short), row
    assert entry.main(["machine", "list"]) == 0
    out = capsys.readouterr().out
    assert short in out and "mv --" not in out, out
    assert entry.main(["machine", "run", "waiter-delayed", "--restart", "--exit-on-wait"]) == 0
    assert "WAITING" in capsys.readouterr().out


def test_a_rerun_of_an_ended_instance_recorded_with_old_output_keys_names_the_way_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ended-instance refusal named `machine replay`, which refuses such an instance."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()
    recorded = paths.state_dir(tmp_path) / "machines" / "tiny" / "machine.asm.toml"
    end = 'reason = "routed"'
    recorded.write_text(TINY.replace(end, end + '\ncapture = { stdout_json = "n" }'), "utf-8")
    assert entry.main(["machine", "run", str(f)]) == 2
    err = capsys.readouterr().err
    assert "was recorded with `capture` or `output_schema`" in err, err
    assert "machine replay" not in err, err


def test_run_refuses_rerun_of_ended_instance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # An ended instance can only be replayed; a rerun refuses before stamping worker.pid.
    from agent6.machine import engine as machine_engine
    from agent6.machine import semantics

    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0  # runs to a terminal
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    # Stand in for the previous worker having exited: a pid that is never alive.
    sentinel = 10**9
    process.write_worker_pid(root, sentinel)
    code = entry.main(["machine", "run", str(f)])
    assert code == 2  # a refusal
    err = capsys.readouterr().err
    assert "already ended" in err
    assert f"`agent6 machine run {f} --restart`" in err
    assert entry.main(["machine", "run", "tiny"]) == 2
    assert "`agent6 machine run tiny --restart`" in capsys.readouterr().err
    # worker.pid was NOT re-stamped with the (live) rerun process pid.
    assert process.read_worker_pid(root) == sentinel
    # The journal still reads terminal, unchanged.
    result = machine_engine.drive(
        semantics.load_machine(root / "machine.asm.toml"),
        machine_journal.MachineJournal(root),
        None,
        live=False,
    )
    assert result.status == "ok"


def test_the_fresh_start_remedy_is_a_command_outside_machines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The printed archive command preserves the instance without leaving a listing row."""
    from agent6.viewmodel.machine import state as machine_state

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path.parent / f"{tmp_path.name} state"))
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    state_dir = paths.state_dir(tmp_path)
    root = state_dir / "machines" / "waiter-delayed"
    # Moving inside machines/ still produces an instance row, even with an invalid id.
    ghost = root.with_name("waiter-delayed.archived-1")
    root.rename(ghost)
    assert machine_state.machine_instance_dirs(state_dir) == [ghost]
    ghost.rename(root)

    # The drift refusal prints a shell-quoted command even when the state path has spaces.
    f.write_text(WAITER_DELAYED.replace('reason = "ticked"', 'reason = "changed"'), "utf-8")
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 2
    err = capsys.readouterr().err
    match = re.search(r"`(mv -- [^`]+)`", err)
    assert match is not None, err
    argv = shlex.split(match[1])
    source, target = map(pathlib.Path, argv[-2:])
    assert source == root
    assert target.parent == root.parent.parent
    assert target.name.startswith("waiter-delayed.archived-")
    subprocess.run(argv, check=True)
    assert not root.exists()
    assert (target / "machine.asm.toml").is_file()
    assert machine_state.machine_instance_dirs(state_dir) == []
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0


def _committed_waiter(repo: pathlib.Path) -> pathlib.Path:
    """Write the waiting machine as a clean bundle in its own repository."""
    _git_init(repo)
    f = _write_machine(repo)
    subprocess.run(["git", "add", f.name], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "waiter"], cwd=repo, check=True)
    return f


def test_restart_archives_an_ended_run_and_starts_fresh(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--restart` on an ended machine begins a new run and keeps the old journal readable."""
    import datetime

    from agent6.machine import engine as machine_engine
    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics
    from agent6.viewmodel.machine import state as machine_state

    monkeypatch.chdir(tmp_path)
    f = _committed_waiter(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    assert entry.main(["machine", "poke", "waiter-delayed"]) == 0
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    state_dir = paths.state_dir(tmp_path)
    root = state_dir / "machines" / "waiter-delayed"
    old = machine_journal.MachineJournal(root).read()
    assert isinstance(old[-1], machine_journal.MachineEnd) and old[-1].state == "woken"
    capsys.readouterr()

    assert entry.main(["machine", "run", str(f), "--restart", "--exit-on-wait"]) == 0

    captured = capsys.readouterr()
    assert "WAITING" in captured.out  # the fresh run parks at its first wait
    ended = datetime.datetime.fromisoformat(old[-1].ts)
    archive = state_dir / f"waiter-delayed.archived-{ended:%Y%m%dT%H%M%S%fZ}"
    assert str(archive) in captured.err
    assert machine_journal.MachineJournal(archive).read() == old
    replay = machine_engine.drive(
        semantics.load_machine(archive / "machine.asm.toml"),
        machine_journal.MachineJournal(archive),
        None,
        live=False,
    )
    assert (replay.status, replay.state) == ("ok", "woken")
    fresh = machine_journal.MachineJournal(root).read()
    assert [type(event) for event in fresh] == [machine_journal.MachineBegin]
    assert fresh[0].ts != old[0].ts
    assert machine_state.machine_instance_dirs(state_dir) == [root]


def test_restart_archives_a_stopped_wait_and_starts_fresh(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plain start keeps the wait; restart archives it intact and arms a new one."""
    import datetime

    from agent6.machine import journal as machine_journal

    monkeypatch.chdir(tmp_path)
    f = _committed_waiter(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    state_dir = paths.state_dir(tmp_path)
    root = state_dir / "machines" / "waiter-delayed"
    begun = machine_journal.MachineJournal(root).read()
    armed = machine_journal.MachineJournal(root).read_pending_wait()
    capsys.readouterr()

    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    assert machine_journal.MachineJournal(root).read() == begun
    assert machine_journal.MachineJournal(root).read_pending_wait() == armed
    with machine_journal.machine_lock(root):
        assert entry.main(["machine", "run", str(f), "--restart", "--exit-on-wait"]) == 1
    err = capsys.readouterr().err
    assert "waiter-delayed is already running" in err
    # The refusal named the lock file and no next step.
    assert "`agent6 machine stop waiter-delayed`" in err
    assert not list(state_dir.glob("waiter-delayed.archived-*"))

    before = datetime.datetime.now(datetime.UTC)
    assert entry.main(["machine", "run", str(f), "--restart", "--exit-on-wait"]) == 0

    captured = capsys.readouterr()
    assert "WAITING" in captured.out
    (archive,) = state_dir.glob("waiter-delayed.archived-*")
    stamp = archive.name.split("archived-")[1]
    assert (
        before.strftime("%Y%m%dT%H%M%S%fZ")
        <= stamp
        <= datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    assert str(archive) in captured.err
    assert machine_journal.MachineJournal(archive).read() == begun
    assert machine_journal.MachineJournal(archive).read_pending_wait() == armed
    assert machine_journal.MachineJournal(root).read() != begun
    assert machine_journal.MachineJournal(root).read_pending_wait() != armed


def test_restart_checks_the_previous_branch_even_without_a_run_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Removing a run state from the bundle cannot discard its unmerged branch."""
    monkeypatch.chdir(tmp_path)
    f = _committed_waiter(tmp_path)
    args = ["machine", "run", str(f), "--exit-on-wait"]
    assert entry.main(args) == 0
    state_dir = paths.state_dir(tmp_path)
    root = state_dir / "machines" / "waiter-delayed"
    old = machine_journal.MachineJournal(root).read()
    work = subprocess.run(
        ["git", "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    branch = "agent6/machine-waiter-delayed"
    subprocess.run(["git", "update-ref", f"refs/heads/{branch}", work], check=True)
    assert entry.main([*args, "--restart"]) == 2
    assert f"git merge {branch}" in capsys.readouterr().err
    assert machine_journal.MachineJournal(root).read() == old
    assert not list(state_dir.glob("waiter-delayed.archived-*"))


def test_poke_drops_signal_for_waiting_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    code = entry.main(["machine", "poke", "waiter-delayed"])
    assert code == 0
    assert "poked" in capsys.readouterr().out
    # The signal is now pending for the next take_signal().
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert machine_journal.MachineJournal(root).take_signal() == (True, None)


def test_poke_carries_data_payload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", '{"cmd": "go"}']) == 0
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    j = machine_journal.MachineJournal(root)
    assert j.take_signal() == (True, {"cmd": "go"})
    j.ack_signal()
    # --message wraps a plain string.
    assert entry.main(["machine", "poke", "waiter-delayed", "--message", "hello"]) == 0
    assert j.take_signal() == (True, "hello")


def test_poke_rejects_invalid_json_data(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", "{not json}"]) == 2
    assert "not valid JSON" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("data", "refusal"),
    [
        ("1" * 5000, "--data is not valid JSON: an integer has 5000 digits; the limit is 4300"),
        ("[" * 100_000 + "]" * 100_000, "--data is nested 100000 levels deep; the limit is 100"),
    ],
    ids=["5000-digit-int", "deep-nesting"],
)
def test_poke_refuses_data_json_loads_cannot_hold(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data: str,
    refusal: str,
) -> None:
    """`json.loads` raised ValueError or RecursionError past the handler, so the poke crashed."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", data]) == 2
    assert refusal in capsys.readouterr().err


@pytest.mark.parametrize("data", ["NaN", "[Infinity]", '{"k": -Infinity}'])
def test_poke_refuses_data_holding_nan_or_infinity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data: str,
) -> None:
    """`json.loads` accepts NaN and Infinity: `poke.json` kept them and the journal wrote null."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", data]) == 2
    assert "--data is not valid JSON: " in capsys.readouterr().err
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert machine_journal.MachineJournal(root).take_signal() == (False, None)


def test_poke_refuses_data_nested_past_the_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Past 198 levels the wake's journal line did not read back."""
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    data = "[" * 101 + "]" * 101
    assert entry.main(["machine", "poke", "waiter-delayed", "--data", data]) == 2
    assert "--data is nested 101 levels deep; the limit is 100" in capsys.readouterr().err
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert machine_journal.MachineJournal(root).take_signal() == (False, None)


def test_poke_refuses_ended_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A terminal machine consumes no signals, so poking it is refused.
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()
    code = entry.main(["machine", "poke", "tiny"])
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSING:") and "already ended" in err
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    assert not (root / "signal").exists()  # no signal was dropped


@pytest.mark.parametrize("alive", [False, True])
def test_poke_refuses_an_instance_without_an_open_wait(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    alive: bool,
) -> None:
    """A poke only wakes the wait that is open now, never a future wait."""
    monkeypatch.chdir(tmp_path)
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    root.mkdir(parents=True)
    (root / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(root).begin(machine="tiny", version=1)
    if alive:
        process.write_worker_pid(root, os.getpid())

    assert entry.main(["machine", "poke", "tiny"]) == 2

    assert "machine 'tiny' has no open wait to poke" in capsys.readouterr().err
    assert not (root / "signal").exists()


def test_poke_missing_instance_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    code = entry.main(["machine", "poke", "nope"])
    assert code == 2
    assert "no machine instance" in capsys.readouterr().err


def test_poke_rejects_an_absolute_path_as_an_instance_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ID cannot redirect the signal write outside the machine state root."""
    monkeypatch.chdir(tmp_path)
    victim = tmp_path / "not-a-machine"
    victim.mkdir()

    assert entry.main(["machine", "poke", str(victim)]) == 2

    assert "no machine instance" in capsys.readouterr().err
    assert not (victim / "signal").exists()


AGENT_MACHINE_HARD = """
machine = "hard-usd"
version = 1
initial = "judge"

[budget]
max_usd = 1.0
max_transitions = 10

[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.judge]
kind = "agent"
prompt = "judge"
output = "out"
timeout_s = 60
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


@pytest.mark.parametrize("mode", [None, "read_only"])
def test_machine_check_accepts_read_only_mode(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str | None,
) -> None:
    """The read-only mode is accepted explicitly and remains the default."""
    from agent6.machine import schema, semantics

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "judge.asm.toml"
    body = AGENT_MACHINE_HARD
    if mode is not None:
        body = body.replace('kind = "agent"', f'kind = "agent"\nmode = "{mode}"')
    source.write_text(body, encoding="utf-8")

    assert entry.main(["machine", "check", str(source)]) == 0, capsys.readouterr().err
    state = semantics.load_machine(source).states["judge"]
    assert isinstance(state, schema.AgentState)
    assert state.mode == "read_only"


def test_machine_check_refuses_agent_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The old mode is refused with one diagnostic naming read_only."""
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "judge.asm.toml"
    source.write_text(
        AGENT_MACHINE_HARD.replace('kind = "agent"', 'kind = "agent"\nmode = "agent"'),
        encoding="utf-8",
    )

    assert entry.main(["machine", "check", str(source)]) == 1
    problems = capsys.readouterr().err.splitlines()
    assert len(problems) == 2
    assert "mode" in problems[1] and "read_only" in problems[1]


AGENT_RUN_MACHINE = AGENT_MACHINE_HARD.replace(
    'machine = "hard-usd"', 'machine = "run-warn"'
).replace('kind = "agent"', 'kind = "agent"\nmode = "run"', 1)


WAIT_THEN_RUN = (
    WAITER_DELAYED.replace('machine = "waiter-delayed"', 'machine = "wait-then-run"')
    .replace('on = { tick = "done", signal = "woken" }', 'on = { tick = "work", signal = "work" }')
    .replace(
        "[states.done]",
        """[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.work]
kind = "agent"
mode = "run"
prompt = "fix it"
output = "out"
timeout_s = 60
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]""",
    )
    .replace('[states.woken]\nkind = "terminal"\nstatus = "ok"\nreason = "signalled"\n', "")
)


def _stop_once_parked(root: pathlib.Path) -> None:
    deadline = time.monotonic() + 30
    while (
        not machine_journal.MachineJournal(root).wait_path.is_file() and time.monotonic() < deadline
    ):
        time.sleep(0.05)
    machine_journal.write_stop_request(root)


@pytest.mark.parametrize("ending", ["waiting", "stopped", "killed"])
def test_machine_grant_survives_a_wait_but_not_a_stop_or_a_kill(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: str,
) -> None:
    """Two agent subprocesses share one grant; a stop or a supervisor killed in the wait ends it.

    A killed supervisor's allows outlived it, so the next invocation ran commands on them.
    """
    stop = ending == "stopped"
    kept = ending == "waiting"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    monkeypatch.delenv("AGENT6_AUTO_APPROVE", raising=False)
    _git_init(tmp_path)
    machine = tmp_path / "tasks.asm.toml"
    machine.write_text(
        WAIT_THEN_RUN.replace('initial = "poll"', 'initial = "first"')
        + """
[states.first]
kind = "agent"
mode = "run"
prompt = "check it"
output = "out"
timeout_s = 60
on = { ok = "poll", failed = "done", budget_exhausted = "done", timeout = "done" }
"""
    )
    subprocess.run(["git", "add", machine.name], check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], check=True)
    root = paths.state_dir(tmp_path) / "machines" / "wait-then-run"
    ipc_approvals.set_session_deny(root, "mcp.blocked")
    config = tmp_path / "config.toml"
    argv = ["--config", str(config), "machine", "run", str(machine)]
    tools = [
        {"index": i, "id": str(i), "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(
            (
                ("run_command", {"argv": ["true"]}),
                ("finish_session", {"summary": "checked", "result": {"ok": True}}),
            )
        )
    ]
    frame = {
        "choices": [{"delta": {"tool_calls": tools}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    with provider_endpoint.serve([frame]) as (url, _calls):
        config.write_text(
            '[sandbox]\nisolation = "none"\n[harness]\nmax_turns = 2\n'
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            '[models.default]\nmodel = "p/m"\n'
            '[mcp]\nenabled = true\n[mcp.servers.notes]\ncommand = ["true"]\n'
            '[mcp.servers.off]\ncommand = ["true"]\nenabled = false\n'
            '[mcp.servers.blocked]\ncommand = ["true"]\n'
        )
        stopper = threading.Thread(target=_stop_once_parked, args=(root,)) if stop else None
        if stopper is not None:
            stopper.start()
        try:
            assert entry.main(argv if stop else [*argv, "--exit-on-wait"]) == 0
        finally:
            if stopper is not None:
                stopper.join()
        start = capsys.readouterr()
        assert ("STOPPED:" if stop else "WAITING:") in start.out, start.err
        assert ipc_approvals.standing_answer(root, "mcp.notes") == ("" if stop else "session")
        assert ipc_approvals.standing_answer(root, "mcp.off") == ""
        assert ipc_approvals.standing_answer(root, "mcp.blocked") == "session-deny"
        assert ipc_approvals.standing_answer(root, "host.example.org") == ""
        if ending == "killed":
            # What a SIGKILL in the wait leaves: the allows, and the dead supervisor's pid.
            dead = subprocess.Popen(["true"])
            dead.wait()
            process.write_worker_pid(root, dead.pid)
        monkeypatch.delenv("AGENT6_DETACHED_AWAY")
        assert entry.main(["machine", "poke", "wait-then-run"]) == 0
        assert entry.main(argv) == 0
        resume = capsys.readouterr()
        assert "OK:" in resume.out, resume.err

    for state, allowed in (("first", True), ("work", kept)):
        log = next((root / "states").glob(f"*-{state}/logs.jsonl"))
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        (command,) = (r for r in rows if r["type"] == "tool.result" and r["name"] == "run_command")
        assert (command.get("exit_code") == 0) is allowed, command
        assert any(r["type"] == "approval.prompt" for r in rows) is not allowed
    assert ipc_approvals.standing_answer(root, ipc_approvals.COMMAND_SCOPE) == ""
    assert ipc_approvals.standing_answer(root, "mcp.notes") == ""
    assert ipc_approvals.standing_answer(root, "mcp.blocked") == "session-deny"
    assert "auto-denies" not in start.err
    assert ("auto-denies" in resume.err) is not kept


def test_machine_start_and_resume_share_one_begin_and_setup_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume uses the journal's commit after HEAD moves and carries setup in the IPC overlay."""
    from agent6.app.machine import state_configs
    from agent6.machine import journal as machine_journal
    from agent6.sessions import layout
    from agent6.vcs.git import status_read

    config_home = tmp_path.parent / f"{tmp_path.name}-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    (config_home / "agent6").mkdir(parents=True)
    (config_home / "agent6" / "config.toml").write_text(
        """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
[models.default]
model = "anthropic/x"
""",
        encoding="utf-8",
    )
    _git_init(tmp_path)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "wait.asm.toml"
    source.write_text(WAIT_THEN_RUN, encoding="utf-8")
    agents = tmp_path / "AGENTS.md"
    agents.write_text("## Setup command\n\n```sh\ntrue\n```\n")
    subprocess.run(["git", "add", "wait.asm.toml", "AGENTS.md"], check=True)
    subprocess.run(["git", "commit", "-qm", "machine base"], check=True)
    base = status_read.status(tmp_path).head_sha
    carried: list[tuple[str, ...]] = []
    real_overlay = agent.state_overlay

    def capture(state: state_configs.StateConfig, path: pathlib.Path) -> agent.StateOverlay:
        overlay = real_overlay(state, path)
        carried.append(tuple(overlay.overlay["git"]["worktree"]["setup_command"]))
        return overlay

    monkeypatch.setattr(agent, "state_overlay", capture)
    argv = ["machine", "run", str(source), "--exit-on-wait", "--auto-approve"]
    assert entry.main(argv) == 0
    root = layout.machines_root(paths.state_dir(tmp_path)) / "wait-then-run"
    journal = machine_journal.MachineJournal(root)
    first = journal.read()[0]
    assert isinstance(first, machine_journal.MachineBegin)
    assert first.base_commit == base
    agents.write_text("## Setup command\n\n```sh\nfalse\n```\n")
    subprocess.run(["git", "commit", "-qam", "move checkout"], check=True)
    assert status_read.status(tmp_path).head_sha != base
    assert entry.main(argv) == 0
    assert carried == [("true",), ("true",)]
    begins = [event for event in journal.read() if isinstance(event, machine_journal.MachineBegin)]
    assert begins == [first]


@pytest.mark.parametrize("merged_chain", [False, True])
def test_fresh_instance_refuses_unmerged_visible_branch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    merged_chain: bool,
) -> None:
    """An absent or merged chain cannot hide unmerged work on the visible branch."""
    from agent6.machine import journal as machine_journal
    from agent6.vcs.git import ref_read

    cfg_home = tmp_path.parent / (tmp_path.name + "-cfg")  # outside the workspace
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    (cfg_home / "agent6").mkdir(parents=True, exist_ok=True)
    (cfg_home / "agent6" / "config.toml").write_text(
        "\n".join(
            (
                "[agent6]",
                "config_version = 1",
                "[providers.anthropic]",
                'backend = "anthropic"',
                'api_key_env = "ANTHROPIC_API_KEY"',
                "[models.default]",
                'model = "anthropic/x"',
            )
        ),
        encoding="utf-8",
    )
    _git_init(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)
    # A prior instance's work sits on the branch, above what HEAD holds.
    for argv in (
        ["checkout", "-q", "-b", "agent6/machine-wait-then-run"],
        ["commit", "-q", "--allow-empty", "-m", "a run state's work"],
        ["checkout", "-q", "-"],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    f = tmp_path / "wtr.asm.toml"
    f.write_text(WAIT_THEN_RUN, encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "wtr.asm.toml"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "machine"], check=True)

    ref = "refs/agent6/machine-wait-then-run/head"
    if merged_chain:
        subprocess.run(["git", "update-ref", ref, "HEAD"], cwd=tmp_path, check=True)
    tip = ref_read.chain_tip(tmp_path, ref)
    branch = "agent6/machine-wait-then-run"
    branch_tip = ref_read.chain_tip(tmp_path, branch)

    assert entry.main(["machine", "run", str(f), "--exit-on-wait", "--auto-approve"]) == 2
    captured = capsys.readouterr()
    assert "WAITING" not in captured.out
    assert f"git merge {branch}" in captured.err
    assert f"git branch -D {branch}" in captured.err
    assert f"git update-ref -d {ref}" in captured.err
    assert ref_read.chain_tip(tmp_path, ref) == tip
    assert ref_read.chain_tip(tmp_path, branch) == branch_tip
    root = paths.state_dir(tmp_path) / "machines" / "wait-then-run"
    assert not machine_journal.MachineJournal(root).exists()
    assert process.read_worker_pid(root) is None


def test_a_state_default_supplies_the_required_baseline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state whose `config` table pins a model route runs without a worker default."""
    from agent6.machine import contracts

    monkeypatch.chdir(tmp_path)
    config_home = tmp_path.parent / f"{tmp_path.name}-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    machine = tmp_path / "pinned.asm.toml"
    machine.write_text(
        AGENT_MACHINE_HARD + '\n[states.judge.config.models.default]\nmodel = "p/m"\n',
        encoding="utf-8",
    )
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n',
        encoding="utf-8",
    )

    def build(*_args: object, **_kwargs: object):
        def run(*_args: object, **_kwargs: object) -> contracts.AgentExecResult:
            return contracts.AgentExecResult(reason="finish_session", payload={"ok": True})

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", build)
    assert entry.main(["--config", str(cfg), "machine", "run", str(machine)]) == 0


def _stub_agent_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent6.machine import contracts

    def build(
        *_args: object, **_kwargs: object
    ) -> Callable[[contracts.AgentRequest, pathlib.Path | None], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, _log: pathlib.Path | None
        ) -> contracts.AgentExecResult:
            return contracts.AgentExecResult(
                reason="finish_session",
                payload={"ok": True},
                usd=0.02,
                input_tokens=123,
                output_tokens=45,
            )

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", build)


@pytest.mark.parametrize(
    ("pin", "role", "percent", "signed_in", "plan_note"),
    [
        (True, "", 10, True, False),
        (True, "", 0, True, False),
        (True, "", 10, False, False),
        (False, "", 10, True, True),
        (True, "reviewer", 10, True, True),
        (True, "planner", 10, True, True),
    ],
)
def test_machine_preflight_judges_the_states_routes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pin: bool,
    role: str,
    percent: int,
    signed_in: bool,
    plan_note: bool,
) -> None:
    """A pinned worker leaves out an unused operator route, but inherited roles stay judged."""
    from agent6.config import secret_store
    from agent6.models import cache

    monkeypatch.chdir(tmp_path)
    _stub_agent_result(monkeypatch)
    from agent6.config import provider_config
    from agent6.providers import oauth, oauth_protocol

    def listed(*_args: object, **_kwargs: object) -> list[str]:
        return []

    if signed_in:
        secret_store.save_oauth_grant(
            "plan",
            oauth.stored_grant_for(
                oauth_protocol.TokenGrant("AT", "RT", 3600),
                provider_config.ChatGPTProviderEntry(backend="chatgpt"),
                now=0,
            ),
        )
    monkeypatch.setattr(cache, "list_models", listed)
    from agent6.config import provider_config
    from tests import price_env

    price_env.write(
        {"priced-model": [1, 2]},
        name="paid",
        entry=provider_config.OpenAIProviderEntry(backend="openai", base_url="http://127.0.0.1:9"),
    )
    config = tmp_path / "config.toml"
    config.write_text(
        '[sandbox]\nisolation = "none"\n'
        '[providers.plan]\nbackend = "chatgpt"\n'
        '[providers.paid]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n'
        '[models.default]\nmodel = "plan/plan-model"\n'
        f"[budget]\nmax_plan_points = {percent}\n"
        + (f'[models.{role}]\nmodel = "plan/plan-model"\n' if role else ""),
        encoding="utf-8",
    )
    machine = tmp_path / "pinned.asm.toml"
    machine.write_text(
        AGENT_MACHINE_HARD
        + ('\n[states.judge.config.models.default]\nmodel = "paid/priced-model"\n' if pin else ""),
        encoding="utf-8",
    )

    assert entry.main(["--config", str(config), "machine", "run", str(machine)]) == 0
    err = capsys.readouterr().err
    assert ("'plan-model' draws on a subscription plan" in err) is plan_note


@pytest.mark.parametrize("ending", ["ok", "waiting", "stopped"])
def test_machine_run_end_line_carries_spend_and_tokens(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: str,
) -> None:
    """Run reports journaled dollars and tokens whether it ends, parks or stops."""
    monkeypatch.chdir(tmp_path)
    _stub_agent_result(monkeypatch)
    config = tmp_path / "config.toml"
    config.write_text(
        '[sandbox]\nisolation = "none"\n'
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n'
        '[models.default]\nmodel = "p/m"\n',
        encoding="utf-8",
    )
    machine = tmp_path / "spend.asm.toml"
    text = AGENT_MACHINE_HARD
    if ending != "ok":
        text = text.replace('= "done"', '= "park"').replace(
            "[states.done]",
            '[states.park]\nkind = "wait"\ndelay_s = "3600"\n'
            'on = { tick = "done", signal = "done" }\n\n[states.done]',
        )
    machine.write_text(text, encoding="utf-8")
    root = paths.state_dir(tmp_path) / "machines" / "hard-usd"

    stopper = (
        threading.Thread(target=_stop_once_parked, args=(root,)) if ending == "stopped" else None
    )
    if stopper is not None:
        stopper.start()
    flags = ["--exit-on-wait"] if ending == "waiting" else []
    try:
        assert entry.main(["--config", str(config), "machine", "run", str(machine), *flags]) == 0
    finally:
        if stopper is not None:
            stopper.join()
    out = capsys.readouterr().out
    assert f"{ending.upper()}: hard-usd" in out
    assert "spent $0.02 (in=123 tok, out=45 tok)" in out


def test_run_refuses_a_legacy_journal_without_a_starting_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pre-record instance must restart rather than infer setup from a different commit."""
    from agent6.sessions import layout

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    source = tmp_path / "legacy.asm.toml"
    source.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    subprocess.run(["git", "add", "legacy.asm.toml"], check=True)
    subprocess.run(["git", "commit", "-qm", "legacy machine"], check=True)
    root = layout.machines_root(paths.state_dir(tmp_path)) / "run-warn"
    journal = machine_journal.MachineJournal(root)
    journal.ensure_dirs()
    journal.journal_path.write_text(
        '{"type":"machine.begin","ts":"t","machine":"run-warn","version":1}\n',
        encoding="utf-8",
    )
    assert entry.main(["machine", "run", str(source)]) == 2
    output = capsys.readouterr().err
    assert (
        "journal has no starting commit.\nTo start fresh, archive the instance directory"
    ) in output
    assert "mv --" in output


# Where a machine's commands are asked for: a configured `ask`, and `auto` below `full`.
_ASKING = [
    ('run_commands = "ask"', "sandbox.run_commands='ask'; "),
    ('isolation = "partial"', "sandbox.run_commands='auto' asks here; "),
]


def _sandbox_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    (tmp_path / "cfg" / "agent6").mkdir(parents=True)
    (tmp_path / "cfg" / "agent6" / "config.toml").write_text(f"[sandbox]\n{line}\n")


@pytest.mark.parametrize(("sandbox", "said"), _ASKING, ids=["ask", "auto"])
def test_run_refuses_clone_setup_under_ask_at_preflight(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sandbox: str,
    said: str,
) -> None:
    """A machine needing setup refuses ask once, before creating a clone or calling a model."""
    _sandbox_config(tmp_path, monkeypatch, sandbox)
    monkeypatch.chdir(tmp_path)
    _git_init(tmp_path)
    machine_file = tmp_path / "setup.asm.toml"
    machine_file.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("## Setup command\n\n```sh\ntrue\n```\n")
    subprocess.run(["git", "add", "setup.asm.toml", "AGENTS.md"], check=True)
    subprocess.run(["git", "commit", "-qm", "machine"], check=True)
    assert entry.main(["machine", "run", str(machine_file)]) == 2
    output = capsys.readouterr().err
    assert output.count("REFUSING:") == 1
    assert (
        f"REFUSING: state 'judge' needs workspace setup, but {said}use --auto-approve or set"
        " sandbox.run_commands='allow' to allow setup\n"
    ) in output


@pytest.mark.parametrize(
    ("standing", "away", "outcome"),
    [
        ("", "", "an unattended machine auto-denies run_command. Approve for this invocation"),
        ("session-deny", "", "the session denial withholds the command tools."),
        ("session", "", "run_command is approved until the machine stops or ends."),
        ("", "approve", "run_command is approved until the machine stops or ends."),
        ("", "wait", "run_command waits for a front-end to answer."),
    ],
    ids=["auto-deny", "session-deny", "session", "approve", "wait"],
)
@pytest.mark.parametrize(("sandbox", "said"), _ASKING, ids=["ask", "auto"])
def test_run_notes_what_an_ask_machine_does_with_run_command(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    standing: str,
    away: str,
    outcome: str,
    sandbox: str,
    said: str,
) -> None:
    """The start note names the outcome the standing answer or `AGENT6_DETACHED_AWAY` gives.

    Only the auto-deny sentence was pinned, so the other outcomes could drift from what the
    machine then holds.
    """
    _sandbox_config(tmp_path, monkeypatch, sandbox)
    monkeypatch.chdir(tmp_path)
    if away:
        monkeypatch.setenv("AGENT6_DETACHED_AWAY", away)
    else:
        monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    root = paths.state_dir(tmp_path) / "machines" / "run-warn"
    if standing == "session":
        ipc_approvals.set_session_allow(root, ipc_approvals.COMMAND_SCOPE)
    elif standing == "session-deny":
        ipc_approvals.set_session_deny(root, ipc_approvals.COMMAND_SCOPE)
    f = tmp_path / "runwarn.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    code = entry.main(["machine", "run", str(f)])
    err = capsys.readouterr().err
    assert code == 2  # no worker configured: refused right after the note
    note = f"this machine has 1 mode='run' agent state and {said}"
    assert note + outcome in err


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("AGENT6_DETACHED_AWAY", "approve"),
        ("AGENT6_DETACHED_AWAY", "wait"),
        ("AGENT6_AUTO_APPROVE", "1"),
        ("AGENT6_NO_COMMANDS", "1"),
    ],
)
def test_run_does_not_warn_of_headless_denial_when_no_approval_will_be_lost(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: str,
) -> None:
    """The early note accounts for the launcher's choice without granting before preflight."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(key, value)
    source = tmp_path / "runwarn.asm.toml"
    source.write_text(AGENT_RUN_MACHINE)
    assert entry.main(["machine", "run", str(source)]) == 2
    assert "auto-denies" not in capsys.readouterr().err
    root = paths.state_dir(tmp_path) / "machines" / "run-warn"
    assert not ipc_approvals.standing_answer(root, ipc_approvals.COMMAND_SCOPE)


def test_run_warns_naming_the_config_file_the_ask_came_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `--config FILE` the remedy is that file; `config set --repo` would not reach it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "runwarn.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    config = tmp_path / "ask.toml"
    config.write_text('[sandbox]\nrun_commands = "ask"\n', encoding="utf-8")
    assert entry.main(["--config", str(config), "machine", "run", str(f)]) == 2
    err = capsys.readouterr().err
    assert f'set sandbox.run_commands = "allow" in {config}' in err
    assert "config set --repo" not in err


def test_run_warns_naming_the_last_config_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under two `--config` files the remedy names the last one: a value set there wins."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "runwarn.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    first = tmp_path / "ask.toml"
    first.write_text('[sandbox]\nrun_commands = "ask"\n', encoding="utf-8")
    second = tmp_path / "later.toml"
    second.write_text("[review]\ninterval_turns = 7\n", encoding="utf-8")
    assert (
        entry.main(["--config", str(first), "--config", str(second), "machine", "run", str(f)]) == 2
    )
    err = capsys.readouterr().err
    assert f'set sandbox.run_commands = "allow" in {second}' in err
    assert str(first) not in err


def test_run_auto_approve_suppresses_the_warning_and_leaves_the_env_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The grant travels in each state's overlay; the supervisor's own process is not approved."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("AGENT6_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "runwarn.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    code = entry.main(["machine", "run", str(f), "--auto-approve"])
    err = capsys.readouterr().err
    assert code == 2  # still refused on the missing worker; that is fine
    assert "auto-denies" not in err  # the grant removed the dead-end
    assert "AGENT6_AUTO_APPROVE" not in os.environ


def test_a_fresh_instance_over_a_stale_chain_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A machine chain ref that outlives its instance dir refuses the run, naming both remedies."""
    import subprocess

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.setenv("AGENT6_AUTO_APPROVE", "1")
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    f = repo / "runwarn.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "runwarn.asm.toml"],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "seed"],
    ):
        subprocess.run(argv, cwd=repo, check=True)
    # The old instance's work: a commit past HEAD that nothing merged.
    work = subprocess.run(
        ["git", "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "update-ref", "refs/agent6/machine-run-warn/head", work], cwd=repo, check=True
    )
    cfg = tmp_path / "agent6.toml"
    cfg.write_text(
        """[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:9"
api_key_env = "AGENT6_TEST_KEY"

[models.default]
model = "p/m"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT6_TEST_KEY", "x")
    code = entry.main(["--config", str(cfg), "machine", "run", str(f)])
    err = capsys.readouterr().err
    assert code == 2
    assert "chain branch 'agent6/machine-run-warn' exists" in err
    assert "git branch -D agent6/machine-run-warn" in err
    # A preflight refusal is not a running worker; the stamped pid must be cleared.

    root = paths.state_dir(repo) / "machines" / "run-warn"
    assert process.read_worker_pid(root) is None
    assert not ipc_approvals.standing_answer(root, ipc_approvals.COMMAND_SCOPE)


PARKED_RUN_MACHINE = """
machine = "run-warn"
version = 1
initial = "park"

[budget]
max_usd = 1.0
max_transitions = 10

[vars.operator]
secs = { type = "int", value = 3600 }

[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.park]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "judge", signal = "judge" }

[states.judge]
kind = "agent"
mode = "run"
prompt = "judge"
output = "out"
timeout_s = 60
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


@pytest.mark.parametrize("chain_present", [False, True])
def test_a_fresh_instance_over_a_merged_chain_starts_from_head(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    chain_present: bool,
) -> None:
    """A chain whose tip HEAD already holds is spent: the instance drops it and starts from HEAD."""
    import subprocess

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.setenv("AGENT6_AUTO_APPROVE", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    f = repo / "runwarn.asm.toml"
    f.write_text(PARKED_RUN_MACHINE, encoding="utf-8")
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "runwarn.asm.toml"],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "seed"],
        ["git", "update-ref", "refs/agent6/machine-run-warn/head", "HEAD"],
        ["git", "branch", "agent6/machine-run-warn", "HEAD"],
    ):
        if argv[1] == "update-ref" and not chain_present:
            continue
        subprocess.run(argv, cwd=repo, check=True)
    cfg = tmp_path / "agent6.toml"
    cfg.write_text(
        """[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:9"
api_key_env = "AGENT6_TEST_KEY"

[models.default]
model = "p/m"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT6_TEST_KEY", "x")
    code = entry.main(["--config", str(cfg), "machine", "run", str(f), "--exit-on-wait"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "REFUSING" not in captured.err
    assert ("work on 'agent6/machine-run-warn' is in HEAD" in captured.err) is chain_present
    assert "WAITING" in captured.out
    # This instance committed nothing and HEAD holds the branch: no merge line.
    assert "changes are on" not in captured.out
    gone = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "refs/agent6/machine-run-warn/head"],
        cwd=repo,
        check=False,
    )
    assert gone.returncode != 0  # the spent chain ref is dropped


def _ended_run_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[pathlib.Path, list[str]]:
    """Run a machine with a run state to its end.

    Returns:
        Its repository, the process cwd, and the command that ran it, with `run_commands = "ask"`.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.setenv("AGENT6_AUTO_APPROVE", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    f = repo / "runwarn.asm.toml"
    # The branch routes past the run state, so the machine ends with no model call.
    f.write_text(
        PARKED_RUN_MACHINE.replace(
            'kind = "wait"\ndelay_s = "{{ secs }}"\non = { tick = "judge", signal = "judge" }',
            'kind = "branch"\n'
            'when = [{ if = "secs == 0", goto = "judge" }, { else = true, goto = "done" }]',
        ),
        encoding="utf-8",
    )
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "runwarn.asm.toml"],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "seed"],
    ):
        subprocess.run(argv, cwd=repo, check=True)
    cfg = tmp_path / "agent6.toml"
    cfg.write_text(
        """[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:9"
api_key_env = "AGENT6_TEST_KEY"

[models.default]
model = "p/m"

[sandbox]
run_commands = "ask"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT6_TEST_KEY", "x")
    run = ["--config", str(cfg), "machine", "run", str(f)]
    assert entry.main(run) == 0, capsys.readouterr().err
    monkeypatch.delenv("AGENT6_AUTO_APPROVE")
    capsys.readouterr()
    return repo, run


def test_status_names_the_branch_that_holds_unmerged_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the run's ending named the branch; `machine status` and `attach --json` did not."""
    repo, _ = _ended_run_machine(tmp_path, monkeypatch, capsys)
    branch = "agent6/machine-run-warn"
    _git_init(repo)
    work = subprocess.run(
        ["git", "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(["git", "update-ref", f"refs/heads/{branch}", work], cwd=repo, check=True)

    def shown() -> tuple[bool, str | None]:
        assert entry.main(["machine", "status", "run-warn"]) == 0
        status = capsys.readouterr().out.splitlines()
        assert entry.main(["attach", "run-warn", "--json"]) == 0
        return f"  {line}" in status, json.loads(capsys.readouterr().out).get("work_line")

    line = f"changes are on {branch}; merge with: `git merge {branch}`"
    assert shown() == (True, line)
    subprocess.run(["git", "merge", "-q", branch], cwd=repo, check=True)
    assert shown() == (False, None)


@pytest.mark.parametrize("refusal", ["a pack", "no provider key"])
def test_a_refused_restart_leaves_the_ended_instance_in_place(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    refusal: str,
) -> None:
    """It was archived before the refusal, so `machine status` said that no instance exists."""
    repo, run = _ended_run_machine(tmp_path, monkeypatch, capsys)
    state_dir = paths.state_dir(repo)
    journal = machine_journal.MachineJournal(state_dir / "machines" / "run-warn")
    ended = journal.read()
    lock.release_workspaces()  # the ended run was a process of its own
    writing = lock.exclude_workspace(repo) if refusal == "a pack" else None
    if refusal == "no provider key":
        monkeypatch.delenv("AGENT6_TEST_KEY")

    assert entry.main([*run, "--restart"]) == 2

    err = capsys.readouterr().err
    said = "agent6 pack is writing" if refusal == "a pack" else "AGENT6_TEST_KEY"
    assert said in err and "archived the previous run" not in err, err
    assert journal.read() == ended
    assert not list(state_dir.glob("run-warn.archived-*"))
    assert entry.main(["machine", "status", "run-warn"]) == 0
    assert "status: ok\n  state: 'done'\n" in capsys.readouterr().out

    if writing is not None:
        lock.release_single_writer(writing)
    monkeypatch.setenv("AGENT6_TEST_KEY", "x")
    assert entry.main([*run, "--restart"]) == 0
    (archive,) = state_dir.glob("run-warn.archived-*")
    assert capsys.readouterr().err.count(f"archived the previous run to {archive}\n") == 1
    assert machine_journal.MachineJournal(archive).read() == ended != journal.read()


def test_a_restart_takes_nothing_from_the_previous_instance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It stands in its place through the checks: no answer, no commit and no journal of it counts.

    A journal of an older version ends in an event that reads, after one that does not.
    """
    repo, run = _ended_run_machine(tmp_path, monkeypatch, capsys)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    root = paths.state_dir(repo) / "machines" / "run-warn"
    ipc_approvals.set_session_deny(root, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.set_away_mode(root, "wait")
    journal = machine_journal.MachineJournal(root)
    started = journal.read()[0].base_commit
    begin, *rest = journal.journal_path.read_text(encoding="utf-8").splitlines(keepends=True)
    retired = '{"type": "machine.retired"}\n'
    journal.journal_path.write_text("".join((begin, retired, *rest)), encoding="utf-8")
    with pytest.raises(machine_journal.JournalError, match="corrupt journal line 2"):
        journal.read()
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "later"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    code = entry.main([*run, "--restart"])

    err = capsys.readouterr().err
    assert code == 0, err
    assert "an unattended machine auto-denies run_command." in err, err
    assert journal.read()[0].base_commit == head != started
    assert not ipc_approvals.standing_answer(root, ipc_approvals.COMMAND_SCOPE)
    assert not ipc_approvals.away_mode(root)


def test_restart_refuses_unmerged_chain_work_before_it_archives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `--restart` refused for unmerged chain work leaves the ended instance in place.

    No advice about running commands comes before it: no execution can use that.
    """
    repo, run = _ended_run_machine(tmp_path, monkeypatch, capsys)
    # The ended run's work: a commit past HEAD that nothing merged.
    work = subprocess.run(
        ["git", "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    ref = "refs/agent6/machine-run-warn/head"
    subprocess.run(["git", "update-ref", ref, work], cwd=repo, check=True)
    state_dir = paths.state_dir(repo)
    root = state_dir / "machines" / "run-warn"

    assert entry.main([*run, "--restart"]) == 2

    err = capsys.readouterr().err
    assert "--auto-approve" not in err
    assert "git merge agent6/machine-run-warn" in err
    assert f"git update-ref -d {ref}" in err
    assert machine_journal.MachineJournal(root).end_event() is not None
    assert not list(state_dir.glob("run-warn.archived-*"))

    subprocess.run(["git", "update-ref", "-d", ref], cwd=repo, check=True)
    assert entry.main([*run, "--restart"]) == 0, capsys.readouterr().err
    assert len(list(state_dir.glob("run-warn.archived-*"))) == 1


def test_run_flags_never_land_in_the_supervisors_environment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flags travel in the resolved configs; the process spawns nothing under them."""
    keys = ("AGENT6_NO_COMMANDS", "AGENT6_DISABLE_SANDBOX")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "nocmd.asm.toml"
    f.write_text(AGENT_RUN_MACHINE, encoding="utf-8")
    entry.main(["machine", "run", str(f), "--no-commands", "--disable-sandbox"])
    assert not any(key in os.environ for key in keys)


def test_apply_operator_env_grants_upgrades_ask_never_no(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent6.app.machine import agent
    from agent6.config import model as config_model

    monkeypatch.setenv("AGENT6_AUTO_APPROVE", "1")
    ask = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    assert agent.apply_operator_env_grants(ask).sandbox.run_commands == "allow"
    denied = config_model.Config.model_validate({"sandbox": {"run_commands": "deny"}})
    assert (
        agent.apply_operator_env_grants(denied).sandbox.run_commands == "deny"
    )  # never resurrected
    monkeypatch.delenv("AGENT6_AUTO_APPROVE")
    assert agent.apply_operator_env_grants(ask).sandbox.run_commands == "ask"  # no grant, no change


TOOL_PROBE_MACHINE = """
machine = "probe-check"
version = 1
initial = "lint"

[budget]
max_usd = 1.0
max_transitions = 10

[states.lint]
kind = "tool"
command = ["definitely-not-a-binary-xyz", "check"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "clean"

[states.fail]
kind = "terminal"
status = "failed"
reason = "lint"
"""


@pytest.mark.parametrize("verb", ["check", "test"])
def test_offline_validation_reads_the_explicit_config_layer(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
) -> None:
    """The top-level `--config` layer applies to every machine command, check and test included."""
    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "tiny.asm.toml"
    machine.write_text(TINY, encoding="utf-8")
    config = tmp_path / "broken.toml"
    config.write_text('[harness]\nnonsense_key = "x"\n', encoding="utf-8")

    assert entry.main(["--config", str(config), "machine", verb, str(machine)]) == 1
    err = capsys.readouterr().err
    assert "FAIL" in err and "nonsense_key" in err


def test_check_validates_the_config_overlay_run_will_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine check` and `test` merge the file's [config] table as `machine run` does."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "bad.asm.toml"
    f.write_text(
        TINY + '\n[config.harness]\nnonsense_key = "x"\n',
        encoding="utf-8",
    )
    assert entry.main(["machine", "check", str(f)]) == 1
    err = capsys.readouterr().err
    assert "FAIL" in err and "nonsense_key" in err
    assert entry.main(["machine", "test", str(f)]) == 1


@pytest.mark.parametrize("verb", ["check", "test"])
def test_check_warns_on_binaries_unreachable_in_the_jail(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
) -> None:
    # The probe covers tool-state command[0] and literal subprocess argv in bundle scripts.
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "probe.asm.toml"
    f.write_text(TOOL_PROBE_MACHINE, encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "helper.py").write_text(
        '"""Bundle helper."""\n\nimport subprocess\n\n\n'
        "def main() -> int:\n"
        '    subprocess.run(["also-missing-tool-abc", "x"], check=False)\n'
        '    subprocess.run(["python3", "-c", "pass"], check=False)\n'
        "    return 0\n",
        encoding="utf-8",
    )
    code = entry.main(["machine", verb, str(f)])
    out = capsys.readouterr()
    assert code == 0  # advisory: the operator may install the tool later
    assert "OK:" in out.out
    assert out.err.startswith("[agent6] WARNING:")
    assert "`definitely-not-a-binary-xyz` ([states.lint] command)" in out.err
    assert "`also-missing-tool-abc` (scripts/helper.py in [states.lint])" in out.err
    assert "or add its folder to PATH and to sandbox.tool_paths." in out.err
    assert "python3" not in out.err  # reachable binaries stay quiet


@pytest.mark.parametrize("verb", ["check", "test"])
def test_offline_validation_prints_sandbox_and_pass_env_notes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
) -> None:
    """Check and test disclose machine sandbox, state sandbox and requested environment names."""
    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "notes.asm.toml"
    machine.write_text(
        TOOL_PROBE_MACHINE.replace('kind = "tool"', 'kind = "tool"\npass_env = ["TOKEN"]')
        + '\n[config.sandbox]\nrun_commands = "deny"\n'
        + '\n[states.lint.config.sandbox]\nrun_commands = "ask"\n',
        encoding="utf-8",
    )
    assert entry.main(["machine", verb, str(machine)]) == 0
    out = capsys.readouterr().out
    assert "[config] sets the sandbox of every state: run_commands = 'deny'" in out
    assert "[states.lint] sets its own sandbox: run_commands = 'ask'" in out
    assert "receives the environment variable TOKEN when [machine].allowed_env allows it" in out


@pytest.mark.needs_namespaces
@pytest.mark.parametrize("verb", ["check", "test"])
def test_script_findings_are_warnings_under_an_ok_verdict(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
) -> None:
    """A lint or type finding in a script failed `machine check` and `machine test`."""
    from agent6.app.machine import scriptcheck

    if set(scriptcheck.available_tools()) != {"ruff", "pyrefly"}:
        pytest.skip("ruff and pyrefly are not both installed")
    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "tiny.asm.toml"
    machine.write_text(TINY, encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "loose.py").write_text("import os\n\n\ndef f(x):\n    return x\n", encoding="utf-8")
    assert entry.main(["machine", verb, str(machine)]) == 0
    out = capsys.readouterr()
    assert "FAIL" not in out.err
    assert "[agent6] WARNING: the scripts have lint or type findings" in out.err
    assert "do not fail the check" in out.err
    assert "scripts/loose.py:1:8: F401" in out.err
    assert "ERROR scripts/loose.py:4:7" in out.err
    assert f"OK: {machine}" in out.out


def test_machine_test_uses_the_resolved_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit none skips offline mocks even when the host supports full isolation."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "operator.toml"
    config.write_text('[sandbox]\nisolation = "none"\n', encoding="utf-8")
    machine = tmp_path / "tiny.asm.toml"
    machine.write_text(TINY, encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "noop_test.py").write_text('"""Offline mock."""\n', encoding="utf-8")

    def environment() -> detect.Environment:
        return detect.Environment(
            in_container=False,
            container_signals=(),
            kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
            userns_supported=True,
            landlock_abi=4,
            seccomp_arch_supported=True,
            sandbox_available=True,
        )

    def unexpected_jail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("offline mocks must not run when the config resolves to none")

    monkeypatch.setattr(detect, "probed_environment", environment)
    monkeypatch.setattr(jail, "run_in_jail", unexpected_jail)
    assert entry.main(["--config", str(config), "machine", "test", str(machine)]) == 0
    assert "1 offline script test not run (no sandbox)" in capsys.readouterr().out


def test_machine_stop_marks_a_running_worker_and_notes_a_dead_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine stop` writes the durable marker only for a live worker.

    A parked or dead instance gets the note and exit 0, never a marker that ambushes the next run.
    """
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    assert entry.main(["machine", "stop", "tiny"]) == 0  # ended: nothing to stop
    err = capsys.readouterr().err
    assert err.startswith("[agent6] ") and "already ended" in err and "nothing to stop" in err
    assert not (root / "stop").exists()

    w = _write_machine(tmp_path)  # waiter: parks WAITING, journal not ended
    assert entry.main(["machine", "run", str(w), "--exit-on-wait"]) == 0
    capsys.readouterr()
    wroot = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    assert entry.main(["machine", "stop", "waiter-delayed"]) == 0  # parked, worker dead
    err = capsys.readouterr().err
    assert err.startswith("[agent6] ") and "not running" in err
    assert not (wroot / "stop").exists()

    def _alive(_root: pathlib.Path) -> bool:
        return True

    monkeypatch.setattr(process, "worker_is_alive", _alive)  # the verb gate's owner
    assert entry.main(["machine", "stop", "waiter-delayed"]) == 0
    assert "stop requested" in capsys.readouterr().out
    assert (wroot / "stop").is_file()


def test_run_start_clears_a_stale_stop_marker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A leftover stop marker does not park the next invocation at its first boundary."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    root.mkdir(parents=True)
    (root / "stop").touch()
    assert entry.main(["machine", "run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "OK:" in out and "STOPPED" not in out
    assert not (root / "stop").exists()


def test_hub_spawn_away_mode_reaches_the_instance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A hub-spawned machine records "wait" on its instance dir at run start.

    Every agent state's bridges then park prompts for the front-end, whenever its viewer registers.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "wait")
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    assert ipc_approvals.away_mode(root) == "wait"


def test_attach_degrades_a_corrupt_journal_like_status(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine status` and the watch print a clean ERROR for a corrupt journal, no traceback."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    (root / "journal.jsonl").write_text('{"type": "machine.begin"\n', encoding="utf-8")
    code = entry.main(["attach", "tiny"])
    assert code == 1
    err = capsys.readouterr().err
    assert "ERROR:" in err


def test_run_refuses_an_explicit_protect_git_the_host_cannot_enforce(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine run` makes the same protect_git check `run` and `ask` make (`config_refusal`)."""
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True, exist_ok=True)
    (cfg_home / "agent6" / "config.toml").write_text(
        '[sandbox]\nprotect_git = "on"\n', encoding="utf-8"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    class _Env:
        detected_isolation = "partial"

    monkeypatch.setattr(detect, "probed_environment", _Env)

    def _partial(_req: str, _env: object) -> str:
        return "partial"

    monkeypatch.setattr(detect, "resolve_isolation", _partial)
    f = workspace / "probe.asm.toml"
    f.write_text(TOOL_PROBE_MACHINE, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 2
    err = capsys.readouterr().err
    assert "REFUSING" in err and "protect_git" in err


def test_run_checks_a_states_devices_at_the_states_own_level(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator's `partial` grants the device, and the state's `full` jail covers it."""
    if not pathlib.Path("/dev/pts/ptmx").exists():
        pytest.skip("this host has no /dev/pts")
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True)
    (cfg_home / "agent6" / "config.toml").write_text(
        '[sandbox]\nisolation = "partial"\nextra_device_paths = ["/dev/pts/ptmx"]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    def _as_asked(requested: str, _env: object) -> str:
        return requested

    monkeypatch.setattr(detect, "resolve_isolation", _as_asked)
    f = workspace / "probe.asm.toml"
    f.write_text(
        TOOL_PROBE_MACHINE + '\n[states.lint.config.sandbox]\nisolation = "full"\n',
        encoding="utf-8",
    )
    assert entry.main(["machine", "run", str(f)]) == 2
    err = capsys.readouterr().err
    assert (
        "REFUSING: [states.lint.config]: sandbox.extra_device_paths: commands cannot open"
        " /dev/pts/ptmx at sandbox.isolation = 'full'"
    ) in err


def test_run_refuses_a_state_dir_inside_the_workspace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine run` refuses a state base inside the workspace, as `run` does."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "inside-state"))
    monkeypatch.chdir(tmp_path)

    class _Env:
        detected_isolation = "full"

    monkeypatch.setattr(detect, "probed_environment", _Env)

    def _full(_req: str, _env: object) -> str:
        return "full"

    monkeypatch.setattr(detect, "resolve_isolation", _full)
    f = tmp_path / "probe.asm.toml"
    f.write_text(TOOL_PROBE_MACHINE, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 2
    err = capsys.readouterr().err
    assert "REFUSING" in err and "private directory" in err


def test_list_joins_instances_with_their_files_and_names_the_rest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 machine` (`machine list`) is the CLI's machines page.

    Each instance's status and current state joined with the authored file, then the files no
    instance has run, and an unparsable file kept by path alone.
    """
    monkeypatch.chdir(tmp_path)
    assert entry.main(["machine"]) == 0
    assert "no machines yet" in capsys.readouterr().out
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    (tmp_path / "waiter.asm.toml").write_text(WAITER_DELAYED, encoding="utf-8")
    (tmp_path / "broken.asm.toml").write_text("not toml {{", encoding="utf-8")
    (tmp_path / "broken2.asm.toml").write_text("also not toml {{", encoding="utf-8")
    assert entry.main(["machine", "run", str(tmp_path / "tiny.asm.toml")]) == 0
    capsys.readouterr()
    assert entry.main(["machine"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split() == ["updated", "status", "state", "id", "spec", "file"]
    tiny = next(line for line in lines if "tiny.asm.toml" in line)
    assert tiny.split()[2:] == ["ok", "done", "tiny", "valid", "tiny.asm.toml"]  # [2:]: the when
    waiter = next(line for line in lines if "waiter.asm.toml" in line)
    assert waiter.split() == ["-", "-", "-", "waiter-delayed", "valid", "waiter.asm.toml"]
    broken = next(line for line in lines if "broken.asm.toml" in line)
    assert broken.split() == ["-", "-", "-", "-", "invalid", "broken.asm.toml"]
    # Two unparsable files (both named "-") keep two rows.
    assert any("broken2.asm.toml" in line for line in lines)


def test_list_names_a_corrupt_machine_journal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The listing keeps the shared unreadable word and says what is corrupt."""
    monkeypatch.chdir(tmp_path)
    root = paths.state_dir(tmp_path) / "machines" / "tiny"
    root.mkdir(parents=True)
    (root / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (root / "journal.jsonl").write_text("{not json\n", encoding="utf-8")

    assert entry.main(["machine", "list"]) == 0

    row = next(line for line in capsys.readouterr().out.splitlines() if "tiny" in line)
    assert "unreadable · corrupt journal line 1" in row


def test_status_and_list_name_a_parked_approval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worker holding an unanswered prompt reads "waiting" and names the state, as the list does.

    `machine status` said "an approval open" whichever prompt waited.
    """
    monkeypatch.chdir(tmp_path)
    f = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    machine_journal.MachineJournal(root).clear_pending_wait()
    process.write_worker_pid(root, os.getpid())
    execution = root / "states" / "0001-attempt"
    execution.mkdir(parents=True)
    (execution / "logs.jsonl").write_text(
        json.dumps({"type": "approval.prompt", "id": "a1", "prompt": "Allow run_command: x"})
        + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(execution, os.getpid())
    assert entry.main(["machine", "status", "waiter-delayed"]) == 0
    out = capsys.readouterr().out
    assert "status: waiting · on an answer in 0001-attempt (answer it in the TUI" in out
    assert entry.main(["machine", "list"]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if "waiter-delayed" in line)
    assert "waiting" in row and "0001-attempt" in row


def test_machine_stop_refuses_an_instance_whose_journal_it_cannot_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt journal is not "nothing to stop": the verb refuses with exit 2 and no marker."""
    import os

    monkeypatch.chdir(tmp_path)
    w = _write_machine(tmp_path)
    assert entry.main(["machine", "run", str(w), "--exit-on-wait"]) == 0
    capsys.readouterr()
    root = paths.state_dir(tmp_path) / "machines" / "waiter-delayed"
    journal = root / "journal.jsonl"
    # Corrupt at the head with a valid tail: a tail-only guard let it through to the fold.
    journal.write_text("{not json\n" + journal.read_text(encoding="utf-8"), encoding="utf-8")
    for alive in (False, True):
        if alive:
            process.write_worker_pid(root, os.getpid())
        assert entry.main(["machine", "stop", "waiter-delayed"]) == 2
        err = capsys.readouterr().err
        assert err.startswith("REFUSING: machine 'waiter-delayed':") and "journal" in err
        assert not (root / "stop").exists()
    # Poke reads the whole journal too: a tail-only read wrote a signal into a dead instance.
    assert entry.main(["machine", "poke", "waiter-delayed"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSING: machine 'waiter-delayed':") and "journal" in err
    assert not any(p.name.startswith("signal") for p in root.iterdir())


def test_a_machine_verb_takes_the_name_the_listing_prints(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine list` prints a name and a file; check, test, graph and run take either."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "machines").mkdir()
    (tmp_path / "machines" / "nightly.asm.toml").write_text(WAITER_DELAYED, encoding="utf-8")
    assert entry.main(["machine", "check", "waiter-delayed"]) == 0
    assert "machines/nightly.asm.toml" in capsys.readouterr().out
    assert entry.main(["machine", "graph", "waiter-delayed"]) == 0
    assert entry.main(["machine", "check", "machines/nightly.asm.toml"]) == 0


@pytest.mark.parametrize("planted", ["folder", "file"])
def test_a_path_named_like_a_machine_does_not_hide_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    planted: str,
) -> None:
    """A word with no `/` or `.` is a name: a folder or a file of that name hid the machine."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "nightly.asm.toml").write_text(WAITER_DELAYED, encoding="utf-8")
    if planted == "folder":
        (tmp_path / "waiter-delayed").mkdir()
    else:
        (tmp_path / "waiter-delayed").write_text("not a machine", encoding="utf-8")
    assert entry.main(["machine", "check", "waiter-delayed"]) == 0
    assert "nightly.asm.toml" in capsys.readouterr().out
    # Spelled as a path, the planted entry is what the verb reads.
    assert entry.main(["machine", "check", "./waiter-delayed"]) == 1


def test_a_name_no_machine_declares_lists_the_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "nightly.asm.toml").write_text(WAITER_DELAYED, encoding="utf-8")
    with pytest.raises(
        errors.OperatorError, match=r"no machine is named 'nope' \(machines: waiter-delayed\)"
    ):
        entry.main(["machine", "run", "nope"])


OLD_KEYS = """
machine = "inst"
version = 1
initial = "emit"

[budget]
max_transitions = 5

[vars.code]
v = { type = "json", default = {} }

[states.emit]
kind = "tool"
command = ["true"]
capture = { stdout_json = "v" }
timeout_s = 5
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


def test_a_name_no_machine_declares_names_the_files_that_do_not_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installed machine whose file names `capture` read as `(machines: none)`."""
    monkeypatch.chdir(tmp_path)
    folder = installed.root() / "inst"
    folder.mkdir(parents=True)
    (folder / installed.FILE).write_text(OLD_KEYS, encoding="utf-8")
    with pytest.raises(errors.OperatorError) as raised:
        entry.main(["machine", "run", "inst"])
    message = str(raised.value)
    assert "no machine is named 'inst' (machines: none)" in message, message
    want = "inst/machine.asm.toml does not load: states.emit: `capture` is not a state key"
    assert want in message, message


def test_a_name_two_files_declare_is_refused_with_both(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("a.asm.toml", "b.asm.toml"):
        (tmp_path / name).write_text(WAITER_DELAYED, encoding="utf-8")
    with pytest.raises(errors.OperatorError, match=r"a\.asm\.toml, b\.asm\.toml\); name the file"):
        entry.main(["machine", "check", "waiter-delayed"])


FAILING_TOOL = """
machine = "failing-tool"
version = 1
initial = "check"

[budget]
max_transitions = 5

[states.check]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "done", nonzero = "broken", timeout = "broken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "checked"

[states.broken]
kind = "terminal"
status = "failed"
reason = "the check failed"
"""


def test_a_failed_tool_step_says_why_in_the_run_and_in_status(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `nonzero` edge reads as progress: the exit code and last output line ride along."""
    from agent6 import kinds
    from agent6.app import reporter as app_reporter
    from agent6.app.machine import run
    from agent6.sandbox import jail

    def failing(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=policy.argv,
            returncode=3,
            stdout="",
            stderr="warming up\npython3: can't open file 'scripts/x.py'\n",
            duration_s=0.0,
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jail, "run_in_jail", failing)
    mfile = tmp_path / "failing.asm.toml"
    mfile.write_text(FAILING_TOOL, encoding="utf-8")
    said: list[str] = []
    assert run.run_machine(mfile, app_reporter.Reporter(out=said.append, err=said.append)) == 1
    assert "[agent6] state 'check': exit 3: python3: can't open file 'scripts/x.py'" in said
    assert entry.main(["machine", "status", "failing-tool"]) == 0
    assert (
        "[0] check --nonzero--> broken -- exit 3: python3: can't open file 'scripts/x.py'"
        in capsys.readouterr().out
    )


def test_tool_exit_124_is_not_a_timeout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tool's own exit 124 follows nonzero, not the jail's timeout edge."""
    from agent6.app import reporter
    from agent6.app.machine import run

    monkeypatch.chdir(tmp_path)
    mfile = tmp_path / "exit124.asm.toml"
    mfile.write_text(
        """machine = "exit124"
version = 1
initial = "t"
[budget]
max_transitions = 5
[states.t]
kind = "tool"
command = ["sh", "-c", "echo hi; exit 124"]
timeout_s = 60
on = { ok = "okend", nonzero = "nzend", timeout = "toend" }
[states.okend]
kind = "terminal"
status = "ok"
reason = "ok"
[states.nzend]
kind = "terminal"
status = "failed"
reason = "routed-nonzero"
[states.toend]
kind = "terminal"
status = "failed"
reason = "routed-timeout"
""",
        encoding="utf-8",
    )
    said: list[str] = []
    assert run.run_machine(mfile, reporter.Reporter(out=said.append, err=said.append)) == 1
    assert any("routed-nonzero" in line for line in said), said
    assert any(line.startswith("[agent6] state 't': exit 124:") for line in said), said
    assert entry.main(["machine", "status", "exit124"]) == 0
    assert "t --nonzero--> nzend" in capsys.readouterr().out
