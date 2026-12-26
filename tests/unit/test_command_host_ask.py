# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The ask about an unlisted host a command reached, its result's lines, and the proxy's door."""

from __future__ import annotations

import builtins
import dataclasses
import json
import os
import pathlib
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import pytest

from agent6 import directive, kinds, portable
from agent6.app import frontend
from agent6.app.machine import agent
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import jail_session, proxy
from agent6.sessions import event_log, ipc, ipc_approvals, journal, journal_operator, process
from agent6.tools import dispatch, host_gate, operator_prompts, results
from agent6.ui import keymap
from agent6.ui import mcp_server as ui_mcp_server
from agent6.ui.acp import frontend as acp_frontend
from agent6.ui.cli import interact

_ASKS = ("session", "no", "session-deny", "deny-unlisted")


def _sandbox(**sandbox: object) -> sandbox_config.SandboxConfig:
    cfg = config_model.Config.model_validate({"sandbox": {"network": "listed", **sandbox}})
    return cfg.sandbox


def _unlisted(host: str) -> proxy.Refusal:
    return proxy.Refusal(host, 443, f"{host} is not in sandbox.hosts", unlisted=True)


class _Operator:
    """Answers each approval from a script and keeps what it was asked."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[operator_prompts.ApprovalRequest] = []

    def __call__(
        self, request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        self.asked.append(request)
        return operator_prompts.ApprovalAnswer(self.answers.pop(0), "frontend")


@pytest.fixture
def command(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> Iterator[Callable[..., results.ExecResult | results.MetricResult]]:
    """Run one `run_command` whose proxy refused the given connections while it ran."""

    def run(
        *refused: proxy.Refusal | BaseException,
        approver: operator_prompts.Approver,
        tool: str = "run_command",
        **sandbox: object,
    ) -> results.ExecResult | results.MetricResult:
        session_dir = tmp_path / "run"
        session_dir.mkdir(exist_ok=True)
        cfg = config_model.Config.model_validate(
            {"sandbox": {"run_commands": "allow", **sandbox}, "harness": {"command_checkin_s": 0}}
        )
        prompts = operator_prompts.OperatorPrompts(
            approver=approver,
            journal=event_log.EventSink(session_dir / "logs.jsonl").emit,
            session_dir=session_dir,
        )
        d = build_dispatcher(
            root=tmp_path,
            config=cfg,
            session_dir=session_dir,
            prompts=prompts,
            execution_id="turn",
            events=event_log.EventSink(session_dir / "logs.jsonl"),
        )
        access = d._jail_access("run_command")
        session = mock.Mock(spec=jail_session.JailSession)

        def _run(argv: tuple[str, ...], **_kw: Any) -> kinds.CommandResult:
            for seen in refused:
                if isinstance(seen, proxy.Refusal):
                    access.noted.refused(seen)
                else:
                    access.noted.failed(seen)
            return kinds.CommandResult(
                argv=argv, returncode=1, stdout="", stderr="", duration_s=0.1
            )

        session.run.side_effect = _run
        with mock.patch.object(d, "_command_access", dataclasses.replace(access, session=session)):
            if tool == "run_metric_command":
                d.metric = directive.MetricSpec("maximize", None, ("true",))
                got = d.dispatch(tool, {})
            else:
                got = d.dispatch(tool, {"argv": ["pip", "download", "requests"]})
        assert isinstance(got, results.ExecResult | results.MetricResult)
        return got

    yield run


def _allowed(host: str) -> str:
    allowed = "allowed now for this session, run the command again"
    return f"refused {host}:443: not in sandbox.hosts; {allowed}."


# The door: decided per connection, with no prompt.


def test_the_door_passes_a_host_the_session_allows_under_ask_only(tmp_path: pathlib.Path) -> None:
    ipc_approvals.set_session_allow(tmp_path, "host.pypi.org")
    asks = host_gate.door(_sandbox(), host_gate.Noted(), tmp_path)
    denies = host_gate.door(_sandbox(hosts_unlisted="deny"), host_gate.Noted(), tmp_path)
    blind = host_gate.door(_sandbox(), host_gate.Noted(), None)
    assert [asks.allowed(h) for h in ("pypi.org", "files.pythonhosted.org")] == [True, False]
    assert denies.allowed("pypi.org") is False, "a stale allow opens nothing under deny"
    assert blind.allowed("pypi.org") is False
    listed = host_gate.door(
        _sandbox(hosts_unlisted="deny", hosts=["pypi.org"]), host_gate.Noted(), None
    )
    assert listed.allowed("pypi.org") is True


def test_a_deny_wins_over_an_allow_at_the_door(tmp_path: pathlib.Path) -> None:
    """A deny of the host, a crash's pair of markers, or "deny unlisted" refuses an allowed host."""
    door = host_gate.door(_sandbox(), host_gate.Noted(), tmp_path)
    ipc_approvals.set_session_allow(tmp_path, "host.pypi.org")
    ipc_approvals.set_session_allow(tmp_path, "host.a.test")
    # A crash between a setter's two steps leaves both markers.
    (ipc_approvals.approvals_path(tmp_path) / "session.deny.host.a.test").write_text("1")
    assert [door.allowed(h) for h in ("pypi.org", "a.test")] == [True, False]
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.UNLISTED_HOSTS_SCOPE)
    assert door.allowed("pypi.org") is False


def test_the_door_never_asks(tmp_path: pathlib.Path) -> None:
    def no_prompt(*_a: object, **_k: object) -> None:
        pytest.fail("the door asked")

    with mock.patch.object(operator_prompts.OperatorPrompts, "approve", no_prompt):
        assert host_gate.door(_sandbox(), host_gate.Noted(), tmp_path).allowed("x.test") is False


# The ask, and the lines the model reads.


def test_each_unlisted_host_is_asked_once_in_the_order_noted(
    command: Callable[..., results.ExecResult | results.MetricResult],
) -> None:
    operator = _Operator("session", "no")
    got = command(
        _unlisted("pypi.org"),
        proxy.Refusal("pypi.org", 8443, "port 8443 is not served; only 443"),
        _unlisted("files.pythonhosted.org"),
        proxy.Refusal("cdn.test", 443, "the TLS name 'other.test' is not cdn.test"),
        _unlisted("pypi.org"),
        ValueError("boom"),
        approver=operator,
    )
    assert [(r.prompt, r.scope, r.answers) for r in operator.asked] == [
        ("Allow host: pypi.org, wanted inside this run's sandbox", "host.pypi.org", _ASKS),
        (
            "Allow host: files.pythonhosted.org, wanted inside this run's sandbox",
            "host.files.pythonhosted.org",
            _ASKS,
        ),
    ]
    assert {r.call_id for r in operator.asked} == {1}
    assert got.network == (
        _allowed("pypi.org"),
        "refused pypi.org:8443: port 8443 is not served; only 443.",
        "refused files.pythonhosted.org:443: not in sandbox.hosts; not approved.",
        "refused cdn.test:443: the TLS name 'other.test' is not cdn.test.",
        "the proxy dropped a connection on an error: ValueError('boom')",
    )


def test_a_standing_answer_gives_the_line_without_asking(
    tmp_path: pathlib.Path, command: Callable[..., results.ExecResult | results.MetricResult]
) -> None:
    session_dir = tmp_path / "run"
    ipc_approvals.set_session_allow(session_dir, "host.pypi.org")
    ipc_approvals.set_session_deny(session_dir, "host.evil.test")
    operator = _Operator()
    got = command(_unlisted("pypi.org"), _unlisted("evil.test"), approver=operator)
    assert operator.asked == []
    assert got.network == (
        _allowed("pypi.org"),
        "refused evil.test:443: the operator denied this host for the session.",
    )


def test_deny_host_and_deny_unlisted_answer_for_the_session(
    tmp_path: pathlib.Path, command: Callable[..., results.ExecResult | results.MetricResult]
) -> None:
    operator = _Operator("session-deny", "deny-unlisted")
    got = command(_unlisted("a.test"), _unlisted("b.test"), _unlisted("c.test"), approver=operator)
    assert len(operator.asked) == 2
    assert got.network == (
        "refused a.test:443: the operator denied this host for the session.",
        "refused b.test:443: the operator denied unlisted hosts for the session.",
        "refused c.test:443: the operator denied unlisted hosts for the session.",
    )


def test_under_deny_nothing_is_asked(
    command: Callable[..., results.ExecResult | results.MetricResult],
) -> None:
    operator = _Operator()
    got = command(_unlisted("pypi.org"), approver=operator, hosts_unlisted="deny")
    assert operator.asked == []
    assert got.network == (
        'refused pypi.org:443: it is not in sandbox.hosts and sandbox.hosts_unlisted is "deny".',
    )


def test_an_answer_the_ask_did_not_offer_approves_nothing(
    tmp_path: pathlib.Path, command: Callable[..., results.ExecResult | results.MetricResult]
) -> None:
    got = command(_unlisted("pypi.org"), approver=_Operator("yes"))
    assert got.network == ("refused pypi.org:443: not in sandbox.hosts; not approved.",)
    assert ipc_approvals.standing_answer(tmp_path / "run", "host.pypi.org") == ""


def test_the_metric_asks_and_names_its_refusals(
    command: Callable[..., results.ExecResult | results.MetricResult],
) -> None:
    operator = _Operator("session")
    got = command(_unlisted("pypi.org"), approver=operator, tool="run_metric_command")
    assert isinstance(got, results.MetricResult)
    assert got.to_wire()["network"] == [_allowed("pypi.org")]
    assert len(operator.asked) == 1


def test_the_tool_result_row_carries_the_lines(
    tmp_path: pathlib.Path, command: Callable[..., results.ExecResult | results.MetricResult]
) -> None:
    got = command(_unlisted("pypi.org"), approver=_Operator("no"))
    rows = [json.loads(line) for line in (tmp_path / "run" / "logs.jsonl").read_text().splitlines()]
    (row,) = [r for r in rows if r["type"] == "tool.result"]
    line = "refused pypi.org:443: not in sandbox.hosts; not approved."
    assert row["network"] == list(got.network) == [line]


@pytest.mark.parametrize(
    ("now", "asked", "line"),
    [
        (True, 0, "refused pypi.org:443: not in sandbox.hosts; not approved."),
        (False, 1, _allowed("pypi.org")),
    ],
)
def test_an_immediate_stop_skips_the_ask(
    tmp_path: pathlib.Path,
    command: Callable[..., results.ExecResult | results.MetricResult],
    now: bool,
    asked: int,
    line: str,
) -> None:
    """A stop marked `now` asks nothing and records nothing; a stop after the turn still asks."""
    session_dir = tmp_path / "run"
    session_dir.mkdir(exist_ok=True)
    assert ipc.request_stop(session_dir, "turn", now=now)
    operator = _Operator("session")
    got = command(_unlisted("pypi.org"), approver=operator)
    assert len(operator.asked) == asked
    assert got.network == (line,)
    assert ipc_approvals.standing_answer(session_dir, "host.pypi.org") == ("" if now else "session")


def test_the_count_line_follows_the_cap() -> None:
    taken = host_gate.Taken(seen=(proxy.Refusal("a.test", 80, "port 80 is not served"),), more=3)
    assert host_gate.lines(taken, {}) == (
        "refused a.test:80: port 80 is not served.",
        "and 3 more refused connections",
    )


# Who is asked when: the run's own approver, unchanged.


def _approver(
    session_dir: pathlib.Path, answer: str | None
) -> tuple[operator_prompts.OperatorPrompts, list[journal.Event]]:
    """The run's gate over its real approver; a front-end writes `answer` once the ask shows."""
    rows: list[journal.Event] = []

    def emit(event: journal.Event) -> None:
        rows.append(event)
        if answer is not None and isinstance(event, journal_operator.ApprovalPrompt):
            ipc_approvals.write_answer(session_dir, event.id, answer)

    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir), journal=emit, session_dir=session_dir
    )
    return prompts, rows


def _ask(session_dir: pathlib.Path, prompts: operator_prompts.OperatorPrompts) -> host_gate.Verdict:
    return host_gate.check(
        "pypi.org",
        "Allow host: pypi.org, wanted inside this run's sandbox",
        sandbox=_sandbox(),
        session_dir=session_dir,
        prompts=prompts,
        answers=host_gate.COMMAND_ANSWERS,
        call_id=1,
    )


def _sources(rows: list[journal.Event]) -> list[str]:
    return [r.source for r in rows if isinstance(r, journal_operator.ApprovalAnswer)]


def test_an_attached_front_end_is_asked(tmp_path: pathlib.Path) -> None:
    process.register_frontend(tmp_path, os.getpid())
    prompts, rows = _approver(tmp_path, "session")
    assert _ask(tmp_path, prompts).allowed
    assert _sources(rows) == ["frontend"]


def test_detached_wait_parks_until_a_front_end_answers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    ipc_approvals.set_away_mode(tmp_path, "wait")
    prompts, rows = _approver(tmp_path, "session")
    assert _ask(tmp_path, prompts).allowed
    assert _sources(rows) == ["await-frontend"]
    (asked,) = (r.id for r in rows if isinstance(r, journal_operator.ApprovalPrompt))
    assert f"waiting on {asked}" in capsys.readouterr().err


def test_detached_deny_refuses_without_asking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    ipc_approvals.set_away_mode(tmp_path, "deny")
    prompts, rows = _approver(tmp_path, None)
    assert _ask(tmp_path, prompts) == host_gate.Verdict(allowed=False)
    assert _sources(rows) == ["away-deny"]


def test_detached_approve_opens_no_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`approve` grants `command`; the host's ask still parks for an answer."""
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    frontend.settle_away_mode(tmp_path, config_model.Config(), can_ask=False)
    assert ipc_approvals.session_allow_set(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert not host_gate.door(_sandbox(), host_gate.Noted(), tmp_path).allowed("pypi.org")
    prompts, rows = _approver(tmp_path, "no")
    assert _ask(tmp_path, prompts) == host_gate.Verdict(allowed=False)
    assert _sources(rows) == ["await-frontend"]


def test_an_unattended_machine_state_refuses_without_asking(tmp_path: pathlib.Path) -> None:
    instance, state = tmp_path / "inst", tmp_path / "inst" / "1-agent"
    state.mkdir(parents=True)
    bridges = agent._build_machine_bridges(
        instance, state, event_log.EventSink(state / "logs.jsonl")
    )
    assert _ask(state, bridges.prompts) == host_gate.Verdict(allowed=False)


def test_mcp_serve_has_no_operator_and_reads_no_stdin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_stdin(*_a: object) -> str:
        pytest.fail("the ask read stdin, which carries the MCP protocol")

    monkeypatch.setattr(builtins, "input", no_stdin)
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    server = ui_mcp_server.MCPServer(
        root=tmp_path, config=cfg, isolation="none", stdin=mock.Mock(), stdout=mock.Mock()
    )
    try:
        d = server._dispatcher
        access = d._jail_access("run_command")
        session = mock.Mock(spec=jail_session.JailSession)

        def _run(argv: tuple[str, ...], **_kw: Any) -> kinds.CommandResult:
            access.noted.refused(_unlisted("pypi.org"))
            return kinds.CommandResult(
                argv=argv, returncode=1, stdout="", stderr="", duration_s=0.1
            )

        session.run.side_effect = _run
        with mock.patch.object(d, "_command_access", dataclasses.replace(access, session=session)):
            got = server._h_run_in_sandbox({"argv": ["pip", "download", "requests"]})
    finally:
        server._dispatcher.close()
    assert got["network"] == ["refused pypi.org:443: not in sandbox.hosts; not approved."]


# A `y` pressed on the ask.


def test_y_on_the_ask_answers_nothing_at_the_terminal_and_denies_at_the_bridge() -> None:
    choices = keymap.offered(host_gate.COMMAND_ANSWERS, host=True)
    assert [c.label for c in choices] == ["allow host", "deny", "deny host", "deny unlisted"]
    assert keymap.approval_prompt_suffix(choices) == (
        "[N/a/d]  (a = allow host for this session, d = deny host for this session, "
        "unlisted = deny unlisted for this session): "
    )
    assert keymap.answer_for("y", choices) is None
    assert ipc_approvals.record_answer(None, "yes", "host.pypi.org", host_gate.COMMAND_ANSWERS) == (
        ipc_approvals.Verdict(approved=False, standing=False)
    )


def test_acp_offers_the_four_answers_and_no_allow_once() -> None:
    offered, standing = acp_frontend._options(host_gate.COMMAND_ANSWERS, "host.pypi.org")
    assert standing
    assert offered == {
        "allow host": "session",
        "deny": "no",
        "deny host": "session-deny",
        "deny unlisted": "deny-unlisted",
    }
