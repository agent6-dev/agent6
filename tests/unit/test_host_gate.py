# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The host gate: the list, the session's answers by host, and the ask `fetch` puts."""

from __future__ import annotations

import json
import os
import pathlib
import re
import socket
from typing import Any

import pytest

from agent6 import portable
from agent6.app import frontend
from agent6.app.parallel import relay
from agent6.config import model as config_model
from agent6.sandbox import proxy
from agent6.sessions import event_log, ipc_approvals, journal, journal_operator
from agent6.tools import dispatch, fetch, host_gate, operator_prompts, tool_errors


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


def _run(
    tmp_path: pathlib.Path, operator: _Operator, sandbox: dict[str, Any] | None = None
) -> tuple[dispatch.ToolDispatcher, list[journal.Event]]:
    """A dispatcher whose session dir keeps the answers, and the journal its gate writes."""
    session_dir = tmp_path / "run"
    session_dir.mkdir(exist_ok=True)
    rows: list[journal.Event] = []
    prompts = operator_prompts.OperatorPrompts(
        approver=operator, journal=rows.append, session_dir=session_dir
    )
    cfg = config_model.Config.model_validate({"sandbox": sandbox or {}})
    d = dispatch.ToolDispatcher(
        root=tmp_path, config=cfg, isolation="full", prompts=prompts, session_dir=session_dir
    )
    return d, rows


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every URL `fetch` went on to read; nothing is resolved or dialled."""
    urls: list[str] = []

    def _read(checked: fetch.Checked) -> fetch.Fetched:
        urls.append(str(checked.url))
        return fetch.Fetched(url=str(checked.url), status=200, content_type="text/plain", body="")

    monkeypatch.setattr(fetch, "fetch_url", _read)
    return urls


def test_allow_host_answers_the_next_fetch_of_that_host_only(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    """An "allow host" stands for the host; another host is still asked about."""
    operator = _Operator("session", "no")
    d, _rows = _run(tmp_path, operator)
    d.dispatch("fetch", {"url": "https://docs.example/a"})
    d.dispatch("fetch", {"url": "https://DOCS.example./b"})
    with pytest.raises(
        tool_errors.ToolDeniedError, match=re.escape("fetch not approved for other.example")
    ):
        d.dispatch("fetch", {"url": "https://other.example/c"})
    assert [r.prompt for r in operator.asked] == [
        "Allow fetch: docs.example /a",
        "Allow fetch: other.example /c",
    ]
    assert fetched == ["https://docs.example/a", "https://docs.example./b"]


def test_deny_host_refuses_the_host_for_the_session_without_asking(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    operator = _Operator("session-deny")
    d, _rows = _run(tmp_path, operator)
    for _ in range(2):
        with pytest.raises(
            tool_errors.ToolDeniedError,
            match=re.escape(
                "fetch refused for docs.example: the operator denied this host for the session"
            ),
        ):
            d.dispatch("fetch", {"url": "https://docs.example/a"})
    assert len(operator.asked) == 1
    assert fetched == []


_UNLISTED_DENIED = "the operator denied unlisted hosts for the session"


def test_deny_unlisted_refuses_every_unlisted_host_without_asking(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    """After "deny unlisted", a host off the list is refused unasked; a listed host still passes."""
    operator = _Operator("deny-unlisted")
    d, _rows = _run(tmp_path, operator, {"hosts": ["pypi.org"]})
    for host in ("docs.example", "other.example", "[2606:4700::1111]"):
        with pytest.raises(
            tool_errors.ToolDeniedError,
            match=re.escape(f"fetch refused for {host.strip('[]')}: {_UNLISTED_DENIED}"),
        ):
            d.dispatch("fetch", {"url": f"https://{host}/a"})
    d.dispatch("fetch", {"url": "https://pypi.org/simple/"})
    assert len(operator.asked) == 1
    assert (tmp_path / "run" / "approvals" / "session.deny.host").is_file()
    assert fetched == ["https://pypi.org/simple/"]


def test_deny_unlisted_stands_only_from_a_hosts_ask_that_offered_it(
    tmp_path: pathlib.Path,
) -> None:
    """Elsewhere the answer is a plain deny: no other prompt can write the hosts' marker."""
    elsewhere = (
        ("host.pypi.org", ipc_approvals.SCOPE_ANSWERS),
        ("command", fetch.ANSWERS),
        (None, fetch.ANSWERS),
    )
    for scope, offered in elsewhere:
        verdict = ipc_approvals.record_answer(tmp_path, "deny-unlisted", scope, offered)
        assert verdict == ipc_approvals.Verdict(approved=False, standing=False), scope
    assert not (tmp_path / "approvals").exists()
    verdict = ipc_approvals.record_answer(tmp_path, "deny-unlisted", "host.pypi.org", fetch.ANSWERS)
    assert verdict == ipc_approvals.Verdict(approved=False, standing=True)
    assert [p.name for p in (tmp_path / "approvals").iterdir()] == ["session.deny.host"]


def test_allow_reads_this_url_once(tmp_path: pathlib.Path, fetched: list[str]) -> None:
    operator = _Operator("yes", "no")
    d, _rows = _run(tmp_path, operator)
    d.dispatch("fetch", {"url": "https://docs.example/a"})
    with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
        d.dispatch("fetch", {"url": "https://docs.example/a"})
    assert len(operator.asked) == 2


def test_the_ask_lists_its_answers_and_names_the_hosts_scope(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    """The journal row says what a front-end offers; a literal IPv6 host has the scope `host`."""
    operator = _Operator("no", "no")
    d, rows = _run(tmp_path, operator)
    for url in ("https://Docs.Example./a", "https://[2606:4700::1111]/a"):
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch("fetch", {"url": url})
    prompts = [row for row in rows if isinstance(row, journal_operator.ApprovalPrompt)]
    assert [(p.scope, p.answers) for p in prompts] == [
        ("host.docs.example", ("yes", "session", "no", "session-deny", "deny-unlisted")),
        ("host", ("yes", "no")),
    ]


def test_an_unlisted_host_under_deny_is_refused_and_never_resolved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _resolver(*_a: object, **_k: object) -> list[object]:
        pytest.fail("an unlisted host must not be looked up")

    monkeypatch.setattr(socket, "getaddrinfo", _resolver)
    operator = _Operator()
    d, _rows = _run(tmp_path, operator, {"hosts": ["pypi.org"], "hosts_unlisted": "deny"})
    with pytest.raises(
        tool_errors.ToolDeniedError,
        match=re.escape('it is not in sandbox.hosts and sandbox.hosts_unlisted is "deny"'),
    ):
        d.dispatch("fetch", {"url": "https://payload.attacker.example/x"})
    assert operator.asked == []


def test_deny_with_no_listed_host_withholds_fetch(tmp_path: pathlib.Path) -> None:
    withheld, _ = _run(tmp_path, _Operator(), {"hosts_unlisted": "deny"})
    offered, _ = _run(tmp_path, _Operator(), {"hosts_unlisted": "deny", "hosts": ["pypi.org"]})
    assert "fetch" not in withheld.available_tool_names()
    with pytest.raises(tool_errors.ToolError, match=re.escape("sandbox.hosts is empty")):
        withheld.dispatch("fetch", {"url": "https://pypi.org/x"})
    assert "fetch" in offered.available_tool_names()


def test_an_answer_for_a_host_is_one_memory_for_every_tool(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    """A host answer given on one tool's ask answers the other tool's, both ways."""
    operator = _Operator("session", "session-deny")
    d, _rows = _run(tmp_path, operator)

    def check(host: str) -> host_gate.Verdict:
        return host_gate.check(
            host,
            f"Allow host: {host}",
            sandbox=d.config.sandbox,
            session_dir=tmp_path / "run",
            prompts=d.tool_context().prompts,
            answers=("session", "no", "session-deny"),
            call_id=None,
        )

    assert check("pypi.org").allowed
    d.dispatch("fetch", {"url": "https://pypi.org/simple/"})
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch("fetch", {"url": "https://files.example/x"})
    assert check("files.example") == host_gate.Verdict(
        allowed=False, refusal="the operator denied this host for the session"
    )
    assert len(operator.asked) == 2
    assert fetched == ["https://pypi.org/simple/"]


def test_a_start_at_a_terminal_drops_allow_host_and_keeps_deny_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fetched: list[str]
) -> None:
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    operator = _Operator("session", "session-deny", "no")
    d, _rows = _run(tmp_path, operator)
    d.dispatch("fetch", {"url": "https://docs.example/a"})
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch("fetch", {"url": "https://other.example/a"})
    frontend.settle_away_mode(tmp_path / "run", config_model.Config(), can_ask=True)
    with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
        d.dispatch("fetch", {"url": "https://docs.example/a"})
    with pytest.raises(tool_errors.ToolDeniedError, match="denied this host for the session"):
        d.dispatch("fetch", {"url": "https://other.example/a"})
    assert len(operator.asked) == 3


def test_deny_unlisted_outlasts_a_start_at_a_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fetched: list[str]
) -> None:
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    operator = _Operator("deny-unlisted")
    d, _rows = _run(tmp_path, operator)
    with pytest.raises(tool_errors.ToolDeniedError, match=re.escape(_UNLISTED_DENIED)):
        d.dispatch("fetch", {"url": "https://docs.example/a"})
    frontend.settle_away_mode(tmp_path / "run", config_model.Config(), can_ask=True)
    with pytest.raises(tool_errors.ToolDeniedError, match=re.escape(_UNLISTED_DENIED)):
        d.dispatch("fetch", {"url": "https://other.example/a"})
    assert len(operator.asked) == 1


def test_approve_while_away_opens_no_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fetched: list[str]
) -> None:
    """`AGENT6_DETACHED_AWAY=approve` grants the commands and MCP servers; a host still asks."""
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    operator = _Operator("no")
    d, _rows = _run(tmp_path, operator)
    frontend.settle_away_mode(tmp_path / "run", config_model.Config(), can_ask=False)
    assert ipc_approvals.session_allow_set(tmp_path / "run", ipc_approvals.COMMAND_SCOPE)
    with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
        d.dispatch("fetch", {"url": "https://docs.example/a"})
    assert len(operator.asked) == 1


def test_a_childs_host_ask_reaches_the_run_and_its_answer_covers_a_sibling(
    tmp_path: pathlib.Path,
) -> None:
    """The run's "allow host" answers the next child's ask of that host without asking."""
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    operator = _Operator("session")
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir)
    ask = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow fetch: docs.example /a",
        "answers": list(ipc_approvals.SCOPE_ANSWERS),
        "scope": "host.docs.example",
    }
    for name in ("first", "second"):
        child = tmp_path / name
        child.mkdir()
        events = [{"type": "session.start", "mode": "run", "user_task": "t"}, ask]
        (child / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": name}))
        (child / "worker.pid").write_text(f"{os.getpid()}\nturn")
        relay.ChildWatch(prompts, parent_dir)(child, f"child {name}", "waiting")
        assert (ipc_approvals.approvals_path(child) / "approval-1.answer").read_text() == "session"
    (asked,) = operator.asked
    assert asked.prompt == "[child first] Allow fetch: docs.example /a"
    assert (asked.scope, asked.answers) == ("host.docs.example", ipc_approvals.SCOPE_ANSWERS)


def test_a_childs_deny_unlisted_answers_the_next_childs_host_ask(tmp_path: pathlib.Path) -> None:
    """The run's "deny unlisted" refuses a sibling's ask of another host; a command still asks."""
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    operator = _Operator("deny-unlisted", "yes")
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir)
    asks = (
        ("first", "Allow fetch: docs.example /a", "host.docs.example", fetch.ANSWERS),
        ("second", "Allow fetch: other.example /a", "host.other.example", fetch.ANSWERS),
        ("third", "Allow run_command: ls", "command", ipc_approvals.SCOPE_ANSWERS),
    )
    written = []
    for name, line, scope, answers in asks:
        child = tmp_path / name
        child.mkdir()
        ask = {
            "type": "approval.prompt",
            "id": "approval-1",
            "prompt": line,
            "answers": list(answers),
            "scope": scope,
        }
        events = [{"type": "session.start", "mode": "run", "user_task": "t"}, ask]
        (child / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": name}))
        (child / "worker.pid").write_text(f"{os.getpid()}\nturn")
        relay.ChildWatch(prompts, parent_dir)(child, f"child {name}", "waiting")
        written.append((ipc_approvals.approvals_path(child) / "approval-1.answer").read_text())
    assert written == ["deny-unlisted", "deny-unlisted", "yes"]
    assert [r.prompt for r in operator.asked] == [
        "[child first] Allow fetch: docs.example /a",
        "[child third] Allow run_command: ls",
    ]


def test_an_allowed_host_is_refused_after_deny_unlisted(
    tmp_path: pathlib.Path, fetched: list[str]
) -> None:
    """Every host off the list is refused after "deny unlisted", one allowed earlier included."""
    operator = _Operator("session", "deny-unlisted")
    d, _rows = _run(tmp_path, operator)
    d.dispatch("fetch", {"url": "https://docs.example/a"})
    with pytest.raises(tool_errors.ToolDeniedError, match=re.escape(_UNLISTED_DENIED)):
        d.dispatch("fetch", {"url": "https://other.example/a"})
    with pytest.raises(tool_errors.ToolDeniedError, match=re.escape(_UNLISTED_DENIED)):
        d.dispatch("fetch", {"url": "https://docs.example/b"})
    assert len(operator.asked) == 2
    assert (tmp_path / "run" / "approvals" / "session.allow.host.docs.example").is_file()
    assert fetched == ["https://docs.example/a"]


def test_nothing_writes_an_allow_for_the_scope_host(tmp_path: pathlib.Path) -> None:
    """A literal host's ask offers one call's answers, and its scope takes no standing answer."""
    for answer in ("session", "session-deny"):
        verdict = ipc_approvals.record_answer(
            tmp_path, answer, ipc_approvals.UNLISTED_HOSTS_SCOPE, ipc_approvals.ONE_CALL_ANSWERS
        )
        assert verdict == ipc_approvals.Verdict(approved=False, standing=False), answer
        # Offered anyway, a standing answer for the scope covers the one call only.
        assert not ipc_approvals.record_answer(
            tmp_path, answer, ipc_approvals.UNLISTED_HOSTS_SCOPE, fetch.ANSWERS
        ).standing
    assert not (tmp_path / "approvals").exists()


def test_a_childs_literal_host_ask_after_deny_unlisted_is_not_put_to_the_operator(
    tmp_path: pathlib.Path,
) -> None:
    """A child's fetch of an address after the run's "deny unlisted" was put to the operator."""
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    ipc_approvals.record_answer(parent_dir, "deny-unlisted", "host.docs.example", fetch.ANSWERS)
    operator = _Operator()
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir)
    child = tmp_path / "child"
    child.mkdir()
    ask = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow fetch: 2606:4700::1111 /a",
        "answers": list(ipc_approvals.ONE_CALL_ANSWERS),
        "scope": ipc_approvals.UNLISTED_HOSTS_SCOPE,
    }
    events = [{"type": "session.start", "mode": "run", "user_task": "t"}, ask]
    (child / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": "child"}))
    (child / "worker.pid").write_text(f"{os.getpid()}\nturn")
    relay.ChildWatch(prompts, parent_dir)(child, "child", "waiting")
    assert (
        ipc_approvals.approvals_path(child) / "approval-1.answer"
    ).read_text() == "deny-unlisted"
    assert operator.asked == []


def _child(
    tmp_path: pathlib.Path, name: str, watch: relay.ChildWatch
) -> tuple[pathlib.Path, operator_prompts.OperatorPrompts]:
    """A child session's gate, whose ask the run's watch relays when the child waits on it."""
    child = tmp_path / name
    child.mkdir()
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    (child / "logs.jsonl").write_text(json.dumps(start) + "\n")
    (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": name}))
    (child / "worker.pid").write_text(f"{os.getpid()}\nturn")

    def approver(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        watch(child, f"child {name}", "waiting")
        return operator_prompts.ApprovalAnswer(
            ipc_approvals.read_answer(child, request.id, timeout_s=0.0) or "no", "frontend"
        )

    sink = event_log.EventSink(child / "logs.jsonl")
    return child, operator_prompts.OperatorPrompts(
        approver=approver, journal=sink.emit, session_dir=child
    )


def _command_ask(
    host: str, child: pathlib.Path, prompts: operator_prompts.OperatorPrompts
) -> host_gate.Verdict:
    """The ask a child's `run_command` puts about a host its proxy refused."""
    return host_gate.check(
        host,
        f"Allow host: {host}, wanted inside this run's sandbox",
        sandbox=config_model.Config().sandbox,
        session_dir=child,
        prompts=prompts,
        answers=host_gate.COMMAND_ANSWERS,
        call_id=1,
    )


def _door(child: pathlib.Path) -> proxy.Policy:
    return host_gate.door(config_model.Config().sandbox, host_gate.Noted(), child)


def test_allow_host_on_the_run_opens_its_childrens_doors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sibling's door read its own answers, so the run's allow refused its first connection."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    operator = _Operator("session")
    watch = relay.ChildWatch(
        operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir), parent_dir
    )
    first, first_gate = _child(tmp_path, "first", watch)
    second, _second_gate = _child(tmp_path, "second", watch)
    for child in (first, second):
        ipc_approvals.share_standing_answers(child, parent_dir)
    assert not _door(first).allowed("pypi.org")
    assert _command_ask("pypi.org", first, first_gate).allowed
    assert _door(first).allowed("pypi.org"), "the child's rerun is let through"
    assert _door(second).allowed("pypi.org"), "the sibling's first connection is let through"
    (asked,) = operator.asked
    assert asked.prompt == "[child first] Allow host: pypi.org, wanted inside this run's sandbox"
    assert (asked.scope, asked.answers) == ("host.pypi.org", host_gate.COMMAND_ANSWERS)


def test_deny_unlisted_on_the_run_covers_a_childs_command(tmp_path: pathlib.Path) -> None:
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    operator = _Operator("deny-unlisted")
    watch = relay.ChildWatch(
        operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir), parent_dir
    )
    first, first_gate = _child(tmp_path, "first", watch)
    second, second_gate = _child(tmp_path, "second", watch)
    denied = host_gate.Verdict(allowed=False, refusal=_UNLISTED_DENIED)
    assert _command_ask("a.test", first, first_gate) == denied
    assert _command_ask("b.test", second, second_gate) == denied
    assert len(operator.asked) == 1
    assert ipc_approvals.standing_answer(second, "host.c.test") == "deny-unlisted"
    assert not _door(second).allowed("b.test")


def test_deny_unlisted_on_the_run_closes_a_host_its_child_was_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child kept its own "allow host" after the run's operator denied unlisted hosts."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    operator = _Operator("session", "deny-unlisted")
    run_gate = operator_prompts.OperatorPrompts(approver=operator, session_dir=parent_dir)
    child, child_gate = _child(tmp_path, "child", relay.ChildWatch(run_gate, parent_dir))
    ipc_approvals.share_standing_answers(child, parent_dir)
    assert _command_ask("pypi.org", child, child_gate).allowed
    assert _door(child).allowed("pypi.org")
    denied = host_gate.Verdict(allowed=False, refusal=_UNLISTED_DENIED)
    assert _command_ask("files.pythonhosted.org", parent_dir, run_gate) == denied
    assert not _door(child).allowed("pypi.org")
    assert _command_ask("pypi.org", child, child_gate) == denied
    assert len(operator.asked) == 2
