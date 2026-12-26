# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The rules that each request of a running session states, read from the requests themselves.

A scripted model and a scripted operator drive real sessions. Something changes a rule while the
session runs. Each test compares the system prompt of the request before the change with the next
request's, and with that of one more request, which is the same again.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import pytest

from agent6 import directive, paths
from agent6.app import role_providers, stop
from agent6.context import memory
from agent6.harness import nudges
from agent6.prompts import loop, notices
from agent6.providers import provider_types
from agent6.sessions import ipc_approvals
from agent6.ui import directive_actions
from agent6.ui.cli import entry
from tests import child_env, launch_env
from tests.sandbox.test_run_commands_auto import _rows, _session
from tests.unit import test_children_cli as children_cli
from tests.unit import test_driver_change as driver_change
from tests.unit import test_harness
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_FULL = pytest.mark.needs_namespaces
# A change that no level decides is driven at `partial` too, which starts without namespaces.
_LEVELS = pytest.mark.parametrize("level", [pytest.param("full", marks=_FULL), "partial"])
_GATE = '["true"]'
_ALLOW, _ASK = 'run_commands = "allow"\n', 'run_commands = "ask"\n'
_CAREFUL = (
    '[models.careful]\nmodel = "p/m"\ndecompose = true\ntask_finish_retries = 1\nverify = "turn"\n'
)
_READ: launch_env.Reply = ("read_file", {"path": "README.md"})
_COMMAND: launch_env.Reply = ("run_command", {"argv": ["true"]})
_VERIFY: launch_env.Reply = ("run_verify_command", {})
_COMMAND_TOOLS = {"run_command", "run_metric_command", "run_verify_command"}
_REFUSED = "not approved: "

type _Step = launch_env.Reply | Callable[[], launch_env.Reply]
type _Drive = Callable[..., list[dict[str, Any]]]


def _start(verb: str = "run", *flags: str, name: str = "s-AAAAAA") -> tuple[str, ...]:
    return (verb, "--session-id", name, *flags, "Look around")


def _system(request: dict[str, Any]) -> str:
    return request["messages"][0]["content"]


def _tools(request: dict[str, Any]) -> set[str]:
    return {tool["function"]["name"] for tool in request["tools"]}


def _description(request: dict[str, Any], name: str) -> str:
    (tool,) = [t["function"] for t in request["tools"] if t["function"]["name"] == name]
    return tool["description"]


def _told(request: dict[str, Any]) -> str:
    """Return what a request holds after its system prompt."""
    return "\n".join(str(message.get("content")) for message in request["messages"][1:])


def _around(sent: list[dict[str, Any]]) -> tuple[str, str]:
    """Return the prompts before and after the first step, the second one sent twice."""
    before, after, again = map(_system, sent[:3])
    assert again == after
    return before, after


def _without(prompt: str, block: str) -> str:
    """Return a prompt with one of its blocks cut out; the prompt has that block."""
    cut, count = re.subn(rf"<{block}>\n.*?</{block}>\n\n", "", prompt, flags=re.DOTALL)
    assert count == 1
    return cut


def _types(line: str) -> Callable[[], launch_env.Reply]:
    """Return the step in which the operator types a line while the model's call is open."""

    def step() -> launch_env.Reply:
        done, said = directive_actions.submit_composer_line(_session(), line)
        assert done, said
        return _READ

    return step


def _stops() -> launch_env.Reply:
    """Let the operator stop the session after the turn whose call is open."""
    assert stop.stop_session(_session(), after_turn=True, request_only=True).ok
    return _READ


@pytest.fixture
def drive(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Drive]:
    """Return a runner of one command line that returns every request the session sent.

    `steps` are the model's replies in turn. One that is a function runs while the model's call is
    open, for what the operator does then. After the last step the model ends the session.
    `answers` are the operator's, one for each approval that the session asks for.
    """
    child_env.init_repo(tmp_path / "repo")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "wait")
    todo: Iterator[_Step] = iter(())
    given: list[str] = []
    read_answer = ipc_approvals.read_answer

    def answered(session_dir: pathlib.Path, prompt_id: str, **kwargs: Any) -> str | None:
        assert ipc_approvals.write_answer(session_dir, prompt_id, given.pop(0))
        return read_answer(session_dir, prompt_id, **kwargs)

    monkeypatch.setattr(ipc_approvals, "read_answer", answered)

    def reply(request: dict[str, Any]) -> launch_env.Reply:
        if request["messages"][-1]["content"].startswith(notices.Topic.RESTART.opener):
            return "A summary."
        if (step := next(todo, None)) is not None:
            return step() if callable(step) else step
        if "finish_planning" in _tools(request):
            return ("finish_planning", {"summary": "Planned.", "plan_markdown": "1. Do it."})
        return launch_env.FINISH if "finish_session" in _tools(request) else "Done."

    with launch_env.scripted_provider(reply_for=reply) as (url, sent):

        def run(
            argv: Sequence[str],
            config: str = "",
            *,
            steps: Iterable[_Step] = (),
            answers: Sequence[str] = (),
            level: str = "partial",
            gate: str = "[]",
            code: int = 0,
        ) -> list[dict[str, Any]]:
            nonlocal todo
            path = paths.global_config_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
                '[models.default]\nmodel = "p/m"\n[review]\nwhen = "never"\n'
                f"[harness.verify]\ncommand = {gate}\n"
                f'[sandbox]\nisolation = "{level}"\n{config}'
            )
            sent.clear()
            todo, given[:] = iter(steps), answers
            assert entry.run_guarded(lambda: entry.main(list(argv))) == code
            assert next(todo, None) is None and not given
            return list(sent)

        yield run


# --- a pick of the driver ----------------------------------------------------------------------


@_LEVELS
def test_a_picked_role_brings_its_rules_and_a_pick_back_the_first_prompt(
    drive: _Drive, level: str
) -> None:
    """The role's gate and finish rules ran while the prompt stated those of the first role."""
    steps = [_types("/model careful"), _READ, _types("/model default"), _READ]
    sent = drive(_start(), _ALLOW + _CAREFUL, steps=steps, level=level, gate=_GATE)
    first, careful, again, back, last = map(_system, sent)
    never, turn = (loop.V2_VERIFY_RUNS[w].format(retries=2, plural="s") for w in ("never", "turn"))
    assert careful == again != first
    assert careful == first.replace(loop.DAG_RULES_OPTIONAL, loop.dag_rules_block(True, 1)).replace(
        never, turn
    )
    assert "<decompose-first>" in careful
    assert "task is open: at most once for a subtask you added," in careful
    assert turn in careful
    assert back == last == first


class _Vendor:
    """Stand in for the client of a vendor that hosts a web search: it dials nothing.

    Its model reads a file at every call. `during` holds what the operator does while each is open.
    """

    def __init__(self, *during: Callable[[], object]) -> None:
        self.during = list(during)
        self.calls: list[dict[str, Any]] = []

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.calls.append(kwargs)
        self.during.pop(0)()
        tool_id = f"v{len(self.calls)}"
        return test_harness._tool_resp("read_file", {"path": "README.md"}, tool_id=tool_id)


@_LEVELS
def test_the_web_search_line_comes_and_goes_with_the_picked_entrys_offer(
    drive: _Drive, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """The provider's search was on offer in a request whose prompt did not say so."""
    vendor = _Vendor(lambda: None, _types("/model default"))
    build = role_providers.build_role_provider

    def built(cfg: Any, role: Any, **kwargs: Any) -> Any:
        hosted = cfg.models.resolve(role).provider == "vendor"
        return vendor if hosted else build(cfg, role, **kwargs)

    monkeypatch.setattr(role_providers, "build_role_provider", built)
    monkeypatch.setenv("VENDOR_KEY", "unused")
    config = (
        f"{_ALLOW}[models.searcher]\nmodel = 'vendor/claude-opus-5-6'\n"
        "[providers.vendor]\nbackend = 'anthropic'\napi_key_env = 'VENDOR_KEY'\n"
        "price_list_fallback = ''\nweb_search = true\n"
    )
    first, back, last = drive(
        _start(), config, steps=[_types("/model searcher"), _READ], level=level
    )
    offered, again = vendor.calls
    assert offered["web_search"] is again["web_search"] is True
    assert offered["system"] == again["system"] != _system(first)
    assert offered["system"].replace(loop.WEB_SEARCH_LINE + "\n", "") == _system(first)
    assert _system(back) == _system(last) == _system(first)


# --- a denial ----------------------------------------------------------------------------------


@_LEVELS
@pytest.mark.parametrize("control", ["agent6", "model"])
def test_deny_all_takes_the_commands_and_their_texts_out_of_one_request(
    drive: _Drive, level: str, control: str
) -> None:
    """The tools left while the prompt went on naming the gate, the network and `run_command`."""
    config = f'{_ASK}[git]\ncontrol = "{control}"\n'
    sent = drive(
        _start(),
        config,
        steps=[_COMMAND, _READ],
        answers=["session-deny"],
        level=level,
        gate=_GATE,
    )
    before, after = _around(sent)
    assert _tools(sent[0]) >= {"run_command", "run_verify_command"}
    assert not _tools(sent[1]) & _COMMAND_TOOLS
    texts = ["<verify-command>"]
    texts += [loop.NETWORK_RULE] if level == "full" else []
    texts += ["Commit your own work via `run_command`"] if control == "model" else []
    assert [text in before for text in texts] == [True] * len(texts)
    assert [text in after for text in texts] == [False] * len(texts)
    assert "verify-command>" not in after and "`run_command`" not in after
    quiet = drive(_start("run", "--no-commands", name="q-BBBBBB"), config, level=level, gate=_GATE)
    assert {_system(request) for request in quiet} == {after}


@_LEVELS
@pytest.mark.parametrize("verb", ["ask", "plan"])
def test_deny_all_takes_the_note_on_commands_out_of_an_ask_and_a_plan(
    drive: _Drive, level: str, verb: str
) -> None:
    sent = drive(
        _start(verb),
        _ASK,
        steps=[_COMMAND, _READ],
        answers=["session-deny"],
        level=level,
        gate=_GATE,
    )
    before, after = _around(sent)
    writable, protected = {
        "ask": (loop.READONLY_COMMAND_NOTE, loop.READONLY_COMMAND_NOTE_PROTECTED),
        "plan": (loop.READONLY_COMMAND_RULE, loop.READONLY_COMMAND_RULE_PROTECTED),
    }[verb]
    assert (protected if level == "full" else writable) in before
    assert "run_command" in _tools(sent[0]) and not _tools(sent[1]) & _COMMAND_TOOLS
    assert "run_command" not in after and "run_verify_command" not in after
    quiet = drive(_start(verb, name="q-BBBBBB"), 'run_commands = "deny"\n', level=level, gate=_GATE)
    assert {_system(request) for request in quiet} == {after}


@_FULL
def test_deny_all_takes_the_rules_on_the_listed_network_and_on_git_out(drive: _Drive) -> None:
    """The rule on the read-only `.git` stayed, though no command was left to meet it."""
    config = f'network = "listed"\n{_ASK}'
    sent = drive(_start(), config, steps=[_COMMAND, _READ], answers=["session-deny"], level="full")
    before, after = _around(sent)
    kept = _without(before, "no-verify-command")
    for rule in (loop.LISTED_NETWORK_RULE, loop.GIT_PROTECT_RULE):
        assert rule in before
        kept = kept.replace(rule, "")
    assert after == kept


@_LEVELS
def test_a_plain_no_to_the_gate_takes_its_tool_and_its_block_out(drive: _Drive, level: str) -> None:
    """The prompt went on naming a gate that nobody runs for the rest of the execution."""
    sent = drive(_start(), _ASK, steps=[_VERIFY, _READ], answers=["no"], level=level, gate=_GATE)
    before, after = _around(sent)
    assert _tools(sent[0]) - _tools(sent[1]) == {"run_verify_command"}
    assert after == _without(before, "verify-command")


@_LEVELS
def test_a_gate_refused_before_the_first_turn_is_in_no_request(drive: _Drive, level: str) -> None:
    """The harness asks first, so the first request read of a gate that was refused already."""
    config = f'{_ASK}[models.worker]\nverify = "finish"\n'
    gate = f"{_GATE}\nat_start = true"
    approved = drive(_start(), config, steps=[_READ], answers=["yes"], level=level, gate=gate)
    refused = drive(
        _start(name="q-BBBBBB"),
        config,
        steps=[_READ],
        answers=["no"],
        level=level,
        gate=gate,
        code=4,  # the gate that the role asks for at the finish judged nothing
    )
    assert "run_verify_command" in _tools(approved[0])
    for request in refused:
        assert "run_command" in _tools(request) and "run_verify_command" not in _tools(request)
        assert _system(request) == _without(_system(approved[0]), "verify-command")


@_LEVELS
def test_a_plain_no_to_the_automatic_metric_takes_a_sentence_out_of_its_block_and_its_tool(
    drive: _Drive, level: str
) -> None:
    """Both went on saying that the harness runs the metric, which it no longer does."""
    edit = ("apply_edit", {"path": "new.txt", "new_string": "new\n"})
    argv = _start("run", "--metric", "minimize -- echo 3")
    sent = drive(argv, _ASK, steps=[edit, _READ], answers=["no"], level=level)
    before, after = _around(sent)
    sentence = (
        "After an editing turn, or one where verify passed, the harness runs it unless\n"
        "the turn called it or its last reading covers the same tree, and reports the\n"
        'latest and best scores in a `<harness topic="metric">` block.\n'
    )
    assert before.count(sentence) == 1
    assert after == before.replace(sentence, "")
    described = [_description(request, "run_metric_command") for request in sent[:3]]
    alone = "Run the configured metric command. Returns the parsed score."
    also = " The harness also runs it after an editing turn that did not call it."
    assert described == [alone + also, alone, alone]


# --- the metric and the gate -------------------------------------------------------------------


@_LEVELS
def test_a_metric_set_and_unset_while_a_run_works_comes_and_goes(drive: _Drive, level: str) -> None:
    spec = "minimize -- echo 3"
    steps = [_types(f"/metric {spec}"), _READ, _types("/metric off"), _READ]
    sent = drive(_start(), _ALLOW, steps=steps, level=level)
    first, measured, again, unset, last = map(_system, sent)
    assert measured == again and _without(measured, "metric-command") == first
    assert '  argv: ["echo", "3"]\n' in measured
    assert unset == last == first
    words = f"{directive.METRIC_POLICY} The operator's current metric: {spec}"
    assert notices.render(notices.Topic.METRIC, words) in _told(sent[1])
    words = "No active metric. Disregard any earlier metric instructions."
    assert notices.render(notices.Topic.METRIC, words) in _told(sent[3])


@_LEVELS
def test_an_adopted_gate_is_named_and_a_dropped_one_gives_the_first_prompt_back(
    drive: _Drive, level: str
) -> None:
    """The next request had the tool while its prompt said that the run has no gate."""
    stated = '## Verify command\n\n```bash\nsh -c "exit 127"\n```\n'
    adopts = ("apply_edit", {"path": "AGENTS.md", "new_string": stated})
    steps = [adopts, _READ, _VERIFY, _READ]
    sent = drive(_start(), _ALLOW, steps=steps, level=level, gate='"auto"')
    first, adopted, again, dropped, last = map(_system, sent)
    offered = ["run_verify_command" in _tools(request) for request in sent]
    assert offered == [False, True, True, False, False]
    assert adopted == again and '  argv: ["sh", "-c", "exit 127"]\n' in adopted
    assert _without(adopted, "verify-command") == _without(first, "no-verify-command")
    assert dropped == last == first
    assert "A verify command was adopted: `sh -c exit 127`." in _told(sent[1])
    why = nudges.VERIFY_UNADOPTED_NOTICE.format(
        cmd="sh -c exit 127", why="exit 127, the command is not found"
    )
    assert why in _told(sent[3])


# --- a restart and a resume --------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _Change:
    """What changes a rule: the config of its session, the model's reply, the answer to it."""

    config: str
    step: _Step
    answers: tuple[str, ...] = ()


_PICK = _Change(_ALLOW + _CAREFUL, _types("/model careful"))
_DENY_ALL = _Change(_ASK, _COMMAND, ("session-deny",))
_NO_GATE = _Change(_ASK, _VERIFY, ("no",))


@_LEVELS
@pytest.mark.parametrize(
    ("line", "row"),
    [("/clear", "compact.cleared"), ("/compact", "compact.summarize.done")],
    ids=["clear", "compact"],
)
@pytest.mark.parametrize(
    "change", [_PICK, _DENY_ALL, _NO_GATE], ids=["pick", "deny all", "no to the gate"]
)
def test_a_restarted_conversation_keeps_the_rules_in_force(
    drive: _Drive, level: str, line: str, row: str, change: _Change
) -> None:
    """The refusal is no longer in the history, so only the prompt can tell the model."""
    sent = drive(
        _start(),
        f"{change.config}[compaction]\nkeep_recent_chars = 0\n",
        steps=[change.step, _types(line), _READ],
        answers=change.answers,
        level=level,
        gate=_GATE,
    )
    before, after, *later = map(_system, sent)
    assert after != before
    assert set(later) == {after}
    assert (_REFUSED in _told(sent[1])) == bool(change.answers)
    assert [seen["type"] for seen in _rows()].count(row) == 1
    assert _REFUSED not in _told(sent[-1])


@_LEVELS
@pytest.mark.parametrize(
    ("change", "flags", "kept"),
    [
        (_PICK, (), True),
        (_PICK, ("--model", "default"), False),
        (_DENY_ALL, (), True),
        (_NO_GATE, (), False),
    ],
    ids=["pick", "pick then a flag", "deny all", "no to the gate"],
)
def test_a_resume_states_the_rules_of_its_own_start(
    drive: _Drive, level: str, change: _Change, flags: tuple[str, ...], kept: bool
) -> None:
    """The session keeps its driver and "deny all"; a plain no ends with its execution."""
    sent = drive(
        _start(),
        change.config,
        steps=[change.step, _stops],
        answers=change.answers,
        level=level,
        gate=_GATE,
        code=130,
    )
    before, after = map(_system, sent)
    argv = ("resume", "s-AAAAAA", *flags, "--steer", "again")
    resumed = drive(argv, change.config, steps=[_READ], level=level, gate=_GATE)
    assert before != after
    assert {_system(request) for request in resumed} == {after if kept else before}
    assert bool(_tools(resumed[0]) & _COMMAND_TOOLS) == (change is not _DENY_ALL)


# --- one reading -------------------------------------------------------------------------------


@_LEVELS
def test_a_request_takes_its_tools_and_its_texts_from_one_reading_of_the_policy(
    drive: _Drive, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """Another process can write "deny all" at any time, also while a request is being built.

    The policy changes after `turn` readings since the last reply, for each `turn` until a request
    is sent before that many readings.
    """
    pathlib.Path("notes").mkdir()
    left = 10_000

    def policy(_resolved: str, _session_dir: pathlib.Path) -> str:
        nonlocal left
        left -= 1
        return "allow" if left >= 0 else "deny"

    def reading() -> Iterator[_Step]:
        nonlocal left
        turn = left = 0
        while left <= 0:
            turn += 1
            left = turn
            pathlib.Path("notes", f"{turn}.txt").write_text(f"{turn}\n")
            yield ("read_file", {"path": f"notes/{turn}.txt"})
        left = 10_000

    monkeypatch.setattr(ipc_approvals, "effective_run_commands", policy)
    # A run that can start children keeps the background tools without its commands.
    config = f'{_ASK}[git]\ncontrol = "model"\n[harness.parallel]\ntool = false\n'
    sent = drive(_start(), config, steps=reading(), level=level, gate=_GATE)
    offered = ["run_command" in _tools(request) for request in sent]
    assert {*offered} == {True, False}
    for commands, request in zip(offered, sent, strict=True):
        prompt = _system(request)
        for tool in ("read_background", "run_verify_command", "stop_background"):
            assert (tool in _tools(request)) == commands
        assert ("<verify-command>" in prompt) == commands
        assert ("Commit your own work via `run_command`" in prompt) == commands
        assert (loop.NETWORK_RULE in prompt) == (commands and level == "full")


# --- what changes nothing ----------------------------------------------------------------------


@_LEVELS
@pytest.mark.parametrize("line", ["", "/clear", "/compact"], ids=["plain", "clear", "compact"])
def test_a_run_sends_one_prompt_whatever_it_writes(drive: _Drive, level: str, line: str) -> None:
    """The files that the prompt states are read at the start of the execution alone."""
    root = pathlib.Path.cwd()
    written = {
        "AGENTS.md": "Use {}.\n",
        "base.md": "MY BASE {}. apply_edit, finish_session\n",
        "skills/tidy/SKILL.md": "---\nname: tidy\ndescription: Use {}.\n---\nTidy it.\n",
    }
    for name, text in written.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text.format("before"))
    facts = memory.memory_dir(paths.state_dir(root))
    memory.add(paths.state_dir(root), "early", "An early fact.")
    config = (
        f'{_ALLOW}[harness.prompt]\nsystem_prompt_file = "{root / "base.md"}"\n'
        f'[skills]\nextra_dirs = ["{root / "skills"}"]\n[git]\ndirty_tree = "include"\n'
    )
    edits: list[tuple[str, dict[str, Any]]] = [
        ("apply_edit", {"path": name, "kind": "overwrite", "new_string": text.format("after")})
        for name, text in written.items()
    ]
    new = {"kind": "create", "new_string": "New.\n"}
    edits += [("apply_edit", {"path": path, **new}) for path in ("new.txt", f"{facts}/fresh.md")]
    steps = [edits, _types(line) if line else _READ, _READ]
    sent = drive(_start(), config, steps=steps, level=level)
    assert (root / "new.txt").exists() and (facts / "fresh.md").exists()
    assert all((root / name).read_text() == text.format("after") for name, text in written.items())
    (prompt,) = {_system(request) for request in sent}
    assert len(sent) == 4 + (line == "/compact")
    assert prompt.startswith("MY BASE before.") and "Use before.\n" in prompt
    assert "- tidy — Use before." in prompt and "- early: An early fact." in prompt
    assert "new.txt" not in prompt and "fresh" not in prompt


@_LEVELS
def test_a_picked_effort_changes_no_byte_of_the_prompt(drive: _Drive, level: str) -> None:
    sent = drive(_start(), _ALLOW, steps=[_types("/effort high"), _READ], level=level, gate=_GATE)
    before, after = _around(sent)
    assert [request.get("reasoning", {}).get("effort") for request in sent] == [
        None,
        "high",
        "high",
    ]
    assert before == after


@_LEVELS
def test_a_plain_no_to_one_command_changes_no_byte_of_the_prompt(drive: _Drive, level: str) -> None:
    sent = drive(_start(), _ASK, steps=[_COMMAND, _READ], answers=["no"], level=level, gate=_GATE)
    before, after = _around(sent)
    assert _REFUSED in _told(sent[1])
    assert before == after and _tools(sent[0]) == _tools(sent[1])


# --- children ----------------------------------------------------------------------------------


def _careful_parent(endpoint: driver_change.Endpoint) -> None:  # noqa: F811
    """Offer the model its children, and the operator the role `careful` on the same model."""
    endpoint.write(_CAREFUL.replace("p/m", "anthropic/claude-base"))
    driver_change._with_children(endpoint)


def test_a_child_keeps_the_prompt_it_started_with_across_its_parents_pick(
    endpoint: driver_change.Endpoint,  # noqa: F811
) -> None:
    _careful_parent(endpoint)
    ready, changed = threading.Event(), threading.Event()
    child: list[str] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if driver_change._CHILD in children_cli._first_task(request):
            child.append(_system(request))
            ready.set()
            assert changed.wait(60)
            return launch_env.FINISH if len(child) > 1 else _READ
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 0:
            return ("parallel", {"task": driver_change._CHILD})
        if turn == 1:
            assert ready.wait(60)
            return driver_change.picking("s-AAAAAA", {"model": "careful"})(request)
        if turn == 2:
            changed.set()
            return ("read_background", {"id": ids[0], "wait_s": 60})
        return launch_env.FINISH

    endpoint.script.extend([route] * 12)
    driver_change.run()  # the task of the child stays open: its parent marks none here
    picked = [row["role"] for row in driver_change.journal() if row["type"] == "driver.set"]
    assert picked == ["careful"]
    assert len(child) == 2 and child[0] == child[1]
    assert "<decompose-first>" not in child[0]


def test_a_child_started_after_the_pick_reads_the_rules_of_the_picked_role(
    endpoint: driver_change.Endpoint,  # noqa: F811
) -> None:
    _careful_parent(endpoint)
    child: list[str] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if driver_change._CHILD in children_cli._first_task(request):
            child.append(_system(request))
            return launch_env.FINISH
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 0:
            return driver_change.picking("s-AAAAAA", {"model": "careful"})(request)
        if turn == 1:
            return ("parallel", {"task": driver_change._CHILD})
        return ("read_background", {"id": ids[0], "wait_s": 60}) if turn == 2 else launch_env.FINISH

    endpoint.script.extend([route] * 8)
    driver_change.run()  # the task of the child stays open: its parent marks none here
    (prompt,) = child
    assert loop.dag_rules_block(True, 1) in prompt


@pytest.mark.parametrize(
    ("pick", "worker", "ran"),
    [
        (
            {"model": "deep"},
            "worker: anthropic/claude-opus-5-6, effort high,",
            ("claude-opus-5-6", "high"),
        ),
        (
            {"model": "chatgpt/gpt-6.3-astra"},
            "worker: chatgpt/gpt-6.3-astra, effort the backend's default,",
            ("gpt-6.3-astra", None),
        ),
        (
            {"effort": "high"},
            "worker: anthropic/claude-base, effort high,",
            ("claude-base", "high"),
        ),
    ],
    ids=["role", "route", "effort"],
)
def test_the_parallel_tool_names_the_driver_that_a_child_started_now_runs(
    endpoint: driver_change.Endpoint,  # noqa: F811
    pick: dict[str, str],
    worker: str,
    ran: tuple[str, str | None],
) -> None:
    """It went on naming the driver of the start, while a new child ran the picked one."""
    driver_change._with_children(endpoint)
    parent: list[dict[str, Any]] = []
    child: list[dict[str, Any]] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if driver_change._CHILD in children_cli._first_task(request):
            child.append(request)
            return launch_env.FINISH
        parent.append(request)
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 0:
            return driver_change.picking("s-AAAAAA", pick)(request)
        if turn == 1:
            return ("parallel", {"task": driver_change._CHILD})
        return ("read_background", {"id": ids[0], "wait_s": 60}) if turn == 2 else launch_env.FINISH

    endpoint.script.extend([route] * 8)
    driver_change.run()  # the task of the child stays open: its parent marks none here
    before, after, again = (_description(request, "parallel") for request in parent[:3])
    first = "worker: anthropic/claude-base, effort the backend's default,"
    assert first in before and worker not in before
    assert worker in after and again == after
    assert roles.ran(child) == [ran]


def test_a_run_without_a_pick_sends_one_tool_list_while_its_child_works(
    endpoint: driver_change.Endpoint,  # noqa: F811
) -> None:
    driver_change._with_children(endpoint)
    lists: list[str] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if driver_change._CHILD in children_cli._first_task(request):
            return launch_env.FINISH
        lists.append(json.dumps(request["tools"]))
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 1:
            return ("parallel", {"task": driver_change._CHILD})
        return (
            _READ
            if turn == 0
            else ("read_background", {"id": ids[0], "wait_s": 60})
            if turn == 2
            else launch_env.FINISH
        )

    endpoint.script.extend([route] * 8)
    driver_change.run()  # the task of the child stays open: its parent marks none here
    assert len(lists) == 4 and len({*lists}) == 1
