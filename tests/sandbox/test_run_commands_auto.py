# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A start under `sandbox.run_commands = "auto"`, end to end: the jail, the journal, the refusal."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.sessions import layout, manifest
from agent6.ui.cli import entry
from tests import child_env, launch_env

_REMEDIES = (
    "  - no commands: sandbox.run_commands = 'deny' (or --no-commands on run, resume and fork)\n"
    "  - attended: start it from a terminal, or set an away-mode"
    " (AGENT6_DETACHED_AWAY=wait|deny|approve) so an absent operator's intent is known"
)
_WAITS = (
    "needs someone to answer, and this run has no TUI and no away-mode. Every command, the"
    " verify gate included, would wait forever.\n"
    "  - unattended: sandbox.run_commands = 'allow' (or --auto-approve)\n" + _REMEDIES
)
_FULL = pytest.mark.needs_namespaces


@pytest.fixture
def start(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., int]]:
    """Return a starter of a session with no terminal, no TUI and no away mode.

    Its model runs the given commands in order, `true` alone by default, then finishes. The
    starter's `results` holds what the model read of each command. The verb `resume` continues
    the session: its commands are those of the whole conversation, the ones that ran first.
    """
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    script: list[list[str]] = []
    results: list[str] = []

    def reply(request: dict[str, Any]) -> launch_env.Reply:
        tools = {tool["function"]["name"] for tool in request.get("tools", ())}
        read = [str(m["content"]) for m in request["messages"] if m.get("role") == "tool"]
        results[:] = read
        if "run_command" in tools and len(read) < len(script):
            return ("run_command", {"argv": script[len(read)]})
        if "finish_planning" in tools:
            return ("finish_planning", {"summary": "Planned.", "plan_markdown": "1. Do it."})
        return launch_env.FINISH if "finish_session" in tools else "Done."

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):

        def run(
            sandbox: str,
            verb: str = "run",
            *flags: str,
            commands: Sequence[list[str]] = (["true"],),
            task: str = "Run true",
        ) -> int:
            script[:] = commands
            config = paths.global_config_path()
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(
                f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
                '[models.default]\nmodel = "p/m"\n'
                f"[sandbox]\n{sandbox}"
                "[harness]\nmax_turns = 8\n[harness.verify]\ncommand = []\n"
                '[review]\nwhen = "never"\n'
            )
            argv = [verb, "--session-id", "s-AAAAAA", *flags, task]
            if verb == "resume":
                argv = [verb, "s-AAAAAA", *flags]
            return entry.run_guarded(lambda: entry.main(argv))

        run.results = results  # type: ignore[attr-defined]
        yield run


def _session(mode: str = "run") -> pathlib.Path:
    state = paths.state_dir(pathlib.Path.cwd())
    return layout.SessionLayout(state, "s-AAAAAA", subdir=kinds.session_bucket(mode)).session_dir


def _rows(mode: str = "run") -> list[dict[str, Any]]:
    text = (_session(mode) / "logs.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.mark.parametrize(
    "sandbox",
    [
        pytest.param('isolation = "full"\n', marks=_FULL, id="auto-at-full"),
        pytest.param('isolation = "full"\nnetwork = "listed"\n', marks=_FULL, id="auto-listed"),
        pytest.param('isolation = "partial"\nrun_commands = "allow"\n', id="allow-at-partial"),
    ],
)
def test_a_start_nobody_answers_runs_a_command_with_no_approval(
    start: Callable[..., int], sandbox: str
) -> None:
    """With the defaults at `full` a command runs unasked, and the record says `allow`."""
    assert start(sandbox) == 0
    rows = _rows()
    (ran,) = [row for row in rows if row["type"] == "tool.result" and row["name"] == "run_command"]
    assert ran["ok"] is True
    assert not [row["type"] for row in rows if row["type"].startswith("approval.")]
    assert manifest.read_manifest(_session()).policy.run_commands == "allow"


@pytest.mark.parametrize(
    ("sandbox", "lead"),
    [
        pytest.param(
            'isolation = "partial"\n',
            "sandbox.run_commands = 'auto' asks under isolation partial, network host. That ",
            id="auto-at-partial",
        ),
        pytest.param(
            'isolation = "full"\nnetwork = "host"\n',
            "sandbox.run_commands = 'auto' asks under isolation full, network host. That ",
            marks=_FULL,
            id="auto-on-the-host-network",
        ),
        pytest.param(
            'isolation = "partial"\nrun_commands = "ask"\n',
            "sandbox.run_commands = 'ask' ",
            id="ask-at-partial",
        ),
        pytest.param(
            'isolation = "full"\nrun_commands = "ask"\n',
            "sandbox.run_commands = 'ask' ",
            marks=_FULL,
            id="ask-at-full",
        ),
    ],
)
def test_a_start_nobody_answers_is_refused_where_commands_are_asked_for(
    start: Callable[..., int], capsys: pytest.CaptureFixture[str], sandbox: str, lead: str
) -> None:
    """The refusal is whole, and no session is left behind."""
    assert start(sandbox) == 2
    assert f"REFUSING: {lead}{_WAITS}\n" in capsys.readouterr().err
    assert not _session().exists()


@pytest.mark.parametrize(
    ("flag", "ran"), [("--auto-approve", True), ("--no-commands", False)], ids=["approve", "none"]
)
def test_the_two_flags_decide_a_start_under_auto_at_partial(
    start: Callable[..., int], flag: str, ran: bool
) -> None:
    """`--auto-approve` runs the command unasked; `--no-commands` withholds the tool."""
    assert start('isolation = "partial"\n', "run", flag) == 0
    rows = _rows()
    results = [row for row in rows if row["type"] == "tool.result" and row["name"] == "run_command"]
    assert [row["ok"] for row in results] == ([True] if ran else [])
    assert not [row["type"] for row in rows if row["type"].startswith("approval.")]
    stamped = manifest.read_manifest(_session()).policy.run_commands
    assert stamped == ("allow" if ran else "deny")
