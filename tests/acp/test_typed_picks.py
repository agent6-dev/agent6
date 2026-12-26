# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The model and the effort of an editor's session, set during a prompt and typed as one.

Each execution runs against the scripted provider, so its requests say what a pick changed.
"""

from __future__ import annotations

import io
import json
import pathlib
import time
from typing import Any, override

import pytest

from agent6 import paths
from agent6.app import frontend as app_frontend
from agent6.sessions import ipc_requests, layout
from agent6.ui.acp import runner
from agent6.ui.acp import server as acp_server
from tests import launch_env
from tests.acp import schema_check, test_config_options
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

Frame = dict[str, Any]
_GOES = "goes out with the next message"


class _Editor(test_config_options._Editor):
    """An editor on the repository and the global config of the scripted provider."""

    def __init__(self, version: int = 1) -> None:  # pyrefly: ignore[missing-super-call]
        self._out = io.BytesIO()
        self.server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=self._out)
        self.server.client_capabilities = app_frontend.FrontendCapabilities(can_ask=True)
        self.server.protocol_version = version
        self.bridge = runner.RunBridge(server=self.server)
        self.sessions = self.bridge.sessions()
        self.server.sessions = self.sessions
        params = {"cwd": str(pathlib.Path.cwd())}
        self.session_id: str = self.call("session/new", params)["result"]["sessionId"]
        self._next = 100

    @override
    def set(self, session_id: str, config_id: str, value: str) -> Frame:
        if self.server.protocol_version == 1:
            return super().set(session_id, config_id, value)
        params = {"sessionId": session_id, "configId": config_id, "value": value, "type": "id"}
        assert not schema_check.v2_errors("SetSessionConfigOptionRequest", params)
        return self.call("session/set_config_option", params)

    def prompt(self, text: str) -> list[Frame]:
        """Send a prompt, and return the frames up to the end of its turn."""
        self._next += 1
        before, params = len(self.frames()), {"sessionId": self.session_id}
        blocks = [{"type": "text", "text": text}]
        message = {"jsonrpc": "2.0", "id": self._next, "method": "session/prompt"}
        self.server._handle(
            json.dumps({**message, "params": {**params, "prompt": blocks}}).encode()
        )
        session = self.sessions.get(params)
        deadline = time.monotonic() + 60
        while session.is_running() or not any(
            frame.get("id") == self._next for frame in self.frames()
        ):
            assert time.monotonic() < deadline, "the prompt did not end"
            time.sleep(0.02)
        return self.frames()[before:]

    def values(self) -> tuple[str, str]:
        """Return the model and the effort that the editor holds, as last told."""
        options = self.sessions.get({"sessionId": self.session_id}).config_options
        return options[0]["currentValue"], options[1]["currentValue"]

    def run_dir(self) -> pathlib.Path:
        state = paths.state_dir(pathlib.Path.cwd())
        return layout.SessionLayout(state, self.session_id).session_dir

    def settings(self) -> list[dict[str, str]]:
        """Return what set the driver's keys at the start of each execution."""
        rows = (self.run_dir() / "logs.jsonl").read_text(encoding="utf-8").splitlines()
        return [
            {item["key"]: item["source"] for item in row["settings"]}
            for row in map(json.loads, rows)
            if row["type"] == "execution.settings"
        ]


def _updates(frames: list[Frame], kind: str) -> list[dict[str, Any]]:
    return [
        update
        for frame in frames
        if frame.get("method") == "session/update"
        and (update := frame["params"]["update"])["sessionUpdate"] == kind
    ]


def _told(frames: list[Frame]) -> list[tuple[str, str]]:
    """Return the model and the effort of each `config_option_update`."""
    return [
        (update["configOptions"][0]["currentValue"], update["configOptions"][1]["currentValue"])
        for update in _updates(frames, "config_option_update")
    ]


def test_a_set_during_a_prompt_applies_before_the_next_model_call(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """It was refused: the pick had to wait for the end of the run."""
    editor = _Editor()
    held: list[tuple[str, str]] = []
    queued: list[ipc_requests.DriverPick | None] = []

    def step(_request: dict[str, Any]) -> launch_env.Reply:
        for name, value in (("model", "deep"), ("effort", "max")):
            assert "result" in editor.set(editor.session_id, name, value)
            held.append(editor.values())
        queued.append(ipc_requests.waiting_driver_pick(editor.run_dir()))
        return ("read_file", {"path": "."})

    endpoint.script.append(step)
    frames = editor.prompt("Inspect it")
    assert held == [("deep", "inherit"), ("deep", "max")], "the waiting request is the value"
    assert queued == [ipc_requests.DriverPick("deep", "max", ("model deep", "effort max"))]
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-opus-5-6", "max")]
    assert ("deep", "max") in _told(frames), "the loop took the request"
    assert ipc_requests.waiting_driver_pick(editor.run_dir()) is None

    # The session keeps it: the next prompt sends no flag.
    editor.prompt("Go on")
    assert roles.ran(endpoint.calls) == [("claude-opus-5-6", "max")]
    assert editor.settings()[-1]["models.worker.model"] == "execution"


@pytest.mark.parametrize("version", [1, 2])
def test_a_model_pick_shows_the_effort_that_the_next_prompt_runs_at(
    endpoint: Endpoint,  # noqa: F811
    version: int,
) -> None:
    """It showed the effort of the last prompt, though a picked model takes its own role's."""
    editor = _Editor(version)

    def pick(name: str, value: str) -> tuple[str, str]:
        assert "result" in editor.set(editor.session_id, name, value)
        return editor.values()

    def sent(text: str) -> list[tuple[str, str | None]]:
        editor.prompt(text)
        return roles.ran(endpoint.calls)

    base = "anthropic/claude-base"
    assert pick("effort", "max") == (base, "max")
    assert (sent("Inspect it"), editor.values()) == ([("claude-base", "max")], (base, "max"))
    assert pick("model", "small") == ("small", "inherit")
    assert (sent("Go on"), editor.values()) == ([("gpt-6.1-terra", "low")], ("small", "low"))
    assert pick("model", base) == (base, "inherit")
    assert pick("effort", "high") == (base, "high")
    assert (sent("And again"), editor.values()) == ([("claude-base", "high")], (base, "high"))
    # Typed, the pick shows the same; a picked effort stays, also where the model comes second.
    assert _told(editor.prompt("/model small")) == [("small", "inherit")]
    assert _told(editor.prompt("/effort max")) == [("small", "max")]
    assert pick("model", "deep") == ("deep", "max")
    assert (sent("At last"), editor.values()) == ([("claude-opus-5-6", "max")], ("deep", "max"))


def test_inherit_during_a_prompt_takes_the_effort_of_the_role(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    editor = _Editor()
    editor.set(editor.session_id, "model", "small")
    editor.set(editor.session_id, "effort", "max")

    def step(_request: dict[str, Any]) -> launch_env.Reply:
        editor.set(editor.session_id, "effort", "inherit")
        waiting = ipc_requests.waiting_driver_pick(editor.run_dir())
        assert waiting is not None and waiting.typed == ("effort inherit",)
        return ("read_file", {"path": "."})

    endpoint.script.append(step)
    editor.prompt("Inspect it")
    assert roles.ran(endpoint.calls) == [("gpt-6.1-terra", "max"), ("gpt-6.1-terra", "low")]


@pytest.mark.parametrize("value", ["far", "anthropic/claude-base"])
def test_a_request_that_changes_nothing_gives_the_old_value_back(
    endpoint: Endpoint,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    """The loop refuses a role whose provider has no key, and skips a model that runs already."""
    monkeypatch.delenv("AGENT6_TEST_NO_KEY", raising=False)
    editor = _Editor()

    def step(_request: dict[str, Any]) -> launch_env.Reply:
        # The config on disk gains the role after the start, as an operator adds one.
        endpoint.write(
            '[providers.keyed]\nbackend = "openai"\nbase_url = "https://keyed.example/v1"\n'
            'api_key_env = "AGENT6_TEST_NO_KEY"\n[models.far]\nmodel = "keyed/m"\n'
        )
        assert "result" in editor.set(editor.session_id, "model", value)
        assert editor.values()[0] == value
        return ("read_file", {"path": "."})

    endpoint.script.append(step)
    frames = editor.prompt("Inspect it")
    assert roles.ran(endpoint.calls) == [("claude-base", None)] * 2
    assert editor.values()[0] == "anthropic/claude-base"
    assert _told(frames)[-1][0] == "anthropic/claude-base"
    rows = (editor.run_dir() / "logs.jsonl").read_text(encoding="utf-8")
    assert ('"directive.refused"' in rows) == (value == "far")


@pytest.mark.parametrize("version", [1, 2])
def test_a_line_between_two_prompts_picks_as_the_option_does(
    endpoint: Endpoint,  # noqa: F811
    version: int,
) -> None:
    """`/model small` was refused as an unknown command, and no prompt could pick `reviewer`."""
    editor = _Editor(version)
    unchanged: list[tuple[str, str]] = []
    for line, said, told in (
        ("/model", "model: anthropic/claude-base (config default)", unchanged),
        ("/model reviewer", f"model reviewer: {_GOES}", [("reviewer", "inherit")]),
        ("/Model small", f"model small: {_GOES}", [("small", "inherit")]),
        ("/effort max", f"effort max: {_GOES}", [("small", "max")]),
        ("/effort", "effort: max", unchanged),
    ):
        frames = editor.prompt(line)
        kind = "agent_message_chunk" if version == 1 else "agent_message"
        (message,) = _updates(frames, kind)
        content = message["content"] if version == 1 else message["content"][0]
        assert content["text"].strip() == f"[agent6] {said}"
        assert _told(frames) == told
        ended = next(i for i, frame in enumerate(frames) if "end_turn" in json.dumps(frame))
        updates = [i for i, f in enumerate(frames) if "config_option_update" in json.dumps(f)]
        assert all(ended < i for i in updates), "the turn ends, then the options follow"
    assert endpoint.calls == [] and not editor.run_dir().exists(), "no execution"
    for line, why in (
        ("/model tiny", '"tiny": no such role (roles: '),
        ("/effort hi", "'hi': /effort takes auto, off, low, medium, high, xhigh or max"),
    ):
        error = editor.prompt(line)[-1]["error"]
        assert error["code"] == -32602 and error["message"].startswith(why)
    refusal = (
        "/preset is not available over ACP, which has no preset option: set agent6.preset in the"
        " config"
    )
    for line in ("/preset quick", "/preset"):  # no run is recorded that a resume could take
        assert editor.prompt(line)[-1]["error"] == {"code": -32602, "message": refusal}
    editor.prompt("Inspect it")
    resume = f"{refusal}, or run agent6 resume {editor.run_dir().name} --preset "
    for line, name in (("/preset", "NAME"), ("/preset quick", "quick")):
        assert editor.prompt(line)[-1]["error"]["message"] == resume + name
    editor.prompt("/model reviewer")
    editor.prompt("Go on")
    editor.prompt("And again")
    assert roles.ran(endpoint.calls) == [
        ("gpt-6.1-terra", "max"),
        ("claude-base", None),
        ("claude-base", None),
    ]
    sources = [settings["models.worker.model"] for settings in editor.settings()]
    assert sources == ["flag", "flag", "execution"], "each pick stands once"
