# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An editor picks the model and the effort of a session's next prompts."""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
from typing import Any

import pytest

from agent6 import paths
from agent6.app import execution, run
from agent6.app import frontend as app_frontend
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop_snapshot
from agent6.models import cache
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.acp import rpc, runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from tests.acp import schema_check

_CONFIG = """
[agent6]
config_version = 1

[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"

[models.default]
model = "anthropic/default-model"

[models.worker]
model = "anthropic/worker-model"
effort = "low"
"""

_EFFORTS = ["inherit", "auto", "off", "low", "medium", "high", "xhigh", "max"]


class _Editor:
    """An ACP connection whose frames are read back from its output."""

    def __init__(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        self.config = tmp_path / "cfg.toml"
        self.config.write_text(_CONFIG, encoding="utf-8")
        # What each provider's cached listing offers, beside the roles' own models.
        self.cached = {"anthropic": ["other-model"]}

        def _cached(name: str) -> list[str]:
            return list(self.cached.get(name, ()))

        monkeypatch.setattr(cache, "cached_models", _cached)
        self._out = io.BytesIO()
        self.server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=self._out)
        self.server.client_capabilities = app_frontend.FrontendCapabilities(can_ask=True)
        self.bridge = runner.RunBridge(server=self.server, config_paths=(self.config,))
        self.sessions = self.bridge.sessions()
        self.server.sessions = self.sessions

    def frames(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self._out.getvalue().splitlines()]

    def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send one request and return its reply frame."""
        line = json.dumps({"jsonrpc": "2.0", "id": 7, "method": method, "params": params})
        self.server._handle(line.encode())
        return next(frame for frame in reversed(self.frames()) if frame.get("id") == 7)

    def new(self, cwd: pathlib.Path) -> tuple[str, list[dict[str, Any]]]:
        result = self.call("session/new", {"cwd": str(cwd)})["result"]
        assert not schema_check.errors("NewSessionResponse", result), result
        return result["sessionId"], result["configOptions"]

    def set(self, session_id: str, config_id: str, value: str) -> dict[str, Any]:
        params = {"sessionId": session_id, "configId": config_id, "value": value}
        assert not schema_check.errors("SetSessionConfigOptionRequest", params)
        return self.call("session/set_config_option", params)


def _repo(path: pathlib.Path) -> pathlib.Path:
    path.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    (path / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "seed.txt"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return path


def _unconfined(*_a: object, **_k: object) -> str:
    return "none"


def _nothing(*_a: object, **_k: object) -> None:
    return None


def _current(options: list[dict[str, Any]]) -> dict[str, str]:
    return {option["id"]: option["currentValue"] for option in options}


def _recorded_run(repo: pathlib.Path, session_id: str, **manifest: Any) -> pathlib.Path:
    """Write a run an editor can resume: a manifest and a resume snapshot."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    record = {
        "version": 0,
        "session_id": session_id,
        "mode": "run",
        "user_task": "t",
        "base_sha": head,
        "base_branch": "main",
        "run_branch": f"agent6/{session_id}",
        **manifest,
    }
    (session_dir / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
    snapshot: dict[str, Any] = {
        "version": loop_snapshot.SNAPSHOT_VERSION,
        "observed": None,
        "messages": [],
        "tool_calls": 0,
        "next_turn": 1,
        "root_task_id": None,
        "original_task": "t",
        "verify_command": [],
    }
    (session_dir / "loop_state.json").write_text(json.dumps(snapshot), encoding="utf-8")
    return session_dir


def test_a_new_session_offers_the_model_and_the_effort_as_complete_lists(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model list is the one every front-end's picker offers; the current route is in it."""
    editor = _Editor(tmp_path, monkeypatch)

    _session_id, options = editor.new(_repo(tmp_path / "repo"))

    model, effort = options
    assert (model["id"], model["category"], model["type"]) == ("model", "model", "select")
    assert model["currentValue"] == "anthropic/worker-model"
    assert [choice["value"] for choice in model["options"]] == [
        "anthropic/default-model",
        "anthropic/other-model",
        "anthropic/worker-model",
    ]
    assert (effort["id"], effort["category"], effort["type"]) == (
        "effort",
        "thought_level",
        "select",
    )
    assert effort["currentValue"] == "inherit"
    assert [choice["value"] for choice in effort["options"]] == _EFFORTS
    reply, _commands = editor.frames()
    assert "modes" not in reply["result"]  # an ACP session only opens runs


@pytest.mark.parametrize("version", [1, 2])
def test_options_preview_and_initial_picks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """A preview opens nothing and setup applies only the supported initial values."""
    editor = _Editor(tmp_path, monkeypatch)
    with editor.config.open("a") as config:
        config.write("[mcp]\nenabled = true\nacp_stdio_servers = true\n")
    editor.call("initialize", {"protocolVersion": version})
    repo = _repo(tmp_path / "repo")
    params = {"cwd": str(repo)}
    recorded = {"driver": {"provider": "anthropic", "model": "recorded-model"}}
    _recorded_run(repo, "run-BBBB22", models=recorded)
    existing = params | {"sessionId": "run-BBBB22"}
    fresh = editor.call("session/options", params)["result"]
    saved = editor.call("session/options", existing)["result"]
    assert fresh["configOptions"][0]["currentValue"] == "anthropic/worker-model"
    assert saved["configOptions"][0]["currentValue"] == "anthropic/recorded-model"
    assert not editor.sessions._by_id and len(editor.frames()) == 3
    missing = editor.call("session/options", params | {"sessionId": "gone"})
    assert missing["error"]["code"] == -32002
    tag = {"type": "id"} if version == 2 else {}
    high = {**tag, "configId": "effort", "value": "high"}
    picks = [
        high,
        {**tag, "configId": "model", "value": "unavailable"},
        {"configId": "unknown", "type": "boolean", "value": False},
    ]
    server: dict[str, Any] = {"name": "local", "command": "/bin/true", "args": [], "env": []}
    if version == 2:
        server["type"] = "stdio"
    setup = {"configOptions": picks, "mcpServers": [server]}
    new = editor.call("session/new", params | setup)["result"]
    assert editor.sessions.get(new).mcp_servers
    assert [o["currentValue"] for o in new["configOptions"]] == ["anthropic/worker-model", "high"]
    method = "session/load" if version == 1 else "session/resume"
    picks[1] = {"configId": "model", "type": "boolean", "value": True}
    opened = editor.call(method, existing | setup)["result"]
    assert [o["currentValue"] for o in opened["configOptions"]] == [
        "anthropic/recorded-model",
        "high",
    ]
    assert not any(
        f.get("params", {}).get("update", {}).get("sessionUpdate") == "config_option_update"
        for f in editor.frames()
    )
    session = editor.sessions.get(existing)
    servers = session.mcp_servers
    before = session.config_options
    assert editor.call("session/options", existing)["result"] == opened
    assert session.config_options is before
    assert servers and session.mcp_servers is servers


@pytest.mark.parametrize("version", [1, 2])
def test_initial_picks_are_validated_before_mutation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    editor.call("initialize", {"protocolVersion": version})
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-AAAA11")
    params = {"cwd": str(repo), "sessionId": "run-AAAA11"}
    pick = {"type": "id", "configId": "effort", "value": "high"}
    invalid: list[Any] = [
        {},
        [0],
        [pick, pick],
        [pick, {}],
        [pick | {"value": False}],
        [pick | {"type": "boolean"}],
        [pick | {"configId": 5}],
    ]
    if version == 2:
        invalid.append([{"configId": "effort", "value": "high"}])
    for entries in invalid:
        reply = editor.call("session/new", {"cwd": str(repo), "configOptions": entries})
        assert reply["error"]["code"] == -32602
    assert not editor.sessions._by_id
    editor.call("session/resume", params)
    count = len(editor.frames())
    bad = editor.call("session/resume", params | {"configOptions": [pick, {}]})
    assert bad["error"]["code"] == -32602 and len(editor.frames()) == count + 1
    assert editor.sessions.get(params).effort is None


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("field", ["additionalDirectories", "configOptions", "mcpServers"])
def test_a_null_setup_list_reads_as_an_omitted_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, field: str, version: int
) -> None:
    """A null `configOptions` was refused, while a null in the other two lists read as empty."""
    editor = _Editor(tmp_path, monkeypatch)
    editor.call("initialize", {"protocolVersion": version})
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-AAAA11")
    new = {"cwd": str(repo)}
    resume = new | {"sessionId": "run-AAAA11"}
    for method, params in (("session/new", new), ("session/resume", resume)):
        null = editor.call(method, params | {field: None})
        omitted = editor.call(method, params)
        assert null["result"]["configOptions"] == omitted["result"]["configOptions"]


def test_a_set_option_answers_with_the_complete_list(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    session_id, before = editor.new(_repo(tmp_path / "repo"))

    result = editor.set(session_id, "effort", "high")["result"]

    assert not schema_check.errors("SetSessionConfigOptionResponse", result), result
    assert _current(result["configOptions"]) == {
        "model": "anthropic/worker-model",
        "effort": "high",
    }
    assert [o["options"] for o in result["configOptions"]] == [o["options"] for o in before]
    picked = editor.set(session_id, "model", "anthropic/other-model")["result"]
    assert _current(picked["configOptions"]) == {
        "model": "anthropic/other-model",
        "effort": "high",
    }
    back = editor.set(session_id, "effort", "inherit")["result"]
    assert _current(back["configOptions"])["effort"] == "inherit"


@pytest.mark.parametrize(
    ("config_id", "value", "why"),
    [
        ("mode", "run", "unknown config option 'mode'; this session offers: model, effort"),
        ("model", "anthropic/no-such", "is not one of the 3 values 'model' offers"),
        ("effort", "extreme", "is not one of the 8 values 'effort' offers"),
    ],
)
def test_an_unknown_option_or_value_is_refused_with_the_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, config_id: str, value: str, why: str
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    session_id, _options = editor.new(_repo(tmp_path / "repo"))

    error = editor.set(session_id, config_id, value)["error"]

    assert error["code"] == -32602 and why in error["message"]
    session = editor.sessions.get({"sessionId": session_id})
    assert (session.model, session.effort) == ("", None)


def test_only_the_model_and_the_effort_are_set_while_a_prompt_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any other option is refused, and the reply says when it applies."""
    editor = _Editor(tmp_path, monkeypatch)
    session_id, _options = editor.new(_repo(tmp_path / "repo"))
    session = editor.sessions.get({"sessionId": session_id})
    session.execution_live = True

    error = editor.set(session_id, "mode", "plan")["error"]
    assert error["code"] == -32602
    assert "a prompt is running on this session" in error["message"]
    assert "applies from the next prompt" in error["message"]

    # The prompt waits for another session's: its execution still reads the picks as its flags.
    values = _current(editor.set(session_id, "effort", "high")["result"]["configOptions"])
    assert values["effort"] == "high"
    assert (session.effort, session.asked) == ("high", False)
    assert "is not one of the" in editor.set(session_id, "effort", "huge")["error"]["message"]


def test_two_sessions_do_not_share_a_pick(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    first, _ = editor.new(repo)
    second, _ = editor.new(repo)

    editor.set(first, "model", "anthropic/other-model")
    editor.set(first, "effort", "max")

    untouched = editor.set(second, "effort", "inherit")["result"]["configOptions"]
    assert _current(untouched) == {"model": "anthropic/worker-model", "effort": "inherit"}
    assert _current(editor.set(first, "effort", "max")["result"]["configOptions"]) == {
        "model": "anthropic/other-model",
        "effort": "max",
    }


def _worker(cfg: config_model.Config) -> tuple[str, str | None]:
    """Return the route and effort the config builds the worker's provider with."""
    role = cfg.models.resolve("worker")
    assert role is not None
    return f"{role.provider}/{role.model}", role.effort


def test_a_new_run_starts_under_the_picked_model_and_effort(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config handed to the run is the one its worker is built from."""
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    started: list[tuple[tuple[str, str | None], object]] = []

    def _run_task(cfg: config_model.Config, _task: str, **kw: Any) -> int:
        started.append((_worker(cfg), kw.get("model")))
        return 0

    monkeypatch.setattr(run, "run_task", _run_task)
    plain, _ = editor.new(repo)
    picked, _ = editor.new(repo)
    editor.set(picked, "model", "anthropic/other-model")
    editor.set(picked, "effort", "high")

    for session_id in (plain, picked):
        session = editor.sessions.get({"sessionId": session_id})
        assert editor.bridge.run(session, "do the thing") == "end_turn"

    assert started == [
        (("anthropic/worker-model", "low"), None),
        (("anthropic/other-model", "high"), "anthropic/other-model"),
    ]


def test_a_resumed_run_is_built_with_the_picked_model_and_effort(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pick reaches the config the resumed execution runs, and no config file is written."""
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    session_dir = _recorded_run(repo, "run-AAAA11")
    built: list[tuple[str, str | None]] = []

    def _execution(cfg: config_model.Config, *_a: object, **_k: object) -> execution.ExecutionEnd:
        built.append(_worker(cfg))
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    params = {"sessionId": "run-AAAA11", "cwd": str(repo)}
    opened = editor.call("session/resume", params)["result"]
    assert not schema_check.errors("ResumeSessionResponse", opened), opened
    assert _current(opened["configOptions"]) == {
        "model": "anthropic/worker-model",
        "effort": "inherit",
    }
    session = editor.sessions.get(params)

    assert editor.bridge.run(session, "carry on") == "end_turn"
    editor.set("run-AAAA11", "model", "anthropic/other-model")
    editor.set("run-AAAA11", "effort", "high")
    assert editor.bridge.run(session, "and again") == "end_turn"

    assert built == [("anthropic/worker-model", "low"), ("anthropic/other-model", "high")]
    # The record every surface reads names the pick as the execution's own, not a layer's.
    driver = sessions_manifest.read_manifest(session_dir).models.driver
    assert driver is not None
    assert (driver.model, driver.effort, driver.effort_source) == ("other-model", "high", "flag")
    assert editor.config.read_text(encoding="utf-8") == _CONFIG
    assert not list(pathlib.Path(os.environ["XDG_CONFIG_HOME"]).rglob("*.toml"))
    assert not list(paths.state_dir(repo).glob("*.toml"))


def test_a_loaded_session_shows_the_route_its_run_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume replays the recorded route, so that is the one the picker shows."""
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    recorded = {"driver": {"provider": "anthropic", "model": "recorded-model"}}
    _recorded_run(repo, "run-BBBB22", models=recorded)

    loaded = editor.call("session/load", {"sessionId": "run-BBBB22", "cwd": str(repo)})["result"]

    assert not schema_check.errors("LoadSessionResponse", loaded), loaded
    model = loaded["configOptions"][0]
    assert model["currentValue"] == "anthropic/recorded-model"
    assert "anthropic/recorded-model" in [choice["value"] for choice in model["options"]]


def test_an_option_agent6_changed_is_told_to_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's provider preflight caches the listing, so the model list grows without a set."""
    editor = _Editor(tmp_path, monkeypatch)
    session_id, before = editor.new(_repo(tmp_path / "repo"))

    def _run_task(*_a: object, **_k: object) -> int:
        editor.cached["anthropic"] = ["other-model", "newly-listed-model"]
        return 0

    monkeypatch.setattr(run, "run_task", _run_task)
    session = editor.sessions.get({"sessionId": session_id})

    assert editor.bridge.run(session, "do the thing") == "end_turn"
    assert editor.bridge.run(session, "once more") == "end_turn"

    told = [
        frame["params"]
        for frame in editor.frames()
        if frame.get("method") == "session/update"
        and frame["params"]["update"]["sessionUpdate"] == "config_option_update"
    ]
    assert len(told) == 1, "an unchanged list is not sent again"
    assert not schema_check.errors("SessionNotification", told[0]), told[0]
    options = told[0]["update"]["configOptions"]
    assert [o["id"] for o in options] == [o["id"] for o in before]
    assert "anthropic/newly-listed-model" in [c["value"] for c in options[0]["options"]]
    assert editor.set(session_id, "effort", "low")["result"]["configOptions"][0] == options[0]


_ROLES = """
[models.small]
model = "anthropic/small-model"
effort = "low"

[models.deep]
model = "anthropic/deep-model"
effort = "high"
"""
_MODELS = [
    {"value": f"anthropic/{name}-model", "name": f"anthropic/{name}-model"}
    for name in ("deep", "default", "other", "small", "worker")
]


class _Runs:
    """Executions that end at once, after the start row the real one journals.

    Attributes:
        built: The worker's route and effort of each execution, and the role that names its keys.
        refuses: End before the start row, as a refusal does.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.built: list[tuple[str, str | None, str]] = []
        self.refuses = False

        def _execution(
            cfg: config_model.Config,
            layout: sessions_layout.SessionLayout,
            *_a: object,
            execution_id: str,
            **_k: object,
        ) -> execution.ExecutionEnd:
            self.built.append((*_worker(cfg), cfg.models.driver_role("worker")))
            if not self.refuses:
                row = {"type": "session.resume", "mode": "run", "execution_id": execution_id}
                with layout.logs_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row) + "\n")
            return execution.ExecutionEnd(2 if self.refuses else 0)

        monkeypatch.setattr(execution, "run_execution", _execution)
        monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
        monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)


def _role(value: str, description: str) -> dict[str, str]:
    return {"value": value, "name": value, "description": description}


def test_the_model_option_lists_the_added_roles_and_a_session_runs_as_a_picked_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The option listed models only, and showed the model of a session that ran as a role."""
    editor = _Editor(tmp_path, monkeypatch)
    editor.config.write_text(_CONFIG + _ROLES, encoding="utf-8")
    runs = _Runs(monkeypatch)
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-AAAA11")
    params = {"sessionId": "run-AAAA11", "cwd": str(repo)}
    opened = editor.call("session/resume", params)["result"]
    assert not schema_check.errors("ResumeSessionResponse", opened), opened
    roles = [_role("deep", "anthropic/deep-model"), _role("small", "anthropic/small-model")]
    before = {
        "id": "model",
        "name": "Model",
        "description": "The role you added or the provider/model the session runs.",
        "category": "model",
        "type": "select",
        "currentValue": "anthropic/worker-model",
        "options": [*roles, *_MODELS],
    }
    assert opened["configOptions"][0] == before
    assert editor.new(repo)[1][0] == before

    picked = editor.set("run-AAAA11", "model", "small")["result"]["configOptions"][0]
    assert picked == {**before, "currentValue": "small"}
    session = editor.sessions.get(params)
    assert editor.bridge.run(session, "carry on") == "end_turn"
    assert runs.built == [("anthropic/small-model", "low", "small")]
    assert editor.bridge.config_options(session)[0]["currentValue"] == "small"
    assert session.model == ""  # the record holds it: no later prompt picks it again

    def small() -> str:
        """Return the description of the role in the option as it is now."""
        listed = editor.bridge.config_options(session)[0]["options"]
        return next(choice["description"] for choice in listed if choice["value"] == "small")

    # The role names another model by now; the session keeps the one it recorded, and says so.
    assert small() == "anthropic/small-model"
    moved = _ROLES.replace("small-model", "other-model")
    editor.config.write_text(_CONFIG + moved, encoding="utf-8")
    assert small() == "anthropic/small-model, as recorded"
    assert editor.bridge.run(session, "and again") == "end_turn"
    assert runs.built[-1] == ("anthropic/small-model", "low", "small")
    editor.set("run-AAAA11", "model", "small")
    assert small() == "anthropic/other-model", "what the next prompt runs"
    assert editor.bridge.run(session, "on its new model") == "end_turn"
    assert runs.built[-1] == ("anthropic/other-model", "low", "small")
    assert small() == "anthropic/other-model"


def test_a_new_run_keeps_the_role_its_first_prompt_picked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    editor.config.write_text(_CONFIG + _ROLES, encoding="utf-8")
    runs = _Runs(monkeypatch)
    session_id, _options = editor.new(_repo(tmp_path / "repo"))
    editor.set(session_id, "model", "deep")
    session = editor.sessions.get({"sessionId": session_id})

    assert editor.bridge.run(session, "do the thing") == "end_turn"

    assert runs.built == [("anthropic/deep-model", "high", "deep")]
    assert session.model == ""
    assert editor.bridge.config_options(session)[0]["currentValue"] == "deep"


def test_a_prompt_refused_before_its_execution_leaves_the_pick(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    editor.config.write_text(_CONFIG + _ROLES, encoding="utf-8")
    runs = _Runs(monkeypatch)
    runs.refuses = True
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-AAAA11")
    params = {"sessionId": "run-AAAA11", "cwd": str(repo)}
    editor.call("session/resume", params)
    editor.set("run-AAAA11", "model", "anthropic/other-model")
    session = editor.sessions.get(params)

    with pytest.raises(rpc.RpcError):
        editor.bridge.run(session, "carry on")

    assert session.model == "anthropic/other-model"
    assert editor.bridge.config_options(session)[0]["currentValue"] == "anthropic/other-model"
    runs.refuses = False
    assert editor.bridge.run(session, "carry on") == "end_turn"
    assert session.model == ""


@pytest.mark.parametrize(
    ("role", "config", "description"),
    [
        ("tester", _CONFIG + _ROLES, "not in the config"),
        ("reviewer", _CONFIG + _ROLES, "anthropic/recorded-model, as recorded"),
        ("tester", "[models", "anthropic/recorded-model"),
    ],
)
def test_a_recorded_role_the_list_would_not_hold_is_in_it_as_the_current_value(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    config: str,
    description: str,
) -> None:
    """One the config lost, a built-in one, and one no config that loads can speak for."""
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    driver = {"provider": "anthropic", "model": "recorded-model"}
    _recorded_run(repo, "run-CCCC33", models={"driver": driver, "driver_role": role})
    params = {"sessionId": "run-CCCC33", "cwd": str(repo)}
    editor.call("session/resume", params)
    editor.config.write_text(config, encoding="utf-8")

    model = editor.bridge.config_options(editor.sessions.get(params))[0]

    assert model["currentValue"] == role
    entry = next(choice for choice in model["options"] if choice["value"] == role)
    assert entry == _role(role, description)
    values = [choice["value"] for choice in model["options"] if "description" in choice]
    assert values == (["tester"] if config == "[models" else sorted(["deep", "small", role]))


def test_a_recorded_session_lists_the_roles_of_its_own_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next prompt runs under the recorded preset, so its roles are the ones to pick."""
    editor = _Editor(tmp_path, monkeypatch)
    preset = '[presets.team.models.tester]\nmodel = "anthropic/tester-model"\n'
    editor.config.write_text(_CONFIG + preset, encoding="utf-8")
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-DDDD44", harness={"preset": "team", "preset_source": "flag"})
    opened = editor.call("session/resume", {"sessionId": "run-DDDD44", "cwd": str(repo)})

    first = opened["result"]["configOptions"][0]["options"][0]
    assert first == _role("tester", "anthropic/tester-model")


def _effort(editor: _Editor, session: acp_session.Session) -> str:
    return editor.bridge.config_options(session)[1]["currentValue"]


def test_the_effort_option_shows_what_the_run_keeps_and_inherit_reads_the_config_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It read `inherit` after every prompt, though the run kept the effort it had recorded."""
    editor = _Editor(tmp_path, monkeypatch)
    editor.config.write_text(_CONFIG + _ROLES, encoding="utf-8")
    runs = _Runs(monkeypatch)
    repo = _repo(tmp_path / "repo")
    assert _current(editor.new(repo)[1])["effort"] == "inherit"  # nothing recorded or picked
    session_id = "run-AAAA11"
    _recorded_run(repo, session_id)
    params = {"sessionId": session_id, "cwd": str(repo)}
    editor.call("session/resume", params)
    session = editor.sessions.get(params)

    editor.set(session_id, "model", "small")
    picked = editor.set(session_id, "effort", "high")["result"]["configOptions"]
    assert _current(picked) == {"model": "small", "effort": "high"}
    assert editor.bridge.run(session, "do the thing") == "end_turn"
    assert runs.built == [("anthropic/small-model", "high", "small")]
    assert (session.effort, _effort(editor, session)) == (None, "high")

    # A later prompt sends no pick and keeps the record, whatever the config names by then.
    moved = _ROLES.replace("small-model", "other-model").replace('"low"', '"medium"')
    editor.config.write_text(_CONFIG + moved, encoding="utf-8")
    assert editor.bridge.run(session, "and again") == "end_turn"
    assert runs.built[-1] == ("anthropic/small-model", "high", "small")

    # `inherit` is a pick: the role's effort of now, on the model the session keeps.
    options = editor.set(session_id, "effort", "inherit")["result"]["configOptions"]
    assert _current(options) == {"model": "small", "effort": "inherit"}
    assert editor.bridge.run(session, "as configured") == "end_turn"
    assert runs.built[-1] == ("anthropic/small-model", "medium", "small")
    assert (session.effort, _effort(editor, session)) == (None, "medium")
    driver = sessions_manifest.read_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / session_id
    ).models.driver
    assert driver is not None
    assert (driver.effort, driver.effort_source) == ("medium", "flag (" + str(editor.config) + ")")
    editor.config.write_text(_CONFIG + _ROLES, encoding="utf-8")
    assert editor.bridge.run(session, "once more") == "end_turn"
    assert runs.built[-1] == ("anthropic/small-model", "medium", "small")


@pytest.mark.parametrize(
    ("driver", "shown"),
    [
        ({"effort": "high", "effort_source": "flag"}, "high"),
        ({"effort": None, "effort_source": "provider default"}, "auto"),
        ({}, "inherit"),  # an older record: its next prompt takes the config's
    ],
)
def test_an_opened_run_shows_the_effort_it_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, driver: dict[str, Any], shown: str
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    repo = _repo(tmp_path / "repo")
    route = {"provider": "anthropic", "model": "recorded-model"}
    _recorded_run(repo, "run-EEEE55", models={"driver": {**route, **driver}})
    params = {"sessionId": "run-EEEE55", "cwd": str(repo)}
    opened = editor.call("session/resume", params)["result"]["configOptions"]
    assert _current(opened)["effort"] == shown


def test_a_prompt_refused_before_its_execution_leaves_the_effort_pick(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    editor = _Editor(tmp_path, monkeypatch)
    runs = _Runs(monkeypatch)
    runs.refuses = True
    repo = _repo(tmp_path / "repo")
    _recorded_run(repo, "run-AAAA11")
    params = {"sessionId": "run-AAAA11", "cwd": str(repo)}
    editor.call("session/resume", params)
    editor.set("run-AAAA11", "effort", "max")
    session = editor.sessions.get(params)
    with pytest.raises(rpc.RpcError):
        editor.bridge.run(session, "carry on")
    assert (session.effort, _effort(editor, session)) == ("max", "max")
