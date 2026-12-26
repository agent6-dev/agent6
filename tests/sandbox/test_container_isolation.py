from __future__ import annotations

import json
import pathlib
import subprocess
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import environment_lease, stamps
from agent6.app import reporter as app_reporter
from agent6.app.session import runtime as session_runtime
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.harness import loop, run_chain
from agent6.sandbox import container
from agent6.sessions import event_log, layout, manifest
from agent6.tools import operator_prompts
from tests.sandbox import conftest
from tests.security import test_output_copies as copies
from tests.unit import test_harness
from tests.unit import test_verify_finish_gate as gate_tests


def test_a_prepared_container_run_settles_its_lease_through_the_dispatcher(
    target: conftest.Target, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one emitter: the dispatcher reports the lease's outcome after the session closed."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    root = target.discovery.target.host_root
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    monkeypatch.setenv("A6_PROBE", "host-only")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "container",
                "run_commands": "allow",
                "pass_env": ["A6_PROBE"],
            },
            "container": {"exec": list(target.discovery.exec)},
            "review": {"when": "never"},
        }
    )
    state_dir = paths.state_dir(root)
    saved = layout.SessionLayout(state_dir, "container-run")
    saved.ensure()
    stamps.write_manifest(saved.manifest_path, manifest.SessionManifest(session_id="container-run"))
    notes: list[str] = []
    reporter = app_reporter.Reporter(out=notes.append, err=notes.append)
    access = session_runtime.prepare_container_execution(
        cfg,
        root,
        session_runtime.container_options(cfg),
        state_dir=state_dir,
        session_id="container-run",
        execution_id="e1",
        reporter=reporter,
    )
    assert access.session is not None and access.session.target is not None
    key = environment_lease.lease_key(
        environment_lease.selector(root, session_runtime.container_options(cfg))
    )
    assert access.session.target.lifecycle_ref == key
    assert any("opaque exec prefix" in note for note in notes), notes
    lease = environment_lease.read_lease(state_dir, key)
    assert lease is not None and lease.owner is None
    assert [b.session_id for b in lease.borrowers] == ["container-run"]
    events = event_log.EventSink(saved.logs_path)
    tools = session_runtime.build_session_tools(
        cfg,
        cwd=root,
        state_dir=state_dir,
        layout=saved,
        isolation="none",
        mode="run",
        events=events,
        prompts=operator_prompts.OperatorPrompts(session_dir=saved.session_dir),
        loop_log=lambda _line: None,
        mcp_manager=None,
        rm_role=harness_config.RoleModel(provider="test", model="test"),
        command_access=access,
    )
    try:
        result = tools.dispatcher.run_setup(("/bin/sh", "-c", 'echo "${A6_PROBE-inside}"'))
        assert result.returncode == 0 and result.stdout == "inside\n"
    finally:
        tools.dispatcher.close()
    rows = [json.loads(line) for line in saved.logs_path.read_text().splitlines()]
    environments = [row for row in rows if row["type"] == "execution.environment"]
    assert len(environments) == 1
    # Behind an exec prefix nothing can look for the container, so the release claims no state.
    assert environments[0]["outcome"] == "unknown"
    assert environments[0]["reason"] == (
        "attached, not owned; behind container.exec its state is not observed"
    )
    targets = [row for row in rows if row["type"] == "execution.target"]
    assert targets and targets[0]["target"]["lifecycle_ref"] == key
    after = environment_lease.read_lease(state_dir, key)
    assert after is not None and after.borrowers == ()


def test_a_hidden_path_refusal_releases_the_lease(
    target: conftest.Target, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preparation that refuses after acquiring leaves no borrower behind."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    root = target.discovery.target.host_root
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "container", "hide_paths": [str(tmp_path / "secret")]},
            "container": {"exec": list(target.discovery.exec)},
        }
    )
    state_dir = paths.state_dir(root)
    options = session_runtime.container_options(cfg)
    try:
        session_runtime.prepare_container_execution(
            cfg, root, options, state_dir=state_dir, session_id="r", execution_id="e"
        )
    except container.ContainerMappingError as exc:
        assert "cannot be inspected" in str(exc)
    else:
        raise AssertionError("an uninspectable hidden path must refuse")
    lease = environment_lease.read_lease(
        state_dir, environment_lease.lease_key(environment_lease.selector(root, options))
    )
    assert lease is not None and lease.borrowers == ()


def test_a_container_run_copies_no_command_output(
    target: conftest.Target, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container's launcher takes no spawn socket: a cut names a path only `read_file` serves."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    root = target.discovery.target.host_root
    head = gate_tests._git_seed(root)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "container", "run_commands": "allow"},
            "container": {"exec": list(target.discovery.exec)},
            "harness": {"verify": {"command": []}},
            "review": {"when": "never"},
        }
    ).with_decompose("worker", "off")
    state_dir = paths.state_dir(root)
    saved = layout.SessionLayout(state_dir, "container-copies")
    saved.ensure()
    access = session_runtime.prepare_container_execution(
        cfg,
        root,
        session_runtime.container_options(cfg),
        state_dir=state_dir,
        session_id=saved.session_id,
        execution_id="e1",
    )
    assert access.output_copier is None
    events = event_log.EventSink(saved.logs_path)
    tools = session_runtime.build_session_tools(
        cfg,
        cwd=root,
        state_dir=state_dir,
        layout=saved,
        isolation="none",
        mode="run",
        events=events,
        prompts=operator_prompts.OperatorPrompts(session_dir=saved.session_dir),
        loop_log=lambda _line: None,
        mcp_manager=None,
        rm_role=harness_config.RoleModel(provider="test", model="test"),
        command_access=access,
    )
    rows, text = copies.seq("row", 30_000)
    provider = mock.MagicMock()
    provider.call.side_effect = [
        test_harness._tool_resp("run_command", {"argv": list(rows)}, tool_id="rows"),
        test_harness._tool_resp("finish_session", {"summary": "read"}, tool_id="finish"),
    ]
    harness = loop.Harness(
        chain=run_chain.RunChain(root, per_turn=False, base_sha=head),
        config=cfg,
        provider=provider,
        dispatcher=tools.dispatcher,
        events=events,
        max_turns=3,
    )
    try:
        harness.run("Print the rows.")
        assert access.session.target is not None
        temp = pathlib.Path(dict(access.session.target.environment.variables)["TMPDIR"])
        assert temp.is_dir() and not list(temp.rglob("agent6-outputs"))
    finally:
        tools.dispatcher.close()
    seen = copies.read(provider.call.call_args.kwargs["messages"])
    assert seen.cut("rows") == f"/agent6-outputs/{copies.digest(text)}.txt"
    assert not list(root.rglob("agent6-outputs"))
