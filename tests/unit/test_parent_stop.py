"""An operator stop during a dispatch, through the run and its child processes."""

from __future__ import annotations

import concurrent.futures
import functools
import json
import pathlib
import sys
import threading
from typing import Any

import pytest

from agent6 import child_records, paths
from agent6.app import stop
from agent6.app.parallel import child_runtime, launch
from agent6.app.parallel import results as parallel_results
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness.parallel import dispatch
from agent6.sessions import child_dispatch
from agent6.ui.cli import entry
from tests import launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as children_cli


def prepare(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a new repository and poll the real children at short intervals."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        child_runtime,
        "run_child_to_completion",
        functools.partial(child_runtime.run_child_to_completion, poll_interval_s=0.01),
    )
    return paths.state_dir(repo) / "sessions" / "runs" / "parent-AAAAAA"


def _end(directory: pathlib.Path) -> dict[str, Any]:
    events = [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]
    return next(event for event in reversed(events) if event["type"] == "session.stop")


@pytest.mark.parametrize("after_turn", [False, True])
def test_stop_during_child_call_and_sibling_import(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    after_turn: bool,
) -> None:
    """A late reply counts only after a plain stop. Both stops count the same live child."""
    parent = prepare(tmp_path, monkeypatch)
    repo = pathlib.Path.cwd()
    early = parent.with_name(f"{parent.name}-p1-l1")
    live = parent.with_name(f"{parent.name}-p2-l1")
    finished, calling, requested, closing = (threading.Event() for _ in range(4))
    answered = threading.Event()
    import_child = parallel_results.import_child
    close = dispatch.ParallelDispatcher.close
    ended_within = stop._ended_within

    # Exercise a provider that returns its reply despite the stop, not a watchdog abort.
    script = """
import runpy
from agent6.providers import openai
stream = openai.OpenAIProvider._call_streaming
def late_reply(self, **kwargs):
    kwargs['should_abort'] = None
    return stream(self, **kwargs)
openai.OpenAIProvider._call_streaming = late_reply
runpy.run_module('agent6.ui.cli.child_agent', run_name='__main__')
"""
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-P", "-E", "-c", script]
    )

    def hold_import(
        res: child_records.Launched, *args: Any, **kwargs: Any
    ) -> child_records.Imported:
        if res.session_dir == early:
            finished.set()
            assert closing.wait(45)
        if res.session_dir == live:
            answered.set()
        return import_child(res, *args, **kwargs)

    def close_dispatch(
        owner: dispatch.ParallelDispatcher, turn: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        closing.set()
        return close(owner, turn)

    def wait_after_request(directory: pathlib.Path, *args: Any) -> bool:
        if directory == live:
            requested.set()
        return ended_within(directory, *args)

    monkeypatch.setattr(parallel_results, "import_child", hold_import)
    monkeypatch.setattr(dispatch.ParallelDispatcher, "close", close_dispatch)
    monkeypatch.setattr(stop, "_ended_within", wait_after_request)
    stops: list[concurrent.futures.Future[stop.StopOutcome]] = []

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        task = children_cli._first_task(body)
        if "PARENT:" in task:
            if stops:
                return launch_env.FINISH
            if not children_cli._turn(body):
                return [("parallel", {"task": child}) for child in ("EARLY", "LIVE")]
            assert finished.wait(45) and calling.wait(45)
            stops.append(pool.submit(stop.stop_session, parent, after_turn=after_turn))
            if after_turn:
                assert stops[0].result().ok
                requested.set()
                assert answered.wait(45)
            else:
                assert requested.wait(45)
            return "waiting"
        if "EARLY" in task:
            if not children_cli._turn(body):
                return ("apply_edit", {"path": "early.txt", "new_string": "done\n"})
            return launch_env.FINISH
        calling.set()
        assert requested.wait(45)
        return ("finish_session", {"summary": "late answer"})

    with (
        concurrent.futures.ThreadPoolExecutor() as pool,
        launch_env.scripted_provider(reply_for=reply) as (url, _calls),
    ):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        options = ["--config", str(config)]
        code = entry.cli_main(
            [*options, "run", "--auto-approve", "--session-id", parent.name, "PARENT: split"]
        )
        output = capsys.readouterr()
        assert code == 130, output.out + output.err
        message = stops[0].result().message
        assert "with its 1 live child" in message
        assert _end(early)["reason"] == "finish_session"
        if after_turn:
            assert _end(live)["reason"] == "finish_session"
            assert _end(live)["summary"] == "late answer"
        summary = _end(parent)["summary"]
        assert summary.partition("live at stop: ")[2].split(";")[0] == live.name, summary
        assert f"live at stop: {live.name}" in output.out
        if after_turn:
            return
        assert _end(live)["reason"] == "steer_abort"
        assert _end(live)["stopped_by"] == "parent"
        assert "model reply discarded" in _end(live)["summary"]
        assert "late answer" not in (live / "logs.jsonl").read_text()
        assert not (repo / "early.txt").exists()
        assert entry.cli_main(["sessions", "list", "--children"]) == 0
        listing = capsys.readouterr().out
        assert "finished · not merged: parent stopped" in listing, listing
        assert f"child {early.name} finished: Local child completed." in output.out
        assert f"child {live.name} stopped on request" in output.out
        first, second = child_dispatch.read_records(parent)
        done, cut = first.children[0], second.children[0]
        assert done.end and (done.end.status, done.end.stopped_by) == ("finished", "")
        assert cut.end and (cut.end.status, cut.end.stopped_by) == ("stopped", "parent")
        assert done.merge is None
        assert entry.cli_main([*options, "resume", parent.name, "--auto-approve"]) == 0
        assert (repo / "early.txt").read_text() == "done\n"
        first, second = child_dispatch.read_records(parent)
        merged = first.children[0].merge
        assert merged and merged.status == "merged"
        held = second.children[0].merge
        assert held and held.status != "merged"
