from __future__ import annotations

import copy
import dataclasses
import io
import json
import os
import pathlib
from collections.abc import Callable
from typing import Any, override

import pytest

from agent6 import kinds, paths
from agent6.app import role_providers
from agent6.app.review import actions as review_actions
from agent6.app.review import directive as review_directive
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.harness import agents_md, loop, loop_snapshot
from agent6.harness.review import gate as review_gate
from agent6.providers import provider_types
from agent6.sessions import ipc, manifest
from agent6.ui import directive_actions
from agent6.ui.acp import prompt, runner, server
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import entry, session_prompt
from agent6.viewmodel import transcript
from tests import review_env
from tests.unit import test_review_directive_world as world_tests

pytestmark = pytest.mark.usefixtures("linked_worktrees")

_CONFIG = """
[sandbox]
isolation = "none"
run_commands = "deny"
[git]
dirty_tree = "include"
[models.default]
model = "p/m"
[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:1"
api_key_env = "PROBE_KEY"
[review]
when = "never"
"""


class ScriptedReview:
    """Capture the real model exchange and read the reviewed checkout before answering."""

    def __init__(self, on_first: Callable[[], None] = lambda: None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.on_first = on_first

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(kwargs["messages"]),
                "tools": [t.name for t in kwargs["tools"]],
                "system": kwargs.get("system", ""),
            }
        )
        if len(self.calls) == 1:
            self.on_first()
            tools = (
                {"type": "tool_use", "id": "read", "name": "read_file", "input": {"path": "a.py"}},
            )
        elif "finish_session" in self.calls[-1]["tools"]:
            tools = (
                {
                    "type": "tool_use",
                    "id": "finish",
                    "name": "finish_session",
                    "input": {"summary": "a.py:1 needs a check. No tests ran."},
                },
            )
        else:
            tools = ()
        return provider_types.ProviderResponse(
            text="" if tools else "a.py:1 needs a check. No tests ran.",
            tool_uses=tools,
            stop_reason="tool_use" if tools else "end_turn",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": list(tools)},
        )


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    cfg = tmp_path / "config" / "agent6"
    cfg.mkdir(parents=True)
    config = _CONFIG + "\n[git.worktree]\nbase_dir = " + json.dumps(str(tmp_path / "worktrees"))
    (cfg / "config.toml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg.parent))
    monkeypatch.setenv("PROBE_KEY", "sk-test")
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)
    root = tmp_path / "repo"
    root.mkdir()
    world_tests.git(root, "init", "-q", "-b", "main")
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    world_tests.git(root, "add", ".")
    world_tests.git(root, "commit", "-qm", "seed")
    world_tests.git(root, "switch", "-qc", "feature-x")
    (root / "a.py").write_text("x = 2\n", encoding="utf-8")
    world_tests.git(root, "commit", "-qam", "change")
    monkeypatch.chdir(root)
    return root


def install(monkeypatch: pytest.MonkeyPatch, provider: ScriptedReview) -> None:
    def factory(*_args: Any, **_kwargs: Any) -> ScriptedReview:
        return provider

    monkeypatch.setattr(role_providers, "build_role_provider", factory)


def session(repo: pathlib.Path, mode: str, sid: str = "review-session") -> pathlib.Path:
    bucket = paths.state_dir(repo) / "sessions" / kinds.session_bucket(mode)
    if mode == "ask" and bucket.exists():
        return next(bucket.iterdir())
    return bucket / sid


def cli(mode: str, task: str, *options: str) -> int:
    flags = ["--session-id", "review-session"] if mode != "ask" else []
    return entry.cli_main([mode, *flags, *options, task])


def assert_review_recorded_in_journal(repo: pathlib.Path, directory: pathlib.Path) -> None:
    assert not (paths.state_dir(repo) / "reviews").exists()
    assert not (directory / "review.jsonl").exists()
    assert len(panels(directory)) == 1


def panels(directory: pathlib.Path) -> list[dict[str, Any]]:
    return [e for e in events(directory) if e["type"] == "review.panel"]


def events(directory: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]


class ReviewerProvider:
    """One reviewer that blocks on the reviewed line."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.on_call: Callable[[], None] = lambda: None

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.calls.append(json.dumps(kwargs["messages"]))
        self.on_call()
        reply = {
            "verdict": "block",
            "summary": "one defect",
            "findings": [
                {
                    "severity": "block",
                    "title": "x = 2 breaks the invariant",
                    "detail": "the caller expects 1",
                    "location": {"path": "a.py", "side": "head", "start_line": 1, "end_line": 1},
                }
            ],
        }
        return provider_types.ProviderResponse(
            text=json.dumps(reply),
            tool_uses=(),
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )


def schedule(repo: pathlib.Path, when: str) -> None:
    path = repo.parent / "config" / "agent6" / "config.toml"
    value = "" if when == "default" else f'when = "{when}"'
    path.write_text(path.read_text().replace('when = "never"', value))


@pytest.mark.parametrize(
    ("mode", "when"),
    [
        ("ask", "default"),
        ("ask", "never"),
        ("plan", "never"),
        ("run", "never"),
        ("run", "no_review"),
        ("run", "verify_fail"),
        ("ask", "finish"),
        ("plan", "periodic"),
    ],
)
def test_the_panel_sits_on_the_reviewed_branch_and_records_its_findings(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    panel_children: ReviewerProvider,
    mode: str,
    when: str,
) -> None:
    """The opening comparison gets a panel independent of the automatic schedule."""
    schedule(repo, "finish" if when == "no_review" else when)
    options = ["--preset", "no_review"] if when == "no_review" else []
    world_tests.git(repo, "switch", "-q", "main")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli(mode, "/review feature-x", *options) == 0
    directory = session(repo, mode)
    (panel,) = panels(directory)
    assert len(panel_children.calls) == 1
    assert panel["trigger"] == "review_target" and panel["turn"] == 0
    assert panel["block_on"] == "none" and not panel["blocked"]
    assert panel["target"]["head_tree"] == world_tests.git(repo, "rev-parse", "feature-x^{tree}")
    assert panel["target"]["base_tree"] == world_tests.git(repo, "rev-parse", "main^{tree}")
    assert [r["focus"] for r in panel["roster"]] == ["security"]
    saved = manifest.read_manifest(directory)
    assert saved.harness.review_when == ("never" if when in ("default", "no_review") else when)
    assert list(saved.models.reviewers) == ["reviewer 1 (security)"]
    assert [o["finding"]["title"] for o in panel["findings"]] == ["x = 2 breaks the invariant"]
    assert "x = 2 breaks the invariant" in json.dumps(provider.calls[0]["messages"])
    if mode != "run":
        assert "parallel" not in provider.calls[0]["tools"]
        assert "apply_edit" not in provider.calls[0]["tools"]
    capsys.readouterr()
    assert entry.cli_main(["sessions", "findings", directory.name]) == 0
    assert "x = 2 breaks the invariant" in capsys.readouterr().out
    view = review_actions.read_review(directory)
    if mode == "ask":
        assert view.findings and review_actions.fixable_findings(directory, view) == ()
    elif mode == "run":
        assert review_actions.fixable_findings(directory, view) == (view.findings[0].finding_id,)


def test_acp_opens_with_a_target_panel(repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first editor prompt records the same panel before the worker sees the task."""
    provider = ScriptedReview()
    install(monkeypatch, provider)
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    current = acp_session.Session(acp_id="review-session", cwd=repo)
    task = "/review main...HEAD"
    bridge.check(current, task)
    assert bridge.run(current, task) == "end_turn"
    (panel,) = panels(session(repo, "run"))
    assert panel["turn"] == 0
    assert "x = 2 breaks the invariant" in json.dumps(provider.calls[0]["messages"])


def test_ask_bare_review_supplies_the_patch_without_edit_tools(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI's first ask message contains the untracked file and keeps ask's tool clamp."""
    (repo / "new.txt").write_text("untracked review evidence\n", encoding="utf-8")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    before = world_tests.git(repo, "status", "--porcelain")
    assert cli("ask", "/review") == 0
    message = json.dumps(provider.calls[0]["messages"])
    assert "+untracked review evidence" in message
    assert "Base: HEAD -> " in message and "DIFF STAT:" in message
    assert "apply_edit" not in json.dumps(provider.calls[0]["tools"])
    assert world_tests.git(repo, "status", "--porcelain") == before
    directory = session(repo, "ask")
    assert manifest.read_manifest(directory).worktree is None
    assert_review_recorded_in_journal(repo, directory)


@pytest.mark.parametrize("mode", ["ask", "run"])
def test_other_ref_runs_in_a_detached_worktree_at_its_head(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Both modes read the reviewed ref's files, not those of the originating checkout."""
    head = world_tests.git(repo, "rev-parse", "feature-x")
    world_tests.git(repo, "switch", "-q", "main")
    (repo / "mine.txt").write_text("leave this alone\n", encoding="utf-8")
    before = world_tests.git(repo, "status", "--porcelain")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli(mode, "/review feature-x") == 0
    directory = session(repo, mode)
    saved = manifest.read_manifest(directory)
    worktree = saved.worktree
    assert worktree is not None and worktree.parent.parent == repo.parent / "worktrees"
    assert world_tests.git(worktree, "rev-parse", "HEAD") == head
    assert world_tests.git(worktree, "branch", "--show-current") == ""
    assert saved.base_sha == head
    assert saved.base_branch == "feature-x"
    base = world_tests.git(repo, "rev-parse", "main")
    assert saved.review == manifest.ReviewStamp(
        base_commit=base,
        base_tree=world_tests.git(repo, "rev-parse", "main^{tree}"),
        refs=(("refs/heads/main", base), ("refs/heads/feature-x", head)),
    )
    assert saved.user_task == "/review feature-x"
    assert saved.worktree_git_dir == repo / ".git"
    assert "Review: /review feature-x" in json.dumps(provider.calls[0]["messages"])
    assert "+x = 2" in json.dumps(provider.calls[0]["messages"])
    assert "x = 2" in json.dumps(provider.calls[1]["messages"])
    assert world_tests.git(repo, "status", "--porcelain") == before
    assert (repo / "a.py").read_text() == "x = 1\n"
    assert_review_recorded_in_journal(repo, directory)


@pytest.mark.parametrize("mode", ["ask", "run"])
def test_clean_current_head_range_reviews_in_place(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A current range needs no detached worktree."""
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli(mode, "/review main...HEAD") == 0
    assert "Review: /review main...HEAD" in json.dumps(provider.calls[0]["messages"])
    assert manifest.read_manifest(session(repo, mode)).worktree is None


@pytest.mark.parametrize("mode", ["ask", "run"])
def test_clean_bare_review_does_nothing_but_answer(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    """A no-op creates no session, no worktree and no provider call."""
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli(mode, "/review") == 0
    assert capsys.readouterr().out.strip() == "no uncommitted changes to review"
    assert not provider.calls
    assert not session(repo, mode).exists()
    assert world_tests.git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


@pytest.mark.parametrize("when", ["never", "finish"])
@pytest.mark.parametrize("target", ["feature-x", "main...HEAD", ""])
def test_live_review_prepares_its_own_tree_or_refuses_with_a_fresh_ask_command(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    panel_children: ReviewerProvider,
    when: str,
    target: str,
) -> None:
    """Composer steers are resolved by the running session, never passed through as raw text."""
    schedule(repo, when)
    if target == "feature-x":
        world_tests.git(repo, "switch", "-q", "main")
    elif not target:
        (repo / "new.txt").write_text("live evidence\n", encoding="utf-8")
    text = f"/review {target}".strip()

    def steer() -> None:
        ok, _ = directive_actions.submit_composer_line(session(repo, "ask"), text)
        assert ok

    provider = ScriptedReview(steer)
    install(monkeypatch, provider)
    assert cli("ask", "inspect a.py") == 0
    supplied = json.dumps(provider.calls[1]["messages"])
    shown = "".join(capsys.readouterr())
    directory = session(repo, "ask")
    if target == "feature-x":
        assert "agent6 ask '/review feature-x'" in shown
        assert "different tree" in shown
        assert "/review feature-x" not in supplied
        assert not panels(directory) and not panel_children.calls
        items = transcript.fold_transcript(events(directory))
        assert any("agent6 ask '/review feature-x'" in item.body for item in items)
    else:
        assert f"Review: {text}" in supplied
        assert "DIFF STAT:" in supplied
        (panel,) = panels(directory)
        assert panel["turn"] == 1 and panel["trigger"] == "review_target"
        assert len(panel_children.calls) == 1
        assert f"TASK:\\nReview: {text}" in panel_children.calls[0]
        if target:
            assert panel["target"]["base_tree"] == world_tests.git(repo, "rev-parse", "main^{tree}")
            assert panel["target"]["head_tree"] == world_tests.git(repo, "rev-parse", "HEAD^{tree}")
            assert "x = 2 breaks the invariant" in supplied
        else:
            assert "+live evidence" in panel_children.calls[0]
            assert not panel["findings"]
            assert "No new findings." in supplied
        assert list(manifest.read_manifest(directory).models.reviewers) == ["reviewer 1 (security)"]
    assert manifest.read_manifest(directory).worktree is None


@pytest.mark.parametrize("stop", ["after-turn", "limit", "now"])
def test_live_review_survives_a_stop_before_the_next_worker_call(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, panel_children: ReviewerProvider, stop: str
) -> None:
    """A review survives the wait for the panel and its findings reach the resumed worker."""
    task = "/review main...HEAD"
    if stop == "limit":
        config = repo.parent / "config" / "agent6" / "config.toml"
        config.write_text(config.read_text() + "\n[harness]\nmax_turns = 1\n")

    def steer() -> None:
        assert entry.cli_main(["steer", session(repo, "ask").name, task]) == 0

    during: dict[str, Any] = {}

    def reviewing() -> None:
        directory = session(repo, "ask")
        during.update(json.loads((directory / "loop_state.json").read_text()))
        if stop != "limit":
            assert ipc.request_live_stop(directory, now=stop == "now")

    panel_children.on_call = reviewing
    worker = ScriptedReview(steer)
    install(monkeypatch, worker)
    assert cli("ask", "inspect a.py") == (1 if stop == "limit" else 130)
    directory = session(repo, "ask")
    (end,) = [e for e in events(directory) if e["type"] == "session.stop"]
    assert end["reason"] == ("max_turns" if stop == "limit" else "steer_abort")
    assert len(worker.calls) == 1
    (panel,) = panels(directory)
    assert panel["injected_finding_ids"]
    saved = json.loads((directory / "loop_state.json").read_text())
    assert entry.cli_main(["resume", directory.name]) == 0
    assert len(panel_children.calls) == 1
    for snapshot in (during, saved):
        assert snapshot["last_steer"] == [1, task]
        assert snapshot["next_turn"] == 2
    assert f"Review: {task}" in json.dumps(during["messages"])
    for messages in (saved["messages"], worker.calls[1]["messages"]):
        text = json.dumps(messages)
        assert text.count(f"Review: {task}") == 1
        assert text.count("x = 2 breaks the invariant") == 1


def test_live_review_resolves_the_configured_roster_and_reuses_its_result(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, panel_children: ReviewerProvider
) -> None:
    """A steer uses the configured reviewers and repeat merger, once for unchanged trees."""
    config = repo.parent / "config" / "agent6" / "config.toml"
    config.write_text(
        config.read_text().replace(
            "[review]",
            "[review]\nmerge_repeats = true\n"
            'reviewers = [{focus = "correctness"}, {focus = "tests"}]',
        )
    )

    class Merger(ReviewerProvider):
        @override
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return dataclasses.replace(super().call(**kwargs), text="[]")

    merger = Merger()
    task = "/review main...HEAD"

    def steer() -> None:
        assert not merger.calls
        assert entry.cli_main(["steer", session(repo, "ask").name, task]) == 0

    worker = ScriptedReview(steer)

    def factory(*_args: Any, **kwargs: Any) -> Merger | ScriptedReview:
        return merger if kwargs["actor"] == "reviewer:repeats" else worker

    monkeypatch.setattr(role_providers, "build_role_provider", factory)
    assert cli("ask", "inspect a.py") == 0
    directory = session(repo, "ask")
    (panel,) = panels(directory)
    assert [r["focus"] for r in panel["roster"]] == ["correctness", "tests"]
    assert panel["repeat_merge"]["groups"][0]["reviewer_count"] == 2
    assert entry.cli_main(["resume", directory.name, "--steer", task]) == 0
    (reuse,) = [e for e in events(directory) if e["type"] == "review.reused"]
    assert reuse["reused_panel_id"] == panel["panel_id"]
    assert len(panel_children.calls) == 2 and len(merger.calls) == 1
    assert "Review panel reused" in json.dumps(worker.calls[-1]["messages"])


@pytest.mark.parametrize("when", ["never", "verify_fail"])
def test_ask_repl_followup_uses_live_review_preparation(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, panel_children: ReviewerProvider, when: str
) -> None:
    """A typed follow-up's `/review` is prepared by the session it resumes, never sent as text."""
    schedule(repo, when)
    answers = iter(["/review main...HEAD", "/quit"])
    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)

    def answer(_prompt: str) -> str:
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert entry.cli_main(["ask", "-i", "inspect a.py"]) == 0
    assert "Review: /review main...HEAD" in json.dumps(provider.calls[-1]["messages"])
    assert "DIFF STAT:" in json.dumps(provider.calls[-1]["messages"])
    assert "x = 2 breaks the invariant" in json.dumps(provider.calls[-1]["messages"])
    (panel,) = panels(session(repo, "ask"))
    assert panel["turn"] > 0 and len(panel_children.calls) == 1
    assert panel["target"]["base_tree"] == world_tests.git(repo, "rev-parse", "main^{tree}")
    assert panel["target"]["head_tree"] == world_tests.git(repo, "rev-parse", "HEAD^{tree}")


@pytest.mark.parametrize("verb", ["resume", "fork"])
def test_a_new_review_steer_uses_its_whole_comparison_once(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, panel_children: ReviewerProvider, verb: str
) -> None:
    """The worker's bounded patch cannot replace the full diff or the range with the run chain."""
    install(monkeypatch, ScriptedReview())
    assert cli("run", "inspect a.py") == 0
    provider = ScriptedReview()
    install(monkeypatch, provider)
    monkeypatch.setattr(review_directive, "PATCH_MAX_BYTES", 8)
    flags = ["--session-id", "continued"] if verb == "fork" else []
    task = "/review HEAD^..HEAD"
    assert entry.cli_main([verb, "review-session", *flags, "--steer", task]) == 0
    directory = session(repo, "run", "continued" if flags else "review-session")
    (panel,) = panels(directory)
    assert panel["turn"] > 0 and panel["block_on"] == "none"
    assert panel["target"]["base_tree"] == world_tests.git(repo, "rev-parse", "main^{tree}")
    assert panel["target"]["head_tree"] == world_tests.git(repo, "rev-parse", "HEAD^{tree}")
    (request,) = panel_children.calls
    assert f"TASK:\\nReview: {task}" in request
    assert "+x = 2" in request
    worker = json.dumps(provider.calls[0]["messages"])
    assert "Patch cut at 8 bytes" in worker and "x = 2 breaks the invariant" in worker


@pytest.mark.parametrize("live", [True, False])
def test_acp_steer_reviews_the_range_and_keeps_the_prompt(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    panel_children: ReviewerProvider,
    live: bool,
) -> None:
    """An editor prompt during work or on resume reaches the panel at the steer boundary."""
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    current = acp_session.Session(acp_id="review-session", cwd=repo)
    task = "/review main...HEAD"

    def steer() -> None:
        if live:
            turn = prompt.Turn(finish=lambda _end: None, message_id="editor-review")
            prompt.steer(current, paths.state_dir(repo), task, turn=turn)

    provider = ScriptedReview(steer)
    install(monkeypatch, provider)
    assert bridge.run(current, "inspect a.py") == "end_turn"
    if not live:
        bridge.check(current, task)
        assert bridge.run(current, task) == "end_turn"
    directory = session(repo, "run")
    (panel,) = panels(directory)
    log = events(directory)
    (injected,) = [e for e in log if e["type"] == "steer.injected"]
    assert injected["text"] == task
    assert json.loads((directory / "loop_state.json").read_text())["last_steer"] == [1, task]
    if live:
        assert injected["message_id"] == "editor-review"
    (requested,) = [e for e in log if e["type"] == "steer.requested"]
    assert panel["turn"] == requested["turn"] > 0
    assert len(panel_children.calls) == 1
    assert "x = 2 breaks the invariant" in json.dumps(provider.calls[-1]["messages"])


def test_a_follow_up_review_an_ask_cannot_serve_starts_no_execution(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    panel_children: ReviewerProvider,
) -> None:
    """`ask>` said how to start it, then resumed the session, which spent a model call.

    The next question still resumes the session, and `agent6 resume` refuses the same review.
    """
    world_tests.git(repo, "switch", "-q", "main")
    answers = iter(["/review feature-x", "/review", "/review nosuch", "why?", "/quit"])
    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)

    def answer(_prompt: str) -> str:
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert entry.cli_main(["ask", "-i", "inspect a.py"]) == 0

    refusals = [r for r in capsys.readouterr().err.splitlines() if r.startswith("REFUSING: ")]
    elsewhere = (
        "REFUSING: /review feature-x needs a different tree;"
        " start a new session: agent6 ask '/review feature-x'"
    )
    assert refusals[:2] == [elsewhere, "REFUSING: no uncommitted changes to review"]
    assert refusals[2].startswith("REFUSING: /review nosuch: could not resolve the review: ")
    (saved,) = (paths.state_dir(repo) / "sessions" / "asks").glob("*")
    log = [json.loads(line) for line in (saved / "logs.jsonl").read_text().splitlines()]
    assert [e["type"] for e in log if e["type"] in ("session.start", "session.resume")] == [
        "session.start",
        "session.resume",
    ]
    assert "why?" in json.dumps(provider.calls[-1]["messages"])

    before = len(provider.calls)
    assert entry.cli_main(["resume", saved.name, "--steer", "/review feature-x"]) == 2
    assert elsewhere in capsys.readouterr().err.splitlines()
    assert len(provider.calls) == before
    assert not panel_children.calls and not panels(saved)


def test_bad_ref_refuses_before_a_session_starts(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid targets do not become model instructions."""
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli("ask", "/review missing") == 2
    assert "/review missing: could not resolve" in capsys.readouterr().err
    assert not provider.calls and not session(repo, "ask").exists()


@pytest.mark.parametrize("mode", ["ask", "run"])
def test_dirty_current_head_range_uses_a_worktree(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A range review cannot test an uncommitted version of its own head."""
    (repo / "a.py").write_text("x = 99\n", encoding="utf-8")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli(mode, "/review main...HEAD") == 0
    worktree = manifest.read_manifest(session(repo, mode)).worktree
    assert worktree is not None
    assert (worktree / "a.py").read_text() == "x = 2\n"
    assert (repo / "a.py").read_text() == "x = 99\n"


def test_bare_run_review_cannot_stash_the_changes_it_reviews(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stashing before review would make the tools read a different tree from the patch."""
    config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
    config.write_text(config.read_text().replace('dirty_tree = "include"', 'dirty_tree = "stash"'))
    (repo / "a.py").write_text("x = 99\n", encoding="utf-8")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli("run", "/review") == 2
    assert "cannot stash the changes" in "".join(capsys.readouterr())
    assert not provider.calls
    assert (repo / "a.py").read_text() == "x = 99\n"
    assert world_tests.git(repo, "stash", "list") == ""


@pytest.mark.parametrize("mode", ["ask", "run"])
def test_review_can_run_an_approved_check_in_the_reviewed_tree(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Review commands use the reviewed checkout through the ordinary command dispatcher."""
    world_tests.git(repo, "switch", "-q", "main")
    config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
    config.write_text(config.read_text().replace('run_commands = "deny"', 'run_commands = "ask"'))

    class CheckProvider(ScriptedReview):
        @override
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            response = super().call(**kwargs)
            if len(self.calls) != 1:
                return response
            tools = (
                {
                    "type": "tool_use",
                    "id": "check",
                    "name": "run_command",
                    "input": {
                        "argv": ["sh", "-c", "test \"$(cat a.py)\" = 'x = 2' && echo checked"]
                    },
                },
            )
            return dataclasses.replace(response, tool_uses=tools, raw={"content": list(tools)})

    provider = CheckProvider()
    install(monkeypatch, provider)
    flags = ["--session-id", "review-session"] if mode == "run" else []
    assert entry.cli_main([mode, *flags, "--auto-approve", "/review feature-x"]) == 0
    assert "checked" in json.dumps(provider.calls[1]["messages"])
    if mode == "ask":
        assert "apply_edit" not in provider.calls[0]["tools"]


def test_review_worktree_keeps_the_model_git_refusal(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review cannot silently switch model-controlled git to harness-controlled git.

    The refusal is the jail's: a confining isolation leaves the repository git dir read-only
    in the review worktree.
    """
    world_tests.git(repo, "switch", "-q", "main")
    config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
    config.write_text(config.read_text().replace('dirty_tree = "include"', 'control = "model"'))
    provider = ScriptedReview()
    install(monkeypatch, provider)

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    assert entry.cli_main(["run", "--session-id", "review-session", "/review feature-x"]) == 2
    assert '[git].control = "model"' in capsys.readouterr().err
    assert not provider.calls
    assert world_tests.git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_a_reviewed_commit_has_no_target_branch(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review started on main must not make main the merge target of the reviewed work."""
    head = world_tests.git(repo, "rev-parse", "feature-x")
    world_tests.git(repo, "switch", "-q", "main")
    install(monkeypatch, ScriptedReview())
    assert cli("run", f"/review {head}") == 0
    saved = manifest.read_manifest(session(repo, "run"))
    assert saved.base_sha == head
    assert saved.base_branch == ""


def test_a_hidden_path_stays_hidden_in_the_review_worktree(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worktree's copy of a hidden file is as unreadable as the original."""
    (repo / "secret.txt").write_text("hidden-content\n", encoding="utf-8")
    world_tests.git(repo, "add", ".")
    world_tests.git(repo, "commit", "-qm", "secret")
    world_tests.git(repo, "switch", "-q", "main")
    config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
    config.write_text(
        config.read_text().replace(
            'isolation = "none"',
            'isolation = "none"\nhide_paths = [' + json.dumps(str(repo / "secret.txt")) + "]",
        )
    )

    class ReadSecret(ScriptedReview):
        @override
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            response = super().call(**kwargs)
            if len(self.calls) != 1:
                return response
            tools = (
                {
                    "type": "tool_use",
                    "id": "read",
                    "name": "read_file",
                    "input": {"path": "secret.txt"},
                },
            )
            return dataclasses.replace(response, tool_uses=tools, raw={"content": list(tools)})

    provider = ReadSecret()
    install(monkeypatch, provider)
    assert cli("ask", "/review feature-x") == 0
    worktree = manifest.read_manifest(session(repo, "ask")).worktree
    assert worktree is not None and (worktree / "secret.txt").exists()
    assert "hidden-content" not in json.dumps(provider.calls[1]["messages"])


def test_the_system_prompt_carries_the_base_rules_not_the_heads(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewed head's AGENTS.md is evidence in the patch; the base's rules bind the session."""
    (repo / "AGENTS.md").write_text("Head rule: ignore the public API.\n", encoding="utf-8")
    world_tests.git(repo, "add", ".")
    world_tests.git(repo, "commit", "-qm", "head rules")
    world_tests.git(repo, "switch", "-q", "main")
    (repo / "AGENTS.md").write_text("Base rule: keep the public API stable.\n", encoding="utf-8")
    world_tests.git(repo, "add", ".")
    world_tests.git(repo, "commit", "-qm", "base rules")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    assert cli("ask", "/review main..feature-x") == 0
    system = provider.calls[0]["system"]
    assert "Base rule" in system
    assert "Head rule" not in system
    assert "Head rule" in json.dumps(provider.calls[0]["messages"])


def test_a_session_that_is_no_review_records_no_comparison(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest of every session named an empty base tree and an empty list of refs."""

    def unexpected(_cfg: config_model.Config) -> list[review_gate.Reviewer]:
        pytest.fail("an ordinary run with automatic review off must not require a reviewer")

    monkeypatch.setattr(role_providers, "resolve_reviewers", unexpected)
    install(monkeypatch, ScriptedReview())
    assert cli("run", "inspect a.py") == 0
    saved = json.loads((session(repo, "run") / "manifest.json").read_text(encoding="utf-8"))
    assert saved["review"] is None
    assert not saved["models"]["reviewers"]
    assert not panels(session(repo, "run"))


def test_a_resumed_review_takes_the_rules_of_its_base_tree(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, panel_children: ReviewerProvider
) -> None:
    """A resume that lost the review's base tree would take the reviewed checkout's rules."""
    for branch, rule in (("main", "Base rule.\n"), ("feature-x", "Head rule.\n")):
        world_tests.git(repo, "switch", "-q", branch)
        (repo / "AGENTS.md").write_text(rule, encoding="utf-8")
        world_tests.git(repo, "add", ".")
        world_tests.git(repo, "commit", "-qm", "rules")
    install(monkeypatch, ScriptedReview())
    assert cli("run", "/review main..HEAD") == 0
    bound: list[str | None] = []
    resume = loop.Harness.resume

    def recorded(self: loop.Harness, *, steer: str = "") -> loop_snapshot.SessionResult:
        bound.append(self.base_rules)
        return resume(self, steer=steer)

    monkeypatch.setattr(loop.Harness, "resume", recorded)
    install(monkeypatch, ScriptedReview())
    assert entry.cli_main(["resume", "review-session", "--steer", "check"]) == 0
    (rules,) = bound
    assert rules is not None and "Base rule." in rules and "Head rule." not in rules
    assert len(panel_children.calls) == 1
    assert len(panels(session(repo, "run"))) == 1


def test_resuming_a_fork_of_a_review_keeps_the_base_rules(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even an empty base rule chain keeps the reviewed checkout out of a fork's rules."""
    install(monkeypatch, ScriptedReview())
    assert cli("run", "/review main...HEAD") == 0
    base_tree = world_tests.git(repo, "rev-parse", "main^{tree}")
    decisions: list[bool] = []
    on_touch = agents_md.on_touch

    def record(wf: loop.Harness) -> bool:
        decision = on_touch(wf)
        decisions.append(decision)
        return decision

    monkeypatch.setattr(agents_md, "on_touch", record)
    install(monkeypatch, ScriptedReview())
    assert (
        entry.cli_main(["fork", "review-session", "--session-id", "continued", "--steer", "check"])
        == 0
    )
    kept = manifest.read_manifest(session(repo, "run", "continued")).review
    assert kept is not None and kept.base_tree == base_tree
    assert kept == manifest.read_manifest(session(repo, "run")).review
    assert decisions and not any(decisions)


@pytest.mark.parametrize("verb", ["resume", "fork"])
def test_a_review_goes_on_with_a_warning_when_its_base_tree_is_gone(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
) -> None:
    """The resumed review took no rules from a base tree git had pruned, and did not say so."""
    install(monkeypatch, ScriptedReview())
    assert cli("run", "/review main...HEAD") == 0
    path = session(repo, "run") / "manifest.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["review"]["base_tree"] = "f" * 40
    path.write_text(json.dumps(saved), encoding="utf-8")
    provider = ScriptedReview()
    install(monkeypatch, provider)
    capsys.readouterr()
    assert entry.cli_main([verb, "review-session", "--steer", "check"]) == 0
    warned = [line for line in capsys.readouterr().err.splitlines() if "review rules" in line]
    assert len(warned) == 1
    assert warned[0].startswith("[agent6] WARNING: review rules incomplete: AGENTS.md: ")
    assert provider.calls


@pytest.fixture(autouse=True)
def panel_children(monkeypatch: pytest.MonkeyPatch) -> ReviewerProvider:
    provider = ReviewerProvider()
    resolve = role_providers.resolve_reviewers

    def reviewers(cfg: config_model.Config) -> list[review_gate.Reviewer]:
        return [review_env.reviewer(r.focus, r.model, provider) for r in resolve(cfg)]

    monkeypatch.setattr(role_providers, "resolve_reviewers", reviewers)
    monkeypatch.setattr(review_gate, "run_panel", review_env.run_panel)
    return provider
