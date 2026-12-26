"""A work child needs a backend that can import its commits under the sender's jail."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from agent6 import budget, child_records, directive, errors, kinds, paths
from agent6.app import reporter
from agent6.app.parallel import children
from agent6.app.session import setup
from agent6.config import layer, model
from agent6.harness import loop_conversation, loop_state
from agent6.harness.parallel import rank
from agent6.harness.parallel import repo as child_repo
from agent6.harness.parallel import work as child_work
from agent6.sandbox import detect
from agent6.sessions import child_dispatch
from agent6.tools import tool_errors
from agent6.ui.cli import entry
from agent6.vcs.git import worktree_ops
from agent6.vcs.gitoxide import helper
from tests import child_env, launch_env

_REFUSAL = (
    'The sender\'s sandbox.isolation resolves to "{}" on the host. '
    'git.backend = "gitoxide" cannot import child commits because agent6-gitoxide '
    'runs outside that jail. Set git.backend = "git".'
)


def _host(monkeypatch: pytest.MonkeyPatch, level: str) -> None:
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    env = dataclasses.replace(
        detect.environment(),
        sandbox_available=True,
        seccomp_arch_supported=True,
        launcher_found=True,
        userns_supported=level == "full",
        landlock_abi=0 if level == "none" else 3,
    )
    monkeypatch.setattr(detect, "probed_environment", lambda: env)


def _config(
    tmp_path: pathlib.Path,
    isolation: str,
    *,
    backend: str = "gitoxide",
    url: str = "http://127.0.0.1:1/v1",
    control: str = "agent6",
) -> model.Config:
    return model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": url}},
            "models": {"default": {"model": "p/base", "verify": "never"}},
            "git": {
                "backend": backend,
                "control": control,
                "commit": {"name": "Configured", "email": "configured@example.org"},
                "worktree": {"base_dir": str(tmp_path / "clones")},
            },
            "sandbox": {"isolation": isolation, "run_commands": "allow"},
            "harness": {"parallel": {"tool": True}, "max_turns": 6},
            "review": {"when": "never"},
        }
    )


@pytest.mark.parametrize(
    ("configured", "host", "resolved"),
    [
        ("full", "full", "full"),
        ("partial", "full", "partial"),
        ("auto", "partial", "partial"),
        ("container", "full", "full"),
        ("container", "partial", "partial"),
        ("container", "none", "none"),
        ("none", "full", "none"),
    ],
)
def test_work_admission_matches_the_fetch_sender(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    configured: str,
    host: str,
    resolved: str,
) -> None:
    """A container's commands run inside it, but its import sender runs on the host."""
    _host(monkeypatch, host)
    # A work request can name the reviewer role without being a panel.
    work = [child_records.ChildTask("write", "reviewer")]
    git = _config(tmp_path, configured, backend="git")
    assert children.resolve(git, reporter.STDIO_REPORTER, work)
    origin = tmp_path / "repo"
    child_env.init_repo(origin)
    clone = tmp_path / "clone"
    child_env.git(origin, "clone", ".", str(clone))
    record = child_env.create_record(origin, "parent-p1-l1", parent="parent")
    cfg = _config(tmp_path, configured)
    setup.apply_git_ops_policy(cfg)
    sender = child_repo.sender_jail(clone, record, cfg)
    assert sender.isolation == resolved
    if resolved == "none":
        assert children.resolve(cfg, reporter.STDIO_REPORTER, work)
        return
    with pytest.raises(errors.OperatorError, match=f'"{resolved}" jail'):
        worktree_ops.fetch_branch(origin, clone, "HEAD:refs/x", sender=sender)
    with pytest.raises(child_records.SelectionError) as refusal:
        children.resolve(cfg, reporter.STDIO_REPORTER, work)
    assert str(refusal.value) == _REFUSAL.format(resolved)


def test_unavailable_sender_level_refuses_instead_of_downgrading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A failed host probe is not permission for an unconfined import."""
    _host(monkeypatch, "none")
    cfg = _config(tmp_path, "full")
    with pytest.raises(child_records.SelectionError) as refusal:
        children.resolve(cfg, reporter.STDIO_REPORTER, [child_records.ChildTask("write", None)])
    assert (
        str(refusal.value)
        == 'Cannot resolve sandbox.isolation = "full" for the sender on the host.'
    )


def test_gitoxide_keeps_reviewers_and_judges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Record-only contracts need no work import."""
    _host(monkeypatch, "full")
    cfg = _config(tmp_path, "full")
    contract = kinds.ConversationContract(system="Review only.", opening="Read.", max_turns=2)
    reviewer = child_records.ChildTask("review", "reviewer", contract=contract)
    judges = rank.judge_tasks(
        [rank.Judge("reviewer", cfg.role_settings("reviewer"), "reviewer")],
        [child_records.CandidateBrief(sid, "write", "", None, None) for sid in ("a", "b")],
        base="",
        max_turns=2,
        tools=None,
    )
    assert len(children.resolve(cfg, reporter.STDIO_REPORTER, [reviewer, *judges])) == 2


@pytest.mark.skipif(not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built")
@pytest.mark.parametrize("source", ["operator", "model"])
def test_refusal_reaches_the_caller_before_any_child_launch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    source: str,
) -> None:
    """The parent must not start or pay for work that gitoxide will refuse to fetch."""
    _host(monkeypatch, "partial")
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    operator = source == "operator"
    replies = [launch_env.FINISH]
    if not operator:
        replies.insert(0, ("parallel", {"task": "write"}))
    with launch_env.scripted_provider(replies, cost_usd=0.01) as (url, calls):
        cfg = _config(tmp_path, "auto", url=url)
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        task = ["--parallel", "1", "write"] if operator else ["delegate"]
        status = entry.cli_main(["--config", str(config), "run", "--auto-approve", *task])
    message = "[parallel] Nothing dispatched. " + _REFUSAL.format("partial")
    state = paths.state_dir(repo)
    (parent,) = (state / "sessions" / "runs").iterdir()
    events = list(map(json.loads, (parent / "logs.jsonl").read_text().splitlines()))
    assert not any(e["type"] == "parallel.dispatched" for e in events)
    if operator:
        assert status == 1 and not calls
        assert message in capfd.readouterr().out
        assert [e["text"] for e in events if e["type"] == "steer.feedback"] == [message]
    else:
        assert status == 0 and len(calls) == 2
        (answer,) = [m for m in calls[1]["messages"] if m["role"] == "tool"]
        assert json.loads(answer["content"]) == {
            "dispatched": False,
            "children": [],
            "message": message,
        }
    assert not child_dispatch.read_records(parent)
    assert not (tmp_path / "clones").exists()
    assert not (state / "launch").exists()


@pytest.mark.skipif(not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built")
@pytest.mark.parametrize("backend", ["git", "gitoxide"])
def test_refused_fresh_continuation_keeps_the_imported_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """A later execution with a jailed sender must not replace the unconfined child's work."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    meter = budget.BudgetTracker(max_usd=10, max_plan_points=-1, max_tokens_fallback=-1)
    command = (
        "echo saved >proof && git add proof && git -c user.name=t -c user.email=t@t commit -m saved"
    )
    with launch_env.scripted_provider(
        [("run_command", {"argv": ["sh", "-c", command]}), launch_env.FINISH], cost_usd=0.01
    ) as (url, calls):
        cfg = _config(tmp_path, "none", url=url, backend=backend, control="model")
        dispatcher = child_env.dispatcher(repo, parent, cfg, meter)
        dispatcher.chain = dataclasses.replace(dispatcher.chain, ref=None)
        result = child_env.completed(
            dispatcher,
            loop_conversation.Conversation(),
            1,
            loop_state.LoopState(original_task="write", tool_calls=0),
            [directive.Segment(task="write", spec="")],
        )
        (child,) = result.children
        assert child.end and child.end.status == "finished" and child.end.commits == 1
        ref = child.end.ref
        assert child_env.git(repo, "show", f"{ref}:proof") == "saved"
        roots = (
            tmp_path / "clones",
            paths.state_dir(repo) / "launch",
            parent.parent / child.session_id,
        )

        def files() -> dict[pathlib.Path, bytes]:
            return {p: p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}

        prior_files = files()
        records = child_dispatch.read_records(parent)
        before = meter.snapshot()
        _host(monkeypatch, "full")
        resumed = child_env.dispatcher(
            repo, parent, _config(tmp_path, "full", url=url, control="model"), meter
        )
        resumed.chain = dispatcher.chain
        with pytest.raises(tool_errors.ToolError) as refusal:
            child_work.steer(resumed, child.session_id, "continue")
        assert str(refusal.value) == _REFUSAL.format("full")
        assert len(calls) == 2 and meter.snapshot() == before
    assert not resumed.open
    assert child_dispatch.read_records(parent) == records
    assert child_env.git(repo, "show", f"{ref}:proof") == "saved"
    assert files() == prior_files
