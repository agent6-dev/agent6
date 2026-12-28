from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from agent6 import budget, budget_children, budget_usage, child_records, kinds, review_records
from agent6.app import role_providers
from agent6.harness import loop_state, toolset
from agent6.harness.parallel import admission
from agent6.harness.parallel import panel as parallel_panel
from agent6.harness.review import gate as review_gate
from agent6.harness.review import verdict as review_verdict
from agent6.sessions import completion
from agent6.ui.acp import updates
from agent6.viewmodel import review, transcript
from tests import child_env, launch_env, review_env, review_traces
from tests.unit import test_harness


def test_reviewer_resolution_constructs_no_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("roster resolution constructed a live provider")

    monkeypatch.setattr(role_providers, "_provider_from_entry", forbidden)
    resolve = getattr(role_providers, "resolve_reviewers", None)
    assert resolve is not None, "reviewers need pure settings resolution"
    reviewers = resolve(child_env.config())
    assert len(reviewers) == 1 and reviewers[0].focus == "security"
    assert reviewers[0].settings == kinds.ModelSettings(kinds.ModelRoute("p", "base"), None, None)
    assert "provider" not in {f.name for f in dataclasses.fields(reviewers[0])}


def test_old_panel_execution_is_deleted() -> None:
    for module, names in (
        (review_verdict, ("structured_review", "repo_review", "ReviewDispatch")),
        (review_gate, ("_run_seats_concurrently",)),
        (toolset, ("READONLY_REVIEW_TOOLS", "build_readonly_review_tools")),
        (role_providers, ("build_review_seats",)),
    ):
        for name in names:
            assert not hasattr(module, name), f"obsolete panel executor: {module.__name__}.{name}"


def test_a_roster_runs_in_batches_each_under_what_the_run_has_left(
    short_repo: pathlib.Path,
) -> None:
    """Each batch's reviewers start under the run's remaining allowance, the earlier spend out.

    The roster's reviewers each held an even fifth from the start, whatever the others used.
    """
    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    meter = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=20)
    executor = child_env.dispatcher(repo, directory, child_env.config(), meter)
    executor.concurrency = 2
    executor.clock = lambda: 1000.0
    observed: list[tuple[int, float]] = []
    deadlines: list[float | None] = []

    @child_env.blocking
    def spawn(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.ChildResult]:
        assert children[0].allowance is not None
        assert all(child.allowance == children[0].allowance for child in children)
        observed.append((len(children), children[0].allowance.usd))
        deadlines.extend(child.limits.deadline_at if child.limits else None for child in children)
        spent = budget_usage.UsageSettlement(usd=1, usd_partial=False, tokens=0)
        for i in (child.number for child in children):
            # The wait's watch counts a reviewer's spend while it runs.
            budget_children.note_running(meter, f"parent-{group}-l{i}", spent)
        return [
            child_records.ChildResult(
                child_records.ChildSpec(i, f"parent-{group}-l{i}", repo, child.settings),
                directory,
                "",
                child_records.ChildEnd("failed", error="scripted failure"),
                usage=spent,
            )
            for child in children
            for i in (child.number,)
        ]

    executor.child_spawner = spawn
    contract = kinds.ConversationContract("s", "o", 1)
    requests = [child_records.ChildTask(str(i), "reviewer", contract=contract) for i in range(5)]
    result = parallel_panel.dispatch_panel(
        executor,
        requests,
        panel_id="roster",
        at=child_env.git(repo, "rev-parse", "HEAD"),
        concurrency=3,
    )
    assert result.dispatched and len(result.children) == 5
    assert observed == [(2, 10), (2, 8), (1, 6)]
    assert meter.estimate_usd()[0] == 5 and meter.snapshot().usd_running_children == 0
    ends = [j.end for j in result.children if j is not None]
    assert ends == [child_records.ChildEnd("failed", error="scripted failure")] * 5
    # The clock did not advance: waiting adds no extra time to a reviewer.
    window = admission.REVIEW_WINDOW_S
    assert deadlines == [1000 + window] * 5


@pytest.mark.parametrize(
    ("case", "error", "requests", "end"),
    [
        ("tools", "no verdict within 3 turns", 3, "max_turns"),
        (
            "truncated",
            "output hit the cap mid-answer (stop_reason=length, 20 output tokens); raise max_tokens"
            " or use a model with more output headroom",
            1,
            "reply_cut",
        ),
    ],
)
def test_real_panel_runs_bound_reviewer_sessions(
    short_repo: pathlib.Path, case: str, error: str, requests: int, end: str
) -> None:
    from agent6.harness.review import panel as review_panel
    from agent6.viewmodel import receipt

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    with review_traces.server(case) as (url, calls):
        cfg = child_env.config(url)
        meter = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=20)
        executor = child_env.dispatcher(repo, directory, cfg, meter)
        (repo / "README.md").write_text("base\nchanged\n")
        target = executor.chain.review_target()
        assert target is not None
        target = executor.chain.retain_review_target(target, "parent")
        result = review_gate.run_panel(
            role_providers.resolve_reviewers(cfg),
            review_panel.ReviewContext(task="Review changes", diff=child_env.git(repo, "diff")),
            target=target,
            executor=executor,
            block_on="any",
            min_blocking_models=2,
            panel_id="test",
            max_turns=3,
            tools=("apply_edit", "finish_session", "parallel", "read_file", "run_command"),
        )
    assert result.abstaining_reviewer_count == 1 and result.per_reviewer[0].verdict == "abstain"
    assert result.per_reviewer[0].error == error
    assert len(calls) == requests
    # A reviewer's reply has the output limit every session's has.
    assert {c["max_tokens"] for c in calls} == {16384}
    # The parent's list, within the reviewer mode's surface: no edit, no child, no finish tool.
    names = {t["function"]["name"] for t in calls[0].get("tools", [])}
    assert names == {"read_file", "run_command"}
    # The contract's prompt stays as it was sent, and a denial can take the tool away.
    assert "run commands" not in calls[0]["messages"][0]["content"]
    child = receipt.read_receipt(directory, repo).children[0]
    record = completion.read_completion(directory.parent.parent / "reviewers" / child.session_id)
    assert record is not None and record.review_binding is not None
    assert record.review_binding.panel_id == "test"
    assert (record.stop_reason, record.asked_for_tools) == (end, end == "max_turns")
    assert record.text == review_traces.response(case, requests)[0]
    assert result.per_reviewer[0].session_id == child.session_id
    assert (repo / "README.md").read_text() == "base\nchanged\n"


@pytest.mark.parametrize("reply", [review_traces.BLOCK, review_traces.PASS])
def test_missing_reviewers_reach_the_worker_and_the_stop(
    short_repo: pathlib.Path, reply: str
) -> None:
    """A partial panel read approved when one reviewer never started."""
    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    (repo / "README.md").write_text("base\nchanged\n")
    logged: list[str] = []
    with launch_env.scripted_provider((reply,)) as (url, _calls):
        cfg = child_env.config(url)
        meter = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=20)
        executor = child_env.dispatcher(repo, directory, cfg, meter)
        spawn = executor.child_spawner
        assert spawn is not None

        def partial(
            children: list[child_records.ChildTask], group: str, *, at: str | None = None
        ) -> list[child_records.StartedChild]:
            if children[0].number == 2:
                raise OSError("config refused")
            return spawn(children, group, at=at)

        executor.child_spawner = partial
        (reviewer,) = role_providers.resolve_reviewers(cfg)
        gate = review_gate.ReviewGate(
            settings=review_gate.ReviewSettings(
                when="finish", reviewers=[reviewer, reviewer], block_on="all"
            ),
            chain=lambda: executor.chain,
            hide=(),
            executor=lambda: executor,
            tools=lambda: review_env.READING_TOOLS,
            budget_remaining=lambda: None,
            log=logged.append,
            emit=executor.emit,
            session_id="parent",
        )
        state = loop_state.LoopState(original_task="Review changes", tool_calls=0, execution_id="e")
        turn = test_harness._turn()
        assert not gate.end_rejected(state, turn, ending="finish_session")
    (panel,) = state.review_panels
    assert panel.abstaining_reviewer_count == 1 and not panel.blocked
    assert panel.completion == "inconclusive", logged
    note = "1 reviewer did not start: config refused"
    assert note in str(logged) and "approved" not in str(logged)
    notice = review_gate.take_notice(turn)
    assert notice and note in notice
    if reply == review_traces.BLOCK:
        assert panel.findings and panel.findings[0].finding.title in notice
    rows = [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]
    view = review.ReviewView()
    for row in rows:
        view = review.apply_event(view, row)
    assert view.panels[-1].reason == note
    rows.append({"type": "session.stop", "execution_id": "e", "reason": "finish_session"})
    items = transcript.fold_transcript(rows)
    assert any(note in item.body for item in items if item.kind == "marker")
    assert note in items[-1].detail and note in updates.status_line(items[-1])


@pytest.mark.parametrize("failure", ["malformed", "missing", "provider", "deadline", "exit"])
def test_failed_artifacts_keep_the_actual_diagnostic(
    short_repo: pathlib.Path, failure: str
) -> None:
    from agent6.harness.review import panel as review_panel

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    executor = child_env.dispatcher(
        repo,
        directory,
        child_env.config(),
        budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=20),
    )
    (repo / "README.md").write_text("base\nchanged\n")
    target = executor.chain.review_target()
    assert target is not None
    target = executor.chain.retain_review_target(target, "parent")

    @child_env.blocking
    def spawn(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.ChildResult]:
        sid = f"parent-{group}-l1"
        reviewer_dir = child_env.create_record(repo, sid, parent="parent", mode="reviewer")
        contract = children[0].contract
        assert contract is not None
        if failure == "malformed":
            (reviewer_dir / completion.COMPLETION_NAME).write_text("not json")
        elif failure != "missing":
            completion.write_completion(
                reviewer_dir,
                completion.CompletionRecord(
                    text=review_traces.PASS,
                    session_id=sid,
                    review_binding=contract.review_binding,
                    stop_reason="provider_error" if failure == "provider" else "answered",
                    calls=1,
                    output_tokens=20,
                    diagnostics=("provider: service unavailable",),
                ),
            )
        return [
            child_records.ChildResult(
                child_records.ChildSpec(1, sid, repo, children[0].settings),
                reviewer_dir,
                "",
                child_records.ChildEnd(
                    "failed",
                    stopped_by="deadline" if failure == "deadline" else "",
                    error="child deadline exceeded"
                    if failure == "deadline"
                    else "child exited 1"
                    if failure == "exit"
                    else "no result",
                ),
                usage=budget_usage.UsageSettlement(usd=0, usd_partial=False, tokens=0),
            )
        ]

    executor.child_spawner = spawn
    result = review_gate.run_panel(
        role_providers.resolve_reviewers(child_env.config()),
        review_panel.ReviewContext(task="Review changes", diff=child_env.git(repo, "diff")),
        target=target,
        executor=executor,
        block_on="any",
        min_blocking_models=2,
        panel_id="failure",
        max_turns=3,
        tools=review_env.READING_TOOLS,
    )
    assert result.abstaining_reviewer_count == 1 and not result.blocked
    expected = {
        "malformed": "malformed completion",
        "missing": "no result",
        "provider": "service unavailable",
        "deadline": "deadline exceeded",
        "exit": "child exited 1",
    }[failure]
    assert expected in (result.per_reviewer[0].error or "")


@pytest.mark.parametrize("wrong", ["panel", "reviewer", "target", "session", "unbound"])
def test_artifact_provenance_is_checked_before_parsing(wrong: str) -> None:
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    binding_type = getattr(review_records, "ReviewBinding", None)
    assert binding_type is not None, "completion evidence needs a parent-owned binding"
    binding = binding_type("panel", 0, target)
    changed = {
        "panel": dataclasses.replace(binding, panel_id="other"),
        "reviewer": dataclasses.replace(binding, reviewer_index=1),
        "target": dataclasses.replace(
            binding, target=dataclasses.replace(target, head_tree="other")
        ),
        "session": binding,
        "unbound": None,
    }[wrong]
    record = completion.CompletionRecord(
        text=review_traces.PASS,
        stop_reason="answered",
        calls=1,
        output_tokens=20,
        session_id="other" if wrong == "session" else "reviewer-session",
        review_binding=changed,
    )
    verdict = review_verdict.verdict_from_completion(
        record,
        binding=binding,
        session_id="reviewer-session",
        focus="security",
        model_route="p/base",
        max_turns=1,
    )
    assert verdict.verdict == "abstain" and "binding" in (verdict.error or "")


def test_worker_child_schedules_its_panel_without_certifying_parent(
    short_repo: pathlib.Path,
) -> None:
    from agent6 import directive
    from agent6.harness import loop_conversation, loop_state
    from agent6.sessions import child_dispatch
    from agent6.viewmodel import receipt

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    with review_traces.server("worker") as (url, calls):
        cfg = child_env.config(url)
        cfg = cfg.model_copy(update={"review": cfg.review.model_copy(update={"when": "finish"})})
        executor = child_env.dispatcher(
            repo,
            directory,
            cfg,
            budget.BudgetTracker(max_usd=10, max_tokens_fallback=10000, max_plan_points=20),
        )
        result = child_env.completed(
            executor,
            loop_conversation.Conversation(),
            1,
            loop_state.LoopState(original_task="parent", tool_calls=0),
            [directive.Segment(task="Change README and finish", spec="1")],
        )
    merge = result.children[0].merge
    assert merge is not None and merge.status == "merged", result.message
    worker = directory.parent / result.children[0].session_id
    panels = receipt.read_receipt(worker, repo).review.panels
    assert len(panels) == 1 and panels[0].completion == "complete"
    leaf = receipt.read_receipt(worker, repo).children[0]
    leaf_dir = directory.parent.parent / "reviewers" / leaf.session_id
    rendered = receipt.render(receipt.read_receipt(worker, repo))
    assert f"Reviewer 1 (security): {leaf.session_id}" in rendered
    assert completion.read_completion(leaf_dir) is not None
    assert child_dispatch.read_records(leaf_dir) == ()
    assert receipt.read_receipt(directory, repo).review.panels == ()
    assert len(calls) == 3


def test_a_reviewer_reads_the_retained_target_not_head_or_live_tree(
    short_repo: pathlib.Path,
) -> None:
    from agent6.harness.review import panel as review_panel

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    with review_traces.server("tools") as (url, calls):
        cfg = child_env.config(url)
        executor = child_env.dispatcher(
            repo,
            directory,
            cfg,
            budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=20),
        )
        (repo / "README.md").write_text("retained target bytes\n")
        target = executor.chain.review_target()
        assert target is not None
        target = executor.chain.retain_review_target(target, "parent")
        diff = child_env.git(repo, "diff")
        (repo / "README.md").write_text("later live bytes\n")
        assert child_env.git(repo, "show", "HEAD:README.md") == "base"
        result = review_gate.run_panel(
            role_providers.resolve_reviewers(cfg),
            review_panel.ReviewContext(task="Review changes", diff=diff),
            target=target,
            executor=executor,
            block_on="any",
            min_blocking_models=2,
            panel_id="retained",
            max_turns=3,
            tools=review_env.READING_TOOLS,
        )
    assert result.per_reviewer[0].error == "no verdict within 3 turns"
    tool_results = [m["content"] for m in calls[1]["messages"] if m["role"] == "tool"]
    assert any("retained target bytes" in text for text in tool_results), tool_results
    assert all("later live bytes" not in text for text in tool_results)
    assert (repo / "README.md").read_text() == "later live bytes\n"


def test_configured_top_level_ask_retains_panel_authority(short_repo: pathlib.Path) -> None:
    from agent6.app.parallel import launch as child_launch

    authority = child_launch.dispatch_authority(
        child_env.config(), mode="ask", session_id="review", root=short_repo
    )
    assert authority.panels and not authority.work


@pytest.mark.parametrize("source", ["operator", "model", "panel"])
def test_only_an_operator_child_can_request_a_panel_with_automatic_review_off(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A model task cannot turn itself into permission to launch reviewers."""
    from agent6.app.parallel import launch as child_launch

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    clone = short_repo / "worker"
    cfg = child_env.config()
    cfg = cfg.model_copy(update={"review": cfg.review.model_copy(update={"when": "never"})})
    path, launch = child_env.launch_worker(repo, clone, cfg, monkeypatch)
    contract = (
        kinds.ConversationContract(system="s", opening="o", max_turns=1)
        if source == "panel"
        else None
    )
    launch = launch.model_copy(
        update={"task_source": source, "task": "/review HEAD^..HEAD", "contract": contract}
    )
    child_launch.write(path.parent, launch)
    authority = child_launch.dispatch_authority(
        cfg, mode="run", session_id=launch.session_id, root=clone
    )
    assert not authority.work and authority.panels == (source == "operator")
    assert launch.limits and authority.deadline_at == launch.limits.deadline_at
    assert not child_launch.dispatch_authority(
        cfg, mode="run", session_id=launch.session_id, root=repo
    ).panels


@pytest.mark.parametrize(
    ("when", "steer"), [("verify_fail", False), ("never", False), ("never", True)]
)
def test_ask_review_uses_real_reviewer_sessions(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, when: str, steer: bool
) -> None:
    """An explicit comparison dispatches and records one reviewer even without a schedule."""
    from agent6 import paths
    from agent6.ui.cli import entry
    from agent6.viewmodel import receipt

    repo = short_repo / "origin"
    child_env.init_repo(repo)
    (repo / "README.md").write_text("base\nchanged\n")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    with review_traces.server("pass") as (url, calls):
        config = short_repo / "cfg.toml"
        config.write_text(f'''[providers.p]
backend = "openai"
base_url = "{url}"
[models.default]
model = "p/base"
verify = "never"
decompose = false
[sandbox]
isolation = "none"
protect_git = "off"
run_commands = "deny"
[review]
when = "{when}"
[harness]
verify.command = []
''')
        args = ["--config", str(config)]
        assert entry.cli_main([*args, "ask", "inspect" if steer else "/review"]) == 0
        (parent,) = (paths.state_dir(repo) / "sessions" / "asks").iterdir()
        if steer:
            assert len(calls) == 1
            assert entry.cli_main([*args, "resume", parent.name, "--steer", "/review"]) == 0
    view = receipt.read_receipt(parent, repo)
    assert len(view.children) == 1 and len(view.review.panels) == 1
    assert view.review.panels[0].completion == "complete"
    assert view.review.panels[0].reviewers[0].session_id == view.children[0].session_id
    assert len(calls) == (3 if steer else 2)
