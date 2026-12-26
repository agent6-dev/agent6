from __future__ import annotations

import dataclasses
import functools
import pathlib
from typing import Any, Literal
from unittest import mock

import pytest

from agent6 import evidence, paths
from agent6.app import merge
from agent6.config import model as config_model
from agent6.sessions import journal, journal_gates, manifest
from agent6.sessions import layout as sessions_layout
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from tests.unit import test_cli_sessions_merge as merge_tests


@pytest.mark.parametrize("method", ["ff_only", "merge", "squash"])
def test_merge_records_bounds_for_reversal(
    tmp_path: pathlib.Path, method: Literal["ff_only", "merge", "squash"]
) -> None:
    """All merge methods retain the target's old tip and the actual method."""
    base = merge_tests._setup_run(
        tmp_path, "receipt", commits=[("a", "one", "one"), ("b", "two", "two")]
    )
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="receipt"
    )
    outcome = merge.execute_merge(
        tmp_path,
        layout=layout,
        manifest=manifest.read_manifest(layout.session_dir),
        run_branch="agent6/receipt",
        target="main",
        method=method,
        cfg=config_model.Config(),
        identity=git_read.CommitIdentity(),
        message="merge",
    )
    assert outcome.status == "merged"
    stamp = manifest.read_manifest(layout.session_dir).merged
    assert stamp is not None
    assert stamp.model_dump().get("method") == method
    assert stamp.model_dump().get("target_before") == base


def test_historical_stamp_keeps_unknown_bounds(tmp_path: pathlib.Path) -> None:
    """A legacy stamp never guesses a method or starting target."""
    stamp = manifest.MergeStamp.model_validate({"sha": "a" * 40, "into": "main"})
    assert "method" in stamp.model_dump()
    assert stamp.model_dump()["method"] is None
    assert stamp.model_dump()["target_before"] is None


def test_failed_stamp_does_not_claim_the_merge_failed(tmp_path: pathlib.Path) -> None:
    """A manifest write failure leaves a successful merge explicitly unstamped."""
    merge_tests._setup_run(tmp_path, "receipt", commits=[("a", "one", "one")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="receipt"
    )
    with mock.patch("agent6.app.stamps.write_manifest", side_effect=OSError("disk full")):
        outcome = merge.execute_merge(
            tmp_path,
            layout=layout,
            manifest=manifest.read_manifest(layout.session_dir),
            run_branch="agent6/receipt",
            target="main",
            method="merge",
            cfg=config_model.Config(),
            identity=git_read.CommitIdentity(),
            message="merge",
        )
    assert outcome.status == "merged" and outcome.stamp_error == "disk full"
    assert manifest.read_manifest(layout.session_dir).merged is None


@pytest.mark.parametrize("method", ["ff_only", "merge", "squash"])
def test_reversal_uses_objects_even_after_source_ref_pruning(
    tmp_path: pathlib.Path, method: str
) -> None:
    """Reversal depends on recorded object ids, never a surviving source ref."""
    from agent6.viewmodel import receipt

    base = merge_tests._setup_run(
        tmp_path, "receipt", commits=[("a", "one", "one"), ("b", "two", "two")]
    )
    source = merge_tests._git(tmp_path, "rev-parse", "agent6/receipt")
    from agent6.vcs.git import merge_ops

    merged = merge_ops.plumb_merge(
        tmp_path, "main", source, method=method, message="merge"
    ).merged_sha
    merge_tests._git(tmp_path, "update-ref", "-d", "refs/heads/agent6/receipt")
    stamp = manifest.MergeStamp.model_validate(
        {"method": method, "sha": merged, "target_before": base, "tip": source}
    )
    plan = receipt.revert_plan(tmp_path, stamp)
    assert plan.kind == method
    assert plan.mainline == (1 if method == "merge" else None)
    assert plan.commits[0] == merged
    assert len(plan.commits) == (2 if method == "ff_only" else 1)


def test_reversal_refuses_missing_objects_and_unverified_parents(tmp_path: pathlib.Path) -> None:
    """Missing or contradictory merge facts never produce executable-looking guidance."""
    from agent6.viewmodel import receipt

    base = merge_tests._setup_run(tmp_path, "receipt", commits=[("a", "one", "one")])
    for stamp in (
        manifest.MergeStamp(sha="f" * 40, method="squash", target_before=base),
        manifest.MergeStamp(sha=base, method="merge", target_before="e" * 40),
        manifest.MergeStamp(sha=base),
    ):
        plan = receipt.revert_plan(tmp_path, stamp)
        assert plan.kind == "manual" and plan.commits == ()
        assert "cannot determine a safe revert" in plan.explanation
    absent = receipt.revert_plan(tmp_path, None)
    assert absent.kind == "not_recorded"
    assert "no merge recorded" in absent.explanation
    assert "no merge occurred" not in absent.explanation


def test_fast_forward_with_merges_requires_a_manual_plan(tmp_path: pathlib.Path) -> None:
    """Fast-forward reversal never guesses a mainline for a two-parent commit."""
    from agent6.vcs.git import merge_ops
    from agent6.viewmodel import receipt

    base = merge_tests._setup_run(tmp_path, "receipt", commits=[("a", "one", "one")])
    merged = merge_ops.plumb_merge(
        tmp_path, "main", "agent6/receipt", method="merge", message="merge"
    ).merged_sha
    stamp = manifest.MergeStamp(sha=merged, method="ff_only", target_before=base)
    plan = receipt.revert_plan(tmp_path, stamp)
    assert plan.kind == "manual" and plan.mainline is None and not plan.commits


@pytest.mark.parametrize(
    "before,after,end,word",
    [
        ("a", "a", "a", "Final tree passed"),
        ("a", "a", "b", "Final tree not certified"),
        ("a", "b", "b", "Final tree not certified"),
    ],
)
def test_receipt_binds_pass_to_observed_tree(
    tmp_path: pathlib.Path, before: str, after: str, end: str, word: str
) -> None:
    """A receipt cannot promote an old pass or a mutating check into final-tree evidence."""
    import json

    from agent6.viewmodel import receipt

    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "manifest.json").write_text("{}")
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "execution_id": "exec"},
        {
            "type": "verify.end",
            "verify_id": "v",
            "execution_id": "exec",
            "command": ["true"],
            "tree_before": before,
            "tree_after": after,
            "scoped": False,
            "selected_paths": [],
            "outcome": "passed",
            "exit_code": 0,
            "duration_s": 1,
            "timeout_s": 10,
            "stdout_tail": "pass",
            "stderr_tail": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
        },
        {"type": "session.stop", "tree": end, "final_verify_id": "v", "verification": "passed"},
    ]
    (saved / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    view = receipt.read_receipt(saved, tmp_path)
    assert word in receipt.render(view)
    assert view.verifications[0].verify_id == "v"
    assert view.execution_id == "exec"


@pytest.mark.parametrize("stamped", [True, False])
def test_the_receipt_names_an_execution_once(tmp_path: pathlib.Path, stamped: bool) -> None:
    """The execution id prints once even without a target or settings stamp."""
    import json

    from agent6 import kinds
    from agent6.viewmodel import receipt

    stamp = evidence.ExecutionTargetEvidence(
        target_id="t1",
        execution_id="e1",
        target=kinds.ExecutionTargetStamp(
            transport="local",
            host_root=pathlib.Path("/work"),
            command_root=pathlib.Path("/work"),
            user="1000",
            home="/home/op",
            environment=kinds.ExecutionEnvironmentPolicy(inherit=False, variable_names=()),
        ),
    )
    rows = [{"type": "session.start", "execution_id": "e1"}]
    if stamped:
        rows.insert(
            0, {"type": "execution.target", **evidence.TARGET.dump_python(stamp, mode="json")}
        )
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    view = receipt.read_receipt(tmp_path, tmp_path)
    assert view.execution_id == "e1"
    assert receipt.render(view).count("Execution: e1") == 1


def test_legacy_receipt_marks_unknown_capture_and_no_gate(tmp_path: pathlib.Path) -> None:
    """Historical tails never imply complete output, and no gate never implies a pass."""
    import json

    from agent6.viewmodel import receipt

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "verify.end", "command": ["true"], "exit_code": 0, "stdout_tail": "ok"})
        + "\n"
    )
    text = receipt.render(receipt.read_receipt(tmp_path, tmp_path))
    assert "capture completeness unknown" in text
    assert "2000" in text
    assert "Final tree not certified" in text
    (tmp_path / "logs.jsonl").write_text("")
    assert "No verification recorded" in receipt.render(receipt.read_receipt(tmp_path, tmp_path))


@pytest.mark.parametrize(
    "stdout,stderr,notice",
    [
        (False, False, ""),
        (True, False, "Output: stdout truncated"),
        (False, True, "Output: stderr truncated"),
        (True, True, "Output: stdout truncated; stderr truncated"),
        (None, False, "Output: capture completeness unknown"),
    ],
)
def test_attempt_summary_names_only_cut_streams(
    stdout: bool | None, stderr: bool | None, notice: str
) -> None:
    """Complete captures add no per-attempt noise, and unknown capture stays unknown."""
    from agent6.viewmodel import receipt

    summary = receipt.verification_summary(
        _record(stdout_truncated=stdout, stderr_truncated=stderr)
    )
    output = [line for line in summary.splitlines() if line.startswith("Output")]
    assert output == ([notice] if notice else [])
    assert "2000" not in summary and "complete capture" not in summary


@pytest.mark.parametrize(
    "target,execution,line",
    [
        ("t", None, "Environment: t"),
        (None, "e", "Execution: e"),
        ("t", "e", "Environment: t; execution: e"),
    ],
)
def test_verification_keeps_each_recorded_identity(
    target: str | None, execution: str | None, line: str
) -> None:
    """An attempt can name its target or execution without knowing the other."""
    from agent6.viewmodel import receipt

    summary = receipt.verification_summary(_record(target_id=target, execution_id=execution))
    assert line in summary.splitlines()


def test_receipt_cli_states_the_cap_once_for_multiple_attempts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI receipt keeps one output cap and each attempt's truncation evidence."""
    import json

    from agent6.ui.cli import entry
    from tests import review_helpers

    saved = review_helpers.reviewed_session(tmp_path)
    with saved.logs_path.open("a", encoding="utf-8") as stream:
        for cut in (False, True):
            row = dataclasses.asdict(_record(stdout_truncated=cut, stderr_truncated=False))
            stream.write(json.dumps({"type": "verify.end", **row}) + "\n")
    monkeypatch.chdir(tmp_path)
    assert entry.main(["sessions", "receipt", saved.session_id]) == 0
    out = capsys.readouterr().out
    assert "Testing (output cap: 2000 characters per stream)\n" in out
    assert out.count("2000 characters") == 1
    assert out.count("stdout truncated") == 1
    assert "complete capture" not in out
    assert out.count("Environment: not recorded") == 1
    assert "execution: unknown" not in out and "Environment: unknown" not in out
    assert "Git commands below" not in out and "These commands are not run." not in out
    explanation = out.partition("\nHow to revert\n")[2]
    assert len(explanation.splitlines()) == 1, "the way to revert ends the receipt"


def test_receipt_cli_is_read_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The receipt command reads evidence without needing a configured provider."""
    import json

    from agent6.ui.cli import entry

    merge_tests._setup_run(tmp_path, "receipt", commits=[])
    monkeypatch.chdir(tmp_path)
    assert entry.main(["sessions", "receipt", "receipt", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["session_id"] == "receipt"
    assert data["verifications"] == []


def test_receipt_compares_recorded_panel_with_end_tree(tmp_path: pathlib.Path) -> None:
    """A finished reviewed session compares immutable tree content without a checkout."""
    from agent6.sessions import event_log
    from agent6.viewmodel import receipt
    from tests import review_helpers

    saved = review_helpers.reviewed_session(tmp_path)
    sink = event_log.EventSink(saved.logs_path)
    sink.emit(
        journal.SessionStop(
            execution_id="execution",
            tree="ht",
            reason="finish_session",
            last_turn=1,
            verification="passed",
        )
    )
    view = receipt.read_receipt(saved.session_dir, tmp_path)
    assert view.review.freshness == "current"
    sink.emit(
        journal.SessionStop(
            execution_id="execution",
            tree="other",
            reason="finish_session",
            last_turn=1,
            verification="passed",
        )
    )
    assert receipt.read_receipt(saved.session_dir, tmp_path).review.freshness == "stale"


def test_historical_baseline_marks_only_its_observation(tmp_path: pathlib.Path) -> None:
    """An id-less baseline event never relabels every earlier verification as baseline."""
    from agent6.viewmodel import receipt

    (tmp_path / "logs.jsonl").write_text(
        '{"type":"verify.end","command":["true"],"exit_code":0}\n'
        '{"type":"verify.end","command":["false"],"exit_code":1}\n'
        '{"type":"verify.baseline","ok":false}\n',
        encoding="utf-8",
    )
    view = receipt.read_receipt(tmp_path, tmp_path)
    assert [record.baseline for record in view.verifications] == [False, True]


@pytest.mark.parametrize("method", ["ff_only", "merge", "squash", None])
def test_revert_request_carries_recorded_facts(tmp_path: pathlib.Path, method: str | None) -> None:
    """A new worker gets recorded facts without needing masked session files."""
    from agent6.app import stamps
    from agent6.vcs.git import merge_ops
    from agent6.viewmodel import receipt

    base = merge_tests._setup_run(tmp_path, "receipt", commits=[("a", "one", "one")])
    saved = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "receipt")
    tip = merge_tests._git(tmp_path, "rev-parse", "agent6/receipt")
    merged = merge_ops.plumb_merge(tmp_path, "main", tip, method=method or "merge", message="merge")
    stamped = manifest.read_manifest(saved.session_dir).model_copy(
        update={
            "merged": manifest.MergeStamp.model_validate(
                {
                    "sha": merged.merged_sha,
                    "method": method,
                    "target_before": base,
                    "tip": tip,
                    "into": "main",
                }
            )
        }
    )
    stamps.write_manifest(saved.manifest_path, stamped)
    view = receipt.read_receipt(saved.session_dir, tmp_path)
    task = receipt.revert_request(view)
    assert base in task and merged.merged_sha in task and tip in task
    assert "main" in task and (method or "not recorded") in task
    if method:
        assert "Commits to revert in order: " + ", ".join(view.revert.commits) in task
    else:
        assert "No safe plan determined" in task
    if method == "merge":
        assert "Mainline: 1" in task
    assert "Inspect the receipt" not in task and "isolated run" not in task
    payload = receipt.as_dict(view)
    commands = [line for line in payload["text"].splitlines() if line.startswith("git revert")]
    assert payload["revert_commands"] == commands and len(commands) == len(view.revert.commits)
    assert ("These commands are not run." in payload["text"]) == bool(commands)


def _record(**changes: Any) -> evidence.VerificationEvidence:
    return dataclasses.replace(
        evidence.VerificationEvidence(
            verify_id="v",
            execution_id=None,
            command=("true",),
            tree_before=None,
            tree_after=None,
            scoped=False,
            selected_paths=(),
            outcome="denied",
            exit_code=None,
            duration_s=0.0,
            timeout_s=0.0,
            stdout_tail="",
            stderr_tail="",
            stdout_truncated=False,
            stderr_truncated=False,
            reason="not available",
        ),
        **changes,
    )


def test_summary_states_the_outcome_once() -> None:
    """A denied attempt's summary read "denied, denied"; the outcome is said once."""
    from agent6.viewmodel import receipt

    assert receipt.verification_summary(_record()).startswith("v: denied, full gate\n")
    passed = _record(outcome="passed", exit_code=0)
    assert receipt.verification_summary(passed).startswith("v: passed, exit 0, full gate\n")


@pytest.mark.parametrize("unreadable", [False, True])
def test_receipt_review_names_absent_panels_but_preserves_read_failures(
    tmp_path: pathlib.Path, unreadable: bool
) -> None:
    """No panel is a known absence, not an unknown review result."""
    from agent6.viewmodel import receipt

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text('{"type":' if unreadable else "")
    text = receipt.render(receipt.read_receipt(tmp_path, tmp_path))
    if unreadable:
        assert "Review: unknown · freshness: unknown" in text
        assert "no panel ran" not in text
    else:
        assert "Review: no panel ran\n" in text
        assert "freshness:" not in text


def test_receipt_payload_carries_the_rendered_text(tmp_path: pathlib.Path) -> None:
    """The web client rendered its own receipt; the payload carries the shared text."""
    from agent6.viewmodel import receipt

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text("")
    view = receipt.read_receipt(tmp_path, tmp_path)
    assert receipt.as_dict(view)["text"] == receipt.render(view, include_output=False)


def test_receipt_uses_one_shared_scan_without_per_line_adapters(tmp_path: pathlib.Path) -> None:
    """Receipt reads share the listing scan and do not build schemas per journal line."""
    import json

    import pydantic

    from agent6.viewmodel import receipt
    from agent6.viewmodel.session import log as session_log

    row = json.dumps({"type": "verify.end", "verify_id": "v", "command": ["true"], "exit_code": 0})
    (tmp_path / "logs.jsonl").write_text((row + "\n") * 2000)
    with (
        mock.patch.object(
            session_log, "scan_session_log", wraps=session_log.scan_session_log
        ) as scan,
        mock.patch.object(pydantic, "TypeAdapter", wraps=pydantic.TypeAdapter) as adapter,
    ):
        receipt.read_receipt(tmp_path, tmp_path)
    assert adapter.call_count == 0
    scan.assert_called_once_with(tmp_path / "logs.jsonl")


def test_torn_live_journal_keeps_evidence_but_cannot_certify(tmp_path: pathlib.Path) -> None:
    """A torn multibyte tail keeps earlier output without certifying a tree."""
    from agent6.sessions import event_log
    from agent6.viewmodel import receipt
    from agent6.viewmodel.session import log as session_log

    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    sink.emit(
        journal_gates.VerifyEnd(
            verify_id="v",
            command=["true"],
            exit_code=0,
            tree_before="tree",
            tree_after="tree",
            stdout_tail="the retained output",
            stderr_tail="",
            scoped=False,
            selected_paths=[],
            outcome="passed",
            duration_s=1.0,
            timeout_s=10.0,
            baseline=False,
            reason="",
        )
    )
    sink.emit(
        journal.SessionStop(
            execution_id="execution",
            reason="finish_session",
            last_turn=1,
            verification="passed",
            final_verify_id="v",
            tree="tree",
        )
    )
    with sink.path.open("ab") as stream:
        stream.write(b'{"type":"session.resume","user_task":"\xe2\x82')
    view = receipt.read_receipt(tmp_path, tmp_path)
    assert len(view.verifications) == 1
    assert view.verifications[0].stdout_tail == "the retained output"
    assert "Final tree not certified" in receipt.render(view)
    assert view.review == session_log.scan_session_log(sink.path).review
    assert view.evidence_notes


def test_local_lifecycle_reason_names_the_target_once(tmp_path: pathlib.Path) -> None:
    from agent6.viewmodel import receipt

    (tmp_path / "logs.jsonl").write_text(
        '{"type":"execution.environment","target_id":"host","outcome":"not_applicable",'
        '"reason":"Local host lifecycle is not managed by agent6."}\n'
    )
    text = receipt.render(receipt.read_receipt(tmp_path, tmp_path))
    assert "Environment (target host): Local host lifecycle is not managed by agent6." in text


_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


@pytest.mark.parametrize("backend", ["git", "gitoxide"])
@pytest.mark.parametrize(
    ("method", "brought"),
    [("squash", 1), ("tasks", 1), ("ff_only", 1), ("tasks", 3), ("ff_only", 3)],
)
def test_a_merge_that_made_the_first_commit_gets_the_plan_of_any_other(
    tmp_path: pathlib.Path,
    backend: Literal["git", "gitoxide"],
    method: Literal["squash", "tasks", "ff_only"],
    brought: int,
) -> None:
    """A target that had no commit records `target_before = ""`, which read as not recorded.

    The commits are shaped as each method leaves them on a target with no commit: a squash
    makes one commit without a parent, `tasks` and `ff_only` put the run's own line there.
    """
    if backend == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    from agent6.vcs.git import policy
    from agent6.viewmodel import receipt

    git = functools.partial(merge_tests._git, tmp_path)
    git("init", "-q", "-b", "main")
    git("checkout", "-q", "--orphan", "agent6/receipt")
    for number in range(brought):
        (tmp_path / f"file{number}.txt").write_text(f"{number}\n")
        git("add", "-A")
        git("commit", "-q", "-m", f"commit {number}")
    tip = git("rev-parse", "HEAD")
    merged = tip
    if method == "squash":
        merged = git("commit-tree", f"{tip}^{{tree}}", "-m", "squash")
    git("update-ref", "refs/heads/main", merged)
    git("checkout", "-q", "main")
    stamp = manifest.MergeStamp(sha=merged, method=method, target_before="", tip=tip)
    with policy.use(policy.GitPolicy(backend=backend)):
        plan = receipt.revert_plan(tmp_path, stamp)
    assert plan.kind == method and plan.mainline is None
    assert plan.commits == tuple(git("rev-list", "--topo-order", merged).split())
    assert len(plan.commits) == brought
    # The commands the receipt prints leave the target with the tree it had: none.
    for commit in plan.commits:
        git("revert", "--no-edit", commit)
    assert git("rev-parse", "HEAD^{tree}") == _EMPTY_TREE
    assert git("status", "--porcelain") == ""


def test_a_first_commit_plan_refuses_what_it_cannot_verify(tmp_path: pathlib.Path) -> None:
    """A squash commit that has a parent, a merge inside the line and a null bound stay manual."""
    from agent6.viewmodel import receipt

    git = functools.partial(merge_tests._git, tmp_path)
    git("init", "-q", "-b", "main")
    for number in range(2):
        (tmp_path / f"file{number}.txt").write_text(f"{number}\n")
        git("add", "-A")
        git("commit", "-q", "-m", f"commit {number}")
    tip = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "side", "HEAD~1")
    (tmp_path / "side.txt").write_text("side\n")
    git("add", "-A")
    git("commit", "-q", "-m", "side")
    git("merge", "-q", "--no-ff", "-m", "merge", "main")
    joined = git("rev-parse", "HEAD")
    unverified = "The recorded target-parent relationship could not be verified"
    for stamp, words in (
        (manifest.MergeStamp(sha=tip, method="squash", target_before=""), unverified),
        (manifest.MergeStamp(sha=tip, method="merge", target_before=""), unverified),
        (
            manifest.MergeStamp(sha=joined, method="ff_only", target_before=""),
            "The fast-forward contains merges or no new commits",
        ),
        (manifest.MergeStamp(sha=tip, method="squash", target_before=None), "cannot determine"),
    ):
        plan = receipt.revert_plan(tmp_path, stamp)
        assert plan.kind == "manual" and plan.commits == ()
        assert words in plan.explanation and "cannot determine a safe revert" in plan.explanation
