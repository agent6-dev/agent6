# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 sessions compare`: advisory verify+judge ranking across already-run candidates.

Real tmp git repos + fabricated run state (manifest.json + logs.jsonl), same fabrication pattern as
test_cli_runs_merge.py (branches) and test_parallel_orchestrator.py (`_write_fake_run`). The judge
path is driven with scripted reviewer sessions (no network).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast, override

import pytest

from agent6 import budget as agent6_budget
from agent6 import budget_usage, child_records, kinds, paths
from agent6.app import compare as app_compare
from agent6.app.parallel import children as app_children
from agent6.config import layer_data
from agent6.config import model as config_model
from agent6.harness.parallel import rank as parallel_rank
from agent6.providers import provider_calls, provider_types
from agent6.sessions import child_dispatch, completion
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import compare_ranking, entry, sessions_compare
from agent6.viewmodel import format


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(repo: pathlib.Path) -> str:
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


def _setup_run(
    repo: pathlib.Path,
    session_id: str,
    *,
    base_sha: str,
    commits: list[tuple[str, str, str]],
    task: str = "implement the thing",
    status: str = "passed",
    cost: float = 0.05,
    plan_points: float = 0.0,
    manifest_extra: dict[str, Any] | None = None,
    budget_extra: dict[str, Any] | None = None,
) -> None:
    """Cut agent6/<session_id> off base_sha with commits and write the run's state fixture.

    Writes manifest.json and logs.jsonl, then returns the checkout to where it was;
    *manifest_extra* merges extra manifest fields (a child's lineage, a compare stamp) and
    *budget_extra* extra budget row fields.
    """
    branch = f"agent6/{session_id}"
    current = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-q", base_sha)
    _git(repo, "checkout", "-q", "-b", branch)
    for name, content, msg in commits:
        (repo / name).write_text(content, encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", msg)
    _git(repo, "checkout", "-q", current)

    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": session_id,
                "base_sha": base_sha,
                "base_branch": "main",
                "run_branch": branch,
                "user_task": task,
                **(manifest_extra or {}),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": task},
        {
            "type": "budget.update",
            "usd_total": cost,
            "plan_observed_points": plan_points,
            "plan_used_percent": plan_points,
            **(budget_extra or {}),
        },
    ]
    if status == "passed":
        events.append(
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
        )
    elif status == "failed":
        events.append(
            {"type": "session.stop", "reason": "provider_error", "verification": "unverified"}
        )
    layout.logs_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    # Run state is isolated by the autouse `_isolate_state` fixture (conftest.py)
    # to a tmp dir OUTSIDE this one; nesting XDG_STATE_HOME under tmp_path here
    # would put untracked run state inside the repo's own working tree, where a
    # second run's `git add -A` sweeps it onto that run's branch and a later
    # checkout back to main deletes it as "not in this branch's tree".
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_compare_needs_at_least_two_ids(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    rc = entry.main(["sessions", "compare", "run-AAAA11"])
    assert rc == 2
    assert "2 or more session ids, or one --parallel group id" in capsys.readouterr().err


def test_compare_of_a_group_id_compares_its_children(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A group id given alone names every child carrying it, in child order.

    It read as one run, too few, and `sessions show` called it ambiguous.
    """
    base = _init_repo(repo)
    for child, cost in ((1, 0.09), (2, 0.01)):
        _setup_run(
            repo,
            f"fan-{child}",
            base_sha=base,
            commits=[(f"{child}.txt", "x\n", f"add {child}")],
            cost=cost,
            manifest_extra={"parallel": {"group": "fan", "number": child, "parent": "fan"}},
        )
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    assert entry.main(["sessions", "compare", "fan"]) == 0
    out = capsys.readouterr().out
    assert "comparing 2 sessions" in out
    assert "fan-1" in out and "fan-2" in out and "run-AAAA11" not in out


def test_compare_unknown_id_errors_loudly(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    rc = entry.main(["sessions", "compare", "run-AAAA11", "nonexistent"])
    assert rc == 2
    assert "no session matches" in capsys.readouterr().err


def test_compare_ambiguous_id_errors_loudly(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(repo, "run-DUPXX1", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    _setup_run(repo, "run-DUPXX2", base_sha=base, commits=[("b.txt", "b\n", "add b")])
    _setup_run(repo, "run-CCCC33", base_sha=base, commits=[("c.txt", "c\n", "add c")])
    rc = entry.main(["sessions", "compare", "run-DUP", "run-CCCC33"])
    assert rc == 2
    assert "ambiguous" in capsys.readouterr().err


def test_compare_rejects_duplicate_id(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")])
    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-AAAA11"])
    assert rc == 2
    assert "more than once" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Mechanical path (no reviewer model configured)
# ---------------------------------------------------------------------------


def test_compare_prefix_resolution_and_mechanical_ranking(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    # Cheaper child fails verify; the other passes -- verify-pass must win despite
    # costing more (mechanical_ranking: verify-pass first, then lower cost).
    _setup_run(
        repo,
        "run-AAAA11",
        base_sha=base,
        commits=[("a.txt", "a\n", "add a")],
        status="failed",
        cost=0.01,
    )
    _setup_run(
        repo,
        "run-BBBB22",
        base_sha=base,
        commits=[("b.txt", "b\n", "add b")],
        status="passed",
        cost=0.09,
    )
    rc = entry.main(["sessions", "compare", "run-AAAA", "run-BBBB22"])  # unique prefix + exact id
    assert rc == 0
    out = capsys.readouterr().out
    assert "ranked candidates" in out
    assert out.index("run-BBBB22") < out.index("run-AAAA11")
    assert "agent6 sessions merge" not in out
    assert next(ln for ln in out.splitlines() if "run-BBBB22" in ln).endswith("   not merged")
    assert "no reviewer model configured" in out
    # Candidate spend is totaled; no judge ran, so no judge figure.
    assert "total: candidates $0.10" in out and "+ judge" not in out


def test_compare_row_of_a_run_without_a_commit_has_nothing_to_merge(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ranked run that committed nothing has no branch, so its row says so."""
    base = _init_repo(repo)
    _setup_run(repo, "run-CCCC77", base_sha=base, commits=[("c.txt", "c\n", "add c")])
    _setup_run(repo, "run-NNNN88", base_sha=base, commits=[], status="passed", cost=0.01)
    _git(repo, "branch", "-D", "agent6/run-NNNN88")  # a run's branch appears at its first commit
    assert entry.main(["sessions", "compare", "run-CCCC77", "run-NNNN88"]) == 0
    out = capsys.readouterr().out
    assert next(ln for ln in out.splitlines() if "run-CCCC77" in ln).endswith("   not merged")
    assert next(ln for ln in out.splitlines() if "run-NNNN88" in ln).endswith(
        "nothing to merge (no commit)"
    )


def test_compare_marks_a_run_merged_only_until_its_next_commit(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resumed run's new commit needs a merge even when its earlier work was merged."""
    base = _init_repo(repo)
    _setup_run(repo, "run-MMMM55", base_sha=base, commits=[("m.txt", "m\n", "add m")])
    _setup_run(repo, "run-NNNN66", base_sha=base, commits=[("n.txt", "n\n", "add n")])
    assert entry.main(["sessions", "merge", "run-MMMM55"]) == 0
    capsys.readouterr()
    compare = ["sessions", "compare", "run-MMMM55", "run-NNNN66"]
    assert entry.main(compare) == 0
    out = capsys.readouterr().out
    merged_row = next(line for line in out.splitlines() if "run-MMMM55" in line)
    assert merged_row.endswith("merged into main")
    other_row = next(line for line in out.splitlines() if "run-NNNN66" in line)
    assert other_row.endswith("   not merged")

    _git(repo, "switch", "agent6/run-MMMM55")
    (repo / "m.txt").write_text("more\n", encoding="utf-8")
    _git(repo, "commit", "-qm", "extend m", "--", "m.txt")
    _git(repo, "update-ref", "refs/agent6/run-MMMM55/head", "HEAD")
    _git(repo, "switch", "main")
    assert entry.main(compare) == 0
    out = capsys.readouterr().out
    resumed_row = next(line for line in out.splitlines() if "run-MMMM55" in line)
    assert resumed_row.endswith("   not merged")


def test_compare_rows_and_total_format_cost_the_same_way(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Per-row and total costs render through the one cost formatter.

    Hand-formatting the rows at four decimals put '$1.5000' above a '$1.52' total.
    """
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-CCCC33",
        base_sha=base,
        commits=[("c.txt", "c\n", "add c")],
        status="passed",
        cost=1.50,
    )
    _setup_run(
        repo,
        "run-DDDD44",
        base_sha=base,
        commits=[("d.txt", "d\n", "add d")],
        status="passed",
        cost=0.02,
    )
    assert entry.main(["sessions", "compare", "run-CCCC33", "run-DDDD44"]) == 0
    out = capsys.readouterr().out
    assert "$1.5000" not in out
    assert "$1.50" in out
    assert "total: candidates $1.52" in out


def test_compare_excludes_a_run_that_never_finished(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that died before session.stop is dropped from a hand-picked comparison, and said so.

    Its truncated spend is the lowest, so mechanical ranking floated it to first place with a
    merge suggestion; the group already excludes such children.
    """
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-EEEE55",
        base_sha=base,
        commits=[("e.txt", "e\n", "add e")],
        status="failed",  # a real verdict, and the more expensive run
        cost=0.09,
    )
    _setup_run(
        repo,
        "run-FFFF66",
        base_sha=base,
        commits=[("f.txt", "f\n", "add f")],
        status="crashed",  # no session.stop
        cost=0.01,
    )
    # A recorded-but-dead worker pid is what makes an unfinished run read "dead".
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="run-FFFF66")
    (layout.session_dir / "worker.pid").write_text("999999999\nturn", encoding="utf-8")

    assert entry.main(["sessions", "compare", "run-EEEE55", "run-FFFF66"]) == 0
    out = capsys.readouterr().out
    assert "1. run-EEEE55" in out
    assert "1. run-FFFF66" not in out
    assert "agent6 sessions merge run-FFFF66" not in out
    assert "run-FFFF66" in out and "dead" in out  # named as excluded, not hidden


def test_compare_excludes_a_run_that_is_still_live(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live run is dropped from a comparison like a died one.

    Its verify reads None and its spend is truncated to the lowest, so ranking floated the
    half-done run to first place with a merge suggestion for a branch still moving.
    """
    import os

    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-GGGG77",
        base_sha=base,
        commits=[("g.txt", "g\n", "add g")],
        status="failed",
        cost=0.09,
    )
    _setup_run(
        repo,
        "run-HHHH88",
        base_sha=base,
        commits=[("h.txt", "h\n", "add h")],
        status="crashed",  # no session.stop...
        cost=0.01,
    )
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="run-HHHH88")
    (layout.session_dir / "worker.pid").write_text(
        f"{os.getpid()}\nturn", encoding="utf-8"
    )  # ...but LIVE

    assert entry.main(["sessions", "compare", "run-GGGG77", "run-HHHH88"]) == 0
    out = capsys.readouterr().out
    assert "1. run-GGGG77" in out
    assert "1. run-HHHH88" not in out
    assert "agent6 sessions merge run-HHHH88" not in out
    assert "run-HHHH88 is still running" in out  # named as excluded, with why


def test_compare_is_read_only(repo: pathlib.Path) -> None:
    """Never merges, never writes to the run's own branch/manifest."""
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")])
    head_before = _git(repo, "rev-parse", "main")
    manifest_before = (
        sessions_layout.SessionLayout(
            state_dir=paths.state_dir(repo), session_id="run-AAAA11"
        ).manifest_path
    ).read_text(encoding="utf-8")
    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])
    assert rc == 0
    assert _git(repo, "rev-parse", "main") == head_before
    assert (
        sessions_layout.SessionLayout(
            state_dir=paths.state_dir(repo), session_id="run-AAAA11"
        ).manifest_path
    ).read_text(encoding="utf-8") == manifest_before


# ---------------------------------------------------------------------------
# Judge path (scripted reviewer sessions, no network)
# ---------------------------------------------------------------------------


def _write_reviewer_config(repo: pathlib.Path) -> None:
    p = paths.repo_config_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        '[providers.anthropic]\nbackend = "anthropic"\napi_key_env = "FAKE_KEY_NOT_SET"\n\n'
        '[models.reviewer]\nmodel = "anthropic/reviewer-default"\n',
        encoding="utf-8",
    )


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeProvider:
    def __init__(
        self, replies: Sequence[str | Exception], *, after: threading.Event | None = None
    ) -> None:
        self._replies = list(replies)
        self._after = after
        self.calls = 0

    def call(self, **_kw: Any) -> Any:
        self.calls += 1
        if self._after is not None:
            assert self._after.wait(5), "the judging status did not animate"
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Resp(reply)


def _stub_reviewers(
    monkeypatch: pytest.MonkeyPatch, build: Callable[..., provider_calls.Provider]
) -> None:
    """Stand in for the spawner `sessions compare` starts its judges with.

    Each judge is a reviewer session of one reply: the scripted provider `build` returns
    for its config answers once, the text is the session's completion record, and what the
    provider billed is the session's usage. A provider that raises is a session that failed.
    """

    def spawner(
        cfg: config_model.Config, origin: pathlib.Path, record_state: pathlib.Path, **kw: Any
    ) -> app_children.GroupSpawner:
        del origin

        def start(
            children: list[child_records.ChildTask], group: str, *, at: str | None = None
        ) -> list[child_records.StartedChild]:
            assert len(children) <= cfg.harness.parallel.max_children
            started: list[child_records.StartedChild] = []
            for number, child in enumerate(children, start=1):
                assert child.contract is not None and child.settings is not None
                sid = f"{kw['parent_session_id']}-{group}-l{number}"
                session_dir = sessions_layout.bucket_dir(record_state, "reviewers") / sid
                session_dir.mkdir(parents=True)
                meter = agent6_budget.BudgetTracker(
                    max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
                )
                error = ""
                try:
                    provider = build(
                        cfg.with_model_settings("reviewer", child.settings),
                        "reviewer",
                        budget=meter,
                    )
                    reply = provider.call(
                        system=child.contract.system,
                        messages=[{"role": "user", "content": child.contract.opening}],
                    )
                    completion.write_completion(
                        session_dir,
                        completion.CompletionRecord(
                            text=reply.text,
                            stop_reason="answered",
                            output_tokens=1,
                            calls=1,
                            session_id=sid,
                        ),
                    )
                except provider_types.ProviderError as exc:
                    error = str(exc)
                usd, partial = meter.estimate_usd()
                ended: concurrent.futures.Future[child_records.ChildResult] = (
                    concurrent.futures.Future()
                )
                ended.set_result(
                    child_records.ChildResult(
                        spec=child_records.ChildSpec(
                            number, sid, session_dir, child.settings, mode="reviewer"
                        ),
                        session_dir=session_dir,
                        branch="",
                        end=child_records.ChildEnd("failed", error=error)
                        if error
                        else child_records.ChildEnd("finished"),
                        usage=budget_usage.UsageSettlement(usd=usd, usd_partial=partial, tokens=0),
                    )
                )
                started.append(child_records.StartedChild(sid, ended))
            return started

        return app_children.GroupSpawner(start, threading.Event(), lambda tasks: tasks)

    monkeypatch.setattr(app_children, "build_child_spawner", spawner)


def _rank(
    cfg: config_model.Config, candidates: list[child_records.CandidateBrief], cwd: pathlib.Path
) -> app_compare.RankOutcome:
    """Rank through the CLI's adapter, as `sessions compare` does after loading its config."""
    effective = layer_data.EffectiveConfig(config=cfg, sources={}, layers=())
    return compare_ranking.rank(effective, candidates, cwd=cwd)


def _stub_builder(provider: object) -> Any:
    """Build the scripted provider a judge's reviewer session answers from.

    Returns *provider* regardless of the arguments: any object with the fake `.call()` shape,
    cast to `Provider` for the caller.
    """

    def _build(*_a: Any, **_k: Any) -> provider_calls.Provider:
        return cast(provider_calls.Provider, provider)

    return _build


class _CostingFakeProvider(_FakeProvider):
    """A fake provider that bills each call into the BudgetTracker its builder received."""

    budget: agent6_budget.BudgetTracker | None = None

    @override
    def call(self, **kw: Any) -> Any:
        assert self.budget is not None
        self.budget.record(
            route=kinds.ModelRoute("reviewer-default", "reviewer-default"),
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            cost_usd=0.0102,
        )
        return super().call(**kw)


def _costing_stub_builder(provider: _CostingFakeProvider) -> Any:
    """`_stub_builder`, but hands the provider the budget it must bill into."""

    def _build(*_a: Any, **kw: Any) -> provider_calls.Provider:
        provider.budget = kw["budget"]
        return cast(provider_calls.Provider, provider)

    return _build


def test_compare_uses_judge_when_reviewer_configured(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")], cost=0.10)
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")], cost=0.02)
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'
    provider = _FakeProvider([verdict])
    _stub_reviewers(monkeypatch, _stub_builder(provider))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    out = capsys.readouterr().out
    assert out.index("run-BBBB22") < out.index("run-AAAA11")
    assert "judge: b is cleaner" in out
    assert "no reviewer model configured" not in out
    assert provider.calls == 1


def test_compare_total_line_accounts_the_judge_calls_own_spend(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The judge call's spend lands on the ranked report's total line."""
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")], cost=0.10)
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")], cost=0.02)
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'
    provider = _CostingFakeProvider([verdict])
    _stub_reviewers(monkeypatch, _costing_stub_builder(provider))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "total: candidates $0.12 + judge $0.01 = $0.13" in out


def test_plan_points_and_a_judge_s_dollars_are_not_added(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Points and dollars stay apart; summed, `2pt + judge $0.01` would count the dollars only.

    The sum is for an all-dollar line; without a judge figure the candidates' points stay too.
    """
    base = _init_repo(repo)
    for sid, name in (("run-AAAA11", "a"), ("run-BBBB22", "b")):
        _setup_run(
            repo,
            sid,
            base_sha=base,
            commits=[(f"{name}.txt", f"{name}\n", f"add {name}")],
            cost=0.0,
            plan_points=1.0,
        )
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'
    _stub_reviewers(monkeypatch, _costing_stub_builder(_CostingFakeProvider([verdict])))
    assert entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"]) == 0
    out = capsys.readouterr().out
    assert "total: candidates 2pt + judge $0.01\n" in out


def test_without_a_judge_the_candidates_keep_their_points(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two plan-metered candidates and no reviewer: the total line is their points."""
    base = _init_repo(repo)
    for sid, name in (("run-AAAA11", "a"), ("run-BBBB22", "b")):
        _setup_run(
            repo,
            sid,
            base_sha=base,
            commits=[(f"{name}.txt", f"{name}\n", f"add {name}")],
            cost=0.0,
            plan_points=1.0,
        )
    assert entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"]) == 0
    assert "total: candidates 2pt\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("first", "second", "total"),
    [
        ({"cost": 0.0, "budget_extra": {"usd_partial": True}}, None, "candidates $?\n"),
        ({"cost": 0.05}, None, "candidates ~$0.05\n"),
        (
            {"cost": 0.0, "budget_extra": {"plan_used_percent": 95.0}},
            {"cost": 0.0, "budget_extra": {"plan_used_percent": 95.0}},
            "candidates 0pt\n",
        ),
    ],
)
def test_the_candidates_total_reads_as_their_rows_do(
    repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    first: dict[str, Any],
    second: dict[str, Any] | None,
    total: str,
) -> None:
    """Rows of `$?` totalled `candidates $0`, and plan rows of `0pt` too.

    An unpriced candidate makes the total a lower bound, as its own row is.
    """
    unpriced: dict[str, Any] = {"cost": 0.0, "budget_extra": {"usd_partial": True}}
    base = _init_repo(repo)
    for (sid, name), spend in zip(
        (("run-AAAA11", "a"), ("run-BBBB22", "b")), (first, second or unpriced), strict=True
    ):
        _setup_run(
            repo, sid, base_sha=base, commits=[(f"{name}.txt", f"{name}\n", f"add {name}")], **spend
        )
    assert entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"]) == 0
    assert f"total: {total}" in capsys.readouterr().out


def test_unpriced_candidates_make_the_sum_with_the_judge_a_lower_bound(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unpriced candidates and a priced judge summed to `= $0.01`, an exact total."""
    base = _init_repo(repo)
    for sid, name in (("run-AAAA11", "a"), ("run-BBBB22", "b")):
        _setup_run(
            repo,
            sid,
            base_sha=base,
            commits=[(f"{name}.txt", f"{name}\n", f"add {name}")],
            cost=0.0,
            budget_extra={"usd_partial": True},
        )
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'
    provider = _CostingFakeProvider([verdict])
    _stub_reviewers(monkeypatch, _costing_stub_builder(provider))
    assert entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"]) == 0
    assert "total: candidates $? + judge $0.01 = ~$0.01\n" in capsys.readouterr().out


def _child_extra(*, winner: bool, rank: int) -> dict[str, Any]:
    return {
        "parallel": {"group": "fan", "number": rank, "parent": "fan"},
        "placement": {"rank": rank, "of": 2, "winner": winner, "group": "fan"},
    }


def test_compare_discloses_a_fresh_verdict_that_contradicts_the_stamp(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Re-judging a group's children never rewrites the stamp, and a flipped winner is said."""
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-AAAA11",
        base_sha=base,
        commits=[("a.txt", "a\n", "add a")],
        manifest_extra=_child_extra(winner=False, rank=2),
    )
    _setup_run(
        repo,
        "run-BBBB22",
        base_sha=base,
        commits=[("b.txt", "b\n", "add b")],
        manifest_extra=_child_extra(winner=True, rank=1),
    )
    _write_reviewer_config(repo)
    # The fresh judge flips the order: stamped winner run-BBBB22 now ranks last.
    verdict = '{"order": ["run-AAAA11", "run-BBBB22"], "summary": "a is cleaner"}'
    _stub_reviewers(monkeypatch, _stub_builder(_FakeProvider([verdict])))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "note: the recorded group verdict picked run-BBBB22" in out
    assert "nothing was re-stamped" in out


def test_compare_stays_quiet_when_the_fresh_verdict_agrees_with_the_stamp(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-AAAA11",
        base_sha=base,
        commits=[("a.txt", "a\n", "add a")],
        manifest_extra=_child_extra(winner=False, rank=2),
    )
    _setup_run(
        repo,
        "run-BBBB22",
        base_sha=base,
        commits=[("b.txt", "b\n", "add b")],
        manifest_extra=_child_extra(winner=True, rank=1),
    )
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b still wins"}'
    _stub_reviewers(monkeypatch, _stub_builder(_FakeProvider([verdict])))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    assert "note:" not in capsys.readouterr().out


def test_failed_judge_announces_what_its_attempts_still_spent(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A judge with no usable order falls back to the mechanical ranking, its spend reported.

    The degradation line carries the spend and the mechanical outcome stamps it.
    """
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")], cost=0.10)
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")], cost=0.02)
    _write_reviewer_config(repo)
    provider = _CostingFakeProvider(["not json at all", "still not json"])
    _stub_reviewers(monkeypatch, _costing_stub_builder(provider))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "judge reviewer failed (" in captured.err
    assert "judge spend $0.01" in captured.err  # the reviewer's one session, billed 0.0102
    assert "total: candidates $0.12 + judge $0.01 = $0.13" in captured.out


class _UnpricedFakeProvider(_FakeProvider):
    """Bill usage with no reported cost under an unpriced model name.

    The shape that makes estimate_usd return (0.0, unknown=True).
    """

    budget: agent6_budget.BudgetTracker | None = None

    @override
    def call(self, **kw: Any) -> Any:
        assert self.budget is not None
        self.budget.record(
            route=kinds.ModelRoute("unpriced-mystery-model", "unpriced-mystery-model"),
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
        return super().call(**kw)


def test_unpriced_judge_spend_reads_as_a_lower_bound_not_nothing(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unpriced reviewer with no reported cost reads as unknown, never hidden or `$0`."""
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")], cost=0.10)
    _setup_run(repo, "run-BBBB22", base_sha=base, commits=[("b.txt", "b\n", "add b")], cost=0.02)
    _write_reviewer_config(repo)
    verdict = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'
    provider = _UnpricedFakeProvider([verdict])

    def _build(*_a: Any, **kw: Any) -> provider_calls.Provider:
        provider.budget = kw["budget"]
        return cast(provider_calls.Provider, provider)

    _stub_reviewers(monkeypatch, _build)

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "+ judge $? = ~$0.12" in out


def test_compare_falls_back_to_mechanical_on_judge_error(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A configured reviewer that never yields a verdict falls back to the mechanical ranking.

    Two malformed replies raise JudgeError; `rank` then ranks as `--parallel`'s auto-compare.
    """
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-AAAA11",
        base_sha=base,
        commits=[("a.txt", "a\n", "add a")],
        status="failed",
        cost=0.01,
    )
    _setup_run(
        repo,
        "run-BBBB22",
        base_sha=base,
        commits=[("b.txt", "b\n", "add b")],
        status="passed",
        cost=0.09,
    )
    _write_reviewer_config(repo)
    provider = _FakeProvider(["not json at all", "still not json"])
    _stub_reviewers(monkeypatch, _stub_builder(provider))

    rc = entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"])

    assert rc == 0
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert provider.calls == 1  # one reviewer session, and its reply held no order
    # Mechanical fallback: verify-pass wins despite costing more.
    assert out.index("run-BBBB22") < out.index("run-AAAA11")
    assert "judge:" not in out
    # The degradation is announced (not silent), so a mechanical table isn't
    # mistaken for a judged one. Same `rank` path feeds `--parallel`'s auto-compare.
    assert "judge reviewer failed (" in err
    assert "no judge ranked the candidates; ranked mechanically" in err


# ---------------------------------------------------------------------------
# "judging..." feedback while the judge call is in flight
# ---------------------------------------------------------------------------


def _reviewer_cfg() -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"reviewer": {"model": "o/reviewer-1"}},
        }
    )


def _two_candidates() -> list[child_records.CandidateBrief]:
    return [
        child_records.CandidateBrief(
            session_id="run-AAAA11",
            task="t",
            diff="",
            verification="passed",
            cost=child_records.Cost(0.1),
        ),
        child_records.CandidateBrief(
            session_id="run-BBBB22",
            task="t",
            diff="",
            verification="passed",
            cost=child_records.Cost(0.2),
        ),
    ]


_VERDICT = '{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b is cleaner"}'

# The one spinner-frame owner every surface shares (imported at top).
_SPINNER_GLYPHS = format.SPINNER_FRAMES


class _FakeTTYOut(io.StringIO):
    """The judge sees when the terminal has shown two frames."""

    def __init__(self) -> None:
        super().__init__()
        self.animated = threading.Event()

    @override
    def isatty(self) -> bool:
        return True

    @override
    def flush(self) -> None:
        super().flush()
        if self.getvalue().count("judging...") >= 2:
            self.animated.set()


def test_rank_plain_judging_line_on_non_tty(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Piped or detached, one truthful line surrounds the judge call and no frame animates."""
    provider = _FakeProvider([_VERDICT])
    _stub_reviewers(monkeypatch, _stub_builder(provider))

    _rank(_reviewer_cfg(), _two_candidates(), tmp_path)

    assert capsys.readouterr().out == "judging...\n"


def test_rank_animates_the_judging_status_on_a_tty(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real terminal spins the run stream's glyphs and cadence, then clears the line."""
    fake = _FakeTTYOut()
    monkeypatch.setattr(sys, "stdout", fake)
    provider = _FakeProvider([_VERDICT], after=fake.animated)
    _stub_reviewers(monkeypatch, _stub_builder(provider))

    _rank(_reviewer_cfg(), _two_candidates(), tmp_path)

    text = fake.getvalue()
    assert any(glyph in text for glyph in _SPINNER_GLYPHS)
    assert "judging..." in text
    assert text.endswith("\r\x1b[2K")  # cleared before control returns to the caller
    frames = text.split("\r\x1b[2K")
    assert len({f for f in frames if f}) >= 2  # ticked through more than one frame


def test_rank_clears_the_judging_status_even_when_the_judge_call_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeTTYOut()
    monkeypatch.setattr(sys, "stdout", fake)
    provider = _FakeProvider([provider_types.ProviderError("down")], after=fake.animated)
    _stub_reviewers(monkeypatch, _stub_builder(provider))

    outcome = _rank(_reviewer_cfg(), _two_candidates(), tmp_path)

    assert outcome.ranked_by == "mechanical"  # judge failed -> fell back
    assert fake.getvalue().endswith("\r\x1b[2K")  # no leftover spinner droppings


def test_rank_mechanical_path_prints_no_judging_line(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no reviewer configured the mechanical fallback is instant and shows no status."""
    outcome = _rank(config_model.Config(), _two_candidates(), tmp_path)

    assert outcome.ranked_by == "mechanical"
    assert capsys.readouterr().out == ""


def _judges_cfg(*judges: str) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"default": {"model": "o/worker-1"}, "reviewer": {"model": "o/reviewer-1"}},
            "harness": {"parallel": {"judges": list(judges)}},
        }
    )


def _three_candidates() -> list[child_records.CandidateBrief]:
    """Three children in the mechanical order B, A, C: a passed gate first, then the lower cost."""
    children: tuple[tuple[str, kinds.Verification, float], ...] = (
        ("A", "passed", 0.3),
        ("B", "passed", 0.2),
        ("C", "failed", 0.1),
    )
    return [
        child_records.CandidateBrief(
            session_id=f"run-{name}",
            task="t",
            diff="",
            verification=gate,
            cost=child_records.Cost(cost),
        )
        for name, gate, cost in children
    ]


def _reviewer_judges(
    monkeypatch: pytest.MonkeyPatch, replies: dict[str, str | Exception]
) -> list[str]:
    """Answer each judge by its model, and return the list of `role=model` reviewers as built."""
    reviewers: list[str] = []

    def build(cfg: config_model.Config, role: Any, **_k: Any) -> provider_calls.Provider:
        resolved = cfg.models.resolve(role)
        assert resolved is not None
        reviewers.append(f"{role}={resolved.model}")
        return cast(provider_calls.Provider, _FakeProvider([replies[resolved.model]]))

    _stub_reviewers(monkeypatch, build)
    return reviewers


def test_several_judges_rank_by_the_lowest_sum_of_ranks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of `[harness.parallel].judges` ranks once using the reviewer route."""
    reviewers = _reviewer_judges(
        monkeypatch,
        {
            "reviewer-1": '{"order": ["run-A", "run-C", "run-B"], "summary": "a first"}',
            "worker-1": '{"order": ["run-C", "run-B", "run-A"], "summary": "c first"}',
        },
    )

    cfg = _judges_cfg("reviewer", "worker")
    cfg = cfg.model_copy(
        update={
            "harness": cfg.harness.model_copy(
                update={"parallel": cfg.harness.parallel.model_copy(update={"max_children": 1})}
            )
        }
    )
    outcome = _rank(cfg, _three_candidates(), tmp_path)

    # Places summed: A 0+2, B 2+1, C 1+0.
    assert outcome.ranking == ("run-C", "run-A", "run-B")
    assert outcome.ranked_by == "judge"
    assert reviewers == ["reviewer=reviewer-1", "reviewer=worker-1"]
    assert outcome.rationale == (
        "lowest sum of ranks over 2 judges\n  reviewer: a first\n  worker: c first"
    )


def test_a_tied_vote_falls_to_the_mechanical_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three judges, each candidate first once: every sum is 3, so the gate and the cost decide."""
    _reviewer_judges(
        monkeypatch,
        {
            "reviewer-1": '{"order": ["run-A", "run-C", "run-B"], "summary": "a"}',
            "worker-1": '{"order": ["run-C", "run-B", "run-A"], "summary": "c"}',
            "other-9": '{"order": ["run-B", "run-A", "run-C"], "summary": "b"}',
        },
    )

    outcome = _rank(_judges_cfg("reviewer", "worker", "o/other-9"), _three_candidates(), tmp_path)

    assert outcome.ranking == ("run-B", "run-A", "run-C")
    assert outcome.ranked_by == "judge"


def test_a_judge_that_fails_is_named_and_the_others_still_decide(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One failed judge does not turn a judged table into a mechanical one."""
    _reviewer_judges(
        monkeypatch,
        {
            "reviewer-1": provider_types.ProviderError("down"),
            "other-9": '{"order": ["run-C", "run-A", "run-B"], "summary": "c first"}',
            "other-8": provider_types.ProviderError("gone"),
        },
    )

    outcome = _rank(
        _judges_cfg("reviewer", "o/other-9", "o/other-8"), _three_candidates(), tmp_path
    )

    assert outcome.ranking == ("run-C", "run-A", "run-B")
    assert (outcome.ranked_by, outcome.rationale) == ("judge", "c first")
    err = capsys.readouterr().err
    assert "judge reviewer failed (no result (down))" in err
    assert "judge o/other-8 failed (no result (gone))" in err
    assert "ranked mechanically" not in err


def test_a_judge_whose_watch_failed_leaves_the_later_judges_counted(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed watch is its judge's failure: the later judges still vote, and the spend is partial.

    The first failed future ended the wait, dropped the later votes and their spend, and the
    spend read exact.
    """
    orders = {
        1: '{"order": ["run-C", "run-A", "run-B"], "summary": "c first"}',
        3: '{"order": ["run-A", "run-C", "run-B"], "summary": "a first"}',
    }

    def start(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        started: list[child_records.StartedChild] = []
        for number, child in enumerate(children, start=1):
            sid = f"compare-{group}-l{number}"
            ended: concurrent.futures.Future[child_records.ChildResult] = (
                concurrent.futures.Future()
            )
            if number == 2:
                ended.set_exception(RuntimeError("its watch died"))
            else:
                session_dir = tmp_path / sid
                session_dir.mkdir()
                completion.write_completion(
                    session_dir,
                    completion.CompletionRecord(
                        text=orders[number],
                        stop_reason="answered",
                        output_tokens=1,
                        calls=1,
                        session_id=sid,
                    ),
                )
                ended.set_result(
                    child_records.ChildResult(
                        spec=child_records.ChildSpec(
                            number, sid, session_dir, child.settings, mode="reviewer"
                        ),
                        session_dir=session_dir,
                        branch="",
                        end=child_records.ChildEnd("finished"),
                        usage=budget_usage.UsageSettlement(
                            usd=float(number), usd_partial=False, tokens=0
                        ),
                    )
                )
            started.append(child_records.StartedChild(sid, ended))
        return started

    outcome = app_compare.rank(
        _judges_cfg("reviewer", "o/other-9", "o/other-8"),
        _three_candidates(),
        spawner=start,
        judging_status=contextlib.nullcontext,
    )

    # Places summed: A 1+0, B 2+2, C 0+1; the tie of A and C goes to the mechanical order.
    assert outcome.ranking == ("run-A", "run-C", "run-B")
    assert (outcome.judge_cost_usd, outcome.judge_cost_partial) == (4.0, True)
    err = capsys.readouterr().err
    assert "judge o/other-9 failed (its watch died)" in err
    assert "could not start" not in err


def test_an_empty_judges_list_is_the_mechanical_order_with_no_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`judges = []` is the switch for no judge; a configured reviewer is not asked."""
    reviewers = _reviewer_judges(monkeypatch, {})

    outcome = _rank(_judges_cfg(), _three_candidates(), tmp_path)

    assert outcome.ranking == ("run-B", "run-A", "run-C")
    assert (outcome.ranked_by, reviewers) == ("mechanical", [])
    assert capsys.readouterr() == ("", "")


def test_compare_reads_a_pruned_runs_change_from_the_recorded_merge(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """After `prune --delete-squashed` a candidate's diff comes from the recorded merge."""
    base = _init_repo(repo)
    _setup_run(repo, "run-PPPP77", base_sha=base, commits=[("p.txt", "p\n", "add p")])
    tip = _git(repo, "rev-parse", "agent6/run-PPPP77")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--squash", "agent6/run-PPPP77")
    _git(repo, "commit", "-q", "-m", "squash p")
    merged_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", "-D", "agent6/run-PPPP77")
    state = paths.state_dir(repo)
    manifest = sessions_layout.SessionLayout(
        state_dir=state, session_id="run-PPPP77", subdir="runs"
    ).manifest_path
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["merged"] = {"into": "main", "sha": merged_sha, "tip": tip}
    manifest.write_text(json.dumps(data), encoding="utf-8")
    _setup_run(repo, "run-QQQQ88", base_sha=base, commits=[("q.txt", "q\n", "add q")])
    assert entry.main(["sessions", "compare", "run-PPPP77", "run-QQQQ88"]) == 0
    out = capsys.readouterr().out
    assert "read from the recorded merge" in out
    assert "empty diff" not in out.lower()


@pytest.mark.parametrize("method", ["squash", "tasks", None])
def test_a_pruned_runs_change_leaves_out_what_the_target_gained_before_its_merge(
    repo: pathlib.Path, method: Literal["squash", "tasks"] | None
) -> None:
    """With the merged tip gone, the diff ran from the run's base to the merge commit.

    It carried the target's own commits since the run started.
    """
    base = _init_repo(repo)
    _setup_run(repo, "run-PPPP77", base_sha=base, commits=[("p.txt", "p\n", "add p")])
    tip = _git(repo, "rev-parse", "agent6/run-PPPP77")
    _git(repo, "checkout", "-q", "main")
    (repo / "t.txt").write_text("t\n", encoding="utf-8")
    _git(repo, "add", "t.txt")
    _git(repo, "commit", "-q", "-m", "the target moves on")
    _git(repo, "merge", "-q", "--squash", "agent6/run-PPPP77")
    _git(repo, "commit", "-q", "-m", "squash p")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", "-D", "agent6/run-PPPP77")
    _git(repo, "reflog", "expire", "--expire=now", "--all")
    _git(repo, "gc", "-q", "--prune=now")
    gone = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", tip], check=False)
    assert gone.returncode != 0
    run = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="run-PPPP77", subdir="runs"
    )
    stamp = sessions_manifest.MergeStamp(into="main", sha=sha, tip=tip, method=method)
    manifest = sessions_manifest.read_manifest(run.session_dir)
    manifest = manifest.model_copy(update={"merged": stamp})

    diff, error, from_merge = sessions_compare._candidate_diff(repo, manifest)

    if method == "squash":
        assert (error, from_merge) == ("", True)
        assert "p.txt" in diff and "t.txt" not in diff
    else:
        assert (diff, from_merge) == ("", False)
        assert error == "the recorded merge cannot isolate this session's change"


def test_a_diff_git_cannot_read_reaches_the_judge_as_unread_not_as_no_change(
    repo: pathlib.Path,
) -> None:
    """A candidate whose recorded base git cannot find reached the judge as `DIFF: none`."""
    base = _init_repo(repo)
    _setup_run(repo, "run-AAAA11", base_sha=base, commits=[("a.txt", "a\n", "add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="run-AAAA11", subdir="runs"
    )
    manifest = sessions_manifest.read_manifest(layout.session_dir)
    lost = manifest.model_copy(update={"base_sha": "0" * 40})
    ((brief,), _rows, _notes) = sessions_compare._screen_candidates(repo, [(layout, lost)])
    assert (brief.diff, brief.cost) == ("", child_records.Cost(0.05))
    assert brief.diff_error.startswith("git diff failed (exit 128)")
    opening = parallel_rank.opening([brief], base="")
    assert "DIFF: could not be read: git diff failed (exit 128)" in opening


def test_a_run_whose_journal_has_no_spend_reading_ranks_as_unknown(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose model call left no spend reading ranked and printed as a run that spent $0."""
    base = _init_repo(repo)
    resolved = []
    for sid in ("run-AAAA11", "run-BBBB22"):
        _setup_run(repo, sid, base_sha=base, commits=[(f"{sid}.txt", "x\n", "add")])
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(repo), session_id=sid, subdir="runs"
        )
        resolved.append((layout, sessions_manifest.read_manifest(layout.session_dir)))
    unread = resolved[0][0].logs_path
    call = {"type": "model.call", "actor": "agent", "model": "m", "provider": "p"}
    rows = [r for r in unread.read_text(encoding="utf-8").splitlines() if "budget.update" not in r]
    rows.insert(1, json.dumps({**call, "model_call_id": "c1"}))
    unread.write_text("".join(r + "\n" for r in rows), "utf-8")

    briefs, _rows, _notes = sessions_compare._screen_candidates(repo, resolved)

    assert [b.cost for b in briefs] == [None, child_records.Cost(0.05)]
    assert parallel_rank.mechanical_ranking(briefs) == ("run-BBBB22", "run-AAAA11")
    assert entry.main(["sessions", "compare", "run-AAAA11", "run-BBBB22"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if "2. run-AAAA11" in line]
    assert "  $?  " in row


def _stamped_group(repo: pathlib.Path) -> None:
    """Two children of one group, stamped with the verdict its auto-compare recorded."""
    base = _init_repo(repo)
    _setup_run(
        repo,
        "run-AAAA11",
        base_sha=base,
        commits=[("a.txt", "a\n", "add a")],
        manifest_extra=_child_extra(winner=False, rank=2),
    )
    _setup_run(
        repo,
        "run-BBBB22",
        base_sha=base,
        commits=[("b.txt", "b\n", "add b")],
        manifest_extra=_child_extra(winner=True, rank=1),
    )
    owner = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="fan")
    owner.ensure()
    owner.manifest_path.write_text(
        json.dumps(
            {
                "comparison": {
                    "group": "fan",
                    "ranking": ["run-BBBB22", "run-AAAA11"],
                    "ranked_by": "judge",
                    "rationale": "b covers the edge case",
                    "judge_cost_usd": 0.0123,
                }
            }
        ),
        encoding="utf-8",
    )
    _write_reviewer_config(repo)


def test_compare_of_a_group_id_prints_the_recorded_verdict_without_judging(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Asking a group for its comparison reads the stamp, never a fresh judge call."""
    _stamped_group(repo)
    judge = _FakeProvider(['{"order": ["run-AAAA11", "run-BBBB22"], "summary": "flip"}'])
    _stub_reviewers(monkeypatch, _stub_builder(judge))

    rc = entry.main(["sessions", "compare", "fan"])

    assert rc == 0
    assert judge.calls == 0, "the recorded verdict is on disk; asking for it costs nothing"
    out = capsys.readouterr().out
    assert "recorded verdict" in out
    assert "b covers the edge case" in out
    assert "judge $0.01" in out
    assert out.index("run-BBBB22") < out.index("run-AAAA11"), "the stamped order, best first"
    assert out.endswith("judge: b covers the edge case\n"), "the verdict ends the output"


def test_compare_of_a_group_says_which_child_its_parent_merged(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The winner in its parent's chain read as unmerged, with a merge command beside it."""
    _stamped_group(repo)
    parent = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="fan")
    tip = _git(repo, "rev-parse", "agent6/run-BBBB22")
    child_dispatch.write_record(
        parent.session_dir,
        child_dispatch.DispatchRecord(
            identity="fan",
            source="model",
            merge_policy="rank",
            owner="exec-1",
            turn=1,
            base="a" * 40,
            children=(
                child_dispatch.ChildRecord(session_id="run-AAAA11", number=1, task="t"),
                child_dispatch.ChildRecord(
                    session_id="run-BBBB22",
                    number=2,
                    task="t",
                    merge=child_records.ChildMerge("merged", sha=tip),
                ),
            ),
            state="complete",
        ),
        now=1,
    )

    def notes() -> list[str]:
        assert entry.main(["sessions", "compare", "fan"]) == 0
        lines = capsys.readouterr().out.splitlines()
        return [ln.rsplit("   ", 1)[1] for ln in lines if ln.startswith(("  1. ", "  2. "))]

    assert notes() == ["merged into fan's chain", "not merged"]

    # A commit past the merge is in no chain but the child's own.
    _git(repo, "switch", "-q", "agent6/run-BBBB22")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "extend b")
    _git(repo, "switch", "-q", "main")
    assert notes() == ["not merged", "not merged"]


def test_rejudge_on_a_group_id_spends_a_fresh_judge_call(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stamped_group(repo)
    judge = _FakeProvider(['{"order": ["run-AAAA11", "run-BBBB22"], "summary": "flip"}'])
    _stub_reviewers(monkeypatch, _stub_builder(judge))

    rc = entry.main(["sessions", "compare", "fan", "--rejudge"])

    assert rc == 0
    assert judge.calls == 1
    out = capsys.readouterr().out
    assert out.index("run-AAAA11") < out.index("run-BBBB22"), "the fresh ranking"
    assert "note: the recorded group verdict picked run-BBBB22" in out


def test_a_group_with_no_recorded_verdict_is_judged(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An auto-compare that never ran leaves no stamp, so the children are ranked instead."""
    base = _init_repo(repo)
    for sid, name in (("run-AAAA11", "a"), ("run-BBBB22", "b")):
        _setup_run(
            repo,
            sid,
            base_sha=base,
            commits=[(f"{name}.txt", f"{name}\n", f"add {name}")],
            manifest_extra={"parallel": {"group": "fan", "number": 1, "parent": "fan"}},
        )
    _write_reviewer_config(repo)
    judge = _FakeProvider(['{"order": ["run-BBBB22", "run-AAAA11"], "summary": "b wins"}'])
    _stub_reviewers(monkeypatch, _stub_builder(judge))

    rc = entry.main(["sessions", "compare", "fan"])

    assert rc == 0
    assert judge.calls == 1
    assert "b wins" in capsys.readouterr().out
