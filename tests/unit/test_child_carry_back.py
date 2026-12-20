"""Carry decisions and memory from the child store named at launch."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import reporter, worktrees
from agent6.app.parallel import child_results, child_runtime, launch, results
from agent6.config import model as config_model
from agent6.context import memory
from agent6.vcs.git import read as git_read
from tests import child_env


def _end(record: pathlib.Path, *, stopped: bool = False) -> None:
    with (record / "logs.jsonl").open("a") as log:
        log.write('{"type":"budget.update","usd_total":1.25}\n')
        if stopped:
            log.write('{"type":"session.stop","reason":"steer_abort","stopped_by":"parent"}\n')
        else:
            log.write('{"type":"session.stop","reason":"finish_session"}\n')


@pytest.mark.parametrize("stopped", [False, True])
def test_finish_import_after_git_moves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stopped: bool
) -> None:
    """A nested clone without `.git` made the origin merge its own memory and double its reads."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(repo / "inside")}}}
    )
    clone = worktrees.place(cfg, repo, "parent-p1") / "child-1"
    with monkeypatch.context() as env:
        path, worker = child_env.launch_worker(repo, clone, cfg, env)
    assert worker.clone is not None
    own, child = paths.state_dir(repo), worker.clone.state
    journal = child_env.create_record(repo, "parent") / "logs.jsonl"
    before = journal.read_bytes()
    record = child_env.create_record(repo, worker.session_id, parent="parent")
    _end(record, stopped=stopped)
    spec = child_records.ChildSpec(1, record.name, clone, None)
    res = child_records.Launched(spec, record, git_read.run_branch_for(record.name))
    shared = memory.add(own, "shared", "base")
    memory.record_use(own, session="parent", wrote=(), read={"shared": 2})
    memory.seed_store(own, child)
    shared.write_text("parent\n")
    (memory.memory_dir(child) / "shared.md").write_text("child\n")
    memory.add(child, "new", "child only")
    memory.record_use(child, session=record.name, wrote=(), read={"shared": 3})
    parent_entry = memory.record_decision(
        own, question="Which day?", answer="Mon", session="parent"
    )
    child_entry = memory.record_decision(
        child, question="Which time?", answer="9", session=record.name
    )
    imported = results.import_child(res, repo, None, cfg)
    (clone / ".git").rename(clone / "moved")
    assert paths.state_dir(clone) == own != child
    with pytest.raises(launch.LaunchError):
        worker.checked_clone(clone)

    result = child_results.finish_import(
        res, imported, cfg=cfg, origin=repo, group=worker.group, reporter=reporter.STDIO_REPORTER
    )

    assert journal.read_bytes() == before
    assert memory.read_use(own)["shared"].reads == 5
    assert memory.decisions_path(own).read_text() == parent_entry + child_entry
    assert (memory.memory_dir(own) / "new.md").read_text() == "child only\n"
    assert shared.read_text() == "parent\n"
    assert (record / "memory-held" / "shared.md").read_text() == "child\n"
    assert result.end.status == ("stopped" if stopped else "finished")
    assert result.usage is not None and result.usage.usd == 1.25
    assert clone.exists() is stopped and child.exists() is stopped
    assert path.exists() is stopped and worker.config.exists() is stopped


def test_a_worker_carries_review_memory_into_its_own_store(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker holds the reviewer's launch and memory, the outer run holds the record."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    worker = tmp_path / "worker"
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(worker / "inside")}}}
    )
    _, parent = child_env.launch_worker(repo, worker, cfg, monkeypatch)
    record_state, own = paths.state_dir(repo), paths.state_dir(worker)
    group = parent.session_id + "-p1"
    clone = worktrees.place(cfg, worker, group) / "child-1"
    spec = child_records.ChildSpec(1, group + "-l1", clone, None, mode="reviewer")

    def spawn(
        argv: list[str], cwd: pathlib.Path, **kwargs: object
    ) -> tuple[pathlib.Path, int, str]:
        record = child_env.create_record(
            repo, spec.session_id, parent=parent.session_id, mode="reviewer"
        )
        _end(record)
        state = paths.state_dir(cwd)
        memory.add(state, "finding", "review only")
        memory.add(state, "shared", "review")
        memory.add(own, "shared", "worker")
        (cwd / ".git").rename(cwd / "moved")
        return record, 1, ""

    result = child_runtime.run_child_to_completion(
        spec,
        "review",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=worker,
        record_state=record_state,
        group=group,
        parent=parent.session_id,
        runtime=child_runtime.ChildRuntime(spawn=spawn),
        contract=kinds.ConversationContract(system="Review.", opening="Read.", max_turns=2),
        workspace=child_env.workspace(cfg, worker, spec, group, record_state=record_state),
    )
    assert result.end.has_result, result
    assert (memory.memory_dir(own) / "finding.md").read_text() == "review only\n"
    assert not memory.memory_dir(record_state).exists()
    assert result.session_dir == record_state / "sessions" / "reviewers" / spec.session_id
    assert (result.session_dir / "memory-held" / "shared.md").read_text() == "review\n"
    assert not clone.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "exposed",
        "malformed",
        "unbound",
        "group",
        "number",
        "session_id",
        "worktree",
        "record_state",
        "origin",
        "none",
    ],
)
def test_recovery_needs_one_matching_launch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Recovery carried memory without proof and read the launch again for deletion."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path)}}})
    clone = worktrees.place(cfg, repo, "parent-p1") / "child-1"
    with monkeypatch.context() as env:
        path, worker = child_env.launch_worker(repo, clone, cfg, env)
    assert worker.clone is not None
    own, child = paths.state_dir(repo), worker.clone.state
    record = child_env.create_record(repo, worker.session_id, parent="parent")
    _end(record)
    branch = git_read.run_branch_for(record.name)
    child_env.git(clone, "checkout", "-b", branch)
    memory.add(child, "new", "child")
    memory.record_decision(child, question="Which time?", answer="9", session=record.name)
    if fault == "missing":
        path.unlink()
    elif fault == "exposed":
        path.chmod(0o644)
    elif fault == "malformed":
        path.write_text("{")
    elif fault != "none":
        data = json.loads(path.read_text())
        if fault == "unbound":
            data["clone"] = None
        elif fault == "origin":
            data["clone"]["state"] = str(own)
        else:
            data[fault] = 2 if fault == "number" else "other"
        path.write_text(json.dumps(data))
    notes: list[str] = []

    def note(message: str) -> None:
        notes.append(message)
        if fault == "none" and memory.decisions_path(own).exists():
            # The launch disappears between carry-back and cleanup.
            path.unlink(missing_ok=True)

    (result,) = child_results.recover_children(
        worker.group,
        [record.name],
        cfg=cfg,
        origin=repo,
        record_state=own,
        reporter=reporter.Reporter(out=notes.append, err=note),
    )
    assert result.session_dir == record and (record / "logs.jsonl").is_file()
    assert result.end.status == "finished" and not result.import_error
    assert result.end.ref == branch and result.imported_tip == child_env.git(
        repo, "rev-parse", branch
    )
    assert result.usage is not None and result.usage.usd == 1.25
    if fault == "none":
        assert (memory.memory_dir(own) / "new.md").read_text() == "child\n"
        assert not clone.exists() and not child.exists()
        return
    assert not memory.decisions_path(own).exists() and not memory.memory_dir(own).exists()
    assert clone.is_dir() and child.is_dir() and worker.config.is_file()
    assert path.exists() is (fault != "missing")
    refusal = "\n".join(notes)
    assert str(clone) in refusal and "kept" in refusal and str(path) in refusal
    assert "decisions" in refusal and "memory" in refusal
    if fault in {"group", "number", "record_state", "session_id", "worktree"}:
        assert fault in refusal
