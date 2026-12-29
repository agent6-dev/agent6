"""A refused launch reports the reason through the parent dispatch."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records, errors, paths
from agent6.app import confine, worktrees
from agent6.app.parallel import children, directories, launch, preparation, resume, wait
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import loop_snapshot
from agent6.harness.parallel import admission
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import child_dispatch, layout, process
from agent6.tools import policy
from agent6.ui.cli import parallel
from agent6.vcs.git import worktree_ops
from agent6.vcs.gitoxide import helper
from tests import child_env, jail_cases, launch_env
from tests.unit import test_children_background as background


@pytest.fixture(params=["git", "gitoxide"])
def cfg(request: pytest.FixtureRequest, tmp_path: pathlib.Path) -> config_model.Config:
    if request.param == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    background._init_repo(tmp_path / "repo")
    config = config_model.Config.model_validate(
        {
            "git": {"backend": request.param, "worktree": {"base_dir": str(tmp_path / "clones")}},
            "models": {"default": {"model": "p/local"}},
            "providers": {"p": {"backend": "openai", "base_url": "http://127.0.0.1:1/v1"}},
            "sandbox": {"isolation": "none" if request.param == "gitoxide" else "auto"},
        }
    )
    session_setup.apply_git_ops_policy(config)
    return config


@pytest.fixture
def operator_disk(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """Provide a directory outside host /tmp, which only the operator's links reach."""
    if not tmp_path.resolve().is_relative_to(policy.HOST_TMP):
        yield tmp_path
        return
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK):
        pytest.skip("needs a writable directory outside /tmp: pass --basetemp outside /tmp")
    with tempfile.TemporaryDirectory(prefix="agent6-disk-", dir=shm) as directory:
        yield pathlib.Path(directory)


def _repo_on(disk: pathlib.Path) -> pathlib.Path:
    """Return the fixture's repository, or a new one when the disk lies elsewhere."""
    repo = disk / "repo"
    if not repo.exists():
        background._init_repo(repo)
    return repo


def _dispatch(
    cfg: config_model.Config,
    repo: pathlib.Path,
    *,
    prepared: bool = False,
) -> child_records.ChildResult:
    directory = wait.child_dir(paths.state_dir(repo), "co", mode="run")
    directory.mkdir(parents=True, exist_ok=True)
    wf = background._harness(
        repo, directory, background._Script(), background._Children(repo, "co"), max_turns=2
    )
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset({"git.backend", "git.commit.name", "git.commit.email"}),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        wf.parallel.child_spawner = group
        if prepared:
            # An uncheckoutable tree can also fail the parent's dirty check.
            record = child_dispatch.DispatchRecord(
                identity="co-p1",
                source="operator",
                owner="exec-1",
                turn=1,
                base=background._git(repo, "rev-parse", "HEAD"),
                children=(
                    child_dispatch.ChildRecord(
                        session_id="co-p1-l1", number=1, task="work", model=None
                    ),
                ),
            )
            tasks = [child_records.ChildTask("work", None)]
            record = record.model_copy(
                update={"children": admission.reserve(wf.parallel, record.identity, tasks)}
            )
            wf.parallel.write(record)
            admission.enqueue(wf.parallel, record, tasks)
            admission.fill(wf.parallel)
        else:
            started = background._start(wf.parallel, ("", "work"))
            assert started.children == ("co-p1-l1",), started.message
        (child,) = wf.parallel.open["co-p1"].children
        # A child's start takes 10 s on a machine that runs the whole suite beside other work.
        return child.result.result(timeout=60)
    finally:
        group.close()


def _clear_identity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME")
        monkeypatch.delenv(f"GIT_{role}_EMAIL")


def test_commit_overrides_reach_the_child_checkout(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clone has no local identity for the detached checkout or the child's refs."""
    _clear_identity(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    clone = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    reflog: list[str] = []

    def capture_checkout(_request: object) -> None:
        reflog.extend(background._git(clone, "reflog", "--format=%gn <%ge>").splitlines())

    with launch_env.scripted_provider(before_reply=capture_checkout) as (url, calls):
        config = config_model.Config.model_validate(
            {
                **child_env.config(url).model_dump(),
                "git": {
                    **cfg.git.model_dump(),
                    "commit": {"name": "Configured", "email": "configured@example.org"},
                },
            }
        )
        session_setup.apply_git_ops_policy(config)
        result = _dispatch(config, repo)
    assert result.end.status == "finished", result.end.error
    assert calls
    assert set(reflog) == {"Configured <configured@example.org>"}


@pytest.mark.parametrize(
    ("source", "identity"),
    [
        ("repository", "t <t@example.com>"),
        ("environment", "Env <env@example.org>"),
        ("config", "Configured <configured@example.org>"),
        ("config name", "Configured <t@example.com>"),
    ],
)
def test_a_child_commits_as_the_identity_its_parent_resolves(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    identity: str,
) -> None:
    """An identity in the repository's own git config alone ended each child before its start."""
    _clear_identity(tmp_path, monkeypatch)
    commit: dict[str, str] = {}
    if source in ("environment", "config"):
        monkeypatch.setenv("GIT_COMMITTER_NAME", "Env")
        monkeypatch.setenv("GIT_COMMITTER_EMAIL", "env@example.org")
    if source.startswith("config"):
        commit = {"name": "Configured"}
        if source == "config":
            commit["email"] = "configured@example.org"
    repo = tmp_path / "repo"
    edit = ("apply_edit", {"path": "new.txt", "old_string": "", "new_string": "work\n"})
    with launch_env.scripted_provider((edit, launch_env.FINISH)) as (url, _calls):
        config = config_model.Config.model_validate(
            {
                **child_env.config(url).model_dump(),
                "git": {**cfg.git.model_dump(), "commit": commit},
            }
        )
        session_setup.apply_git_ops_policy(config)
        result = _dispatch(config, repo)
    assert result.end.status == "finished", result.end.error
    made = background._git(repo, "log", "-1", "--format=%an <%ae>|%cn <%ce>", result.end.ref)
    assert made.split("|") == [identity, identity]


def test_a_childs_own_commit_and_its_reviewer_carry_the_repositorys_identity(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under model-owned git the child runs `git commit`; the reviewer is the child's own child."""
    _clear_identity(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    commit = ["sh", "-c", "echo work > new.txt && git add new.txt && git commit -qm work"]

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        turns = sum(1 for message in body["messages"] if message["role"] == "assistant")
        if "finish_session" not in json.dumps(body.get("tools", [])):
            return "No findings."
        return ("run_command", {"argv": commit}) if turns == 0 else launch_env.FINISH

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        config = config_model.Config.model_validate(
            {
                **child_env.config(url).model_dump(),
                "git": {**cfg.git.model_dump(), "control": "model"},
                "review": {"when": "finish"},
            }
        )
        session_setup.apply_git_ops_policy(config)
        result = _dispatch(config, repo)
    assert (result.end.status, result.end.commits) == ("finished", 1), result.end.error
    made = background._git(repo, "log", "-1", "--format=%an <%ae>|%cn <%ce>", result.end.ref)
    assert made.split("|") == ["t <t@example.com>"] * 2
    (panel,) = child_dispatch.read_records(result.session_dir)
    ends = [child.end.status for child in panel.children if child.end is not None]
    assert (panel.source, ends) == ("panel", ["finished"]), panel


def test_missing_identity_does_not_suggest_configuring_a_disposable_clone(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent whose repository names nobody hands none, and the child says what is missing."""
    _clear_identity(tmp_path, monkeypatch)
    background._git(tmp_path / "repo", "config", "--remove-section", "user")
    result = _dispatch(cfg, tmp_path / "repo")
    assert result.end.status == "never_started"
    reason = result.end.error
    assert "Git identity not configured" in reason
    assert "user.name" in reason and "user.email" in reason
    assert "git -C" not in reason
    assert "[git.commit]" in reason
    assert "new child clones" in reason
    assert not result.spec.worktree.exists()


def test_partial_clone_is_removed(cfg: config_model.Config, tmp_path: pathlib.Path) -> None:
    """Git leaves a clone behind when the tree cannot be checked out."""
    repo = tmp_path / "repo"
    # The tree fits in the object store but not on disk.
    parent = worktrees.child_worktree_root(cfg, repo, "co-p1").parent
    parent.mkdir(parents=True)
    (parent / "older").write_text("keep")
    blob = background._git(repo, "rev-parse", "HEAD:README.md")
    background._git(repo, "update-index", "--add", "--cacheinfo", "100644", blob, "x" * 256)
    background._git(repo, "commit", "-qm", "long path")
    result = _dispatch(cfg, repo, prepared=True)
    assert result.end.status == "never_started" and "clone" in result.end.error
    assert not result.spec.worktree.exists()
    assert f" -> {result.spec.worktree} failed" in result.end.error
    assert "/proc/" not in result.end.error
    assert not result.spec.worktree.parent.exists()
    assert (parent / "older").read_text() == "keep"


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("checkout", ""),
        ("receipt", "not an independent child clone"),
        ("config", "a symlink"),
        ("launch", "child-1.json"),
        ("memory", "cannot seed memory"),
        ("log", "logs.jsonl"),
        ("capture", "missing-capture"),
        ("spawn", "failed to start agent6"),
        ("exit", "exited 2"),
    ],
)
def test_failed_start_removes_the_fresh_clone(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    reason: str,
) -> None:
    """The spawner removes its checkout and private files even without a child record."""
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    memory.add(state, "fact", "the parent's own")
    private = layout.launch_dir(state, "co-p1")
    clone = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    state_path = paths.state_base() / paths.repo_id(clone)
    old = [paths.jail_cache_home(clone)]
    if failure != "memory":
        old.append(state_path)
    for directory in old:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        (directory / "older").write_text("keep")
    if failure == "checkout":
        checkout = worktree_ops.checkout_detached

        def missing(root: pathlib.Path, rev: str) -> None:
            checkout(root, "1" * 40)

        monkeypatch.setattr(worktree_ops, "checkout_detached", missing)
    elif failure == "receipt":

        def refuse(root: pathlib.Path) -> None:
            assert (root / ".git").is_dir()
            raise launch.LaunchError("not an independent child clone")

        monkeypatch.setattr(launch.CloneReceipt, "capture", refuse)
    elif failure == "config":
        private.parent.mkdir(parents=True)
        private.symlink_to(repo, target_is_directory=True)
    elif failure == "launch":
        launch.private_dir(private)
        (private / "child-1.json").mkdir()
    elif failure == "memory":

        def fail_seed(src: pathlib.Path, dst: pathlib.Path) -> int:
            raise OSError("cannot seed memory")

        monkeypatch.setattr(memory, "seed_store", fail_seed)
    elif failure == "log":
        (wait.child_dir(state, "co-p1-l1", mode="run") / "logs.jsonl").mkdir(parents=True)
    elif failure == "capture":
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing-capture"))
    elif failure == "spawn":
        monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    else:
        monkeypatch.setattr(
            launch,
            "bootstrap_argv",
            lambda: [sys.executable, "-c", "open('setup', 'w').close(); raise SystemExit(2)"],
        )

    result = _dispatch(cfg, repo)
    assert result.end.status == "never_started" and result.end.error
    assert reason in result.end.error
    assert (result.pid > 0) == (failure == "exit")
    assert not result.spec.worktree.exists()
    assert not (private / "child-1-config.toml").exists()
    assert not (private / "child-1.json").is_file()
    for directory in old:
        assert (directory / "older").read_text() == "keep"
    assert state_path.exists() == (failure != "memory")
    reached_state = failure in {"capture", "spawn", "exit", "log"}
    assert (f"kept {state_path}: it already existed" in result.end.error) == reached_state
    assert result.spec.worktree == clone
    assert memory.show(state, "fact") == "the parent's own\n"


@pytest.mark.parametrize(
    "name", ["child-1-config.toml", "child-1.json", "child-1.json.tmp", "clone"]
)
def test_existing_destination_is_not_claimed(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """An empty checkout or a private file can belong to an earlier launch."""
    repo = tmp_path / "repo"
    private = layout.launch_dir(paths.state_dir(repo), "co-p1")
    launch.private_dir(private)
    target = private / name
    if name == "clone":
        target = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
        target.mkdir(parents=True)
    else:
        target.write_text("older")
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    result = _dispatch(cfg, repo)
    assert result.end.status == "never_started"
    if name == "clone":
        assert not list(target.iterdir())
    else:
        assert target.read_text() == "older"
        assert not result.spec.worktree.exists()
    if name.endswith(".tmp"):
        assert "failed to start" in result.end.error
        assert list(private.iterdir()) == [target]
    else:
        assert f"kept {target}" in result.end.error


def test_sibling_replaces_the_group(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sibling with the shared mount can rename a group and plant a replacement."""
    repo = tmp_path / "repo"
    group = worktrees.child_worktree_root(cfg, repo, "co-p1")
    other = tmp_path / "other"
    (other / "child-1").mkdir(parents=True)
    marker = other / "child-1" / "older"
    marker.write_text("keep")
    script = """from pathlib import Path
import sys
group = Path.cwd().parent
group.rename(group.with_name('moved'))
group.symlink_to(sys.argv[1])
"""
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", script, str(other)]
    )
    result = _dispatch(cfg, repo)
    assert result.end.status == "never_started"
    assert marker.read_text() == "keep"
    assert not (group.with_name("moved") / "child-1").exists()
    assert f"kept {group}" in result.end.error
    if sys.platform == "linux":
        assert f"made remains at {group.with_name('moved')}" in result.end.error


def test_unknown_start_names_a_moved_group(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A group moved during a launch whose start is unknown stays named in the failure."""
    repo = tmp_path / "repo"
    group = worktrees.child_worktree_root(cfg, repo, "co-p1")
    log = wait.child_dir(paths.state_dir(repo), "co-p1-l1", mode="run") / "logs.jsonl"
    script = """import os, sys
from pathlib import Path
log = Path(sys.argv[3])
log.parent.mkdir(parents=True)
log.write_text('broken\\n')
os.rename(sys.argv[1], sys.argv[2])
sys.exit(2)
"""
    argv = [sys.executable, "-c", script, str(group), str(group.with_name("moved")), str(log)]
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: argv)
    result = _dispatch(cfg, repo)
    assert result.end.status == "failed"
    assert "could not confirm the child start" in result.end.error
    assert f"kept {group}: directory moved or removed" in result.end.error


def test_sibling_replaces_the_checkout(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different directory under the same open parent must not be walked."""
    repo = tmp_path / "repo"
    script = """from pathlib import Path
clone = Path.cwd()
clone.rename(clone.with_name('moved'))
clone.mkdir()
(clone / 'older').write_text('keep')
"""
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [sys.executable, "-c", script])
    result = _dispatch(cfg, repo)
    clone = result.spec.worktree
    assert result.end.status == "never_started"
    assert (clone / "older").read_text() == "keep"
    assert not list(clone.with_name("moved").iterdir())
    assert f"kept {clone}: replacement left intact, removed the reserved files" in result.end.error
    assert not (paths.state_base() / paths.repo_id(clone)).exists()


# A child that calls the model and writes into its checkout, without a start report.
_STARTED = r"""import sys
from pathlib import Path
directory = Path(sys.argv[1]); directory.mkdir()
(directory / 'logs.jsonl').write_text('{"type":"model.call"}\n')
Path('work').write_text('keep')
"""


def test_model_call_survives_a_lost_start(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker can leave a model call but no matching start report."""
    repo = tmp_path / "repo"
    directory = wait.child_dir(paths.state_dir(repo), "co-p1-l1", mode="run")
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", _STARTED, str(directory)]
    )
    result = _dispatch(cfg, repo)
    assert result.end.status == "failed" and result.import_error
    assert (result.spec.worktree / "work").read_text() == "keep"


def _fds() -> set[str]:
    return {path.name for path in pathlib.Path("/proc/self/fd").iterdir()}


@pytest.mark.parametrize("callback", [True, False])
def test_launch_exception(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    callback: bool,
) -> None:
    """A preparation or readiness exception unwinds the launch after reaping the worker."""
    repo = tmp_path / "repo"
    private = layout.launch_dir(paths.state_dir(repo), "co-p1")
    launch.private_dir(private)
    marker = private / "older"
    marker.write_text("keep")
    clone = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    state = paths.state_base() / paths.repo_id(clone)
    if callback:
        monkeypatch.setattr(
            launch, "bootstrap_argv", lambda: [sys.executable, "-c", "import time; time.sleep(2)"]
        )

        def fail_read(directory: pathlib.Path) -> None:
            assert state.is_dir()
            raise errors.OperatorError("lost worker")

        monkeypatch.setattr(process, "read_worker_pid", fail_read)
    else:

        def fail_checkout(root: pathlib.Path, rev: str) -> None:
            raise errors.OperatorError("lost helper")

        monkeypatch.setattr(worktree_ops, "checkout_detached", fail_checkout)
    before = _fds()
    with pytest.raises(errors.OperatorError, match="lost"):
        _dispatch(cfg, repo)
    assert _fds() == before
    assert not clone.exists() and not state.exists()
    assert list(private.iterdir()) == [marker] and marker.read_text() == "keep"


def _swap_archive_group(
    tmp_path: pathlib.Path,
    clone: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    after_check: bool,
) -> pathlib.Path:
    other = tmp_path / "other"
    (other / clone.name).mkdir(parents=True)
    marker = other / clone.name / "draft"
    marker.write_text("keep")
    check = resume.check_workspace

    def checked(
        spec: child_records.ChildSpec,
        private: pathlib.Path,
        *,
        parent: str,
        record_state: pathlib.Path,
    ) -> launch.CloneReceipt:
        checked = check(spec, private, parent=parent, record_state=record_state)
        swap()
        return checked

    rename = os.rename

    def swap() -> None:
        rename(clone.parent, tmp_path / "moved")
        clone.parent.symlink_to(other)

    def before_move(
        src: str, dst: str, *, src_dir_fd: int | None = None, dst_dir_fd: int | None = None
    ) -> None:
        if pathlib.Path(src).name == clone.name:
            swap()
        rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    if after_check:
        monkeypatch.setattr(resume, "check_workspace", checked)
    else:
        monkeypatch.setattr(os, "rename", before_move)
    return marker


def _check_failed_archive(
    case: str,
    tmp_path: pathlib.Path,
    clone: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    group: children.GroupSpawner,
    tasks: list[child_records.ChildTask],
) -> None:
    if case == "failed_move":
        with (
            mock.patch.object(os, "rename", side_effect=OSError("move failed")),
            pytest.raises(children.ParallelError, match="move failed") as failure,
        ):
            group(tasks, "p1")
        (folder,) = clone.parent.parent.glob("kept-*")
        assert not list(folder.iterdir())
        assert (clone / "draft").read_text() == "uncommitted"
        assert str(folder) in str(failure.value)
        return
    marker = _swap_archive_group(tmp_path, clone, monkeypatch, after_check=case == "archive")
    with pytest.raises(children.ParallelError):
        group(tasks, "p1")
    assert marker.read_text() == "keep"
    kept = tmp_path / "moved" / clone.name
    if case == "move":
        (kept,) = clone.parent.parent.glob("kept-*/*")
    assert (kept / "draft").read_text() == "uncommitted"


@pytest.mark.parametrize(
    "case",
    [
        "kept",
        "fresh",
        "restore",
        "removed",
        "abandoned",
        "corrupt",
        "cache",
        "archive",
        "move",
        "failed_move",
    ],
)
def test_continuation_start_failure(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    case: str,
) -> None:
    """A restored checkout is disposable, unlike the earlier execution and its files."""
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    sid = "co-p1-l1"
    if case == "cache":
        cache = request.getfixturevalue("operator_disk") / "cache"
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
        cfg = cfg.model_copy(
            update={
                "git": cfg.git.model_copy(update={"worktree": config_model.Config().git.worktree})
            }
        )
        disk = tmp_path / "disk"
        disk.mkdir()
        paths.cache_dir().mkdir(parents=True)
        (paths.cache_dir() / "worktrees").symlink_to(disk)
    directory = child_env.create_record(repo, sid, parent="co")
    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                **json.loads(manifest.read_text()),
                "base_sha": background._git(repo, "rev-parse", "HEAD"),
            }
        )
    )
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=[],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="work",
        verify_command=(),
    )
    (directory / "loop_state.json").write_text(snapshot.model_dump_json())
    with (directory / "logs.jsonl").open("a") as log:
        log.write('{"type":"model.call"}\n')
    clone = worktrees.place(cfg, repo, "co-p1") / "child-1"
    worktree_ops.clone_repo(repo, clone)
    (clone / "draft").write_text("uncommitted")
    receipt = launch.CloneReceipt.capture(clone)
    receipt.state.mkdir(parents=True)
    (receipt.state / "older").write_text("keep")
    private = layout.launch_dir(state, "co-p1")
    config = private / "child-1-config.toml"
    path = launch.write(
        private,
        launch.ChildLaunch(
            worktree=clone,
            clone=receipt,
            record_state=state,
            session_id=sid,
            task="work",
            standing_dir=None,
            config=config,
            settings=cfg.role_settings("worker"),
            driver_role="worker",
            parent="co",
            group="co-p1",
            number=1,
        ),
    )
    config.write_text("older")
    before = path.read_bytes()
    if case == "cache":
        child_record = child_dispatch.ChildRecord(
            session_id=sid,
            number=1,
            task="work",
            model=None,
            merge=child_records.ChildMerge("retained"),
        )
        assert not resume.continue_error(
            "co-p1", child_record, cfg=cfg, origin=repo, record_state=state, parent="co"
        )
        assert worktrees.child_worktree_root(cfg, repo, "co-p1") == clone.parent
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    group = children.build_child_spawner(
        cfg,
        repo,
        state,
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    fresh = case != "kept"
    continuation = child_records.ChildContinuation(1, "finish", fresh=fresh)
    tasks = [child_records.ChildTask("work", None, continuation=continuation)]
    try:
        if case in {"archive", "move", "failed_move"}:
            _check_failed_archive(case, tmp_path, clone, monkeypatch, group, tasks)
            return
        if case == "corrupt":
            script = "import sys; open(sys.argv[1], 'a').write('broken\\n')"
            monkeypatch.setattr(
                launch,
                "bootstrap_argv",
                lambda: [sys.executable, "-c", script, str(directory / "logs.jsonl")],
            )
            (failed_child,) = group(tasks, "p1")
            end = failed_child.result.result(timeout=15).end
            assert end.status == "failed" and clone.exists()
            for original in (path, config):
                (backup,) = private.glob(f"{original.name}.*")
                assert f"kept {backup}" in end.error
            return
        if case == "abandoned":
            missing = child_records.ChildContinuation(2, "finish", fresh=True)
            before_fds = _fds()
            with pytest.raises(children.ParallelError):
                group([*tasks, child_records.ChildTask("other", None, continuation=missing)], "p1")
            assert _fds() == before_fds
            assert not clone.exists()
        elif case == "removed":
            shutil.rmtree(clone)
        elif case == "restore":
            with monkeypatch.context() as patch:

                def fail_checkout(root: pathlib.Path, rev: str) -> None:
                    raise OSError("restore failed")

                patch.setattr(worktree_ops, "checkout_detached", fail_checkout)
                with pytest.raises(children.ParallelError, match="restore failed"):
                    group(tasks, "p1")
            assert not clone.exists()
        else:
            (first,) = group(tasks, "p1")
            failed = first.result.result(timeout=15)
            assert failed.end.status == "never_started" and "exited 2" in failed.end.error
            assert f"kept {clone.parent.parent if fresh else clone}" in failed.end.error
            assert clone.exists() is not fresh
        assert config.read_text() == "older" and path.read_bytes() == before
        (child,) = group(tasks, "p1")
        result = child.result.result(timeout=15)
    finally:
        group.close()
    assert result.end.status == "never_started" and "exited 2" in result.end.error, result.end.error
    assert clone.exists() is not fresh
    if case != "removed":
        (kept,) = clone.parent.parent.glob("kept-*/*") if fresh else [clone]
        assert (kept / "draft").read_text() == "uncommitted"
    assert (receipt.state / "older").read_text() == "keep"
    assert config.read_text() == "older" and path.read_bytes() == before


@pytest.mark.parametrize("link", ["state", "worktrees", "group", "repo"])
def test_launch_links(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    operator_disk: pathlib.Path,
    link: str,
) -> None:
    """Only the operator's bases can point to a different disk."""
    repo = tmp_path / "repo"
    monkeypatch.setenv("XDG_STATE_HOME", str(operator_disk / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(operator_disk / "cache"))
    base = str(repo / "inside") if link == "repo" else "auto"
    cfg = cfg.model_copy(
        update={
            "git": cfg.git.model_copy(
                update={"worktree": cfg.git.worktree.model_copy(update={"base_dir": base})}
            )
        }
    )
    target = tmp_path / "disk"
    target.mkdir()
    path = paths.state_base() if link == "state" else worktrees.base_dir(cfg, repo)
    if link == "group":
        path = worktrees.child_worktree_root(cfg, repo, "co-p1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    result = _dispatch(cfg, repo, prepared=True)
    assert result.end.status == "never_started"
    if link in {"state", "worktrees"}:
        assert "exited 2" in result.end.error, result.end.error
    else:
        assert result.pid == 0 and not list(target.iterdir())
    assert path.is_symlink()


@pytest.mark.parametrize("anchor", ["container", "checkout", "tmp", "grant", "mcp", "state"])
def test_link_above_base(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    operator_disk: pathlib.Path,
    anchor: str,
) -> None:
    """A link inside a writable root must not relocate a host clone or its state."""
    repo = _repo_on(operator_disk)
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    with tempfile.TemporaryDirectory(dir=policy.HOST_TMP) as temp:
        root = pathlib.Path(temp) if anchor == "tmp" else operator_disk / "grant"
        if anchor in {"container", "checkout"}:
            root = repo
        root.mkdir(exist_ok=True)
        link = root / (".agent6" if anchor == "container" else "alias")
        link.symlink_to(outside)
        sandbox = {"extra_write_paths": [str(root)]}
        data = cfg.model_dump()
        if anchor == "container":
            data["sandbox"] = {"isolation": "container"}
        elif anchor == "state":
            data["sandbox"] = sandbox
            monkeypatch.setenv("XDG_STATE_HOME", str(link / "state"))
        else:
            data["git"]["worktree"]["base_dir"] = str(link / "worktrees")
            if anchor == "grant":
                data["sandbox"] = sandbox
            if anchor == "mcp":
                server = {"command": ["true"], "sandbox": sandbox}
                data["mcp"] = {"enabled": True, "servers": {"test": server}}
        cfg = config_model.Config.model_validate(data)
        if anchor in {"grant", "mcp", "state"}:
            grants = policy.write_grants(cfg, repo, policy.resolve_grants(cfg, repo))
            assert [grant.real for grant in grants] == [root]
        held = policy.HOST_TMP if anchor == "tmp" else root
        assert directories.location(cfg, repo, link)[0] == held
        result = _dispatch(cfg, repo, prepared=True)
        assert result.pid == 0, result.end.error
        assert not result.spec.worktree.exists()
        if anchor != "state":
            assert not list(outside.iterdir())
        assert link.is_symlink()


@pytest.mark.parametrize("anchor", ["checkout", "grant"])
def test_child_starts_below_an_anchor(
    cfg: config_model.Config,
    monkeypatch: pytest.MonkeyPatch,
    operator_disk: pathlib.Path,
    anchor: str,
) -> None:
    """A clone opened from the checkout or a write grant runs its child there."""
    repo = _repo_on(operator_disk)
    root = repo if anchor == "checkout" else operator_disk / "grant"
    root.mkdir(exist_ok=True)
    data = cfg.model_dump()
    data["git"]["worktree"]["base_dir"] = str(root / "wt")
    if anchor == "grant":
        data["sandbox"] = {"extra_write_paths": [str(root)]}
    cfg = config_model.Config.model_validate(data)
    assert directories.location(cfg, repo, root / "wt")[0] == root
    directory = wait.child_dir(paths.state_dir(repo), "co-p1-l1", mode="run")
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", _STARTED, str(directory)]
    )
    result = _dispatch(cfg, repo, prepared=True)
    assert result.pid > 0 and result.end.status == "failed", result.end.error
    assert result.spec.worktree.is_relative_to(root / "wt")
    assert (result.spec.worktree / "work").read_text() == "keep"


@pytest.mark.parametrize("rename", ["clone", "group"])
def test_renamed_directory_is_reported(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, rename: str
) -> None:
    """Removal through the held descriptor leaves an empty directory under a new name."""
    repo = tmp_path / "repo"
    target = worktrees.child_worktree_root(cfg, repo, "co-p1")
    if rename == "clone":
        target /= "child-1"
    script = "import sys, os; os.rename(sys.argv[1], sys.argv[2]); sys.exit(2)"
    argv = [sys.executable, "-c", script, str(target), str(target.with_name("moved"))]
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: argv)
    result = _dispatch(cfg, repo)
    assert not list(target.with_name("moved").iterdir())
    assert str(target) in result.end.error and "directory moved" in result.end.error
    if sys.platform == "linux":
        assert str(target.with_name("moved")) in result.end.error


def test_finish_exception_releases_group(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected journal error must not leave stale ownership for the next launch."""
    repo = tmp_path / "repo"
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    with monkeypatch.context() as patch:

        def fail(attempt: preparation.Attempt, pid: int) -> bool:
            raise RuntimeError("journal error")

        patch.setattr(preparation.Attempt, "_started", fail)
        before = _fds()
        with pytest.raises(RuntimeError, match="journal error"):
            _dispatch(cfg, repo, prepared=True)
        assert _fds() == before
    assert (root / "child-1" / "README.md").exists()
    root.rename(root.with_name("old"))
    layout.launch_dir(paths.state_dir(repo), "co-p1").rename(tmp_path / "old-launch")
    # The retry need not get the same descriptor numbers.
    with (repo / "README.md").open():
        result = _dispatch(cfg, repo, prepared=True)
    assert "exited 2" in result.end.error, result.end.error
    assert not root.exists()


@pytest.mark.parametrize("swap", [True, False])
def test_reservation_gap(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, swap: bool
) -> None:
    """A directory planted between mkdir and open does not belong to this launch."""
    repo = tmp_path / "repo"
    clone = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    other = tmp_path / "older"
    other.mkdir()
    (other / "draft").write_text("keep")
    mkdir = os.mkdir

    def replace(path: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        mkdir(path, mode, dir_fd=dir_fd)
        if path == clone.name and dir_fd is not None:
            clone.rename(tmp_path / "moved")
            if swap:
                other.rename(clone)
            else:
                clone.symlink_to(other)

    monkeypatch.setattr(os, "mkdir", replace)
    result = _dispatch(cfg, repo)
    assert result.end.status == "never_started"
    assert (clone / "draft").read_text() == "keep"
    assert f"kept {clone}:" in result.end.error


def test_leaf_removed_during_cleanup(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disappearing leaf must not stop removal of the rest of the clone."""
    unlink = os.unlink
    removed = []

    def disappear(name: str, *, dir_fd: int | None = None) -> None:
        unlink(name, dir_fd=dir_fd)
        if name == "README.md" and dir_fd is not None:
            removed.append(name)
            raise FileNotFoundError(name)

    monkeypatch.setattr(os, "unlink", disappear)
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    result = _dispatch(cfg, tmp_path / "repo")
    assert removed and result.end.status == "never_started"
    assert not result.spec.worktree.exists()


def test_recorded_clone_is_checked_out_by_name(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git in a recorded checkout's jail cannot enter the launcher's procfs."""
    clone = child_repo.clone_worktree
    seen: list[pathlib.Path] = []

    def record(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        clone(origin, dest, holding=holding, copy_objects=copy_objects)
        paths.write_git_exposure(dest, paths.GitExposure("partial", None))

    def observe(path: pathlib.Path, rev: str) -> None:
        seen.append(path)
        raise OSError("observed")

    monkeypatch.setattr(child_repo, "clone_worktree", record)
    monkeypatch.setattr(worktree_ops, "checkout_detached", observe)
    result = _dispatch(cfg, tmp_path / "repo")
    assert "observed" in result.end.error
    if cfg.git.backend == "git":
        assert seen == [result.spec.worktree]
    else:
        assert seen[0].parent == pathlib.Path(f"/proc/{os.getpid()}/fd")


def test_reserved_clone_runs_on_host(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clone needs the launcher's procfs: at a recorded origin only the sender is jailed.

    The gitoxide helper would read a recorded origin on the host, so that clone refuses.
    """
    repo = tmp_path / "repo"
    clone = child_repo.clone_worktree
    seen: list[list[str]] = []

    def observe(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        assert dest.parent == pathlib.Path(f"/proc/{os.getpid()}/fd")
        record = paths.git_exposure_record(origin)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text("partial\n")
        try:
            with mock.patch.object(subprocess, "Popen", wraps=subprocess.Popen) as started:
                try:
                    clone(origin, dest, holding=holding, copy_objects=copy_objects)
                finally:
                    seen.extend(list(call.args[0]) for call in started.call_args_list)
        finally:
            record.unlink()

    monkeypatch.setattr(child_repo, "clone_worktree", observe)
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    result = _dispatch(cfg, repo)
    if cfg.git.backend == "git":
        assert "failed to start" in result.end.error, result.end.error
        (cloned,) = [argv for argv in seen if "clone" in argv]
        assert pathlib.Path(cloned[0]).name == "git" and "--no-local" in cloned
        assert cloned[-1].startswith(f"/proc/{os.getpid()}/fd/")
    else:
        assert result.end.error.startswith(f"clone {repo} -> "), result.end.error
        assert [str(helper.HELPER)] not in seen


@jail_cases.needs_partial
def test_a_clone_reserved_in_a_recorded_origin_fetches_by_its_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clone by transfer fetched into its reserved folder in the origin's jail, by procfs.

    The folder lies in the recorded origin, so that fetch's git ran in the origin's jail, which
    cannot enter the launcher's procfs: the child's clone failed.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {
            "git": {"worktree": {"base_dir": str(repo / "clones")}},
            "models": {"default": {"model": "p/local"}},
            "providers": {"p": {"backend": "openai", "base_url": "http://127.0.0.1:1/v1"}},
            "sandbox": {"isolation": "partial", "protect_git": "off"},
        }
    )
    session_setup.apply_git_ops_policy(cfg)
    paths.write_git_exposure(repo, paths.GitExposure("partial", None))
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])

    result = _dispatch(cfg, repo)

    assert "failed to start" in result.end.error, result.end.error


@pytest.mark.parametrize("long_path", [False, True])
@pytest.mark.parametrize("in_worktree", [False, True])
def test_a_launch_names_the_repository_of_the_dispatching_checkout(
    cfg: config_model.Config,
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    long_path: bool,
    in_worktree: bool,
) -> None:
    """A child's clone names no repository, so its start knew of none that a grant covers.

    A repository's id gives its path back only where that is shorter than 100 bytes.
    """
    repo = (tmp_path / "held" / ("long" * 25) if long_path else short_repo) / "repo"
    background._init_repo(repo)
    parent = repo
    if in_worktree:
        parent = tmp_path / "linked"
        background._git(repo, "worktree", "add", "-q", "--detach", str(parent))
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    seen: list[tuple[pathlib.Path | None, str | None]] = []
    warnings: list[str] = []
    write = launch.write

    def written(
        directory: pathlib.Path, launched: launch.ChildLaunch, **options: Any
    ) -> pathlib.Path:
        file = write(directory, launched, **options)
        with monkeypatch.context() as env:
            env.setenv(launch.ENV, str(file))
            for protect in ("auto", "on"):
                covered = {
                    "isolation": "full",
                    "protect_git": protect,
                    "extra_write_paths": [str(repo.parent)],
                }
                child = config_model.Config.model_validate({"sandbox": covered})
                refusal = confine.config_refusal(child, "full", launched.worktree)
                seen.append((launched.repository, refusal))
            partial = config_model.Config.model_validate(
                {"sandbox": {"isolation": "partial", "extra_write_paths": [str(repo.parent)]}}
            )
            warnings.extend(confine.repository_warnings(partial, "partial", launched.worktree))
        raise launch.LaunchError("seen")

    monkeypatch.setattr(launch, "write", written)
    result = _dispatch(cfg, parent)
    assert "seen" in result.end.error
    assert seen == [
        (
            repo,
            f"sandbox.protect_git = '{protect}' requires a repository that commands cannot write,"
            f" but sandbox.extra_write_paths entry {repo.parent} covers {repo}, the repository of"
            f" this session's checkout. Grant the folders below {repo.parent} that commands write,"
            " or set sandbox.protect_git = 'off' to let commands write .git.",
        )
        for protect in ("auto", "on")
    ]
    assert warnings == [
        f"jailed commands can write {repo}, the repository of this session's checkout, because"
        f" {repo.parent} (sandbox.extra_write_paths) covers it. A command could change its files"
        f" and its .git, which git on this host uses. Grant the folders below {repo.parent} that"
        " commands write."
    ]
