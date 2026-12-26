"""Child clone deletion needs the child's working and staged files, not just its commits."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

from agent6 import child_records, errors, kinds, paths
from agent6.app import worktrees
from agent6.app.parallel import launch, trees
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import child_dispatch, layout
from agent6.vcs.git import ref_read
from agent6.vcs.gitoxide import helper
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli


def _launch(
    state: pathlib.Path, spec: child_records.ChildSpec, *, parent: str = "parent"
) -> tuple[pathlib.Path, launch.CloneReceipt]:
    """Write and read the private launch that supplies cleanup's receipt."""
    group = spec.worktree.parent.name
    private = layout.launch_dir(state, group)
    launch.write(
        private,
        launch.ChildLaunch(
            worktree=spec.worktree,
            clone=launch.CloneReceipt.capture(spec.worktree),
            record_state=state,
            session_id=spec.session_id,
            task="work",
            standing_dir=None,
            config=private / f"child-{spec.number}-config.toml",
            settings=kinds.ModelSettings(kinds.ModelRoute("p", "base")),
            driver_role="worker",
            parent=parent,
            group=group,
            number=spec.number,
        ),
    )
    return private, launch.import_receipt(spec, group=group, own_state=state, record_state=state)


@pytest.fixture(params=["git", "gitoxide"])
def inside(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, config_model.Config]:
    if request.param == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"backend": request.param, "worktree": {"base_dir": str(repo / "inside")}}}
    )
    session_setup.apply_git_ops_policy(cfg)
    return repo, cfg


def test_object_exists_by_tree_pin_and_id(inside: tuple[pathlib.Path, config_model.Config]) -> None:
    """Gitoxide rejected the child's tree pin even when it held the recorded tree."""
    repo, _ = inside
    tree = cli._git(repo, "rev-parse", "HEAD^{tree}")
    ref = trees.pin("child", tree)
    cli._git(repo, "update-ref", ref, tree)

    assert ref_read.object_exists(repo, tree)
    assert not ref_read.object_exists(repo, "1" * len(tree))
    assert not ref_read.object_exists(repo, trees.pin("other", tree))
    assert ref_read.object_exists(repo, ref)
    trees.verify_pin(repo, "child", "end", tree)
    with pytest.raises(
        errors.GitError, match="recorded end tree is missing from refs/agent6/other/"
    ):
        trees.verify_pin(repo, "other", "end", tree)


def test_commit_is_reachable_by_ref_and_id(
    inside: tuple[pathlib.Path, config_model.Config],
) -> None:
    """Gitoxide compared the ref name directly to commit ids in the log."""
    repo, _ = inside
    tip = cli._git(repo, "rev-parse", "HEAD")
    ref = cli._git(repo, "symbolic-ref", "HEAD")
    assert ref_read.commit_is_reachable(repo, tip)
    assert not ref_read.commit_is_reachable(repo, ref_read.chain_ref_for("missing"))
    assert ref_read.commit_is_reachable(repo, ref)


def _child(
    repo: pathlib.Path, cfg: config_model.Config, number: int = 1
) -> tuple[child_records.ChildSpec, pathlib.Path, launch.CloneReceipt]:
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / f"child-{number}"
    cli._git(repo, "clone", str(repo), str(clone))
    spec = child_records.ChildSpec(number, f"parent-p1-l{number}", clone, None)
    private, receipt = _launch(paths.state_dir(repo), spec)
    worktrees.write_child_config(cfg, spec, explicit_leaves=frozenset(), into=private)
    receipt.state.mkdir(parents=True)
    paths.jail_cache_home_of(receipt.state.name).mkdir(mode=0o700, parents=True)
    return spec, private, receipt


@pytest.mark.parametrize("target", ["checkout", "group", "state", "home", "launch", "config"])
@pytest.mark.parametrize("link", [False, True], ids=["replacement", "link"])
def test_cleanup_refuses_a_swap_after_the_last_reachability_check(
    inside: tuple[pathlib.Path, config_model.Config],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    link: bool,
) -> None:
    """A sibling could redirect removal after the last proof, even through a group link."""
    repo, cfg = inside
    spec, private, receipt = _child(repo, cfg)
    original = {
        "checkout": spec.worktree,
        "group": spec.worktree.parent,
        "state": receipt.state,
        "home": paths.jail_cache_home_of(receipt.state.name),
        "launch": private,
        "config": private / "child-1-config.toml",
    }[target]
    replacement = repo.parent / "outside" if link else original
    sentinel = replacement / {
        "group": "child-1/sentinel",
        "launch": "child-1.json",
        "config": "",
    }.get(target, "sentinel")
    reachable = ref_read.commit_is_reachable

    def swap(path: pathlib.Path, sha: str) -> bool:
        assert reachable(path, sha)
        original.rename(original.with_name("moved"))
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("replacement")
        if link:
            original.symlink_to(replacement)
        return True

    monkeypatch.setattr(ref_read, "commit_is_reachable", swap)
    kept: list[str] = []
    worktrees.cleanup(
        spec,
        receipt,
        origin=repo,
        record_state=paths.state_dir(repo),
        launch_dir=private,
        cfg=cfg,
        note_keep=lambda path, why: kept.append(f"{path}: {why}"),
    )
    assert sentinel.read_text() == "replacement"
    assert any(str(original) in note and "replaced" in note for note in kept)
    assert original.is_symlink() is link
    assert original.with_name("moved").exists()


def test_cleanup_cannot_redirect_a_later_removal_during_descent(
    inside: tuple[pathlib.Path, config_model.Config], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking every path before the first deletion still left later removals exposed."""
    repo, cfg = inside
    spec, private, receipt = _child(repo, cfg)
    replacement = repo.parent / "outside"
    replacement.mkdir()
    sentinel = replacement / "child-1.json"
    sentinel.write_text("keep")
    unlink = os.unlink

    def swap(name: str, *, dir_fd: int | None = None) -> None:
        unlink(name, dir_fd=dir_fd)
        if name == "README.md" and dir_fd is not None:
            private.rename(private.with_name("moved"))
            private.symlink_to(replacement)

    monkeypatch.setattr(os, "unlink", swap)
    kept: list[str] = []
    worktrees.cleanup(
        spec,
        receipt,
        origin=repo,
        record_state=paths.state_dir(repo),
        launch_dir=private,
        cfg=cfg,
        note_keep=lambda path, why: kept.append(f"{path}: {why}"),
    )
    assert private.is_symlink() and sentinel.read_text() == "keep"
    assert not spec.worktree.exists()
    assert any(str(private) in note and "replaced" in note for note in kept)


@pytest.mark.parametrize("swap", ["new-clone", "group-link", "missing"])
def test_cleanup_opens_only_the_original_checkout_below_the_launch_anchor(
    inside: tuple[pathlib.Path, config_model.Config], swap: str
) -> None:
    """A fresh clean clone or a group link back to the original passed Git's checks."""
    repo, cfg = inside
    spec, private, receipt = _child(repo, cfg)
    group = spec.worktree.parent
    moved = group.rename(group.with_name("moved"))
    if swap == "new-clone":
        cli._git(repo, "clone", str(repo), str(spec.worktree))
    elif swap == "group-link":
        group.symlink_to(moved, target_is_directory=True)
    kept: list[str] = []
    worktrees.cleanup(
        spec,
        receipt,
        origin=repo,
        record_state=paths.state_dir(repo),
        launch_dir=private,
        cfg=cfg,
        note_keep=lambda path, why: kept.append(f"{path}: {why}"),
    )
    assert (moved / "child-1/.git").is_dir()
    assert group.exists() is (swap != "missing")
    if swap != "missing":
        assert (spec.worktree / ".git").is_dir()
    assert receipt.state.exists() and (private / "child-1.json").is_file()
    assert any(str(group) in note for note in kept)


def test_cleanup_removes_only_one_sibling_at_a_time(
    inside: tuple[pathlib.Path, config_model.Config],
) -> None:
    """The group directories go only when both children have been removed."""
    repo, cfg = inside
    first, private, one = _child(repo, cfg)
    second, _, two = _child(repo, cfg, 2)
    group = first.worktree.parent
    state = paths.state_dir(repo)
    for spec, receipt in ((first, one), (second, two)):
        assert (spec.worktree / ".git").is_dir() and receipt.state.is_dir()
        home = paths.jail_cache_home_of(receipt.state.name)
        assert home.is_dir()
        config = private / f"child-{spec.number}-config.toml"
        grant = private / f"child-{spec.number}.json"
        assert config.is_file() and grant.is_file()
        worktrees.cleanup(
            spec,
            receipt,
            origin=repo,
            record_state=state,
            launch_dir=private,
            cfg=cfg,
            note_keep=lambda path, why: pytest.fail(f"kept {path}: {why}"),
        )
        assert not spec.worktree.exists() and not receipt.state.exists() and not home.exists()
        assert not config.exists() and not grant.exists()
    assert not group.exists() and not private.exists()
    assert group.parent.is_dir() and private.parent.is_dir()


@pytest.mark.parametrize("swap", ["temporary", "git-moved", "head-moved"])
def test_cleanup_cannot_prove_a_child_commit_safe_in_another_repository(
    inside: tuple[pathlib.Path, config_model.Config], monkeypatch: pytest.MonkeyPatch, swap: str
) -> None:
    """The origin's tips or a clean replacement's tips hid an unreachable commit."""
    repo, cfg = inside
    spec, private, receipt = _child(repo, cfg)
    clone = spec.worktree
    (clone / "only-here").write_text("keep me")
    cli._git(clone, "add", "only-here")
    cli._git(clone, "commit", "-qm", "work")
    tips = ref_read.commit_tips

    def temporary(path: pathlib.Path) -> tuple[str, ...]:
        moved = clone.rename(clone.with_name("moved"))
        clone.symlink_to(repo, target_is_directory=True)
        try:
            return tips(path)
        finally:
            clone.unlink()
            moved.rename(clone)

    if swap == "temporary":
        monkeypatch.setattr(ref_read, "commit_tips", temporary)
    elif swap == "head-moved":
        (clone / ".git/HEAD").rename(clone / ".git/saved")
    else:
        (clone / ".git").rename(clone / "moved")
    kept: list[str] = []
    worktrees.cleanup(
        spec,
        receipt,
        origin=repo,
        record_state=paths.state_dir(repo),
        launch_dir=private,
        cfg=cfg,
        note_keep=lambda path, why: kept.append(f"{path}: {why}"),
    )
    assert (clone / "only-here").read_text() == "keep me"
    assert receipt.state.is_dir() and (private / "child-1.json").is_file()
    assert any(str(clone) in note for note in kept)
    if swap != "head-moved":
        assert "cannot reach" in kept[0]


def test_cleanup_keeps_a_checkout_for_a_queued_continuation(
    inside: tuple[pathlib.Path, config_model.Config],
) -> None:
    """A queued continuation needs its previous checkout before it has a live worker."""
    repo, cfg = inside
    spec, private, receipt = _child(repo, cfg)
    state = paths.state_dir(repo)
    child = child_dispatch.ChildRecord(
        session_id=spec.session_id,
        number=1,
        task="work",
        queue_order=2,
        continuation=child_dispatch.ContinuationRecord(
            sequence=1, instruction="continue", usage_before=child_dispatch.UsageRecord(usd=1)
        ),
    )
    dispatch = child_dispatch.DispatchRecord(
        identity="parent-p1",
        source="operator",
        owner="parent",
        turn=1,
        base=cli._git(repo, "rev-parse", "HEAD"),
        children=(child,),
        state="running",
    )
    child_dispatch.write_record(state / "sessions/runs/parent", dispatch, now=1)
    kept: list[str] = []
    worktrees.cleanup(
        spec,
        receipt,
        origin=repo,
        record_state=state,
        launch_dir=private,
        cfg=cfg,
        note_keep=lambda path, why: kept.append(f"{path}: {why}"),
    )
    assert spec.worktree.is_dir() and receipt.state.is_dir() and private.is_dir()
    assert any(str(spec.worktree) in note and "continuation" in note for note in kept)


def test_cleanup_removes_the_state_its_receipt_names(tmp_path: pathlib.Path) -> None:
    """A clone whose `.git` was renamed resolved by name to the origin's state."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(repo / "inside")}}}
    )
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    state = paths.state_dir(repo)
    spec = child_records.ChildSpec(1, sid, clone, None)
    private, own = _launch(state, spec)
    own.state.mkdir(parents=True)
    (state / "journal").write_text("parent")
    (clone / ".git").rename(clone / "moved")
    worktrees.cleanup(spec, own, origin=repo, record_state=state, launch_dir=private, cfg=cfg)
    assert (state / "journal").read_text() == "parent"
    assert not own.state.exists() and not clone.exists()


def test_cleanup_leaves_the_directories_another_dispatch_holds(tmp_path: pathlib.Path) -> None:
    """Cleanup removed the emptied repo id and launch directories a second dispatch held open."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path)}}})
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    state = paths.state_dir(repo)
    spec = child_records.ChildSpec(1, sid, clone, None)
    private, receipt = _launch(state, spec)
    held = [os.open(path, os.O_RDONLY | os.O_DIRECTORY) for path in (group.parent, private.parent)]
    try:
        worktrees.cleanup(
            spec, receipt, origin=repo, record_state=state, launch_dir=private, cfg=cfg
        )
        assert not group.exists() and not private.exists()
        for fd in held:
            os.mkdir("parent-p2", dir_fd=fd)
    finally:
        for fd in held:
            os.close(fd)


@pytest.mark.parametrize("sweep", [False, True], ids=["cleanup", "prune"])
@pytest.mark.parametrize(
    ("measured", "nested"),
    [(True, ""), (False, ""), (True, "indexed"), (True, "worktree")],
    ids=["recorded", "unmeasured", "indexed-gitlink", "worktree-gitlink"],
)
def test_cleanup_requires_both_dirty_trees(
    tmp_path: pathlib.Path, sweep: bool, measured: bool, nested: str
) -> None:
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}}
    )
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    spec = child_records.ChildSpec(1, sid, clone, None)
    state = paths.state_dir(repo)
    record = state / "sessions" / "runs" / sid
    record.mkdir(parents=True)
    (record / "manifest.json").write_text(
        json.dumps({"session_id": sid, "mode": "run", "git_control": "model"})
    )
    (clone / "draft").write_text("working")
    if nested:
        background._init_repo(clone / "nested")
        (clone / "nested" / "README.md").write_text("uncommitted nested work")
        cli._git(clone, "add", "nested")
    cli._git(clone, "add", "draft")
    work = cli._git(clone, "write-tree")
    if nested == "worktree":
        cli._git(clone, "rm", "--cached", "-f", "nested")
    (clone / "draft").write_text("staged")
    cli._git(clone, "add", "draft")
    index = cli._git(clone, "write-tree")
    (clone / "draft").write_text("working")
    stop = {"type": "session.stop", "reason": "provider_error"}
    if measured:
        stop.update(tree=work, index_tree=index)
    (record / "logs.jsonl").write_text(json.dumps(stop) + "\n")
    private, receipt = _launch(state, spec)
    if sweep:
        worktrees.sweep_group_clones(repo, cfg)
    else:
        worktrees.cleanup(
            spec, receipt, origin=repo, record_state=state, launch_dir=private, cfg=cfg
        )
    if nested:
        assert (clone / "nested" / "README.md").read_text() == "uncommitted nested work"
    elif measured:
        assert not clone.exists()
        cli._git(repo, "gc", "--prune=now")
        assert cli._git(repo, "show", f"{work}:draft") == "working"
        assert cli._git(repo, "show", f"{index}:draft") == "staged"
    else:
        assert (clone / "draft").read_text() == "working"
        assert cli._git(clone, "show", ":draft") == "staged"


def test_a_sweep_under_a_weaker_level_than_the_child_ran_under_keeps_the_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later sweep read a `full` child's clone with the sandbox disabled.

    The sweep took its level from its own environment, so the clone's side of the fetch ran
    on the host over a `.git` the child's commands could write.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}}
    )
    clone = worktrees.place(cfg, repo, "parent-p1") / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    record = paths.state_dir(repo) / "sessions" / "runs" / sid
    record.mkdir(parents=True)
    (record / "manifest.json").write_text(
        json.dumps({"session_id": sid, "mode": "run", "policy": {"isolation": "full"}})
    )
    (clone / "draft").write_text("working")
    cli._git(clone, "add", "draft")
    tree = cli._git(clone, "write-tree")
    stop = {"type": "session.stop", "reason": "provider_error", "tree": tree, "index_tree": tree}
    (record / "logs.jsonl").write_text(json.dumps(stop) + "\n")
    _launch(paths.state_dir(repo), child_records.ChildSpec(1, sid, clone, None))
    monkeypatch.setenv("AGENT6_DISABLE_SANDBOX", "1")

    kept: list[str] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda _path, why: kept.append(why)
    ) == (0, 1)
    assert "full" in kept[0] and "none" in kept[0]

    assert (clone / "draft").read_text() == "working"
    arrived = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", tree], capture_output=True, check=False
    )
    assert arrived.returncode != 0, "the sweep fetched the clone's tree on the host"


@pytest.mark.parametrize("sweep", [False, True], ids=["cleanup", "prune"])
@pytest.mark.parametrize("nested", ["unchanged", "moved", "populated"])
def test_cleanup_keeps_a_clone_for_nested_work_only(
    tmp_path: pathlib.Path, sweep: bool, nested: str
) -> None:
    """A gitlink the child's base records, with no nested checkout, kept every clone."""
    lib = tmp_path / "lib"
    background._init_repo(lib)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    link = cli._git(lib, "rev-parse", "HEAD")
    cli._git(repo, "update-index", "--add", "--cacheinfo", f"160000,{link},vendor")
    cli._git(repo, "commit", "-q", "-m", "track a nested repository")
    base = cli._git(repo, "rev-parse", "HEAD")
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}}
    )
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    state = paths.state_dir(repo)
    record = state / "sessions" / "runs" / sid
    record.mkdir(parents=True)
    (record / "manifest.json").write_text(
        json.dumps({"session_id": sid, "mode": "run", "git_control": "model", "base_sha": base})
    )
    if nested == "moved":
        cli._git(clone, "update-index", "--cacheinfo", f"160000,{base},vendor")
    if nested == "populated":
        cli._git(lib, "clone", "-q", str(lib), str(clone / "vendor"))
        (clone / "vendor" / "README.md").write_text("uncommitted nested work")
    tree = cli._git(clone, "write-tree")
    stop = {"type": "session.stop", "reason": "finish_session", "tree": tree, "index_tree": tree}
    (record / "logs.jsonl").write_text(json.dumps(stop) + "\n")
    spec = child_records.ChildSpec(1, sid, clone, None)
    private, receipt = _launch(state, spec)
    if sweep:
        worktrees.sweep_group_clones(repo, cfg)
    else:
        worktrees.cleanup(
            spec, receipt, origin=repo, record_state=state, launch_dir=private, cfg=cfg
        )
    assert clone.exists() is (nested != "unchanged")
    if nested == "populated":
        assert (clone / "vendor" / "README.md").read_text() == "uncommitted nested work"


@pytest.mark.parametrize("sweep", [False, True], ids=["cleanup", "prune"])
def test_cleanup_removes_a_reviewer_clone_that_holds_a_command_artifact(
    tmp_path: pathlib.Path, sweep: bool
) -> None:
    """A reviewer's end records no tree, so one unignored file kept its clone."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}}
    )
    group = worktrees.place(cfg, repo, "parent-rfinal1")
    clone = group / "child-1"
    sid = "parent-rfinal1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    state = paths.state_dir(repo)
    record = state / "sessions" / "reviewers" / sid
    record.mkdir(parents=True)
    (record / "manifest.json").write_text(json.dumps({"session_id": sid, "mode": "reviewer"}))
    rows = [
        {"type": "session.start", "mode": "reviewer"},
        {"type": "session.stop", "reason": "finish_session"},
    ]
    (record / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (clone / "coverage.xml").write_text("<coverage/>")
    spec = child_records.ChildSpec(1, sid, clone, None, mode="reviewer")
    private, receipt = _launch(state, spec)
    if sweep:
        worktrees.sweep_group_clones(repo, cfg)
    else:
        worktrees.cleanup(
            spec, receipt, origin=repo, record_state=state, launch_dir=private, cfg=cfg
        )
    assert not clone.exists()
