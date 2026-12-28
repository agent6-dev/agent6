# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 resume` after the run's work merged, and after an operator commit on its branch.

Every resume here runs in the base checkout, the way a real one does: the run branch is never
checked out.
"""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any

import pytest

from agent6 import paths
from agent6.app import merge_plan, role_providers
from agent6.app.session import runtime as session_runtime
from agent6.providers import provider_types
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import entry
from agent6.vcs.git import ref_read
from agent6.vcs.gitoxide import helper

_CONFIG = """
[sandbox]
isolation = "none"
run_commands = "deny"

[models.default]
model = "p/m"

[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:1"
api_key_env = "PROBE_KEY"

[review]
when = "never"

[git]
dirty_tree = "include"
"""

_Step = tuple[str, tuple[dict[str, Any], ...]]


class _Scripted:
    """One canned ProviderResponse per call; the last repeats."""

    def __init__(self, script: list[_Step]) -> None:
        self.script = script
        self.user_texts: list[list[str]] = []

    def call(self, **kw: Any) -> provider_types.ProviderResponse:
        text, tools = self.script[min(len(self.user_texts), len(self.script) - 1)]
        self.user_texts.append(
            [
                block["text"]
                for message in kw["messages"]
                if message["role"] == "user"
                for block in message["content"]
                if isinstance(block, dict) and block.get("type") == "text"
            ]
        )
        return provider_types.ProviderResponse(
            text=text,
            tool_uses=tools,
            stop_reason="tool_use" if tools else "end_turn",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": [*([{"type": "text", "text": text}] if text else []), *tools]},
        )


def _edit(path: str, content: str) -> _Step:
    tool = {
        "type": "tool_use",
        "id": "e1",
        "name": "apply_edit",
        "input": {"path": path, "old_string": "", "new_string": content, "kind": "overwrite"},
    }
    return ("", (tool,))


def _finish() -> _Step:
    tool = {"type": "tool_use", "id": "t1", "name": "finish_session", "input": {"summary": "done"}}
    return ("", (tool,))


def _none_isolation(*_a: Any, **_k: Any) -> str:
    return "none"


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _setup(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True)
    (cfg_home / "agent6" / "config.toml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("PROBE_KEY", "sk-probe")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "seed")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(session_runtime, "select_isolation", _none_isolation)
    return repo


def _play(monkeypatch: pytest.MonkeyPatch, argv: list[str], script: list[_Step]) -> int:
    return _play_recording(monkeypatch, argv, script)[0]


def _play_recording(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], script: list[_Step]
) -> tuple[int, _Scripted]:
    prov = _Scripted(script)

    def _factory(*_a: Any, **_k: Any) -> _Scripted:
        return prov

    monkeypatch.setattr(role_providers, "build_role_provider", _factory)
    return entry.cli_main(argv), prov


def _manifest(repo: pathlib.Path, session_id: str) -> sessions_manifest.SessionManifest:
    return sessions_manifest.read_manifest(paths.state_dir(repo) / "sessions" / "runs" / session_id)


def _commit_on_main(repo: pathlib.Path, name: str) -> None:
    (repo / name).write_text("operator\n", encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", f"add {name}")


def _changed(repo: pathlib.Path, old: str, new: str) -> list[str]:
    return _git(repo, "diff", "--name-only", old, new).splitlines()


@pytest.mark.parametrize("options", [[], ["--method", "squash"]], ids=["default", "squash"])
def test_a_resume_after_a_squash_merge_continues_from_head(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    options: list[str],
) -> None:
    """After a squash merge, the next merge takes only new work and uses its instruction.

    The resume parented on the old chain tip and committed the checkout's whole tree, so its
    next commit took the commits the base gained since, `sessions diff` showed work that had
    already merged, and the note called committed content "changes no commit has".
    """
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-SQUASH", "Add z.txt. Start with one line."]
    merge = ["sessions", "merge", "merge-SQUASH", *options]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    assert entry.cli_main(merge) == 0
    assert _git(repo, "log", "-1", "--format=%s") == "Add z.txt"
    _commit_on_main(repo, "r.md")
    head = _git(repo, "rev-parse", "HEAD")
    capfd.readouterr()

    resume = ["resume", "merge-SQUASH", "--steer", "Add y.txt. Leave z.txt alone."]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0

    assert "holds changes no commit has" not in capfd.readouterr().err
    base = _manifest(repo, "merge-SQUASH").base_sha
    chain = ref_read.chain_ref_for("merge-SQUASH")
    assert _git(repo, "rev-parse", f"{base}^{{tree}}") == _git(
        repo, "rev-parse", f"{head}^{{tree}}"
    )
    assert _changed(repo, base, chain) == ["y.txt"]
    assert entry.cli_main(["sessions", "diff", "merge-SQUASH", "--stat"]) == 0
    shown = capfd.readouterr().out
    assert "y.txt" in shown and "r.md" not in shown and "z.txt" not in shown
    session = paths.state_dir(repo) / "sessions" / "runs" / "merge-SQUASH"
    config = tmp_path / "preview.toml"
    config.write_text('[git]\nmerge_method = "squash"\n', encoding="utf-8")
    preview = merge_plan.merge_preview(repo, session, config_paths=(config,) if options else ())
    assert entry.cli_main(merge) == 0
    assert _changed(repo, head, "main") == ["y.txt"]
    subject = _git(repo, "log", "-1", "--format=%s")
    body = _git(repo, "log", "-1", "--format=%b")
    assert preview.titles == (subject,)
    assert (subject, body) == ("Add y.txt", "done")


def test_first_steer_since_the_merge_titles_the_squash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last of several follow-ups must not displace the first from the squash title."""
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-STEERS", "Fix the parser"]
    resume = ["resume", "merge-STEERS", "--steer"]
    merge = ["sessions", "merge", "merge-STEERS"]
    assert _play(monkeypatch, run, [_edit("parser.py", "pass\n"), _finish()]) == 0
    test = [*resume, "Test the parser"]
    assert _play(monkeypatch, test, [_edit("test_parser.py", "pass\n"), _finish()]) == 0
    assert entry.cli_main(merge) == 0
    first = _git(repo, "rev-parse", "HEAD")

    export = [*resume, "Add CSV export. Use headers."]
    assert _play(monkeypatch, export, [_edit("csv_export.py", "pass\n"), _finish()]) == 0
    guide = [*resume, "Document the export"]
    assert _play(monkeypatch, guide, [_edit("guide.md", "CSV\n"), _finish()]) == 0
    help_text = [*resume, "Fix the typo in the help"]
    assert _play(monkeypatch, help_text, [_edit("help.md", "Help\n"), ("Typo fixed.", ())]) == 0
    session = paths.state_dir(repo) / "sessions" / "runs" / "merge-STEERS"
    preview = merge_plan.merge_preview(repo, session, config_paths=())
    assert entry.cli_main(merge) == 0
    assert _changed(repo, first, "HEAD") == ["csv_export.py", "guide.md", "help.md"]
    assert _git(repo, "log", "-1", "--format=%B") == (
        "Add CSV export\n\ncontinued: Document the export\n\ncontinued: Fix the typo in the help"
        "\n\nTypo fixed."
    )
    assert preview.titles == ("Add CSV export",)


@pytest.mark.parametrize("finish", [False, True])
def test_follow_up_uses_only_a_summary_since_the_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, finish: bool
) -> None:
    """A turn-limited edit can get a summary on resume, never from the merged task."""
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-LIMIT1", "Fix the parser"]
    merge = ["sessions", "merge", "merge-LIMIT1", "--method", "squash"]
    assert _play(monkeypatch, run, [_edit("parser.py", "pass\n"), ("Fixed the parser.", ())]) == 0
    assert entry.cli_main(merge) == 0
    assert _git(repo, "log", "-1", "--format=%b") == "Fixed the parser."

    paths.repo_config_path(repo).write_text("[harness]\nmax_turns = 1\n", encoding="utf-8")
    resume = ["resume", "merge-LIMIT1", "--steer", "Fix the typo in the help"]
    assert _play(monkeypatch, resume, [_edit("help.md", "Help\n")]) == 1
    if finish:
        assert _play(monkeypatch, ["resume", "merge-LIMIT1"], [_finish()]) == 0
    assert entry.cli_main(merge) == 0
    body = "done" if finish else "- update help.md"
    assert _git(repo, "log", "-1", "--format=%B") == f"Fix the typo in the help\n\n{body}"


def test_resume_reports_a_clean_merge_without_requesting_a_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request names the clean merge and leaves the next action to the model."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--worktree", "--session-id", "merge-CLEAN1", "t"]
    assert _play(monkeypatch, run, [_edit("a.py", "x = 2\n"), _finish()]) == 0
    _commit_on_main(repo, "r.md")

    resume = ["resume", "merge-CLEAN1", "--merge", "main"]
    rc, prov = _play_recording(monkeypatch, resume, [_finish()])

    assert rc == 0
    sha = _git(repo, "rev-parse", ref_read.chain_ref_for("merge-CLEAN1"))
    assert (
        '<harness topic="resume">main was merged into this run\'s work before this execution'
        f" (commit {sha[:12]}). No conflicts.</harness>"
    ) in prov.user_texts[0]


def test_a_resume_resolves_a_conflict_by_merging_the_target_branch_in(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """`resume --merge main` merges main into the run's chain in its worktree, markers and all.

    The model hears the conflicted path at its first turn, resolves it, and the next merge
    squashes only the resolved work: the chain now descends from main's tip.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # the worktree's home
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--worktree", "--session-id", "merge-MERGEIN", "t"]
    assert _play(monkeypatch, run, [_edit("a.py", "x = 2\n"), _finish()]) == 0
    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "main moved the same line")
    main_tip = _git(repo, "rev-parse", "HEAD")
    assert entry.cli_main(["sessions", "merge", "merge-MERGEIN"]) == 1
    err = capfd.readouterr().err
    assert "CONFLICT" in err and "    agent6 resume merge-MERGEIN --merge main" in err

    resume = ["resume", "merge-MERGEIN", "--merge", "main"]
    rc, prov = _play_recording(monkeypatch, resume, [_edit("a.py", "x = 23\n"), _finish()])

    assert rc == 0
    out = capfd.readouterr().err
    assert "merged main into the session's work" in out and "conflicts left in a.py" in out
    chain = ref_read.chain_ref_for("merge-MERGEIN")
    log = _git(repo, "rev-list", "--parents", chain).splitlines()
    merge_commit = next(line for line in log if len(line.split()) == 3)
    assert main_tip in merge_commit.split()[1:]
    assert (
        '<harness topic="resume">main was merged into this run\'s work before this execution'
        f" (commit {merge_commit[:12]}). Conflicts were left in: a.py. A text conflict carries"
        " both sides between markers; a binary or a modify/delete keeps one side, the other at"
        " main. Git's notes:\n  CONFLICT (content): Merge conflict in a.py</harness>"
    ) in prov.user_texts[0]
    assert entry.cli_main(["sessions", "merge", "merge-MERGEIN"]) == 0
    assert _git(repo, "show", "main:a.py") == "x = 23"
    assert _changed(repo, main_tip, "main") == ["a.py"]


@pytest.mark.parametrize(
    ("feature", "dirty_tree", "where"),
    [
        ("", "stash", []),
        ("", "stash", ["--worktree"]),
        ("unrelated", "stash", []),
        ("extra.txt", "include", []),
        ("a.py", "include", []),
    ],
    ids=["no-branch", "no-branch-worktree", "unrelated", "untracked-in-the-way", "edited"],
)
def test_a_refused_merge_leaves_a_merged_run_as_it_was(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    feature: str,
    dirty_tree: str,
    where: list[str],
) -> None:
    """A refused `resume --merge` moved the run's refs, base and merge record to HEAD first.

    `sessions diff` then showed no changes. A branch git cannot merge into any tree also left the
    operator's edit in a stash.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # the worktree's home
    repo = _setup(tmp_path, monkeypatch)
    config = tmp_path / "cfg" / "agent6" / "config.toml"
    config.write_text(_CONFIG.replace('"include"', f'"{dirty_tree}"'), encoding="utf-8")
    run = ["run", *where, "--session-id", "merge-REFUSE", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    assert entry.cli_main(["sessions", "merge", "merge-REFUSE"]) == 0
    _commit_on_main(repo, "r.md")
    if feature == "unrelated":
        _git(repo, "branch", "feature", _git(repo, "commit-tree", "HEAD^{tree}", "-m", "root"))
    elif feature:
        _git(repo, "switch", "-q", "-c", "feature")
        _commit_on_main(repo, feature)
        _git(repo, "switch", "-q", "main")
    checkout = _manifest(repo, "merge-REFUSE").worktree or repo
    (checkout / (feature if feature == "extra.txt" else "a.py")).write_text("mine\n", "utf-8")

    def state() -> tuple[str, str, str, sessions_manifest.SessionManifest]:
        capfd.readouterr()
        assert entry.cli_main(["sessions", "diff", "merge-REFUSE"]) == 0
        diff = capfd.readouterr().out
        refs, status = _git(checkout, "for-each-ref"), _git(checkout, "status", "--short")
        return diff, refs, status, _manifest(repo, "merge-REFUSE")

    before = state()
    assert "z.txt" in before[0]
    assert _play(monkeypatch, ["resume", "merge-REFUSE", "--merge", "feature"], [_finish()]) == 2
    err = capfd.readouterr().err
    assert "ERROR: cannot merge feature into this session's work: " in err
    assert "continuing from HEAD" not in err
    assert state() == before


@pytest.mark.parametrize("backend", ["git", "gitoxide"])
def test_a_merged_run_takes_a_branch_in_where_it_continues(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """The branch merges onto the commit the run continues from, and its refs move there once."""
    if backend == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    repo = _setup(tmp_path, monkeypatch)
    config = tmp_path / "cfg" / "agent6" / "config.toml"
    config.write_text(f'{_CONFIG}backend = "{backend}"\n', encoding="utf-8")
    run = ["run", "--session-id", "merge-TAKEIN", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    assert entry.cli_main(["sessions", "merge", "merge-TAKEIN"]) == 0
    chain = ref_read.chain_ref_for("merge-TAKEIN")
    merged_tip = _git(repo, "rev-parse", chain)
    _commit_on_main(repo, "r.md")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "-c", "feature")
    _commit_on_main(repo, "f.md")
    _git(repo, "switch", "-q", "main")
    capfd.readouterr()

    resume = ["resume", "merge-TAKEIN", "--merge", "feature"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0

    err = capfd.readouterr().err
    assert err.index("continuing from HEAD") < err.index("merged feature into the session's work")
    manifest = _manifest(repo, "merge-TAKEIN")
    base, merge = manifest.base_sha, _git(repo, "rev-parse", f"{chain}~1")
    assert manifest.merged is not None and manifest.merged.tip == base
    assert _git(repo, "rev-parse", f"{base}^1", f"{base}^2").split() == [merged_tip, head]
    parents = _git(repo, "rev-parse", f"{merge}^1", f"{merge}^2").split()
    assert parents == [base, _git(repo, "rev-parse", "feature")]
    assert _git(repo, "rev-parse", "agent6/merge-TAKEIN") == _git(repo, "rev-parse", chain)
    assert _changed(repo, base, chain) == ["f.md", "y.txt"]
    assert (repo / "f.md").is_file()
    assert entry.cli_main(["sessions", "merge", "merge-TAKEIN"]) == 0
    assert _git(repo, "log", "-1", "--format=%B") == "t\n\ndone"


def test_a_resumed_run_merges_cleanly_after_prune_delete_squashed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run resumed after its refs were pruned starts its chain on HEAD and merges cleanly.

    With the chain ref gone the resume parented on the run's original base, so the new chain
    held the merged work a second time and its merge conflicted with the squash on the base.
    """
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-PRUNED", "t"]
    assert _play(monkeypatch, run, [_edit("a.py", "x = 2\n"), _finish()]) == 0
    assert entry.cli_main(["sessions", "merge", "merge-PRUNED"]) == 0
    _commit_on_main(repo, "r.md")
    assert entry.cli_main(["sessions", "prune", "--delete-squashed"]) == 0
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("merge-PRUNED")) is None
    head = _git(repo, "rev-parse", "HEAD")

    resume = ["resume", "merge-PRUNED", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("a.py", "x = 3\n"), _finish()]) == 0
    capsys.readouterr()

    assert _manifest(repo, "merge-PRUNED").base_sha == head
    assert entry.cli_main(["sessions", "merge", "merge-PRUNED"]) == 0
    assert "CONFLICT" not in capsys.readouterr().err
    assert _changed(repo, head, "main") == ["a.py"]
    assert _git(repo, "show", "main:a.py") == "x = 3"


def test_a_resume_keeps_its_chain_when_the_checkout_lacks_the_merge_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Merged into a branch that is not checked out, the run continues on its own chain."""
    repo = _setup(tmp_path, monkeypatch)
    _git(repo, "branch", "other")
    run = ["run", "--session-id", "merge-OTHER1", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    base = _manifest(repo, "merge-OTHER1").base_sha
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("merge-OTHER1"))
    assert entry.cli_main(["sessions", "merge", "merge-OTHER1", "--into", "other"]) == 0

    resume = ["resume", "merge-OTHER1", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0

    assert _manifest(repo, "merge-OTHER1").base_sha == base
    chain = ref_read.chain_ref_for("merge-OTHER1")
    assert _git(repo, "rev-parse", f"{chain}~1") == tip
    assert entry.cli_main(["sessions", "merge", "merge-OTHER1"]) == 0
    assert _git(repo, "log", "-1", "--format=%B") == "t\n\ncontinued: more\n\ndone"


def _commit_on_the_run_branch(repo: pathlib.Path, session_id: str) -> str:
    """Add a commit to `agent6/<id>` the way an operator in another worktree would."""
    branch = f"refs/heads/{ref_read.run_branch_for(session_id)}"
    tree = _git(repo, "rev-parse", f"{branch}^{{tree}}")
    sha = _git(repo, "commit-tree", tree, "-p", branch, "-m", "operator note")
    _git(repo, "update-ref", branch, sha)
    return sha


def test_resume_refuses_when_the_run_branch_holds_a_commit_the_chain_lacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A commit made on `agent6/<id>` refuses the resume, which would leave it behind.

    The resume read only the chain ref, so it committed past the operator's commit and the
    run's merge then omitted it, with no word at either step.
    """
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-BRANCH", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    chain = ref_read.chain_ref_for("merge-BRANCH")
    tip = ref_read.chain_tip(repo, chain)
    theirs = _commit_on_the_run_branch(repo, "merge-BRANCH")
    capsys.readouterr()

    resume = ["resume", "merge-BRANCH", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 2

    err = capsys.readouterr().err
    assert "agent6/merge-BRANCH" in err and theirs[:12] in err
    assert "agent6 sessions merge merge-BRANCH" in err and "--force" in err
    assert ref_read.chain_tip(repo, chain) == tip
    assert ref_read.branch_tip_sha(repo, "agent6/merge-BRANCH") == theirs

    forced = [*resume, "--force"]
    assert _play(monkeypatch, forced, [_edit("y.txt", "1\n"), _finish()]) == 0
    assert "agent6/merge-BRANCH stays at" in capsys.readouterr().err
    assert ref_read.branch_tip_sha(repo, "agent6/merge-BRANCH") == theirs
    assert _git(repo, "rev-parse", f"{chain}~1") == tip


def test_a_resume_after_merging_an_operator_commit_on_the_run_branch_continues_from_head(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal's first way out works: merge the branch with the commit, then resume."""
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-BOTH01", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    _commit_on_the_run_branch(repo, "merge-BOTH01")
    assert entry.cli_main(["sessions", "merge", "merge-BOTH01"]) == 0
    head = _git(repo, "rev-parse", "HEAD")

    resume = ["resume", "merge-BOTH01", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0

    chain = ref_read.chain_ref_for("merge-BOTH01")
    assert _changed(repo, _manifest(repo, "merge-BOTH01").base_sha, chain) == ["y.txt"]
    assert ref_read.branch_tip_sha(repo, "agent6/merge-BOTH01") == ref_read.chain_tip(repo, chain)
    assert entry.cli_main(["sessions", "merge", "merge-BOTH01"]) == 0
    assert _changed(repo, head, "main") == ["y.txt"]


def test_a_fork_from_a_turn_before_the_source_merged_starts_at_that_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork cut before its source's base moved does not inherit the moved base.

    The source's base is the commit it continued from after the merge; a fork of an earlier turn
    does not descend from it, so its diff against that base would read backwards.
    """
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-FORK01", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    start = _manifest(repo, "merge-FORK01").base_sha
    assert entry.cli_main(["sessions", "merge", "merge-FORK01"]) == 0
    _commit_on_main(repo, "r.md")
    resume = ["resume", "merge-FORK01", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0
    assert _manifest(repo, "merge-FORK01").base_sha != start

    fork = ["fork", "merge-FORK01", "--at-turn", "1", "--no-run", "--session-id", "merge-FORK02"]
    assert entry.cli_main(fork) == 0

    child = _manifest(repo, "merge-FORK02")
    assert child.base_sha == child.forked_from_sha == start


def test_a_resumed_fork_of_a_squash_merged_run_shows_only_its_own_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """After the source merges, the fork's diff and merge include only the fork's own work.

    The fork kept its source's base, so `sessions diff` showed the source's merged file
    while the merge included only the fork's work.
    """
    repo = _setup(tmp_path, monkeypatch)
    run = ["run", "--session-id", "merge-SRC001", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    fork = ["fork", "merge-SRC001", "--no-run", "--session-id", "merge-SRC002"]
    assert entry.cli_main(fork) == 0
    assert entry.cli_main(["sessions", "merge", "merge-SRC001"]) == 0
    merged_tip = _git(repo, "rev-parse", "main")

    resume = ["resume", "merge-SRC002", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0
    capfd.readouterr()

    assert entry.cli_main(["sessions", "diff", "merge-SRC002", "--stat"]) == 0
    shown = capfd.readouterr().out
    assert "y.txt" in shown and "z.txt" not in shown
    assert entry.cli_main(["sessions", "merge", "merge-SRC002"]) == 0
    assert _changed(repo, merged_tip, "main") == ["y.txt"]


def test_a_run_merged_into_another_branch_continues_there_once_it_is_checked_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base branch follows the merge only onto the target branch.

    A checkout on any other branch that holds that commit keeps the recorded base
    branch, so the run's next merge does not target a branch nothing was merged into.
    """
    repo = _setup(tmp_path, monkeypatch)
    _git(repo, "branch", "other")
    run = ["run", "--session-id", "merge-INTO01", "t"]
    assert _play(monkeypatch, run, [_edit("z.txt", "1\n"), _finish()]) == 0
    assert entry.cli_main(["sessions", "merge", "merge-INTO01", "--into", "other"]) == 0
    (repo / "z.txt").unlink()
    _git(repo, "switch", "-q", "other")

    resume = ["resume", "merge-INTO01", "--steer", "more"]
    assert _play(monkeypatch, resume, [_edit("y.txt", "1\n"), _finish()]) == 0

    manifest = _manifest(repo, "merge-INTO01")
    assert manifest.base_branch == "other"
    assert _changed(repo, manifest.base_sha, ref_read.chain_ref_for("merge-INTO01")) == ["y.txt"]

    assert entry.cli_main(["sessions", "merge", "merge-INTO01"]) == 0
    _git(repo, "switch", "-q", "-c", "side")
    assert _play(monkeypatch, resume, [_edit("x.txt", "1\n"), _finish()]) == 0
    manifest = _manifest(repo, "merge-INTO01")
    assert manifest.base_branch == "other"
    assert _changed(repo, manifest.base_sha, ref_read.chain_ref_for("merge-INTO01")) == ["x.txt"]
