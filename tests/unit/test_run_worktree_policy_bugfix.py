# SPDX-License-Identifier: Apache-2.0
"""Regression tests: how `agent6 run` starts on a working tree that is not clean.

Untracked files are the operator's: a run starts on them without a word,
records them as `untracked-at-start`, and never commits them (an earlier
shape refused every such tree as "dirty" and, when told not to ask, swept
them into the first auto-commit). Uncommitted changes to tracked
files ask the operator (stash / include / cancel) over the same channel as
`ask_user`; a run nobody can answer refuses BEFORE any session dir exists,
`dirty_tree = "stash"` stashes without asking, and `"include"` includes
without asking.
"""

from __future__ import annotations

import dataclasses
import itertools
import pathlib
import subprocess

import pytest

from agent6 import paths
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import (
    git_config,
    harness_config,
    layer,
    layer_data,
    model_roles,
    provider_config,
    sandbox_config,
)
from agent6.config import model as config_model
from agent6.models import validate
from agent6.sessions import layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import operator_prompts, schema
from agent6.ui.cli import run
from agent6.vcs.git import merge_ops, ref_read, status_read
from agent6.vcs.git import read as git_read


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _init_repo(repo: pathlib.Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")


def _runnable_cfg(git_cfg: git_config.GitConfig) -> config_model.Config:
    return config_model.Config(
        providers={
            "openrouter": provider_config.OpenAIProviderEntry(
                backend="openai",
                base_url="https://openrouter.ai/api/v1",
            )
        },
        models=model_roles.ModelsConfig(
            default=harness_config.RoleModel(provider="openrouter", model="kimi")
        ),
        git=git_cfg,
        # Answerable, so the worktree policy under test is what decides: the
        # `ask` default has nobody to answer it here and is refused first.
        sandbox=sandbox_config.SandboxConfig(run_commands="allow"),
    )


class _Stop(Exception):  # noqa: N818  # a signal, not an error  # a signal, not an error
    """Raised by a stub to end the run right after the tree policy ran."""


# Whether the tracked files read unmodified at the stop point, per stopped run.
_seen_at_stop: list[bool] = []


def _patch_common(
    monkeypatch: pytest.MonkeyPatch, cfg: config_model.Config, *, stop_after_policy: bool
) -> None:
    def _load_effective(*a: object, **k: object) -> layer_data.EffectiveConfig:
        return layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    def _noop(*a: object, **k: object) -> None:
        return None

    # The fake worker model ("kimi") isn't in the real on-disk model cache, so
    # the lifecycle's route preflight would refuse it before the tree policy
    # under test. Bypass it here (its own validation is covered separately).
    def _model_ok(*a: object, **k: object) -> object:
        from agent6.models import validate

        return validate.ModelValidation(unknown=(), suggestions={}, can_validate=False)

    def _stop(*_a: object, **_k: object) -> object:
        _seen_at_stop.append(status_read.status(pathlib.Path.cwd()).modified_count == 0)
        raise _Stop

    monkeypatch.setattr(layer, "load_effective", _load_effective)
    monkeypatch.setattr(session_setup, "apply_git_ops_policy", _noop)
    monkeypatch.setattr(validate, "validate_configured_model", _model_ok)
    monkeypatch.setattr(git_read, "verify_git_identity", _noop)
    if stop_after_policy:
        # The first step after the tree policy and the untracked snapshot: the
        # execution body's provider session.
        monkeypatch.setattr(session_runtime, "build_session_providers", _stop)


def _answering_frontend(
    monkeypatch: pytest.MonkeyPatch, *answers: str
) -> list[schema.UserQuestion]:
    """Return a front-end that can ask and gives the answers in order, the last one from then on.

    The list the asked questions land in comes with it.
    """
    asked: list[schema.UserQuestion] = []
    replies = itertools.chain(answers, itertools.repeat(answers[-1]))
    real = run.session_frontend

    def _frontend(config_paths: tuple[pathlib.Path, ...] = (), _caps: object = None) -> object:
        fe = real(config_paths)

        def _questioner(_sd: pathlib.Path) -> operator_prompts.Questioner:
            def _ask(
                request: operator_prompts.QuestionRequest, /
            ) -> operator_prompts.QuestionAnswer:
                asked.extend(request.questions)
                return operator_prompts.QuestionAnswer(
                    tuple(next(replies) for _ in request.questions), "stdin"
                )

            return _ask

        return dataclasses.replace(
            fe,
            capabilities=dataclasses.replace(fe.capabilities, can_ask=True),
            build_questioner=_questioner,
        )

    monkeypatch.setattr(run, "session_frontend", _frontend)
    return asked


def _session_dirs(state: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in (state / "sessions" / "runs").glob("*") if p.is_dir())


def test_untracked_files_are_not_dirt_and_are_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "notes.txt").write_text("mine\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    err = capsys.readouterr().err
    assert "REFUSING" not in err and "PARKED" not in err
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "mine\n"
    (session_dir,) = _session_dirs(paths.state_dir(repo))
    assert layout.read_untracked_at_start(session_dir) == {"notes.txt"}
    assert sessions_manifest.read_manifest(session_dir).parked is None


def test_modified_tracked_files_refuse_when_nobody_can_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    # stdin is not a terminal under pytest and no away-mode is set: nobody to ask.
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)

    rc = run._cmd_run((), "do a thing")

    assert rc == 2
    err = capsys.readouterr().err
    assert "REFUSING: 1 tracked file has uncommitted changes:\n- seed.txt" in err
    assert "no terminal and no front-end" in err
    assert '[git].dirty_tree = "stash"' in err and '"include"' in err
    # The operator's edit is untouched and no session dir survives the refusal.
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"
    assert _session_dirs(paths.state_dir(repo)) == []


@pytest.mark.parametrize("answer", ["stash", "stash: set them aside", "STASH"])
def test_answer_stash_stashes_tracked_changes_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    (repo / "notes.txt").write_text("mine\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)
    asked = _answering_frontend(monkeypatch, answer)

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    assert len(asked) == 1
    assert asked[0].options == ("stash", "include", "cancel")
    assert "seed.txt" in asked[0].question
    # Stashed for the run (the tree read clean while it ran, the untracked
    # file left alone), and restored when it ended: "stash" promises both.
    assert _seen_at_stop[-1] is True
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "mine\n"
    assert _git(repo, "stash", "list") == ""
    (session_dir,) = _session_dirs(paths.state_dir(repo))
    assert layout.read_untracked_at_start(session_dir) == {"notes.txt"}


def test_answer_include_starts_with_the_changes_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)
    _answering_frontend(monkeypatch, "include")

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"
    assert _git(repo, "stash", "list") == ""


def test_an_answer_that_names_no_choice_is_asked_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stahs` at the question about uncommitted changes parked the run, as `cancel` does."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)
    asked = _answering_frontend(monkeypatch, "stahs", ":", "stash")

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    assert "seed.txt" in asked[0].question
    again = schema.UserQuestion(question="give one option:", options=("stash", "include", "cancel"))
    assert asked[1:] == [again, again]
    assert _seen_at_stop[-1] is True
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"


@pytest.mark.parametrize(
    "answers", [("cancel",), ("",), ("no idea", ""), ("no idea", "cancel")], ids=str
)
def test_answer_cancel_parks_the_run_with_its_task(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)
    asked = _answering_frontend(monkeypatch, *answers)

    rc = run._cmd_run((), "do a thing")

    assert rc == 2 and len(asked) == len(answers)
    err = capsys.readouterr().err
    assert "PARKED: the working tree has uncommitted changes to tracked files" in err
    (session_dir,) = _session_dirs(paths.state_dir(repo))
    assert f"agent6 resume {session_dir.name}" in err
    parked = sessions_manifest.read_manifest(session_dir).parked
    assert parked is not None
    assert (parked.task, parked.reason) == ("do a thing", "uncommitted changes")
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"


def test_auto_stash_stashes_without_asking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _patch_common(
        monkeypatch, _runnable_cfg(git_config.GitConfig(dirty_tree="stash")), stop_after_policy=True
    )
    asked = _answering_frontend(monkeypatch, "cancel")

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    assert asked == []
    # auto_stash without auto_stash_pop: stashed for the run, left stashed after.
    assert _seen_at_stop[-1] is True
    assert status_read.status(repo).is_clean
    assert "agent6 auto-stash before run" in _git(repo, "stash", "list")


def test_dirty_tree_include_includes_without_asking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    cfg = _runnable_cfg(git_config.GitConfig(dirty_tree="include"))
    _patch_common(monkeypatch, cfg, stop_after_policy=True)
    asked = _answering_frontend(monkeypatch, "cancel")

    with pytest.raises(_Stop):
        run._cmd_run((), "do a thing")

    assert asked == []
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "edited\n"


def test_the_last_runs_unmerged_work_is_named_as_such(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The last run's unmerged work is named as such.

    A run's edits sit uncommitted on the checkout until its branch merges; the next run's dirty-tree
    text names that run and its merge, instead of calling agent6's own work the operator's
    uncommitted changes.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    prior = layout.bucket_dir(state, "runs") / "prior-run-AAAAAA"
    prior.mkdir(parents=True)
    (prior / "logs.jsonl").write_text('{"type": "session.start", "user_task": "t"}\n')
    (repo / "seed.txt").write_text("edited by the prior run\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD").strip()
    assert merge_ops.chain_commit(
        repo, "agent6 turn 1", ref=ref_read.chain_ref_for(prior.name), fallback_parent=head
    )
    _patch_common(monkeypatch, _runnable_cfg(git_config.GitConfig()), stop_after_policy=True)

    assert run._cmd_run((), "do a thing") == 2
    err = capsys.readouterr().err
    assert (
        "(they match the unmerged work of session prior-run-AAAAAA, on agent6/prior-run-AAAAAA):"
        in err
    )
    assert "agent6 sessions merge prior-run-AAAAAA" in err

    # Answered "cancel", the parked message names the merge as well.
    _answering_frontend(monkeypatch, "cancel")
    assert run._cmd_run((), "do a thing") == 2
    parked = capsys.readouterr().err
    assert "PARKED" in parked and "agent6 sessions merge prior-run-AAAAAA" in parked, parked
    assert "(they match the unmerged work of session prior-run-AAAAAA)" in parked, parked

    # A commit added to the base since (another file) does not hide the
    # match: the comparison is per modified file, not whole-tree.
    (repo / "other.txt").write_text("later\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-q", "-m", "later work on main")
    assert run._cmd_run((), "do a thing") == 2
    assert "the unmerged work of session prior-run-AAAAAA" in capsys.readouterr().err

    # A further edit of the operator's own is not the run's work.
    (repo / "seed.txt").write_text("edited by the prior run\nand by me\n", encoding="utf-8")
    assert run._cmd_run((), "do a thing") == 2
    assert "unmerged work" not in capsys.readouterr().err
