# SPDX-License-Identifier: Apache-2.0
"""`ui.spawn.spawn_new_work`, the one start every hub makes for a new run, plan or ask.

Its argv, its `/parallel` dispatch and its refusals.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from agent6 import paths
from agent6.config import layer, write
from agent6.models import validate
from agent6.sessions import lock
from agent6.ui import spawn


def _capture_locate(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    captured: list[list[str]] = []

    def _fake_locate(
        argv: list[str], cwd: pathlib.Path, **_k: object
    ) -> tuple[pathlib.Path | None, str]:
        captured.append(list(argv))
        return None, "not started"

    monkeypatch.setattr(spawn, "spawn_and_locate", _fake_locate)
    return captured


def test_argv_ends_options_before_task_and_carries_the_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task that looks like a flag rides behind `--`; the config-default preset adds no flag."""
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "run", "--allow-root pwn", preset="no_review")
    assert captured[-1][1:] == ["run", "--preset", "no_review", "--", "--allow-root pwn"]
    spawn.spawn_new_work(tmp_path, "plan", "do it")
    assert captured[-1][1:] == ["plan", "--", "do it"]


def test_config_path_stamps_the_argv_head(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "ask", "why?", config_paths=(tmp_path / "c.toml",))
    assert captured[-1][1:] == ["--config", str(tmp_path / "c.toml"), "ask", "--", "why?"]


def test_unknown_mode_and_empty_task_are_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_locate(monkeypatch)
    assert spawn.spawn_new_work(tmp_path, "machine", "x") == (None, "unknown mode 'machine'")
    assert spawn.spawn_new_work(tmp_path, "run", "  ") == (None, "empty task")
    assert captured == []


def test_the_run_options_ride_as_their_flags_and_a_seeded_run_needs_no_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--worktree`, `--from` and `--max-usd` follow the preset and model; a plan is the task."""
    captured = _capture_locate(monkeypatch)
    options = spawn.RunOptions(worktree=True, seed_from="plan-one-AAAAAA", max_usd=2.5)
    spawn.spawn_new_work(tmp_path, "run", "", preset="fast", options=options)
    assert captured[-1][1:] == [
        "run",
        "--preset",
        "fast",
        "--worktree",
        "--from",
        "plan-one-AAAAAA",
        "--max-usd",
        "2.5",
    ]
    spawn.spawn_new_work(tmp_path, "run", "and this", options=spawn.RunOptions(seed_from="p"))
    assert captured[-1][1:] == ["run", "--from", "p", "--", "and this"]
    spawn.spawn_new_work(tmp_path, "ask", "why?", options=spawn.RunOptions(max_usd=1))
    assert captured[-1][1:] == ["ask", "--max-usd", "1", "--", "why?"]


def test_run_only_options_are_refused_for_other_modes_and_groups(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_locate(monkeypatch)
    worktree = spawn.RunOptions(worktree=True)
    assert spawn.spawn_new_work(tmp_path, "plan", "x", options=worktree) == (
        None,
        "a worktree and a seed session are run options; this is plan",
    )
    assert spawn.spawn_new_work(tmp_path, "run", "/parallel 2 -- x", options=worktree) == (
        None,
        "/parallel children clone the checkout; drop the worktree, the seed session and the images",
    )
    assert spawn.spawn_new_work(tmp_path, "ask", "", options=spawn.RunOptions(max_usd=1)) == (
        None,
        "empty task",
    )
    assert captured == []


def test_detached_env_streams_and_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child streams to logs.jsonl and its prompts wait for a front-end; PATH is inherited."""
    captured_env: dict[str, str] = {}

    class _FakeProc:
        pid = 424242
        returncode = 0

        def poll(self) -> int:
            return 0

    def _fake_popen(argv: list[str], **kw: object) -> _FakeProc:
        env = kw.get("env")
        if isinstance(env, dict):
            captured_env.update(env)
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    spawn.spawn_new_work(tmp_path, "ask", "why?")
    assert captured_env["AGENT6_STREAM_TO_LOG"] == "1"
    assert captured_env["AGENT6_DETACHED_AWAY"] == "wait"
    assert "PATH" in captured_env


# --- the `/parallel` new-work directive: dispatch children ------------------------


def test_parallel_child_count(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "run", "/parallel 2 -- add a greeting")
    assert captured[-1][1:] == ["run", "--parallel=2", "--", "add a greeting"]


def _configure_worker() -> None:
    """Configure the provider used by the child selectors."""
    from agent6 import paths

    cfg_home = paths.global_config_dir()
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "config.toml").write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/base"\n',
        encoding="utf-8",
    )


def test_parallel_model_list_with_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_worker()
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(
        tmp_path, "run", "/parallel o/gpt-5,o/opus -- refactor", preset="no_review"
    )
    assert captured[-1][1:] == [
        "run", "--preset", "no_review", "--parallel=o/gpt-5,o/opus", "--", "refactor",
    ]  # fmt: skip


def test_malformed_parallel_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_locate(monkeypatch)
    session_dir, err = spawn.spawn_new_work(tmp_path, "run", "/parallel")
    assert session_dir is None
    assert "/parallel" in err  # the directive error surfaces, no spawn happens
    assert captured == []


class _Eff:
    def __init__(self, cfg: object) -> None:
        self.config = cfg


def _provider_cfg() -> object:
    from agent6.config import model as config_model

    return config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"worker": {"model": "o/moonshotai/kimi-k2.6"}},
        }
    )


def test_parallel_refuses_unknown_model_before_spawn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cache exists to validate against -> a typo'd model is the composer's normal
    # error path, nothing spawned.
    cache = tmp_path / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "o.json").write_text(
        json.dumps({"models": ["moonshotai/kimi-k2.6"]}), encoding="utf-8"
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # The miss re-checks the live listing before refusing; stub it with the
    # same ids so the refusal rests on "fresh" evidence (no real network).
    from agent6.models import validate as models_validate

    def _listing(*_a: object) -> list[str] | None:
        return ["moonshotai/kimi-k2.6"]

    monkeypatch.setattr(models_validate, "_fresh_listing", _listing)

    def _eff(_cwd: object, _cp: object = None, *, preset: str = "") -> _Eff:
        del preset
        return _Eff(_provider_cfg())

    monkeypatch.setattr(layer, "load_effective", _eff)
    captured = _capture_locate(monkeypatch)
    session_dir, err = spawn.spawn_new_work(
        tmp_path, "run", "/parallel o/moonshotai/kimi-k2.7 -- fix it"
    )
    assert session_dir is None
    assert "unknown model 'o/moonshotai/kimi-k2.7'" in err
    assert "closest: o/moonshotai/kimi-k2.6" in err
    assert captured == []  # nothing spawned


def test_parallel_validation_uses_the_picked_model_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hub model pick changes the worker provider before a `/parallel` segment is checked."""
    from agent6.config import model as config_model
    from agent6.models import validate as models_validate

    cache = tmp_path / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "o.json").write_text(json.dumps({"models": ["o-model"]}), encoding="utf-8")
    (cache / "q.json").write_text(json.dumps({"models": ["q-child"]}), encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "o": {"backend": "openai", "base_url": "https://o/v1"},
                "q": {"backend": "openai", "base_url": "https://q/v1"},
            },
            "models": {"default": {"model": "o/o-model"}},
        }
    )

    def _eff(_cwd: object, _cp: object = None, *, preset: str = "") -> _Eff:
        del preset
        return _Eff(cfg)

    def _listing(*_a: object) -> list[str]:
        return ["o-model"]

    monkeypatch.setattr(layer, "load_effective", _eff)
    monkeypatch.setattr(models_validate, "_fresh_listing", _listing)
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(
        tmp_path, "run", "/parallel q/q-child,q/q-child -- fix it", model="q/q-default"
    )
    assert captured[-1][1:] == [
        "run",
        "--model=q/q-default",
        "--parallel=q/q-child,q/q-child",
        "--",
        "fix it",
    ]


def test_parallel_unknown_model_no_cache_proceeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No cache to validate against -> never block; the detached child's own
    # preflight warns. The spawn happens.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))

    def _eff(_cwd: object, _cp: object = None, *, preset: str = "") -> _Eff:
        del preset
        return _Eff(_provider_cfg())

    monkeypatch.setattr(layer, "load_effective", _eff)
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "run", "/parallel o/made-up/model -- fix it")
    assert captured[-1][1:] == ["run", "--parallel=o/made-up/model", "--", "fix it"]


def test_parallel_only_for_run_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # plan/ask cannot dispatch children: the text is a literal task (rides behind `--`).
    captured = _capture_locate(monkeypatch)
    for task in ("/parallel 2 -- add a greeting", "/parallel 2 add a greeting"):
        spawn.spawn_new_work(tmp_path, "plan", task)
        assert captured[-1][1:] == ["plan", "--", task]


def test_parallel_omitted_spec_is_one_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No spec -> one isolated child: --parallel 1 (a clone child, not an in-place run).
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "run", "/parallel refactor the parser")
    assert captured[-1][1:] == ["run", "--parallel=1", "--", "refactor the parser"]


def test_parallel_multi_segment_spawns_one_group_per_segment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_worker()
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(
        tmp_path, "run", "/parallel 2 -- task A /parallel o/gpt-5,o/opus -- task B"
    )
    assert [c[1:] for c in captured] == [
        ["run", "--parallel=2", "--", "task A"],
        ["run", "--parallel=o/gpt-5,o/opus", "--", "task B"],
    ]


def test_parallel_partial_spawn_failure_surfaces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One child failing to spawn fails the whole message: open the run or show the error."""

    def fake_spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str,
        model: str,
        effort: str,
        spec: str,
        options: object = None,
        config_paths: object = (),
    ) -> tuple[pathlib.Path | None, str]:
        if "task B" in task:
            return None, "boom"
        return tmp_path / "run-A", ""

    monkeypatch.setattr(spawn, "_spawn_run", fake_spawn)

    def no_refusal(
        cwd: pathlib.Path,
        segments: object,
        config_paths: object = (),
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
    ) -> None:
        del cwd, segments, config_paths, preset, model

    monkeypatch.setattr(validate, "directive_model_refusal", no_refusal)
    session_dir, err = spawn.spawn_new_work(
        tmp_path, "run", "/parallel 2 -- task A /parallel 3 -- task B"
    )
    assert session_dir is None
    assert "boom" in err and "task B" in err
    # The child that started is named, so a resend of the message does not
    # launch it a second time.
    assert err.index("child 1 (task A): running as run-A") < err.index("child 2")  # child order


@pytest.mark.parametrize(
    ("task", "why"),
    [
        ("/parallel 2 -- good task /parallel", "/parallel needs a task"),
        ("/parallel 2 fix it", 'starts 2 children on "fix it"'),
        ("/parallel 2 -- good task /parallel 3 test it", 'starts 3 children on "test it"'),
    ],
)
def test_a_malformed_segment_spawns_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, task: str, why: str
) -> None:
    """All or nothing: one malformed segment refuses the whole message."""
    captured = _capture_locate(monkeypatch)
    session_dir, err = spawn.spawn_new_work(tmp_path, "run", task)
    assert session_dir is None and why in err
    assert captured == []


def test_a_busy_checkout_is_refused_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run into a checkout another run is driving is refused at once; plan and ask spawn."""
    captured = _capture_locate(monkeypatch)

    def _held(_state: pathlib.Path, _checkout: pathlib.Path) -> bool:
        return True

    def _holder(_state: pathlib.Path, _checkout: pathlib.Path) -> str:
        return "busy-run"

    monkeypatch.setattr(lock, "repo_writer_held", _held)
    monkeypatch.setattr(lock, "repo_writer_holder", _holder)
    session_dir, err = spawn.spawn_new_work(tmp_path, "run", "do it")
    assert session_dir is None and "busy-run" in err and "worktree" in err
    assert captured == []
    spawn.spawn_new_work(tmp_path, "ask", "why?")
    assert captured[-1][1:] == ["ask", "--", "why?"]
    # A worktree run has a checkout of its own, so the busy one is no refusal.
    spawn.spawn_new_work(tmp_path, "run", "do it", options=spawn.RunOptions(worktree=True))
    assert captured[-1][1:] == ["run", "--worktree", "--", "do it"]


def test_detached_resume_refuses_a_malformed_steer_before_spawning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare `/pin` on a finished run is refused here, with the child's message.

    The continue rides a detached `resume --steer` whose stdio nobody reads.
    """

    def _must_not_spawn(*_a: object, **_k: object) -> object:
        pytest.fail("nothing may be spawned for a malformed steer")

    monkeypatch.setattr(subprocess, "Popen", _must_not_spawn)
    err = spawn.spawn_detached_resume(tmp_path, "runny-one-AAAAAA", steer="/pin")
    assert "pin needs an instruction" in err
    assert "needs a task" in spawn.spawn_detached_resume(
        tmp_path, "runny-one-AAAAAA", steer="/parallel 3 --"
    )
    assert 'starts 3 children on "fix it"' in spawn.spawn_detached_resume(
        tmp_path, "runny-one-AAAAAA", steer="/parallel 3 fix it"
    )


def test_a_timeout_says_what_it_knows(tmp_path: pathlib.Path) -> None:
    """A child still starting after the wait is not known to have failed.

    A slow resume preflight read as "has not started" while the run went on.
    """
    err = spawn.spawn_and_confirm(
        ["sleep", "3"], tmp_path, started=lambda pid: False, timeout_s=0.5
    )
    assert "has not reported starting within 0s (`agent6 ps` shows whether it is running)" in err


def test_argv_carries_the_model_route(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picker's route rides as `--model` after the preset, on every /parallel child too."""
    _connected(tmp_path, monkeypatch)
    captured = _capture_locate(monkeypatch)
    spawn.spawn_new_work(tmp_path, "plan", "t", preset="no_review", model="o/m")
    assert captured[-1][1:] == ["plan", "--preset", "no_review", "--model=o/m", "--", "t"]
    spawn.spawn_new_work(tmp_path, "run", "/parallel 2 -- t", model="o/m")
    assert captured[-1][1:] == ["run", "--model=o/m", "--parallel=2", "--", "t"]
    spawn.spawn_new_work(tmp_path, "run", "/parallel 2 -- t", model="small", effort="high")
    flags = ["--model=small", "--effort=high", "--parallel=2"]
    assert captured[-1][1:] == ["run", *flags, "--", "t"]


@pytest.mark.parametrize("mode", ["run", "plan", "ask"])
@pytest.mark.parametrize("task", ["/task fix the parser", "/undo", "/pin keep it short"])
def test_a_composer_command_as_the_task_is_refused_before_any_spawn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str, task: str
) -> None:
    """`/task`, `/undo` or `/pin` typed in the new-work box is named before a run starts.

    The child's own refusal would land on a detached process nobody reads.
    """
    captured = _capture_locate(monkeypatch)

    session_dir, err = spawn.spawn_new_work(tmp_path, mode, task)

    assert session_dir is None
    assert err == f"{task.split(maxsplit=1)[0]} is a composer command, not an instruction"
    assert captured == []


def _connected(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    target = paths.global_config_path()
    target.parent.mkdir(parents=True)
    target.write_text('[providers.o]\nbackend = "openai"\nbase_url = "https://o/v1"\n# keep this\n')
    return target


def test_first_pick_is_global_before_the_child_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picked worker left the default unset and the child refused to start."""
    target = _connected(tmp_path, monkeypatch)
    original = target.read_text()
    seen: list[str] = []

    def start(argv: list[str], cwd: pathlib.Path, **_kwargs: object) -> tuple[pathlib.Path, str]:
        default = layer.load_effective(cwd).config.models.default
        assert default is not None and (default.provider, default.model) == ("o", "m")
        seen.append(argv[-1])
        return tmp_path / "started", ""

    monkeypatch.setattr(spawn, "spawn_and_locate", start)
    for model, notice in (
        ("o/m", f"Set [models.default] = o/m in {target}."),
        ("o/other", ""),
        ("", ""),
    ):
        assert spawn.spawn_new_work(tmp_path, "run", "work", model=model) == (
            tmp_path / "started",
            notice,
        )
        assert target.read_text() == original + '\n[models.default]\nmodel = "o/m"\n'
        assert not paths.repo_config_path(tmp_path).exists()
    assert seen == ["work"] * 3


def test_blank_pick_skips_the_write_and_a_refusal_stops_the_spawn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never start after a refused save or write the blank picker value."""
    target = _connected(tmp_path, monkeypatch)
    original = target.read_bytes()
    captured = _capture_locate(monkeypatch)

    def refuse(*_args: object) -> str:
        return "refused write"

    monkeypatch.setattr(write, "set_config_leaves", refuse)
    assert spawn.spawn_new_work(tmp_path, "run", "work") == (None, "not started")
    assert spawn.spawn_new_work(tmp_path, "run", "work", model="o/m") == (None, "refused write")
    assert len(captured) == 1
    assert target.read_bytes() == original


def test_a_refused_first_launch_saves_nothing_and_a_failed_one_names_the_save(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused or failed first launch changed the global default with no notice saying so."""
    target = _connected(tmp_path, monkeypatch)
    original = target.read_text()
    captured = _capture_locate(monkeypatch)

    def _held(_state: pathlib.Path, _checkout: pathlib.Path) -> bool:
        return True

    worktree = spawn.RunOptions(worktree=True)
    found, err = spawn.spawn_new_work(
        tmp_path, "run", "/parallel 2 -- t", model="o/m", options=worktree
    )
    assert found is None and err.startswith("/parallel children clone the checkout")
    monkeypatch.setattr(lock, "repo_writer_held", _held)
    found, err = spawn.spawn_new_work(tmp_path, "run", "work", model="o/m")
    assert found is None and "is already driving this checkout" in err
    assert target.read_text() == original and captured == []
    notice = f"Set [models.default] = o/m in {target}."
    found, err = spawn.spawn_new_work(tmp_path, "run", "work", model="o/m", options=worktree)
    assert (found, err) == (None, f"not started\n{notice}")
    target.write_text(original)
    found, err = spawn.spawn_new_work(tmp_path, "run", "/parallel 2 -- t", model="o/m")
    assert (found, err) == (None, f"child 1 (t): not started\n{notice}")
