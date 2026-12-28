# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session runs as a role: `--model small` brings that role's keys, and the session keeps it.

The tests drive the command line against one scripted provider, under two roles that the
operator added: `small` and `deep`.
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import execution, preflight, reporter, role_providers, stamps
from agent6.app.parallel import children, launch
from agent6.app.session import setup as session_setup
from agent6.config import child_snapshot, layer, validation
from agent6.config import model as config_model
from agent6.harness.parallel import rank
from agent6.models import choices, validate
from agent6.sessions import journal, layout, manifest, process
from agent6.ui import directive_actions, parallel_preview, spawn
from agent6.ui.acp import prompt
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import completers, entry, session_prompt
from agent6.viewmodel import policy
from tests import child_env, launch_env

_SMALL = '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\neffort = "low"\n'
_DEEP = '[models.deep]\nmodel = "anthropic/claude-opus-5-6"\neffort = "high"\nverify = "finish"\n'
_ROLES = "deep, default, helper, planner, reviewer, small, worker"


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return a committed repository, the current directory of the test."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    return repo


@pytest.fixture
def configure(repo: pathlib.Path) -> Iterator[Callable[..., None]]:
    """Return a writer of the global config, its two providers served by one endpoint."""

    def finish(request: dict[str, Any]) -> launch_env.Reply:
        tools = {tool["function"]["name"] for tool in request.get("tools", ())}
        return (
            ("finish_planning", {"summary": "Planned.", "plan_markdown": "1. Do it."})
            if "finish_planning" in tools
            else launch_env.FINISH
            if "finish_session" in tools
            else "Done."
        )

    with launch_env.scripted_provider(reply_for=finish) as (url, calls):

        def write(*models: str, extra: str = "") -> None:
            config = paths.global_config_path()
            config.parent.mkdir(parents=True, exist_ok=True)
            provider = f'backend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            config.write_text(
                f"[providers.anthropic]\n{provider}[providers.chatgpt]\n{provider}"
                '[models.default]\nmodel = "anthropic/claude-base"\n'
                + "".join(models)
                + '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
                f'[git.worktree]\nbase_dir = "{repo.parent / "clones"}"\n'
                "[harness]\nmax_turns = 3\n[harness.parallel]\njudges = []\n"
                '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n' + extra
            )

        write.calls = calls  # type: ignore[attr-defined]
        write(_SMALL, _DEEP)
        yield write


@pytest.fixture
def calls(configure: Callable[..., None]) -> list[dict[str, Any]]:
    """Return the requests the provider received."""
    return configure.calls  # type: ignore[attr-defined]


def record(session_id: str = "s-AAAAAA", mode: str = "run") -> manifest.SessionManifest:
    """Return a session's manifest."""
    return manifest.read_manifest(directory(session_id, mode))


def directory(session_id: str = "s-AAAAAA", mode: str = "run") -> pathlib.Path:
    """Return a session's directory."""
    return layout.SessionLayout(
        paths.state_dir(pathlib.Path.cwd()), session_id, subdir=kinds.session_bucket(mode)
    ).session_dir


def cli(*argv: str) -> int:
    """Run a command as the shell does: a refusal prints its reason and exits 2."""
    return entry.run_guarded(lambda: entry.main(list(argv)))


def start(*argv: str) -> int:
    """Run `agent6 run` as the session `s-AAAAAA`."""
    return cli("run", "--session-id", "s-AAAAAA", *argv, "Inspect it")


def resume(*argv: str, session_id: str = "s-AAAAAA") -> int:
    """Give a session new work."""
    return cli("resume", session_id, "--steer", "Go on", *argv)


def ran(calls: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Return each request's model and effort, and forget them."""
    found = [(call["model"], call.get("reasoning", {}).get("effort")) for call in calls]
    calls.clear()
    return found


@pytest.fixture
def executed(monkeypatch: pytest.MonkeyPatch) -> list[config_model.Config]:
    """Replace each execution with a record of the config it was given."""
    configs: list[config_model.Config] = []

    def execute(cfg: config_model.Config, *_a: object, **_k: object) -> execution.ExecutionEnd:
        configs.append(cfg)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", execute)
    return configs


@pytest.mark.parametrize(
    ("command", "own"), [("run", "worker"), ("ask", "worker"), ("plan", "planner")]
)
def test_a_role_brings_its_ten_keys_to_the_modes_own_role(
    configure: Callable[..., None],
    executed: list[config_model.Config],
    command: str,
    own: kinds.BuiltinRole,
) -> None:
    """`--model` took a provider/model alone, so no session ran as an added role."""
    keys = (
        '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\neffort = "low"\ntemperature = 0.5\n'
        'verify = "turn"\ndecompose = true\ntask_checkoff = false\n'
        "settled_notice_after_turns = 7\nstagnation_notice_after_s = 60.0\n"
        "task_finish_retries = 1\ntask_stuck_notice_after_turns = 9\n"
    )
    configure(keys)
    argv = [command, "--session-id", "s-AAAAAA", "--model", "small", "Inspect it"]
    assert entry.main(argv) == 0
    small = kinds.ModelSettings(
        kinds.ModelRoute("chatgpt", "gpt-6.1-terra"),
        effort="low",
        temperature=0.5,
        verify="turn",
        decompose=True,
        task_checkoff=False,
        settled_notice_after_turns=7,
        stagnation_notice_after_s=60.0,
        task_finish_retries=1,
        task_stuck_notice_after_turns=9,
    )
    (cfg,) = executed
    assert cfg.role_settings(own) == small
    base = kinds.ModelSettings(kinds.ModelRoute("anthropic", "claude-base"))
    others = {"worker", "planner", "reviewer", "helper"} - {own}
    assert {role: cfg.role_settings(role) for role in others} == dict.fromkeys(others, base)
    saved = record(mode=command).models
    assert (saved.driver_role, saved.driver) == (
        "small",
        manifest.ModelBrief(
            provider="chatgpt", model="gpt-6.1-terra", effort="low", effort_source="global"
        ),
    )


def test_the_role_wins_over_a_model_of_the_same_name(
    configure: Callable[..., None], calls: list[dict[str, Any]]
) -> None:
    """A word without a slash is a role; the model of that name is written with its provider."""
    configure('[models.m]\nmodel = "chatgpt/other"\n')
    assert start("--model", "m") == 0
    assert (ran(calls)[0][0], record().driver_role) == ("other", "m")
    assert resume("--model", "chatgpt/m") == 0
    assert (ran(calls)[0][0], record().driver_role) == ("m", "worker")


_NO_TINY = (
    f'"tiny": no such role (roles: {_ROLES}); name a model as provider/model'
    " (configured providers: anthropic, chatgpt)"
)


@pytest.mark.parametrize(
    ("selector", "said"),
    [
        ("tiny", _NO_TINY),
        *(
            (
                f"{effort}:{name}",
                f"'{effort}:{name}': --model takes a role or provider/model;"
                " set the effort with --effort",
            )
            for effort, name in (
                ("auto", "small"),
                ("off", "small"),
                ("low", "small"),
                ("medium", "small"),
                ("high", "small"),
                ("xhigh", "small"),
                ("max", "small"),
                ("high", "chatgpt/gpt-6.1-terra"),
            )
        ),
    ],
)
@pytest.mark.usefixtures("configure")
def test_a_selector_that_names_nothing_refuses_before_a_session_exists(
    capsys: pytest.CaptureFixture[str], selector: str, said: str
) -> None:
    assert start("--model", selector) == 2
    assert said in capsys.readouterr().err.splitlines()[-1]
    assert not directory().exists()


_TERRA = '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\neffort = "low"\n'
_ASTRA = '[models.small]\nmodel = "chatgpt/gpt-6.3-astra"\neffort = "low"\n'


@pytest.mark.parametrize(
    ("small", "argv", "model", "role", "note"),
    [
        (_ASTRA + 'verify = "finish"\n', [], "gpt-6.1-terra", "small", ""),
        (
            _TERRA,
            ["--model", "deep"],
            "claude-opus-5-6",
            "deep",
            "resuming with anthropic/claude-opus-5-6 (deep);"
            " recorded: chatgpt/gpt-6.1-terra (small)",
        ),
        (
            _ASTRA,
            ["--model", "small"],
            "gpt-6.3-astra",
            "small",
            "resuming with chatgpt/gpt-6.3-astra (small); recorded: chatgpt/gpt-6.1-terra (small)",
        ),
        (_TERRA, ["--model", "small"], "gpt-6.1-terra", "small", ""),
        (
            _TERRA,
            ["--model", "chatgpt/gpt-6.3-astra"],
            "gpt-6.3-astra",
            "worker",
            "resuming with chatgpt/gpt-6.3-astra; recorded: chatgpt/gpt-6.1-terra (small)",
        ),
        (
            _TERRA,
            ["--model", "chatgpt/gpt-6.1-terra"],
            "gpt-6.1-terra",
            "worker",
            "resuming with chatgpt/gpt-6.1-terra; recorded: chatgpt/gpt-6.1-terra (small)",
        ),
    ],
    ids=["bare", "other-role", "same-role-new-model", "same-role", "model", "same-model"],
)
def test_a_resume_prints_the_role_and_the_model_it_changed(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    small: str,
    argv: list[str],
    model: str,
    role: str,
    note: str,
) -> None:
    """A bare resume keeps the recorded role and model and says nothing of the config's."""
    assert start("--model", "small") == 0
    assert ran(calls) == [("gpt-6.1-terra", "low")]
    configure(small, _DEEP)
    capsys.readouterr()
    assert resume(*argv) == 0
    notes = [line for line in capsys.readouterr().err.splitlines() if "resuming with" in line]
    assert notes == ([f"[agent6] {note}"] if note else [])
    assert ran(calls)[0][0] == model
    # The session keeps the choice until another --model.
    assert resume() == 0
    assert ran(calls)[0][0] == model
    assert (record().driver_role, record().models.driver_role) == (role, role)


def test_a_bare_resume_reads_the_roles_other_keys_from_the_config_of_the_moment(
    configure: Callable[..., None], executed: list[config_model.Config], repo: pathlib.Path
) -> None:
    assert start("--model", "small") == 0
    configure(_ASTRA + 'verify = "finish"\ntask_finish_retries = 0\n')
    target = session_setup.load_session_config(repo, (), mode="run", model=record().recorded_driver)
    settings = target.config.role_settings("worker")
    assert (settings.route.model, settings.verify, settings.task_finish_retries) == (
        "gpt-6.1-terra",
        "finish",
        0,
    )
    assert len(executed) == 1


_GONE = (
    'the session runs as the role "small", and the config has no such role'
    " (roles: deep, default, helper, planner, reviewer, worker). Pass --model SELECTOR,"
    " or add the role: agent6 model small PROVIDER/MODEL"
)


def test_a_role_that_is_gone_refuses_a_bare_resume_on_every_surface(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The web and the terminal UI spawn the resume and show what it printed."""
    assert start("--model", "small") == 0
    configure(_DEEP)
    calls.clear()
    capsys.readouterr()
    said = f"cannot resume s-AAAAAA: {_GONE}"
    assert resume() == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"REFUSING: {said}"
    assert spawn.spawn_detached_resume(repo, "s-AAAAAA", steer="Go on") == f"REFUSING: {said}"
    assert calls == []
    assert resume("--model", "deep") == 0
    assert (ran(calls), record().driver_role) == ([("claude-opus-5-6", "high")], "deep")


def test_a_record_without_a_role_resumes_as_the_modes_own(
    configure: Callable[..., None], calls: list[dict[str, Any]]
) -> None:
    configure(_SMALL)
    assert entry.main(["plan", "--session-id", "s-AAAAAA", "Inspect it"]) == 0
    path = directory(mode="plan") / manifest.MANIFEST_NAME
    saved = json.loads(path.read_text())
    assert saved["models"].pop("driver_role") == "planner"
    path.write_text(json.dumps(saved))
    assert (record(mode="plan").driver_role, record(mode="plan").picked_role) == ("planner", "")
    calls.clear()
    assert resume() == 0
    assert ran(calls)[0][0] == "claude-base"


def test_a_follow_up_and_a_background_worker_keep_the_recorded_model(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    repo: pathlib.Path,
) -> None:
    """Both handed `--model` on, which would pick the role again and take its new model."""
    assert start("--model", "small") == 0
    configure(_ASTRA)
    calls.clear()
    answers = iter(["Go on", "/exit"])
    assert (
        session_prompt.end_of_session_prompt(
            rc=0, session_id="s-AAAAAA", session_dir=directory(), ask=lambda _: next(answers)
        )
        == 0
    )
    assert (ran(calls), record().driver_role) == ([("gpt-6.1-terra", "low")], "small")

    left_out = journal.SessionStop(execution_id="e", reason="detached", last_turn=1)
    handed: list[list[str]] = []

    def detached(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0, detached=left_out)

    def hand_over(_cwd: object, _sid: str, *, flags: Sequence[str], **_k: object) -> str:
        handed.append(list(flags))
        return ""

    with monkeypatch.context() as patched:
        patched.setattr(execution, "run_execution", detached)
        patched.setattr(spawn, "spawn_detached_resume", hand_over)
        assert resume() == 0
        assert (
            entry.main(["run", "--session-id", "t-AAAAAA", "--model", "small", "Inspect it"]) == 0
        )
    assert handed == [[], []]
    assert record().recorded_driver.route == kinds.ModelRoute("chatgpt", "gpt-6.1-terra")
    calls.clear()
    assert spawn.spawn_detached_resume(repo, "s-AAAAAA", steer="Go on") == ""
    pid = process.read_worker_pid(directory())
    assert pid is not None
    try:
        # The provider ends with the test, and a worker that outlives it retries for good.
        deadline = time.monotonic() + 60
        while process.pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not process.pid_alive(pid)
    finally:
        if process.pid_alive(pid):
            os.killpg(pid, signal.SIGKILL)  # it leads a session of its own
    assert ran(calls) == [("gpt-6.1-terra", "low")]


@pytest.mark.usefixtures("configure")
def test_each_argv_that_agent6_builds_holds_a_selector_in_one_element(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argvs: list[list[str]] = []

    def located(argv: list[str], *_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        argvs.append(argv[1:])
        return repo, ""

    def confirmed(argv: list[str], *_a: object, **_k: object) -> str:
        argvs.append(argv[1:])
        return ""

    monkeypatch.setattr(spawn, "spawn_and_locate", located)
    monkeypatch.setattr(spawn, "spawn_and_confirm", confirmed)
    spawn.spawn_new_work(repo, "run", "Fix it", model="small")
    spawn.spawn_new_work(repo, "run", "/parallel high:small -- Fix it", model="deep")
    layout.SessionLayout(paths.state_dir(repo), "s-AAAAAA").ensure()
    spawn.spawn_detached_resume(repo, "s-AAAAAA", model="small")
    assert argvs == [
        ["run", "--model=small", "--", "Fix it"],
        ["run", "--model=deep", "--parallel=high:small", "--", "Fix it"],
        ["resume", "s-AAAAAA", "--model=small"],
    ]


def test_a_picked_role_is_no_first_model(
    configure: Callable[..., None], repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hub saves the first model it is given as `models.default`; a role's name is none."""
    configure(_SMALL)
    config = paths.global_config_path()
    config.write_text(config.read_text().replace('model = "anthropic/claude-base"\n', "", 1))
    before = config.read_text()

    def located(*_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        return repo, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", located)
    assert spawn.spawn_new_work(repo, "run", "Fix it", model="small") == (repo, "")
    assert config.read_text() == before


def child(number: int, parent: str = "s-AAAAAA") -> str:
    """Return the id of a child in its parent's first group."""
    return f"{parent}-p1-l{number}"


def test_a_child_records_the_role_whose_keys_it_runs(
    calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """A child kept no role, and a fork of it ran the config's worker."""
    assert start("--parallel", "high:small,1,worker,anthropic/claude-other,deep") == 0
    roles = [record(child(n)).models.driver_role for n in range(1, 6)]
    assert roles == ["small", "worker", "worker", "worker", "deep"]
    ran(calls)
    capsys.readouterr()
    assert entry.main(["fork", child(1), "--session-id", "f-AAAAAA", "--steer", "Go on"]) == 0
    assert record("f-AAAAAA").driver_role == "small"
    assert ran(calls)[0][0] == "gpt-6.1-terra"


def test_the_children_of_a_session_that_runs_as_a_role_read_its_driver(
    calls: list[dict[str, Any]],
) -> None:
    """A child by count, the selector `worker` and the other keys of a model are the driver's."""
    assert start("--model", "small", "--parallel", "1,worker,anthropic/claude-other,deep") == 0
    assert record().models.driver_role == "small"
    roles = [record(child(n)).models.driver_role for n in range(1, 5)]
    assert roles == ["small", "small", "small", "deep"]
    assert sorted(ran(calls)) == [
        ("claude-opus-5-6", "high"),
        ("claude-other", "low"),
        ("gpt-6.1-terra", "low"),
        ("gpt-6.1-terra", "low"),
    ]


def test_the_judges_and_reviewers_of_a_session_that_runs_as_a_role_keep_theirs(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    configure(_SMALL, '[models.reviewer]\nmodel = "anthropic/claude-critic"\n')
    data = layer.load_effective(repo, ()).config.model_dump()
    data["harness"]["parallel"]["judges"] = ["1", "worker", "small", "anthropic/claude-judge"]
    plain = config_model.validate_config(data)
    cfg = plain.with_session_driver("worker", kinds.SessionDriver("small"))
    assert cfg.role_settings("worker").route.model == "gpt-6.1-terra"
    judges = rank.configured_judges(cfg, log=print)
    assert judges == rank.configured_judges(plain, log=print)
    assert role_providers.resolve_reviewers(cfg) == role_providers.resolve_reviewers(plain)
    contract = kinds.ConversationContract(system="s", opening="o", max_turns=1)
    tasks = [
        child_records.ChildTask(
            "Rank", judge.selector, settings=judge.settings, role=judge.role, contract=contract
        )
        for judge in judges
    ]
    assert [children.driver_role(cfg, task) for task in tasks] == [
        "reviewer",
        "worker",
        "small",
        "reviewer",
    ]


def test_a_launch_file_names_the_role(tmp_path: pathlib.Path) -> None:
    fields = launch.ChildLaunch.model_fields
    assert fields["driver_role"].is_required()
    with pytest.raises(launch.LaunchError, match="driver_role"):
        path = tmp_path / "private" / "child-1.json"
        launch.write_private(path, "{}")
        launch.read_file(path)


def test_a_child_whose_role_left_the_config_still_loads(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, configure: Callable[..., None]
) -> None:
    """A continued child keeps the role of its manifest, which its parent's config can lack."""
    configure(_DEEP)
    parent = layer.load_effective(repo, ())
    snapshot = repo.parent / "snapshot.toml"
    snapshot.write_text(child_snapshot.build(parent.config, explicit_leaves=parent.explicit_leaves))
    settings = kinds.ModelSettings(kinds.ModelRoute("chatgpt", "gpt-6.1-terra"), effort="low")
    launch_env.mark_child(
        monkeypatch, repo.parent / "launch", settings=settings, config=snapshot, driver_role="small"
    )
    effective = session_setup.load_session_config(repo, (snapshot,), mode="run")
    assert effective.config.role_settings("worker") == settings
    assert effective.config.models.driver_role("worker") == "small"
    assert effective.effort_source == "launch"


def test_the_surfaces_name_the_role_beside_the_model(
    calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert start("--model", "small") == 0
    assert calls
    capsys.readouterr()
    assert policy.model_lines(record())[0] == "small chatgpt/gpt-6.1-terra effort low from global"
    assert entry.main(["sessions", "show", "s-AAAAAA"]) == 0
    assert "model:      chatgpt/gpt-6.1-terra (small)" in capsys.readouterr().out.splitlines()
    assert entry.main(["sessions", "show", "s-AAAAAA", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (shown["role"], shown["model"]) == ("small", "chatgpt/gpt-6.1-terra")
    rows = {row["key"]: row for row in shown["settings"][-1]["settings"]}
    assert (rows["models.worker.model"]["value"], rows["models.worker.model"]["source"]) == (
        "chatgpt/gpt-6.1-terra",
        "flag",
    )
    assert rows["models.worker.effort"]["source"] == "flag"
    assert entry.main(["sessions", "list", "--json"]) == 0
    assert [row["role"] for row in json.loads(capsys.readouterr().out)] == ["small"]

    assert resume() == 0
    capsys.readouterr()
    assert entry.main(["sessions", "show", "s-AAAAAA", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    rows = {row["key"]: row for row in shown["settings"][-1]["settings"]}
    assert rows["models.worker.effort"]["source"] == "execution"
    assert rows["models.small.effort"]["source"] == "global"

    path = directory() / manifest.MANIFEST_NAME
    saved = json.loads(path.read_text())
    saved["models"]["driver"] = None
    path.write_text(json.dumps(saved))
    assert entry.main(["sessions", "show", "s-AAAAAA", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["role"] == ""


def test_the_model_lines_repeat_a_role_that_also_drives() -> None:
    """A table by name lost the reviewer's line, or the helper's, under a driver of that name."""
    models = manifest.ModelsBrief(
        driver=manifest.ModelBrief(provider="p", model="m", effort="low", effort_source="global"),
        driver_role="helper",
        reviewer=manifest.ModelBrief(provider="p", model="r", effort_source="provider default"),
        helper=manifest.ModelBrief(provider="p", model="h", effort_source="provider default"),
    )
    session = manifest.SessionManifest(mode="run", models=models)
    assert [line.split(" effort")[0] for line in policy.model_lines(session)] == [
        "helper p/m",
        "reviewer p/r",
        "helper p/h",
    ]
    session = session.model_copy(
        update={"models": models.model_copy(update={"driver_role": "reviewer"})}
    )
    assert [line.split(" effort")[0] for line in policy.model_lines(session)] == [
        "reviewer p/m",
        "reviewer p/r",
        "helper p/h",
    ]


@pytest.mark.usefixtures("configure")
def test_the_refusals_name_the_key_of_the_role_that_runs(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[str] = []
    refusing = reporter.Reporter(out=said.append, err=said.append)

    def unlisted(cfg: config_model.Config, role: str) -> validate.ModelValidation:
        found = cfg.models.resolve(role)
        assert found is not None
        return validate.ModelValidation((found.model,), {}, can_validate=True)

    monkeypatch.setattr(validate, "validate_configured_model", unlisted)
    cfg = session_setup.load_session_config(repo, (), mode="run", model="small").config
    assert not preflight.route_preflight(cfg, "worker", reporter=refusing)
    assert said == [
        "REFUSING: configured models.small.model 'gpt-6.1-terra' is not in its provider's model"
        " listing (checked live). Set one with: agent6 model small chatgpt/<model>"
    ]
    gone = kinds.SessionDriver("small", kinds.ModelRoute("left", "m"))
    with pytest.raises(validation.ConfigError) as error:
        session_setup.load_session_config(repo, (), mode="run", model=gone)
    assert str(error.value) == (
        "models.small.model = 'left/m' but [providers.left] is not configured."
        " Known providers: anthropic, chatgpt."
    )


def test_a_recorded_model_that_cannot_take_the_roles_temperature_refuses(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    """The check is the one a child's selector gets, and it names the role's key."""
    configure(
        '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\ntemperature = 0.5\n',
        extra='[providers.plan]\nbackend = "chatgpt"\n',
    )
    recorded = kinds.SessionDriver("small", kinds.ModelRoute("plan", "m"))
    with pytest.raises(validation.ConfigError) as error:
        session_setup.load_session_config(repo, (), mode="run", model=recorded)
    assert str(error.value) == (
        'models.small.temperature = 0.5 reaches small on backend "chatgpt", which has no'
        " temperature field; remove it, or set it only on roles whose provider takes it"
    )


@pytest.mark.usefixtures("configure")
def test_an_effort_beside_a_role_keeps_the_judges_worker(repo: pathlib.Path) -> None:
    """An editor's `effort` option sets the effort alone, over the role a session runs as."""
    effective = session_setup.load_session_config(
        repo, (), mode="run", model=kinds.SessionDriver("small"), effort="high"
    )
    worker = effective.config.role_settings("worker")
    assert (worker.route.model, worker.effort) == ("gpt-6.1-terra", "high")
    baseline = effective.config.models.baseline.resolve("worker")
    assert baseline is not None and baseline.model == "claude-base"
    assert effective.effort_source == "flag"


@pytest.mark.usefixtures("configure")
def test_completion_of_the_flag_offers_every_role_then_every_model(repo: pathlib.Path) -> None:
    cfg = layer.load_effective(repo, ()).config
    offered = completers._complete_selectors("")
    assert offered == choices.selector_choices(cfg)
    assert offered[:7] == _ROLES.split(", ")
    assert completers._complete_selectors("sm") == ["small"]
    assert completers._complete_model_routes("sm") == []


@pytest.mark.usefixtures("configure")
def test_a_parallel_line_is_checked_against_the_role_the_run_runs_as(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's pick and the live session's record both reach the check."""
    configs: list[config_model.Config] = []

    def checked(routes: Sequence[object], cfg: config_model.Config) -> validate.ModelValidation:
        configs.append(cfg)
        return validate.ModelValidation((), {}, can_validate=True)

    monkeypatch.setattr(validate, "validate_spec_models", checked)

    def located(*_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        return repo, ""

    with monkeypatch.context() as patched:
        patched.setattr(spawn, "spawn_and_locate", located)
        spawn.spawn_new_work(repo, "run", "/parallel 2 -- Fix it", model="small")
    assert start("--model", "small") == 0
    assert directive_actions.steer_refusal(directory(), "/parallel 2 -- Fix it") is None
    assert [cfg.role_settings("worker").route.model for cfg in configs] == ["gpt-6.1-terra"] * 2


def test_every_check_of_a_parallel_line_reads_the_driver_of_its_session(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    """An editor's check and the composer's preview read the configured worker's temperature."""
    worker = "[models.worker]\ntemperature = 0.5\n"
    configure(_SMALL, worker, extra='[providers.plan]\nbackend = "chatgpt"\n')
    with_worker = parallel_preview.describe("/parallel plan/m -- Fix it", repo)
    assert with_worker is not None and "models.worker.temperature = 0.5" in with_worker.text
    _seed_record(repo, kinds.ModelRoute("chatgpt", "gpt-6.1-terra"))
    conversation = acp_session.Session("acp", repo, session_id="s-AAAAAA")
    line, state = "/parallel plan/m -- Fix it", paths.state_dir(repo)
    assert directive_actions.steer_refusal(directory(), line) is None
    assert prompt.start_refusal(conversation, line, state, ()) is None
    drawn = parallel_preview.describe(line, repo, session_dir=directory())
    assert drawn is not None and drawn.ready


def _seed_record(repo: pathlib.Path, route: kinds.ModelRoute) -> None:
    """Write the record of a run as `small` on a route, with no execution."""
    saved = layout.SessionLayout(paths.state_dir(repo), "s-AAAAAA")
    saved.ensure()
    saved.logs_path.write_text("")
    driver = manifest.ModelBrief(provider=route.provider, model=route.model)
    models = manifest.ModelsBrief(driver=driver, driver_role="small")
    stamps.write_manifest(
        saved.manifest_path,
        manifest.SessionManifest(session_id="s-AAAAAA", mode="run", models=models),
    )


@pytest.mark.usefixtures("configure", "executed")
def test_a_typed_role_of_the_modes_own_keeps_each_keys_layer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--model worker` names the role the run has anyway: no surface shows a role."""
    assert start("--model", "worker") == 0
    assert (record().driver_role, record().picked_role) == ("worker", "")
    capsys.readouterr()
    assert entry.main(["sessions", "show", "s-AAAAAA"]) == 0
    assert "(worker)" not in capsys.readouterr().out


def fork(*argv: str, session_id: str = "f-AAAAAA") -> int:
    """Fork `s-AAAAAA` under the given id."""
    return cli("fork", "s-AAAAAA", "--session-id", session_id, *argv)


_FORKS = (("f-AAAAAA", ("--steer", "Go on")), ("f-BBBBBB", ("--no-run",)))


@pytest.mark.parametrize(
    ("argv", "ran_as", "role"),
    [
        ([], ("claude-base", None), "worker"),
        (["--model", "small"], ("gpt-6.1-terra", "low"), "small"),
    ],
    ids=["no-flag", "role"],
)
def test_a_fork_runs_what_its_source_ran(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    ran_as: tuple[str, str | None],
    role: str,
) -> None:
    """A fork kept its source's model only where a flag had set it."""
    assert start(*argv) == 0
    source = record()
    config = paths.global_config_path()
    changed = config.read_text().replace("claude-base", "claude-new")
    config.write_text(changed.replace("gpt-6.1-terra", "gpt-6.3-astra"))
    for session_id, continues in _FORKS:
        calls.clear()
        capsys.readouterr()
        assert fork(*continues, session_id=session_id) == 0, continues
        assert "resuming with" not in capsys.readouterr().err, continues
        if "--no-run" in continues:
            assert not calls
            assert resume(session_id=session_id) == 0
        assert ran(calls) == [ran_as], continues
        saved = record(session_id)
        assert (saved.driver_role, saved.models.driver) == (role, source.models.driver), continues
        assert record().recorded_driver == source.recorded_driver, continues


def test_a_forks_own_selector_is_recorded_in_the_fork_alone(
    calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """`fork` took no `--model`: another one needed `--no-run` and a resume."""
    assert start("--model", "small") == 0
    source = record().recorded_driver
    assert source.route == kinds.ModelRoute("chatgpt", "gpt-6.1-terra")
    for session_id, continues in _FORKS:
        calls.clear()
        capsys.readouterr()
        assert fork("--model", "deep", *continues, session_id=session_id) == 0, continues
        said = capsys.readouterr().err.splitlines()
        assert [line for line in said if "resuming with" in line] == [
            "[agent6] resuming with anthropic/claude-opus-5-6 (deep);"
            " recorded: chatgpt/gpt-6.1-terra (small)"
        ], continues
        assert (record(session_id).driver_role, record().driver_role) == ("deep", "small"), (
            continues
        )
        if "--no-run" in continues:
            assert not calls
            assert resume(session_id=session_id) == 0
            assert "resuming with" not in capsys.readouterr().err
        assert ran(calls) == [("claude-opus-5-6", "high")], continues
        assert record().recorded_driver == source, continues


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        ([], f"REFUSING: cannot fork s-AAAAAA: {_GONE}"),
        (["--model", "tiny"], _NO_TINY.replace(", small", "")),
    ],
    ids=["gone", "tiny"],
)
@pytest.mark.usefixtures("calls")
def test_a_fork_checks_the_role_before_the_fork_exists(
    configure: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    said: str,
) -> None:
    assert start("--model", "small") == 0
    configure(_DEEP)
    capsys.readouterr()
    assert fork("--steer", "Go on", *argv) == 2
    assert said in capsys.readouterr().err.splitlines()[-1]
    assert not directory("f-AAAAAA").exists()
    assert fork("--no-run", "--model", "deep") == 0
    assert record("f-AAAAAA").driver_role == "deep"


def test_an_undo_keeps_the_role_and_refuses_one_that_is_gone_before_it_commits(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    repo: pathlib.Path,
) -> None:
    """`/undo` committed the tree as it stood before the fork was refused."""
    assert start("--model", "small") == 0
    assert resume() == 0
    configure(_DEEP)
    (repo / "f.txt").write_text("an edit since\n")
    refs = child_env.git(repo, "for-each-ref")
    sessions = sorted(path.name for path in directory().parent.iterdir())
    capsys.readouterr()
    assert cli("resume", "s-AAAAAA", "--steer", "/undo") == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"REFUSING: cannot fork s-AAAAAA: {_GONE}"
    assert child_env.git(repo, "for-each-ref") == refs
    assert sorted(path.name for path in directory().parent.iterdir()) == sessions

    configure(_ASTRA)
    assert cli("resume", "s-AAAAAA", "--steer", "/undo") == 0
    (undone,) = {path.name for path in directory().parent.iterdir()} - set(sessions)
    calls.clear()
    assert resume(session_id=undone) == 0
    assert (ran(calls), record(undone).driver_role) == ([("gpt-6.1-terra", "low")], "small")


@pytest.mark.usefixtures("calls")
def test_no_surface_says_that_a_flag_set_the_model(capsys: pytest.CaptureFixture[str]) -> None:
    """The mark told a fork apart that kept its source's model; every fork keeps it."""
    assert start("--model", "small", "--parallel", "1") == 0
    capsys.readouterr()
    for argv in (["show", "s-AAAAAA"], ["show", "s-AAAAAA", "--json"], ["list", "--json"]):
        assert cli("sessions", *argv) == 0
        out = capsys.readouterr().out
        assert "from --model" not in out and "from_flag" not in out
    assert "driver_from_flag" not in (directory() / manifest.MANIFEST_NAME).read_text()


def undo_in_a_fork(*fork_argv: str) -> str:
    """Fork a `small` session of two messages without a run, `/undo` in the fork, name the new one.

    The fork got no message of its own, so its last message lies in its source.
    """
    assert start("--model", "small") == 0
    assert resume() == 0
    assert fork("--no-run", *fork_argv) == 0
    sessions = {path.name for path in directory().parent.iterdir()}
    assert cli("resume", "f-AAAAAA", "--steer", "/undo") == 0
    (undone,) = {path.name for path in directory().parent.iterdir()} - sessions
    return undone


def test_an_undo_in_a_fork_keeps_the_role_of_the_fork(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The new session took the role of the session that holds the checkpoint: the source's."""
    undone = undo_in_a_fork("--model", "deep")
    assert record(undone).driver_role == "deep"
    calls.clear()
    capsys.readouterr()
    assert resume(session_id=undone) == 0
    assert ran(calls) == [("claude-opus-5-6", "high")]
    # Nothing differs from the session that was undone, so the note stays silent.
    assert "resuming with" not in capsys.readouterr().err
    # A second undo, in the new session, follows the same rule.
    sessions = {path.name for path in directory().parent.iterdir()}
    assert cli("resume", undone, "--steer", "/undo") == 0
    (again,) = {path.name for path in directory().parent.iterdir()} - sessions
    assert record(again).driver_role == "deep"


def test_an_undo_in_a_fork_whose_role_is_gone_names_the_fork(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    repo: pathlib.Path,
) -> None:
    """The refusal names the session that was undone, and nothing is committed or created."""
    assert start("--model", "small") == 0
    assert resume() == 0
    assert fork("--no-run", "--model", "deep") == 0
    configure(_SMALL)
    refs = child_env.git(repo, "for-each-ref")
    sessions = sorted(path.name for path in directory().parent.iterdir())
    capsys.readouterr()
    assert cli("resume", "f-AAAAAA", "--steer", "/undo") == 2
    last = capsys.readouterr().err.splitlines()[-1]
    assert last.startswith('REFUSING: cannot fork f-AAAAAA: the session runs as the role "deep"')
    assert child_env.git(repo, "for-each-ref") == refs
    assert sorted(path.name for path in directory().parent.iterdir()) == sessions


def test_the_help_of_parallel_names_the_sessions_own_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """It named the worker model, and under `--model small` the attempts run as `small`."""
    with pytest.raises(SystemExit) as left:
        entry.main(["run", "--help"])
    assert left.value.code == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "N starts N attempts on this session's own model. A list starts one" in shown
