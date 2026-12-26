# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A parked start keeps what the first command gave the session.

Each test holds the checkout's writer lock, starts a run that parks, frees the lock and
starts the session with `agent6 resume`, against one scripted provider.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shlex
import time
from collections.abc import Generator, Iterator, Sequence
from typing import Any

import pytest

from agent6 import directive, paths
from agent6.app import execution, role_providers, run, stamps
from agent6.config import layer
from agent6.config import model as config_model
from agent6.graph import storage
from agent6.sessions import child_dispatch, journal, layout, lock, manifest
from agent6.ui import spawn
from agent6.ui.cli import entry, live, repl, session_prompt
from agent6.ui.cli import run as cli_run
from tests import child_env, launch_env
from tests.unit import test_children_cli as children_cli

type Children = list[tuple[str, list[tuple[str, tuple[str, ...]]]]]


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return a committed repository, the current directory of the test."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    return repo


@pytest.fixture
def replies() -> list[tuple[str, dict[str, Any]] | str]:
    """Return the model's replies in order, the last one repeated; a test puts its own first."""
    return [launch_env.FINISH]


@pytest.fixture
def calls(
    repo: pathlib.Path, replies: list[tuple[str, dict[str, Any]] | str]
) -> Iterator[list[dict[str, Any]]]:
    """Serve the configured model and return its requests."""
    with launch_env.scripted_provider(replies) as (url, calls):
        config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            '[models.default]\nmodel = "p/m"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            f'[git.worktree]\nbase_dir = "{repo.parent / "clones"}"\n'
            "[harness]\nmax_turns = 3\n[harness.parallel]\njudges = []\n"
            '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n'
        )
        yield calls


@contextlib.contextmanager
def busy(repo: pathlib.Path) -> Generator[None]:
    """Hold the checkout, as a live run does."""
    fd = lock.acquire_repo_writer(paths.state_dir(repo), repo, "run-LIVE")
    assert fd is not None
    try:
        yield
    finally:
        lock.release_single_writer(fd)


def park(repo: pathlib.Path, *argv: str) -> pathlib.Path:
    """Start `agent6 run` in a busy checkout and return the directory of the parked session."""
    with busy(repo):
        assert entry.main(["run", "--session-id", "parked-AAAAAA", *argv]) == 2
    return session_dir(repo, "parked-AAAAAA")


def session_dir(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    """Return a run's session directory."""
    return layout.SessionLayout(paths.state_dir(repo), session_id).session_dir


def given(
    repo: pathlib.Path, session_id: str, first: dict[str, Any]
) -> tuple[str, list[str], Children]:
    """Return the pins of a session's first request, its standing tasks and its children."""
    directory = session_dir(repo, session_id)
    texts = [children_cli._text(message) for message in first["messages"]]
    nodes = storage.load_graph(layout.layout_of(directory)).values()
    return (
        "\n".join(text for text in texts if text.startswith("PINNED operator instructions")),
        [node.title for node in nodes if node.standing],
        [
            (record.spec, [(child.task, child.pins) for child in record.children])
            for record in child_dispatch.read_records(directory)
        ],
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["--pin", "Keep the API.", "--pin", "Use tabs.", "Inspect it"],
            (
                "PINNED operator instructions (verbatim):\n1. Keep the API.\n2. Use tabs.",
                [],
                [],
            ),
        ),
        (["--standing", "Hunt for defects", "Inspect it"], ("", ["Hunt for defects"], [])),
        (["--parallel", "2", "Inspect it"], ("", [], [("2", [("Inspect it", ())] * 2)])),
        (["/parallel 2 -- Inspect it"], ("", [], [("2", [("Inspect it", ())] * 2)])),
    ],
    ids=["pin", "standing", "parallel", "directive"],
)
def test_a_start_that_parks_gives_the_session_its_command_asked_for(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    argv: list[str],
    expected: tuple[str, list[str], Children],
) -> None:
    """The resume of a parked start began an ordinary session, without the flag."""
    entry.main(["run", "--session-id", "free-AAAAAA", *argv])
    assert given(repo, "free-AAAAAA", calls[0]) == expected

    directory = park(repo, *argv)
    calls.clear()
    entry.main(["resume", "parked-AAAAAA"])
    assert given(repo, "parked-AAAAAA", calls[0]) == expected
    assert stamps.parked_stamp(directory) is None


_GIVEN = ["--pin", "Keep the API.", "--standing", "Hunt for defects", "Inspect it"]
_SAVED = manifest.ParkedStamp(
    task="Inspect it",
    operator_task="Inspect it",
    reason="checkout busy",
    pins=("Keep the API.",),
    standing="Hunt for defects",
)


@pytest.mark.usefixtures("calls")
def test_a_resume_that_parks_again_or_fails_saves_the_same_submission(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second park and the failed first start kept the task alone."""
    directory = park(repo, *_GIVEN)
    assert stamps.parked_stamp(directory) == _SAVED
    with busy(repo):
        assert entry.main(["resume", "parked-AAAAAA"]) == 2
    assert stamps.parked_stamp(directory) == _SAVED

    def _interrupt(*_a: object, **_k: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(role_providers, "build_role_provider", _interrupt)
    assert entry.cli_main(["resume", "parked-AAAAAA"]) == 130
    assert stamps.parked_stamp(directory) == _SAVED


@pytest.mark.parametrize("starts", [True, False], ids=["starts", "fails"])
def test_a_run_that_takes_a_parked_id_over_replaces_the_whole_submission(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    starts: bool,
) -> None:
    """No pin and no goal of the parked command stays, whether the new start runs or fails."""
    taken = ["--pin", "Use tabs.", "Fix it"]
    saved = manifest.ParkedStamp(
        task="Fix it", operator_task="Fix it", reason="checkout busy", pins=("Use tabs.",)
    )
    directory = park(repo, *_GIVEN)
    if starts:
        park(repo, *taken)
        assert stamps.parked_stamp(directory) == saved
        assert entry.main(["run", "--session-id", "parked-AAAAAA", *taken]) == 0
        assert given(repo, "parked-AAAAAA", calls[0]) == (
            "PINNED operator instructions (verbatim):\n1. Use tabs.",
            [],
            [],
        )
        return

    def _interrupt(*_a: object, **_k: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(role_providers, "build_role_provider", _interrupt)
    assert entry.cli_main(["run", "--session-id", "parked-AAAAAA", *taken]) == 130
    assert stamps.parked_stamp(directory) == saved


def test_a_parked_editor_prompt_keeps_each_of_its_parallel_tasks(
    repo: pathlib.Path, calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """An editor sends several tasks in one prompt, whose text still holds the directive."""
    prompt = "/parallel 2 -- Inspect it /parallel Fix it"
    segments = tuple(directive.parse_directive(prompt) or ())
    with busy(repo):
        code = run.run_task(
            layer.load_effective(repo, ()).config,
            prompt,
            opening=segments,
            surface="acp start",
            frontend=cli_run.session_frontend(),
            started_at=time.time(),
            session_id="parked-AAAAAA",
        )
    assert code == 2
    parked = stamps.parked_stamp(session_dir(repo, "parked-AAAAAA"))
    assert parked is not None and parked.task == prompt
    assert [(entry.spec, entry.task) for entry in parked.parallel] == [
        ("2", "Inspect it"),
        ("", "Fix it"),
    ]
    rows, _ = shown(capsys)
    assert rows[1:] == ["parallel:   2 -- Inspect it", "parallel:   1 -- Fix it"]
    entry.main(["resume", "parked-AAAAAA"])
    _, _, children = given(repo, "parked-AAAAAA", calls[0])
    assert children == [("2", [("Inspect it", ())] * 2), ("", [("Fix it", ())])]


@pytest.mark.parametrize("parks", [True, False], ids=["parks", "starts"])
def test_a_pin_and_a_parallel_task_that_are_not_utf_8_are_cleaned(
    repo: pathlib.Path, calls: list[dict[str, Any]], parks: bool
) -> None:
    """An argument byte outside UTF-8 is a lone surrogate, which no manifest can hold."""
    argv = ["--pin", "caf\udce9", "--parallel", "1", "Fix \udce9"]
    if parks:
        park(repo, *argv)
        entry.main(["resume", "parked-AAAAAA"])
    else:
        entry.main(["run", "--session-id", "parked-AAAAAA", *argv])
    _, _, children = given(repo, "parked-AAAAAA", calls[0])
    assert children == [("1", [("Fix \ufffd", ("caf\ufffd",))])]


def shown(capsys: pytest.CaptureFixture[str]) -> tuple[list[str], dict[str, Any]]:
    """Return what `sessions show` prints under `preset:` and its JSON, for the parked session."""
    capsys.readouterr()
    assert entry.main(["sessions", "show", "parked-AAAAAA"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert entry.main(["sessions", "show", "parked-AAAAAA", "--json"]) == 0
    preset = next(i for i, line in enumerate(out) if line.startswith("preset:"))
    return out[preset + 1 :], json.loads(capsys.readouterr().out)


def test_sessions_show_prints_the_pins_and_the_goal_of_a_parked_session(
    repo: pathlib.Path, calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """A parked session showed its task, its model and its preset alone."""
    directory = park(repo, "--pin", "Use tabs.", *_GIVEN)
    rows, facts = shown(capsys)
    assert rows == [
        "Environment: not recorded",
        "pins:       Use tabs.",
        "            Keep the API.",
        "standing:   Hunt for defects",
    ]
    saved = json.loads((directory / "manifest.json").read_text())["parked"]
    assert facts["parked"] == saved and saved["standing"] == "Hunt for defects"
    assert (facts["pins"], facts["parallel"]) == ([], None)

    entry.main(["resume", "parked-AAAAAA"])
    assert calls
    rows, facts = shown(capsys)
    assert "pins:       Use tabs." in rows
    assert not [row for row in rows if row.startswith(("standing:", "parallel:"))]
    assert facts["parked"] is None and facts["pins"] == ["Use tabs.", "Keep the API."]


@pytest.mark.usefixtures("calls")
def test_sessions_show_prints_the_spec_and_the_words_of_a_parked_parallel_start(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The saved task of a `--parallel` start holds the seed of `--from`; the row has the words."""
    assert entry.main(["run", "--session-id", "source-AAAAAA", "Inspect it"]) == 0
    park(repo, "--from", "source-AAAAAA", "--parallel", "2", "Fix it\nand test it")
    rows, facts = shown(capsys)
    assert rows == [
        "Environment: not recorded",
        "parallel:   2 -- Fix it",
        "            and test it",
    ]
    (saved,) = facts["parked"]["parallel"]
    assert saved["spec"] == "2" and saved["task"].endswith("Fix it\nand test it")
    assert "source-AAAAAA" in saved["task"] and facts["parallel"] is None


@pytest.mark.usefixtures("calls")
def test_a_parked_start_keeps_the_session_it_was_seeded_from(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The start kept the text of `--from` and lost the link to the session it came from."""
    assert entry.main(["run", "--session-id", "source-AAAAAA", "Inspect it"]) == 0
    park(repo, "--from", "source-AAAAAA", "Fix it")
    assert entry.main(["resume", "parked-AAAAAA"]) == 0
    capsys.readouterr()
    assert entry.main(["sessions", "show", "parked-AAAAAA"]) == 0
    assert "seeded from: source-AAAAAA" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    ("first", "again", "model"),
    [
        ([], [], "m"),
        (["--model", "p/other"], [], "other"),
        ([], ["--model", "p/other"], "other"),
    ],
    ids=["neither", "start", "resume"],
)
def test_a_parked_start_runs_the_model_of_its_record_or_of_its_resume(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    first: list[str],
    again: list[str],
    model: str,
) -> None:
    """A start sent to the background hands no model on: the record has it."""
    left_out = journal.SessionStop(execution_id="e", reason="detached", turns=1)
    handed: list[list[str]] = []

    def detached(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0, detached=left_out)

    def hand_over(_cwd: object, _sid: str, *, flags: Sequence[str], **_k: object) -> str:
        handed.append(list(flags))
        return ""

    park(repo, *first, "Inspect it")
    with monkeypatch.context() as patched:
        patched.setattr(execution, "run_execution", detached)
        patched.setattr(spawn, "spawn_detached_resume", hand_over)
        assert entry.main(["resume", "parked-AAAAAA", *again]) == 0
    assert handed == [[]]

    assert entry.main(["resume", "parked-AAAAAA", *again]) == 0
    assert [call["model"] for call in calls] == [model]
    capsys.readouterr()
    assert entry.main(["sessions", "show", "parked-AAAAAA"]) == 0
    assert f"model:      p/{model}" in capsys.readouterr().out.splitlines()


@pytest.mark.usefixtures("calls")
def test_a_parked_start_runs_under_the_caps_of_the_command_that_starts_it(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A park keeps the work: the cap of the parked command came back over the config's."""
    ran: list[float] = []

    def execute(cfg: config_model.Config, *_a: object, **_k: object) -> execution.ExecutionEnd:
        ran.append(cfg.budget.max_usd)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", execute)
    park(repo, "--max-usd", "1.5", "Inspect it")
    assert entry.main(["resume", "parked-AAAAAA"]) == 0
    assert entry.main(["resume", "parked-AAAAAA", "--max-usd", "5"]) == 0
    assert ran == [config_model.Config().budget.max_usd, 5.0]


@pytest.fixture
def dashboards(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Give the test a terminal without a screen; return whether each start opened its view."""
    opened: list[bool] = []

    @contextlib.contextmanager
    def dashboard(_session_dir: pathlib.Path, *, enabled: bool, **_k: object) -> Generator[None]:
        opened.append(enabled)
        yield

    def stop(*_a: object) -> str:
        return "/stop"

    def no_follow_up(*, rc: int, **_k: object) -> int:
        return rc

    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    monkeypatch.setattr(live, "tui_session", dashboard)
    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)
    monkeypatch.setattr(session_prompt, "end_of_session_prompt", no_follow_up)
    monkeypatch.setattr(repl, "_read_command", stop)
    return opened


@pytest.mark.usefixtures("calls")
def test_the_resume_of_a_parked_start_opens_the_terminal_interface(
    repo: pathlib.Path, dashboards: list[bool]
) -> None:
    """`resume --tui` on a parked session ran in the plain command line."""
    park(repo, "Inspect it")
    assert entry.main(["resume", "parked-AAAAAA", "--tui"]) == 0
    assert dashboards == [True]


_EDIT = ("apply_edit", {"path": "a.txt", "old_string": "", "new_string": "a\n"})


@pytest.mark.usefixtures("dashboards")
def test_the_resume_of_a_parked_start_pauses_after_its_first_commit(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    replies: list[tuple[str, dict[str, Any]] | str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`resume -i` on a parked session took no input after a commit."""
    replies.insert(0, _EDIT)
    park(repo, "Inspect it")
    entry.main(["resume", "parked-AAAAAA", "-i"])
    assert "[agent6] turn 1 committed" in capsys.readouterr().err
    assert len(calls) == 1


def parked_text(err: str) -> str:
    """Return what a park printed under its first line, before the other ways to run the task."""
    _, found, text = err.partition("Your task is saved as session 'parked-AAAAAA':\n")
    assert found
    return text.partition("or run it now in its own worktree")[0]


@pytest.mark.usefixtures("calls", "dashboards")
@pytest.mark.parametrize(
    ("typed", "again", "named"),
    [
        ("", "", ""),
        ("--disable-sandbox", " --disable-sandbox", "--disable-sandbox"),
        ("--auto-approve", " --auto-approve", "--auto-approve"),
        ("--no-commands", " --no-commands", "--no-commands"),
        ("--config over.toml", " --config over.toml", "--config"),
        (
            "--config over.toml --config 'b c.toml'",
            " --config over.toml --config 'b c.toml'",
            "--config",
        ),
        ("--max-usd 1.5", " --max-usd 1.5", "--max-usd"),
        ("--max-tokens-fallback 900", " --max-tokens-fallback 900", "--max-tokens-fallback"),
        ("--max-plan-points 3", " --max-plan-points 3.0", "--max-plan-points"),
        ("-i", " -i", "-i"),
        ("--tui", " --tui", "--tui"),
        (
            "--tui --config over.toml --max-usd 1.5 --config 'b c.toml' --no-commands"
            " --disable-sandbox",
            " --disable-sandbox --no-commands --config over.toml --config 'b c.toml'"
            " --max-usd 1.5 --tui",
            "--disable-sandbox, --no-commands, --config, --max-usd, --tui",
        ),
    ],
)
def test_a_park_names_each_flag_that_it_does_not_save(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
    again: str,
    named: str,
) -> None:
    """A start with one of these flags parked with the text of a start without flags."""
    for name in ("over.toml", "b c.toml"):
        (repo / name).write_text("")
    # The variable holds for every command of the shell: no flag to give again.
    monkeypatch.setenv("AGENT6_DISABLE_SANDBOX", "1")
    park(repo, *shlex.split(typed), "Inspect it")
    line = f"    agent6 resume parked-AAAAAA{again}    (starts it)\n"
    if named:
        them = "them" if ", " in named else "it"
        line += f"Not saved with the task: {named}. The command above gives {them} again.\n"
    assert parked_text(capsys.readouterr().err) == line
    if named:
        # A resume that parks names its own flags, not the first command's.
        with busy(repo):
            assert entry.main(["resume", "parked-AAAAAA"]) == 2
        text = parked_text(capsys.readouterr().err)
        assert text == "    agent6 resume parked-AAAAAA    (starts it)\n"


@pytest.mark.parametrize("interactive", [True, False], ids=["interactive", "tui"])
def test_the_resume_line_of_a_park_puts_each_flag_in_force(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    replies: list[tuple[str, dict[str, Any]] | str],
    dashboards: list[bool],
    capsys: pytest.CaptureFixture[str],
    interactive: bool,
) -> None:
    """The resume then let the model run commands that the first command had withheld."""
    config = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6" / "config.toml"
    standing = "ask" if interactive else "allow"
    config.write_text(
        config.read_text()
        .replace('isolation = "none"', 'isolation = "full"')
        .replace('run_commands = "deny"', f'run_commands = "{standing}"')
    )
    over = repo.parent / "over all.toml"
    over.write_text("[harness]\nmax_turns = 1\n")
    replies.insert(0, _EDIT)
    flags = ["--auto-approve", "-i"] if interactive else ["--no-commands", "--tui"]
    flags += ["--max-usd", "1.5"]
    directory = park(repo, "--disable-sandbox", "--config", str(over), *flags, "Inspect it")
    line, *_ = parked_text(capsys.readouterr().err).splitlines()
    program, *argv = shlex.split(line.removesuffix("(starts it)"))
    assert program == "agent6"

    entry.main(argv)
    policy = manifest.read_manifest(directory).policy
    assert (policy.isolation, policy.run_commands) == ("none", "allow" if interactive else "deny")
    assert dashboards == [not interactive]
    assert ("[agent6] turn 1 committed" in capsys.readouterr().err) is interactive
    assert len(calls) == 1, "the cap of --config did not end the run"
    rows = (directory / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    settled = next(r for r in map(json.loads, rows) if r["type"] == "execution.settings")
    (cap,) = [item for item in settled["settings"] if item["key"] == "budget.max_usd"]
    assert (float(cap["value"]), cap["source"]) == (1.5, "flag")
