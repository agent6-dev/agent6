# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A parked start keeps what the first command gave the session.

Each test holds the checkout's writer lock, starts a run that parks, frees the lock and
starts the session with `agent6 resume`, against one scripted provider.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import time
from collections.abc import Generator, Iterator
from typing import Any

import pytest

from agent6 import directive, paths
from agent6.app import role_providers, run, stamps
from agent6.config import layer
from agent6.graph import storage
from agent6.sessions import child_dispatch, layout, lock, manifest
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
    repo: pathlib.Path, calls: list[dict[str, Any]]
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


@pytest.mark.usefixtures("calls")
def test_the_resume_of_a_parked_start_opens_the_terminal_interface(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --tui` on a parked session ran in the plain command line."""
    opened: list[bool] = []

    @contextlib.contextmanager
    def dashboard(
        _session_dir: pathlib.Path, *, enabled: bool, config_paths: tuple[pathlib.Path, ...]
    ) -> Generator[None]:
        del config_paths
        opened.append(enabled)
        yield

    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    monkeypatch.setattr(live, "tui_session", dashboard)
    park(repo, "Inspect it")
    assert entry.main(["resume", "parked-AAAAAA", "--tui"]) == 0
    assert opened == [True]


def test_the_resume_of_a_parked_start_pauses_after_its_first_commit(
    repo: pathlib.Path,
    calls: list[dict[str, Any]],
    replies: list[tuple[str, dict[str, Any]] | str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`resume -i` on a parked session took no input after a commit."""
    edit = {"path": "a.txt", "old_string": "", "new_string": "a\n"}
    replies.insert(0, ("apply_edit", edit))

    def stop(*_a: object) -> str:
        return "/stop"

    def no_follow_up(*, rc: int, **_k: object) -> int:
        return rc

    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)
    monkeypatch.setattr(session_prompt, "end_of_session_prompt", no_follow_up)
    monkeypatch.setattr(repl, "_read_command", stop)
    park(repo, "Inspect it")
    entry.main(["resume", "parked-AAAAAA", "-i"])
    assert "[agent6] turn 1 committed" in capsys.readouterr().err
    assert len(calls) == 1
