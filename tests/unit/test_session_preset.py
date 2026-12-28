# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session keeps the preset it started with, at the rank of the layer that named it.

The operator has two presets, `careful` and `quick`. The repository's config sets one value that
`careful` sets too, so each test reads from that value where the preset stands.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app import execution
from agent6.config import child_snapshot, layer, layer_data, layer_presets, validation
from agent6.config import model as config_model
from agent6.models import choices
from agent6.sessions import manifest
from agent6.ui import directive_actions, directive_completion, parallel_preview
from agent6.ui.acp import prompt
from agent6.ui.acp import session as acp_session
from tests import child_env
from tests.unit import test_parked_start as parked
from tests.unit import test_session_role as sessions

repo = sessions.repo
configure = sessions.configure
calls = sessions.calls

_PRESETS = (
    "[presets.careful.harness]\nmax_turns = 7\nverify = { retries = 5 }\n"
    "[presets.quick.harness]\nmax_turns = 5\n"
)
_QUICK = "[presets.quick.harness]\nmax_turns = 5\n"
_KNOWN = "deep_review, no_review, none, quick, review"


def named(layer_name: str, preset: str, configure: Callable[..., None], repo: pathlib.Path) -> None:
    """Write both configs with a preset named in one layer, or in none."""
    selector = f'[agent6]\npreset = "{preset}"\n'
    configure(extra=_PRESETS + (selector if layer_name == "global" else ""))
    path = paths.repo_config_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    own = "[harness.verify]\nretries = 1\n"
    path.write_text((selector if layer_name == "repo" else "") + own)


@pytest.fixture
def next_config(monkeypatch: pytest.MonkeyPatch) -> Callable[..., config_model.Config]:
    """Return a runner of one command that hands back the config its execution got."""

    def run(*argv: str) -> config_model.Config:
        configs: list[config_model.Config] = []

        def execute(cfg: config_model.Config, *_a: object, **_k: object) -> execution.ExecutionEnd:
            configs.append(cfg)
            return execution.ExecutionEnd(0)

        with monkeypatch.context() as patched:
            patched.setattr(execution, "run_execution", execute)
            assert sessions.cli(*argv) == 0
        (cfg,) = configs
        return cfg

    return run


def resumed(session_id: str = "s-AAAAAA", *argv: str) -> tuple[str, ...]:
    """Return the command that gives a session new work."""
    return ("resume", session_id, "--steer", "Go on", *argv)


def facts(cfg: config_model.Config) -> tuple[str, int, int]:
    """Return the applied preset, a value only a preset sets, and one the repository sets too."""
    return cfg.agent6.preset, cfg.harness.max_turns, cfg.harness.verify.retries


_KEPT: list[tuple[kinds.PresetSource, list[str], tuple[str, int, int]]] = [
    # A global preset stays below the repository's config, any other one stands above it.
    ("global", [], ("careful", 7, 1)),
    ("repo", [], ("careful", 7, 5)),
    ("flag", ["--preset", "careful"], ("careful", 7, 5)),
    ("default", [], ("none", 3, 1)),
]


@pytest.mark.parametrize(("source", "argv", "kept"), _KEPT, ids=[row[0] for row in _KEPT])
def test_a_session_keeps_its_preset_and_its_rank(
    calls: list[dict[str, Any]],
    configure: Callable[..., None],
    next_config: Callable[..., config_model.Config],
    repo: pathlib.Path,
    source: kinds.PresetSource,
    argv: list[str],
    kept: tuple[str, int, int],
) -> None:
    """A preset that the config named was read again at each start, `none` included."""
    named(source, "careful", configure, repo)
    assert sessions.start(*argv) == 0
    harness = sessions.record().harness
    assert (harness.preset, harness.preset_source) == (kept[0], source)
    calls.clear()
    for later, fork in (("global", "f-AAAAAA"), ("repo", "f-BBBBBB"), ("default", "f-CCCCCC")):
        named(later, "quick", configure, repo)
        assert facts(next_config(*resumed())) == kept, later
        assert sessions.record().harness.ranked_preset == kinds.RankedPreset(kept[0], source), later

        assert sessions.fork("--no-run", session_id=fork) == 0, later
        assert sessions.record(fork).harness.ranked_preset == harness.ranked_preset, later
        assert facts(next_config(*resumed(fork))) == kept, later
        assert sessions.record().harness.ranked_preset == harness.ranked_preset, later
        assert not calls, later


@pytest.mark.usefixtures("calls")
def test_a_resumes_own_preset_is_kept_from_then_on(
    configure: Callable[..., None],
    next_config: Callable[..., config_model.Config],
    repo: pathlib.Path,
) -> None:
    named("global", "careful", configure, repo)
    assert sessions.start() == 0
    assert facts(next_config(*resumed("s-AAAAAA", "--preset", "quick"))) == ("quick", 5, 1)
    assert facts(next_config(*resumed())) == ("quick", 5, 1)
    assert facts(next_config(*resumed("s-AAAAAA", "--preset", "none"))) == ("none", 3, 1)
    assert facts(next_config(*resumed())) == ("none", 3, 1)
    assert sessions.record().harness.ranked_preset == kinds.RankedPreset("none", "flag")


@pytest.mark.parametrize(("source", "argv", "kept"), _KEPT, ids=[row[0] for row in _KEPT])
@pytest.mark.usefixtures("calls")
def test_a_parked_start_keeps_the_preset_of_its_command(
    configure: Callable[..., None],
    next_config: Callable[..., config_model.Config],
    repo: pathlib.Path,
    source: kinds.PresetSource,
    argv: list[str],
    kept: tuple[str, int, int],
) -> None:
    named(source, "careful", configure, repo)
    parked.park(repo, *argv, "Inspect it")
    named("global", "quick", configure, repo)
    assert facts(next_config("resume", "parked-AAAAAA")) == kept
    ranked = sessions.record("parked-AAAAAA").harness.ranked_preset
    assert ranked == kinds.RankedPreset(kept[0], source)


@pytest.mark.parametrize("source", ["global", "flag"])
@pytest.mark.usefixtures("calls")
def test_a_preset_that_is_gone_refuses_and_creates_nothing(
    configure: Callable[..., None],
    next_config: Callable[..., config_model.Config],
    repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    source: str,
) -> None:
    """A config-named preset that left the config was replaced by what the config named then."""
    named(source, "careful", configure, repo)
    argv = ["--preset", "careful"] if source == "flag" else []
    assert sessions.start(*argv) == 0
    assert sessions.resume() == 0
    configure(extra=_QUICK)
    (repo / "f.txt").write_text("an edit since\n")
    before = (
        child_env.git(repo, "for-each-ref"),
        sorted(path.name for path in sessions.directory().parent.iterdir()),
        (sessions.directory() / manifest.MANIFEST_NAME).read_text(),
    )
    why = (
        's-AAAAAA: the session runs under the preset "careful", and the config has no such preset'
        f" (presets: {_KNOWN})."
    )
    again = f"cannot resume {why} Pass --preset NAME (none for no preset), or add"
    copied = f"cannot fork {why} Add"
    capsys.readouterr()
    for command, said in (
        (resumed(), again),
        (resumed("s-AAAAAA", "--model", "chatgpt/other"), again),
        (("fork", "s-AAAAAA", "--steer", "Go on"), copied),
        (("fork", "s-AAAAAA", "--no-run"), copied),
        (("resume", "s-AAAAAA", "--steer", "/undo"), copied),
    ):
        assert sessions.cli(*command) == 2
        last = capsys.readouterr().err.splitlines()[-1]
        assert last == f"REFUSING: {said} [presets.careful] to the config."
    assert before == (
        child_env.git(repo, "for-each-ref"),
        sorted(path.name for path in sessions.directory().parent.iterdir()),
        (sessions.directory() / manifest.MANIFEST_NAME).read_text(),
    )
    assert next_config(*resumed("s-AAAAAA", "--preset", "none")).agent6.preset == "none"
    # A name typed after the flag keeps its own refusal.
    capsys.readouterr()
    assert sessions.cli(*resumed("s-AAAAAA", "--preset", "tiny")) == 2
    assert f"unknown preset 'tiny'. Known presets: {_KNOWN}." in capsys.readouterr().err


@pytest.mark.usefixtures("calls")
def test_the_preset_is_checked_before_the_role_that_it_defines(
    configure: Callable[..., None], capsys: pytest.CaptureFixture[str]
) -> None:
    small = '[presets.careful.models.small]\nmodel = "chatgpt/gpt-6.1-terra"\n'
    configure(extra=small)
    assert sessions.start("--preset", "careful", "--model", "small") == 0
    configure()
    capsys.readouterr()
    assert sessions.resume() == 2
    assert 'runs under the preset "careful"' in capsys.readouterr().err.splitlines()[-1]
    configure(extra="[presets.careful.harness]\nmax_turns = 7\n")
    assert sessions.resume() == 2
    assert 'runs as the role "small"' in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize(
    ("source", "at"), [("default", 0), ("global", 1), ("repo", 2), ("flag", 2)]
)
def test_a_preset_stands_where_the_layer_that_named_it_would(
    source: kinds.PresetSource, at: int
) -> None:
    """A preset whose layer was gone went to the top, over `--config`."""
    preset = layer_data.Layer("preset", None, {})
    names: tuple[layer_data.LayerName, ...] = ("global", "repo", "flag", "machine", "state")
    layers = [layer_data.Layer(name, None, {}) for name in names]
    placed = layer_presets.insert_preset(layers, preset, source)
    assert [lyr.name for lyr in placed].index("preset") == at
    for gone in ({"global"}, {"repo"}, {"global", "repo"}):
        rest = [lyr for lyr in layers if lyr.name not in gone]
        placed = layer_presets.insert_preset(rest, preset, source)
        below = {"global", "repo"} if at == 2 else {"global"} if at == 1 else set()
        assert {lyr.name for lyr in placed[: placed.index(preset)]} == below - gone


@pytest.mark.usefixtures("calls")
def test_a_child_records_the_rank_of_its_parents_preset(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    """The parent hands its child the preset by name: as a flag's, a fork would rank it higher."""
    named("global", "careful", configure, repo)
    assert sessions.start("--parallel", "1") == 0
    assert sessions.record(sessions.child(1)).harness.ranked_preset == kinds.RankedPreset(
        "careful", "global"
    )


def test_a_child_loads_beside_a_selector_that_its_parents_flag_passed_over(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    """The parent ran under `--preset none` over a selector that is no name; its child did not."""
    configure(extra="[agent6]\npreset = 3\n")
    parent = layer.load_effective(repo, (), preset="none")
    snapshot = repo.parent / "snapshot.toml"
    snapshot.write_text(child_snapshot.build(parent.config, explicit_leaves=parent.explicit_leaves))
    child = child_snapshot.load(repo, snapshot, preset=parent.config.agent6.preset)
    assert child.preset == kinds.RankedPreset("none", "flag")


@pytest.mark.usefixtures("calls")
def test_every_reader_of_the_record_applies_the_preset_at_its_rank(
    configure: Callable[..., None],
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A name handed on as a `--preset` would put a global preset over the repository's config."""
    named("global", "careful", configure, repo)
    assert sessions.start() == 0
    named("global", "quick", configure, repo)
    loaded: list[tuple[object, config_model.Config]] = []
    real = layer.load_effective

    def load(*args: Any, **kwargs: Any) -> layer_data.EffectiveConfig:
        found = real(*args, **kwargs)
        loaded.append((kwargs.get("preset"), found.config))
        return found

    monkeypatch.setattr(layer, "load_effective", load)
    session_dir = sessions.directory()
    assert parallel_preview.describe("/parallel 2 -- Fix it", repo, session_dir=session_dir)
    assert directive_actions.steer_refusal(session_dir, "/parallel 2 -- Fix it") is None
    directive_completion.complete_arguments(
        "models", cwd=repo, config_paths=(), session_dir=session_dir
    )
    conversation = acp_session.Session("acp", repo)
    conversation.session_id = "s-AAAAAA"
    prompt.refusal(conversation, "/nothing", paths.state_dir(repo), ())
    prompt.start_refusal(conversation, "/parallel 2 -- Fix it", paths.state_dir(repo), ())
    ranked = kinds.RankedPreset("careful", "global")
    assert [(preset, facts(cfg)) for preset, cfg in loaded] == [(ranked, ("careful", 7, 1))] * 5
    assert choices.resume_preset_label(repo, (), session_dir) == "careful (as recorded)"

    assert sessions.resume() == 0
    capsys.readouterr()
    assert sessions.cli("sessions", "show", "s-AAAAAA", "--json") == 0
    rows = json.loads(capsys.readouterr().out)["settings"][-1]["settings"]
    row = next(row for row in rows if row["key"] == "agent6.preset")
    assert (row["value"], row["source"], row["file"]) == ("careful", "execution", None)


@pytest.mark.usefixtures("calls")
def test_an_editors_slash_word_names_the_session_whose_preset_is_gone(
    configure: Callable[..., None], repo: pathlib.Path
) -> None:
    named("global", "careful", configure, repo)
    assert sessions.start() == 0
    configure()
    conversation = acp_session.Session("acp", repo)
    conversation.session_id = "s-AAAAAA"
    said = prompt.refusal(conversation, "/nothing", paths.state_dir(repo), ())
    assert said is not None
    assert said.startswith('cannot resume s-AAAAAA: the session runs under the preset "careful"')
    recorded = kinds.RankedPreset("careful", "global")
    with pytest.raises(validation.RecordedChoiceError):
        layer.load_effective(repo, (), preset=recorded)


def test_an_undo_in_a_fork_keeps_the_preset_of_the_fork(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    next_config: Callable[..., config_model.Config],
) -> None:
    """The new session ran under the preset of the session that holds the checkpoint."""
    configure(extra=_PRESETS)
    assert sessions.start() == 0
    assert sessions.resume() == 0
    assert sessions.fork("--no-run") == 0
    assert sessions.cli("resume", "f-AAAAAA", "--preset", "review") == 0
    names = {path.name for path in sessions.directory().parent.iterdir()}
    assert sessions.cli("resume", "f-AAAAAA", "--steer", "/undo") == 0
    (undone,) = {path.name for path in sessions.directory().parent.iterdir()} - names
    kept = sessions.record("f-AAAAAA").harness.ranked_preset
    assert kept.name == "review"
    assert sessions.record(undone).harness.ranked_preset == kept
    assert next_config(*resumed(undone)).agent6.preset == "review"
