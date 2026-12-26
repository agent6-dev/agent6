# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The rows of the composers' pickers, which both UIs read from `models/choices.py`."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6.models import choices

CONFIG = """\
[providers.anthropic]
backend = "anthropic"
[providers.chatgpt]
backend = "chatgpt"
[models.default]
model = "chatgpt/gpt-6.3-astra"
[models.planner]
model = "anthropic/claude-fable-5"
"""
ROLES = """\
[models.small]
model = "chatgpt/gpt-6.1-terra"
effort = "low"
[models.deep]
model = "anthropic/claude-opus-5-6"
effort = "high"
"""
PRESET = """\
[presets.cheap.models.small]
model = "chatgpt/gpt-6.1-terra-mini"
[presets.cheap.models.tiny]
model = "chatgpt/gpt-6.1-terra-mini"
[presets.cheap.models.worker]
model = "chatgpt/gpt-6.1-terra"
"""
MODELS = [
    "anthropic/claude-fable-5",
    "anthropic/claude-opus-5-6",
    "chatgpt/gpt-6.1-terra",
    "chatgpt/gpt-6.3-astra",
]


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    for name in ("CONFIG", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(tmp_path / name.lower()))
    configure(tmp_path, CONFIG + ROLES + PRESET)
    repo = tmp_path / "repo"
    repo.mkdir()
    return repo


def configure(tmp_path: pathlib.Path, text: str) -> None:
    path = tmp_path / "config" / "agent6" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def record(tmp_path: pathlib.Path, *, mode: str = "run", **fields: object) -> pathlib.Path:
    """Write a session's manifest and return its directory."""
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    body = {"session_id": "session", "mode": mode, **fields}
    (session / "manifest.json").write_text(json.dumps(body), encoding="utf-8")
    return session


def drove(route: str, role: str = "", effort: str | None = None) -> dict[str, object]:
    """Return the `models` record of a session that ran a route, as a role when one is named."""
    provider, _, model = route.partition("/")
    driver = {"provider": provider, "model": model, "effort": effort, "effort_source": "global"}
    return {"driver": driver, "driver_role": role}


def model_rows(
    repo: pathlib.Path, *, mode: str = "run", preset: str = "", session: pathlib.Path | None = None
) -> list[tuple[str, str]]:
    rows = choices.model_rows(repo, (), mode=mode, preset=preset, session_dir=session)
    return [(row.value, row.label) for row in rows]


def same(*values: str) -> list[tuple[str, str]]:
    """Return the rows whose label is their value."""
    return [(value, value) for value in values]


ADDED = [("deep", "deep (anthropic/claude-opus-5-6)"), ("small", "small (chatgpt/gpt-6.1-terra)")]


def test_a_new_session_offers_the_config_default_then_the_added_roles_then_the_models(
    repo: pathlib.Path,
) -> None:
    default = ("", "chatgpt/gpt-6.3-astra (config default)")
    assert model_rows(repo) == [default, *ADDED, *same(*MODELS)]
    planned = ("", "anthropic/claude-fable-5 (config default)")
    assert model_rows(repo, mode="plan") == [planned, *ADDED, *same(*MODELS)]


def test_a_config_without_added_roles_offers_its_models_alone(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    configure(tmp_path, CONFIG)
    default = ("", "chatgpt/gpt-6.3-astra (config default)")
    offered = same("anthropic/claude-fable-5", "chatgpt/gpt-6.3-astra")
    assert model_rows(repo) == [default, *offered]


def test_the_rows_follow_the_picked_preset(repo: pathlib.Path) -> None:
    """A preset adds a role, moves one to another model and moves the default."""
    mini = "chatgpt/gpt-6.1-terra-mini"
    assert model_rows(repo, preset="cheap") == [
        ("", "chatgpt/gpt-6.1-terra (config default)"),
        ("deep", "deep (anthropic/claude-opus-5-6)"),
        ("small", f"small ({mini})"),
        ("tiny", f"tiny ({mini})"),
        *same(*MODELS[:3], mini, MODELS[3]),
    ]


def test_a_config_that_does_not_load_leaves_the_first_row_alone(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    assert model_rows(repo, preset="no-such") == [("", "none (config default)")]
    ran = record(tmp_path, models=drove("chatgpt/gpt-6.1-terra", "small"))
    row = ("", "small (chatgpt/gpt-6.1-terra, as recorded)")
    assert model_rows(repo, preset="no-such", session=ran) == [row]
    gone = {"preset": "no-such", "preset_source": "flag"}
    lost = record(tmp_path, models=drove("chatgpt/gpt-6.3-astra", "worker"), harness=gone)
    assert model_rows(repo, session=lost) == [("", "chatgpt/gpt-6.3-astra (as recorded)")]
    configure(tmp_path, "[models\n")
    assert model_rows(repo) == [("", "none (config default)")]


@pytest.mark.parametrize(("mode", "role"), [("run", "worker"), ("ask", ""), ("plan", "planner")])
def test_a_resume_as_the_modes_own_role_leads_with_the_recorded_model(
    repo: pathlib.Path, tmp_path: pathlib.Path, mode: str, role: str
) -> None:
    ran = record(tmp_path, mode=mode, models=drove("chatgpt/gpt-6.2", role))
    first = ("", "chatgpt/gpt-6.2 (as recorded)")
    assert model_rows(repo, session=ran) == [first, *ADDED, *same(*MODELS)]
    assert model_rows(repo, preset="cheap", session=ran)[0] == first


def test_a_resume_as_an_added_role_leads_with_the_role_and_its_recorded_model(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The list keeps the role on the model the config names now, which a pick of it takes."""
    ran = record(tmp_path, models=drove("chatgpt/gpt-6.1-terra", "small"))
    first = ("", "small (chatgpt/gpt-6.1-terra, as recorded)")
    assert model_rows(repo, session=ran) == [first, *ADDED, *same(*MODELS)]
    moved = ROLES.replace("gpt-6.1-terra", "gpt-6.3-astra")
    configure(tmp_path, CONFIG + moved)
    assert model_rows(repo, session=ran)[:3] == [
        first,
        ("deep", "deep (anthropic/claude-opus-5-6)"),
        ("small", "small (chatgpt/gpt-6.3-astra)"),
    ]


def test_a_resume_as_a_role_the_config_lost_says_so(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The role's presence is read under the picked preset, else the recorded one."""
    ran = record(tmp_path, models=drove("chatgpt/gpt-6.1-terra-mini", "tiny"))
    assert model_rows(repo, session=ran) == [
        ("", "tiny (not in the config)"),
        *ADDED,
        *same(*MODELS),
    ]
    held = ("", "tiny (chatgpt/gpt-6.1-terra-mini, as recorded)")
    assert model_rows(repo, preset="cheap", session=ran)[0] == held
    under = {"preset": "cheap", "preset_source": "flag"}
    ran = record(tmp_path, models=drove("chatgpt/gpt-6.1-terra-mini", "tiny"), harness=under)
    assert model_rows(repo, session=ran)[0] == held
    assert model_rows(repo, preset="none", session=ran)[0] == ("", "tiny (not in the config)")


def test_a_resume_without_a_recorded_model_leads_with_the_configs(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A record that names no model, or cannot be read, runs the config's."""
    under = {"preset": "cheap", "preset_source": "flag"}
    ran = record(tmp_path, harness=under)
    assert model_rows(repo, session=ran)[0] == ("", "chatgpt/gpt-6.1-terra (config default)")
    (ran / "manifest.json").write_text("{", encoding="utf-8")
    assert model_rows(repo, session=ran)[0] == ("", "chatgpt/gpt-6.3-astra (config default)")
