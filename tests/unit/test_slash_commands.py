# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Slash commands describe existing handlers without importing them into the parser."""

from __future__ import annotations

import inspect
import pkgutil
import typing

from agent6 import directive


def test_each_command_names_one_handler() -> None:
    names = [row.name for row in directive.COMMANDS]
    assert len(names) == len(set(names))
    for row in directive.COMMANDS:
        assert row.name.startswith("/") and row.help.splitlines() == [row.help]
        assert row.accepts and row.accepts.isdisjoint(row.refuses)
        assert inspect.isfunction(pkgutil.resolve_name(row.handler)), row.handler


def test_clear_is_offered_where_compact_is() -> None:
    commands = {row.name: row for row in directive.COMMANDS}
    assert "/clear" in commands
    clear = commands["/clear"]
    assert clear.usage == "/clear"
    assert "conversation" in clear.help and "keep the session" in clear.help
    assert "new session" in clear.help
    assert clear.accepts == commands["/compact"].accepts == {"pause", "steer", "script"}
    assert clear.refuses == commands["/compact"].refuses
    assert {"acp", "child", "resume"} <= clear.refuses
    assert directive.steer_problem("/clear") == "/clear is a composer command, not an instruction"


def test_a_task_is_not_a_steer() -> None:
    picks = {"/effort", "/model", "/preset"}  # a composer acts on these; as a task each is refused
    assert {row.name for row in directive.commands_for("start")} == {
        "/parallel",
        "/review",
        "/help",
        *picks,
    }
    assert {row.name for row in directive.commands_for("plan/ask")} == {"/review", "/help", *picks}
    assert {row.name for row in directive.commands_for("child")} == {"/review"}
    assert not directive.commands_for("parent")
    for row in directive.COMMANDS:
        for surface in typing.get_args(directive.Surface):
            # A valid argument keeps a malformed directive from masquerading as a refusal.
            problem = directive.steer_problem(f"{row.name} argument", surface)
            refused = surface in row.refuses or row.name in picks
            assert bool(problem) == refused, (row.name, surface)


def test_a_preset_is_picked_where_a_message_starts_an_execution() -> None:
    """The model and the effort can change in a running session, the preset at a start alone."""
    commands = {row.name: row for row in directive.COMMANDS}
    names = [row.name for row in directive.COMMANDS]
    assert names[names.index("/metric") :][:4] == ["/metric", "/model", "/effort", "/preset"]
    starts = {"start", "plan/ask", "resume", "next", "ask -i"}
    live = {"pause", "steer", "script", "run -i", "acp start", "acp"}
    assert commands["/model"].accepts == commands["/effort"].accepts == starts | live
    assert commands["/model"].refuses == commands["/effort"].refuses == {"child"}
    assert commands["/preset"].accepts == starts
    assert commands["/preset"].refuses == live | {"child"}
    # A scripted steer names a view only for a command that opens one or takes a turn back.
    assert {"/restate", "/shells", "/undo"} == directive.VIEW_COMMANDS


def test_undo_and_pin_are_no_first_message_and_act_in_a_session() -> None:
    """A first `/undo` or `/pin TEXT` became the task of the session it started."""
    undo, pin = (
        next(row for row in directive.COMMANDS if row.name == name) for name in ("/undo", "/pin")
    )
    assert pin.refuses == {"start", "plan/ask", "acp start", "child"}
    assert undo.refuses == {"start", "plan/ask", "child", "script"}
    assert {"pause", "steer", "resume", "run -i", "next", "ask -i"} <= undo.accepts
    assert {"pause", "steer", "script", "resume", "acp", "next", "ask -i"} == pin.accepts
    # An editor has no `/undo`: alone it is refused as an unknown word, with words it is text.
    assert {"acp start", "acp"}.isdisjoint(undo.accepts)


def test_skill_names_come_from_the_configured_skills() -> None:
    (skill,) = [row for row in directive.COMMANDS if row.name == "/<skill>"]
    assert {"steer", "resume", "pause", "script", "acp"} <= skill.accepts
    assert "acp start" not in skill.accepts
    assert skill not in directive.commands_for("pause")


def test_help_uses_lowercase_phrases() -> None:
    for command in directive.COMMANDS:
        assert command.help[0].islower() and not command.help.endswith("."), command.help


def test_background_only_acts_on_a_live_command() -> None:
    command = next(row for row in directive.COMMANDS if row.name == "/background")
    assert command.usage == "/background"
    assert command.help == "move the running command to the background"
    assert command.accepts == {"pause", "steer", "script", "acp"}
    for surface in (
        "acp start",
        "ask -i",
        "child",
        "next",
        "plan/ask",
        "resume",
        "run -i",
        "start",
    ):
        assert surface in command.refuses
    assert directive.steer_problem("/BACKGROUND", "resume")
