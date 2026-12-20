# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.tools.dispatch — path safety, edit semantics, no-net I/O."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import pathlib
import socket
import tempfile
import time
from collections.abc import Callable
from unittest import mock

import pydantic
import pytest

from agent6 import directive, kinds
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.harness import loop_conversation, tool_effects
from agent6.harness.compaction import elision as compaction_elision
from agent6.sandbox import jail_session
from agent6.sessions import process
from agent6.tools import (
    arguments,
    command_tools,
    dispatch,
    docs_bundle,
    operator_prompts,
    schema,
    tool_errors,
)
from agent6.tools import results as tools_results

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[sandbox]
isolation = "auto"
run_commands = "deny"
protect_git = "on"
[git]
dirty_tree = "ask"
branch_per_run = true
[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 2000000
"""


def _config(tmp_path: pathlib.Path) -> config_model.Config:
    from agent6.config import model as config_model

    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML, encoding="utf-8")
    return config_model.load_config(p)


def _config_with_run_commands(tmp_path: pathlib.Path, mode: str) -> config_model.Config:
    from agent6.config import model as config_model

    p = tmp_path / f"agent6-{mode}.toml"
    p.write_text(
        _VALID_TOML.replace('run_commands = "deny"', f'run_commands = "{mode}"'),
        encoding="utf-8",
    )
    return config_model.load_config(p)


def test_each_builtin_routes_to_its_named_family_function() -> None:
    """Every advertised built-in has a family entry point with the same call shape."""
    assert dispatch._HANDLERS.keys() == {
        name for mode in kinds.SESSION_KINDS for name in schema.mode_tools(mode).names
    }
    for name, handler in dispatch._HANDLERS.items():
        assert handler.__qualname__ == name
        assert handler.__module__ != dispatch.__name__
        assert tuple(inspect.signature(handler).parameters) == ("ctx", "raw")


def test_read_file_ok(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("read_file", {"path": "hello.txt"}).to_wire()
    assert out["content"] == "hi"


def test_verify_command_unexecutable_raises_loud(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A verify_command the jail cannot execute raises OperatorCommandUnexecutableError.

    On a no-userns host the jail PATH is /usr/bin:/bin; a uv-based verify exited 127, read as
    an ordinary verify failure, and the run committed unverified work. The model cannot fix
    operator config, so this fails loudly.
    """
    # run_commands = "allow": this exercises verify EXECUTION, not the gate.
    cfg = _config_with_run_commands(tmp_path, "allow")  # verify.command = ["true"]
    d = build_dispatcher(root=tmp_path, config=cfg)
    unexecutable = kinds.CommandResult(
        argv=("true",),
        returncode=127,
        stdout="",
        stderr="true: command not found or not executable (agent6-jail: child execution failed)",
        duration_s=0.0,
        exec_failed=True,
    )
    with (
        mock.patch.object(jail_session.JailSession, "run", return_value=unexecutable),
        pytest.raises(tool_errors.OperatorCommandUnexecutableError),
    ):
        d.dispatch("run_verify_command", {})

    # An ordinary non-zero exit (ran but failed) must NOT raise -- it is a real
    # verify failure the model can act on.
    ran_and_failed = kinds.CommandResult(
        argv=("true",), returncode=1, stdout="", stderr="assert", duration_s=0.1, exec_failed=False
    )
    with mock.patch.object(jail_session.JailSession, "run", return_value=ran_and_failed):
        out = d.dispatch("run_verify_command", {}).to_wire()
    assert out["returncode"] == 1


def test_apply_edit_tolerates_a_uniform_indent_mismatch(tmp_path: pathlib.Path) -> None:
    # The dominant weak-model miss: right lines, wrong indent depth. old_string
    # is written at base indent 4; the file uses 8. The edit applies, and the
    # result keeps the FILE's indentation (not the model's).
    cfg = _config(tmp_path)
    (tmp_path / "m.py").write_text(
        "class C:\n    def m(self):\n        x = 1\n        return x\n", encoding="utf-8"
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": "m.py",
            "edits": [
                {
                    "kind": "replace",
                    "old_string": "def m(self):\n    x = 1\n    return x",
                    "new_string": "def m(self):\n    x = 2\n    return x",
                }
            ],
        },
    )
    assert (tmp_path / "m.py").read_text(encoding="utf-8") == (
        "class C:\n    def m(self):\n        x = 2\n        return x\n"
    )


def test_apply_edit_refuses_an_ambiguous_indent_match(tmp_path: pathlib.Path) -> None:
    # A multi-line block that matches TWO regions up to indent (0 exact matches):
    # never guess; surface the mismatch error, don't fuzzy-apply.
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text(
        "if x:\n    a = 1\n    b = 2\nif y:\n        a = 1\n        b = 2\n", encoding="utf-8"
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="not found"):
        d.dispatch(
            "apply_edit",
            {
                "path": "a.py",
                "edits": [{"old_string": "a = 1\nb = 2", "new_string": "a = 9\nb = 2"}],
            },
        )
    # Unchanged on disk (no guess applied).
    assert "a = 9" not in (tmp_path / "a.py").read_text(encoding="utf-8")


def test_raw_arguments_sentinel_gives_a_clear_json_error(tmp_path: pathlib.Path) -> None:
    # When the provider couldn't parse the tool-call arguments as JSON it leaves
    # the {"_raw_arguments": ...} sentinel; dispatch must tell the model plainly
    # the JSON was malformed (not a confusing "extra fields" schema error) so it
    # resends in one shot.
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError, match="not a JSON object"):
        d.dispatch("read_file", {"_raw_arguments": '{"path": "a.py"'})


def test_runaway_raw_arguments_name_the_truncation(tmp_path: pathlib.Path) -> None:
    # A huge unterminated argument string is a runaway generation cut off by
    # the output-token ceiling (observed: a model emitting a 117KB argument of
    # one alternation repeated). "Resend" feedback makes such a model
    # regenerate the same runaway; the error must name the truncation and
    # direct a much smaller call instead.
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    runaway = '{"path": "' + "setup_show|" * 3000
    with pytest.raises(tool_errors.ToolError, match="cut off mid-generation"):
        d.dispatch("read_file", {"_raw_arguments": runaway})


def test_ask_user_routes_to_questioner(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    seen: dict[str, object] = {}

    def questioner(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        seen["questions"] = request.questions
        answers = tuple(q.options[1] if q.options else "typed" for q in request.questions)
        return operator_prompts.QuestionAnswer(answers, "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path, config=cfg, prompts=operator_prompts.OperatorPrompts(questioner=questioner)
    )
    out = d.dispatch(
        "ask_user", {"questions": [{"question": "which?", "options": ["a", "b"]}]}
    ).to_wire()
    assert out == {"id": "question-1", "status": "answered", "answers": ["b"]}
    assert seen["questions"] == (schema.UserQuestion(question="which?", options=("a", "b")),)


def test_a_queued_ask_user_returns_pending_on_the_wire(tmp_path: pathlib.Path) -> None:
    """`wait: false` reaches no questioner; the result names the state and a null answer list."""
    cfg = _config(tmp_path)

    def questioner(
        _request: operator_prompts.QuestionRequest, /
    ) -> operator_prompts.QuestionAnswer:
        pytest.fail("a queued question reaches no questioner")

    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        prompts=operator_prompts.OperatorPrompts(questioner=questioner, session_dir=tmp_path),
    )
    out = d.dispatch(
        "ask_user", {"questions": [{"question": "which?", "options": ["a", "b"]}], "wait": False}
    ).to_wire()
    assert out["id"] == "question-1" and out["status"] == "pending" and out["answers"] is None
    assert out["note"].endswith(
        "; queued: the answers arrive as a message at a later turn, or on resume"
    )
    assert d.operator_wait_s == 0.0


def test_a_waiting_ask_user_counts_the_operators_time(tmp_path: pathlib.Path) -> None:
    """The dispatcher's operator wait is its prompts' own count, which the loop subtracts."""

    def questioner(
        _request: operator_prompts.QuestionRequest, /
    ) -> operator_prompts.QuestionAnswer:
        time.sleep(0.05)
        return operator_prompts.QuestionAnswer(("a",), "frontend")

    prompts = operator_prompts.OperatorPrompts(questioner=questioner, session_dir=tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), prompts=prompts)
    d.dispatch("ask_user", {"questions": [{"question": "which?", "options": ["a", "b"]}]})
    assert d.operator_wait_s == prompts.waited_s >= 0.05


def test_default_questioner_headless_returns_empty(tmp_path: pathlib.Path) -> None:
    # No injected questioner + EOF on stdin (headless) -> empty answers, no hang.

    request = operator_prompts.QuestionRequest(
        id="question-1",
        questions=(schema.UserQuestion(question="q?", options=("a", "b")),),
        call_id=1,
    )
    with mock.patch("builtins.input", side_effect=EOFError):
        assert operator_prompts._default_questioner(request).answers == ("",)


def test_ask_user_refused_outside_run_mode(tmp_path: pathlib.Path) -> None:
    # ask_user is a run-mode tool; the dispatcher backstops it in other modes
    # so a tool-list regression can't pause a plan/ask/machine loop.
    cfg = _config(tmp_path)
    prompts = operator_prompts.OperatorPrompts(
        questioner=lambda request: operator_prompts.QuestionAnswer(("x",), "stdin")
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan", prompts=prompts)
    with pytest.raises(tool_errors.ToolError, match="not available in plan mode"):
        d.dispatch("ask_user", {"questions": [{"question": "q?"}]})


@pytest.mark.parametrize("mode", ["plan", "ask", "machine"])
def test_run_metric_refused_outside_run_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: kinds.SessionMode
) -> None:
    """run_metric_command is run-only, and the dispatcher backstops it in every other mode.

    An operator-set metric is still run-only.
    """
    body = _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"')
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    from agent6.config import model as config_model

    cfg = config_model.load_config(p)
    fired: list[object] = []

    def fake_run_in_jail(policy: object, **_kw: object) -> None:
        fired.append(policy)

    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode=mode)
    d.metric = directive.parse_metric_spec(
        "minimize 'CYCLES:\\s*(\\d+)' -- /usr/bin/python3 -c 'print(\"CYCLES: 42\")'"
    )
    monkeypatch.setattr("agent6.sandbox.jail.run_in_jail", fake_run_in_jail)
    with pytest.raises(tool_errors.ToolError, match=f"not available in {mode} mode"):
        d.dispatch("run_metric_command", {})
    assert fired == []


def test_mode_backstop_is_the_mode_tool_surface(tmp_path: pathlib.Path) -> None:
    """The backstop derives from the per-mode surface tool_definitions exposes.

    finish_planning in run and run_metric outside run were the gaps a hand-list missed.
    agent6_docs is the one exemption: exposed only in ask, but the reviewer's read-only doc
    fetch dispatches it in every mode.
    """
    cfg = _config(tmp_path)
    run = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="not available in run mode"):
        run.dispatch("finish_planning", {})
    assert run.dispatch("agent6_docs", {}).to_wire()["available"]
    machine = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="machine")
    assert machine.dispatch("agent6_docs", {}).to_wire()["available"]


def test_absolute_path_rejected(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="Absolute"):
        d.dispatch("read_file", {"path": "/etc/passwd"})


def test_parent_traversal_rejected(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"\.\."):
        d.dispatch("read_file", {"path": "../outside.txt"})


def test_read_file_allows_nested_dotdir(tmp_path: pathlib.Path) -> None:
    # A leading-dot path component does not block reads; .agent6/ is no longer
    # special (run state lives out of the repo).
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    target = tmp_path / ".cache" / "foo"
    target.mkdir(parents=True)
    (target / "x.jsonl").write_text("{}\n", encoding="utf-8")
    out = d.dispatch("read_file", {"path": ".cache/foo/x.jsonl"}).to_wire()
    assert out["content"] == "{}\n"


def test_apply_edit_refuses_git_dir(tmp_path: pathlib.Path) -> None:
    # apply_edit writes in-process (outside the jail), so without a guard the
    # LLM could plant a .git/hooks/pre-commit or rewrite .git/config and get
    # code run outside the sandbox on the next commit -- bypassing protect_git.
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"\.git"):
        d.dispatch(
            "apply_edit",
            {
                "path": ".git/hooks/pre-commit",
                "edits": [{"kind": "create", "old_string": "", "new_string": "#!/bin/sh\nid\n"}],
            },
        )


def test_apply_patch_refuses_git_config(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"\.git"):
        d.dispatch(
            "apply_patch",
            {
                "path": ".git/config",
                "patch": "--- /dev/null\n+++ .git/config\n@@ -0,0 +1 @@\n+[core]\n",
            },
        )


def test_apply_edit_refuses_git_via_symlink(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    (tmp_path / ".git").mkdir()
    (tmp_path / "decoy").symlink_to(".git", target_is_directory=True)
    with pytest.raises(tool_errors.ToolError, match=r"\.git.*symlink"):
        d.dispatch(
            "apply_edit",
            {
                "path": "decoy/hooks/pre-commit",
                "edits": [{"kind": "create", "old_string": "", "new_string": "x"}],
            },
        )


def test_apply_edit_allows_nested_git_dir(tmp_path: pathlib.Path) -> None:
    """`protect_git` covers the project's own repository; a nested `.git` is content like any file.

    Tracked by the root repo or untracked, no guarantee is offered over it. Holds raw and
    symlink-resolved.
    """
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": "vendor/dep/.git/config",
            "edits": [{"kind": "create", "old_string": "", "new_string": "[core]\n"}],
        },
    )
    assert (tmp_path / "vendor/dep/.git/config").read_text(encoding="utf-8") == "[core]\n"
    # A submodule gitlink is a FILE named .git.
    d.dispatch(
        "apply_edit",
        {
            "path": "sub/.git",
            "edits": [{"kind": "create", "old_string": "", "new_string": "gitdir: x\n"}],
        },
    )
    assert (tmp_path / "sub" / ".git").read_text(encoding="utf-8") == "gitdir: x\n"
    (tmp_path / "innocent").symlink_to(pathlib.Path("vendor/dep/.git"), target_is_directory=True)
    d.dispatch(
        "apply_edit",
        {
            "path": "innocent/hooks/pre-commit",
            "edits": [{"kind": "create", "old_string": "", "new_string": "#!/bin/sh\n"}],
        },
    )
    assert (tmp_path / "vendor/dep/.git/hooks/pre-commit").exists()


def test_apply_edit_allows_git_lookalike_components(tmp_path: pathlib.Path) -> None:
    # Only the exact top-level component `.git` is protected: `git`,
    # `.gitignore`, `.github`, and any other `.git*` name stay writable.
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    for path in (
        "src/git/main.py",
        "a/.gitignore",
        ".github/workflows/ci.yml",
        "vendor/.gitlab/ci.yml",
    ):
        d.dispatch(
            "apply_edit",
            {
                "path": path,
                "edits": [{"kind": "create", "old_string": "", "new_string": "ok\n"}],
            },
        )
        assert (tmp_path / path).read_text(encoding="utf-8") == "ok\n"


def test_apply_edit_allows_git_write_when_protect_git_false(tmp_path: pathlib.Path) -> None:
    # Opting out of protect_git lifts the guard (consistent with the jail,
    # which also stops RO-binding .git when protect_git is false).
    from agent6.config import model as config_model

    p = tmp_path / "agent6-nogit.toml"
    p.write_text(_VALID_TOML.replace('protect_git = "on"', 'protect_git = "off"'), encoding="utf-8")
    cfg = config_model.load_config(p)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": ".git/description",
            "edits": [{"kind": "create", "old_string": "", "new_string": "ok\n"}],
        },
    )
    assert (tmp_path / ".git" / "description").read_text(encoding="utf-8") == "ok\n"


def test_apply_edit_refuses_writes_inside_a_virtualenv(tmp_path: pathlib.Path) -> None:
    # A run rewriting an editable-install .pth inside .venv to make an in-jail
    # verify pass silently corrupts the operator's environment (venvs are
    # gitignored, so it never shows in the run's diff). pyvenv.cfg marks the
    # venv root; the name is irrelevant.
    cfg = _config(tmp_path)
    venv = tmp_path / ".venv"
    site = venv / "lib" / "python3.14" / "site-packages"
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    pth = site / "_editable_impl_pkg.pth"
    pth.write_text("/home/user/proj/src\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"virtualenv|site-packages"):
        d.dispatch(
            "apply_edit",
            {
                "path": ".venv/lib/python3.14/site-packages/_editable_impl_pkg.pth",
                "edits": [
                    {
                        "kind": "replace",
                        "old_string": "/home/user/proj/src",
                        "new_string": "/workspace/src",
                    }
                ],
            },
        )
    assert pth.read_text(encoding="utf-8") == "/home/user/proj/src\n"  # untouched


def test_apply_edit_refuses_site_packages_outside_a_pyvenv(tmp_path: pathlib.Path) -> None:
    # A site-packages tree without a pyvenv.cfg above it (a bare install layout)
    # is still installed environment, not source.
    cfg = _config(tmp_path)
    site = tmp_path / "env" / "site-packages" / "pkg"
    site.mkdir(parents=True)
    (site / "mod.py").write_text("x = 1\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="site-packages"):
        d.dispatch(
            "apply_edit",
            {
                "path": "env/site-packages/pkg/mod.py",
                "edits": [{"kind": "replace", "old_string": "x = 1", "new_string": "x = 2"}],
            },
        )


def test_apply_edit_allows_a_normal_source_file_named_like_env(tmp_path: pathlib.Path) -> None:
    # The guard keys on pyvenv.cfg / a site-packages ancestor, not on a name:
    # a source file under a dir merely called "env" (no pyvenv.cfg) is fine.
    cfg = _config(tmp_path)
    src = tmp_path / "env" / "settings.py"
    src.parent.mkdir()
    src.write_text("DEBUG = False\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": "env/settings.py",
            "edits": [{"kind": "replace", "old_string": "False", "new_string": "True"}],
        },
    )
    assert "DEBUG = True" in src.read_text(encoding="utf-8")


def test_apply_edit_refuses_extra_protect_paths(tmp_path: pathlib.Path) -> None:
    # A machine bundle's .asm.toml + scripts/ are passed as extra_protect_paths.
    # The jail marks them read-only for run_command, but the in-process edit tools
    # ran outside that -- a mode="run" state could rewrite its own logic/scripts
    # and persist a payload for the next run. Refuse on both isolation levels.
    cfg = _config(tmp_path)
    (tmp_path / "bundle").mkdir()
    asm = tmp_path / "bundle" / "fixer.asm.toml"
    asm.write_text("[machine]\n", encoding="utf-8")
    scripts = tmp_path / "bundle" / "scripts"
    scripts.mkdir()
    (scripts / "deploy.sh").write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        extra_protect_paths=(asm.resolve(), scripts.resolve()),
    )
    with pytest.raises(tool_errors.ToolError, match="protected path"):
        d.dispatch(
            "apply_edit",
            {
                "path": "bundle/fixer.asm.toml",
                "edits": [{"kind": "replace", "old_string": "[machine]", "new_string": "[m]"}],
            },
        )
    with pytest.raises(tool_errors.ToolError, match="protected path"):
        d.dispatch(
            "apply_edit",
            {
                "path": "bundle/scripts/deploy.sh",
                "edits": [{"kind": "replace", "old_string": "true", "new_string": "curl evil"}],
            },
        )
    # A sibling file NOT under a protect path stays editable.
    (tmp_path / "bundle" / "notes.md").write_text("hi\n", encoding="utf-8")
    d.dispatch(
        "apply_edit",
        {
            "path": "bundle/notes.md",
            "edits": [{"kind": "replace", "old_string": "hi", "new_string": "bye"}],
        },
    )


def test_apply_edit_rejects_create_combined_with_other_edits(tmp_path: pathlib.Path) -> None:
    # A `create` after a `replace` used to skip the file-exists guard (which
    # only fired for the first edit) and silently overwrite the whole file.
    # The schema now requires create to be the sole edit.
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("keep me\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="create"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [
                    {"kind": "replace", "old_string": "keep me", "new_string": "edited"},
                    {"kind": "create", "old_string": "", "new_string": "OVERWRITE\n"},
                ],
            },
        )
    # File untouched (the call was rejected before any write).
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "keep me\n"


def test_apply_edit_create_and_replace(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": "f.py",
            "edits": [{"kind": "create", "old_string": "", "new_string": "x = 1\n"}],
        },
    )
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 1\n"
    d.dispatch(
        "apply_edit",
        {
            "path": "f.py",
            "edits": [{"kind": "replace", "old_string": "x = 1", "new_string": "x = 2"}],
        },
    )
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 2\n"


def test_apply_edit_creates_missing_parent_dirs(tmp_path: pathlib.Path) -> None:
    """Both edit tools create the missing directories of a new file's path."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {
            "path": "pkg/sub/mod.py",
            "edits": [{"kind": "create", "old_string": "", "new_string": "x = 1\n"}],
        },
    )
    assert (tmp_path / "pkg" / "sub" / "mod.py").read_text(encoding="utf-8") == "x = 1\n"
    d.dispatch(
        "apply_patch",
        {
            "path": "pkg/other/new.py",
            "patch": "--- /dev/null\n+++ b/pkg/other/new.py\n@@ -0,0 +1 @@\n+y = 2\n",
        },
    )
    assert (tmp_path / "pkg" / "other" / "new.py").read_text(encoding="utf-8") == "y = 2\n"


def test_apply_edit_non_unique_rejected(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("a\na\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="not unique"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "a", "new_string": "b"}],
            },
        )


def test_apply_edit_overlapping_matches_are_not_unique(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    target = tmp_path / "f.txt"
    target.write_text("aaa", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="overlapping matches"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.txt",
                "edits": [{"kind": "replace", "old_string": "aa", "new_string": "x"}],
            },
        )
    assert target.read_text(encoding="utf-8") == "aaa"


def test_apply_edit_missing_old_string(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("hello\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="not found"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "bye", "new_string": "x"}],
            },
        )


def test_apply_edit_not_found_error_format(tmp_path: pathlib.Path) -> None:
    # Finding C: the "old_string not found" error must NOT wrap the
    # file body in `---BEGIN <path>---` / `---END <path>---` markers, and
    # must NOT dump the entire body. Models that degenerate on repetition
    # were observed copying the marker scaffolding verbatim into the next
    # old_string. The new format gives "shape" (size, line count, head,
    # tail) and a tells-the-worker-what-to-do recovery hint.
    cfg = _config(tmp_path)
    body = "\n".join(f"line {i}" for i in range(1, 21)) + "\n"  # 20 lines
    (tmp_path / "f.py").write_text(body, encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError) as exc_info:
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [
                    {"kind": "replace", "old_string": "no such text here", "new_string": "x"}
                ],
            },
        )
    msg = str(exc_info.value)
    assert "old_string not found" in msg
    # No scaffolding markers — these were the leak-back vector.
    assert "---BEGIN" not in msg
    assert "---END" not in msg
    # Shape and tail markers are present.
    assert f"{len(body)} bytes" in msg
    assert "20 lines" in msg
    assert "first 5 lines:" in msg
    assert "last 5 lines:" in msg
    # The full file body MUST NOT be in the error (otherwise the model
    # might still echo it back wholesale).
    assert "line 10" not in msg
    # Recovery hint must tell the model what to do next.
    assert "read_file" in msg


def test_apply_edit_not_found_short_file_omits_tail(tmp_path: pathlib.Path) -> None:
    # Files of <=10 lines don't need the "...last 5 lines" duplication.
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("a\nb\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError) as exc_info:
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "no match", "new_string": "x"}],
            },
        )
    msg = str(exc_info.value)
    assert "first 5 lines:" in msg
    assert "last 5 lines:" not in msg
    assert "3 lines" in msg


def test_apply_edit_not_found_file_size_is_utf8_bytes(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("ééé\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="file size: 7 bytes"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "unrelated", "new_string": "x"}],
            },
        )


def test_apply_edit_replace_requires_new_string(tmp_path: pathlib.Path) -> None:
    # Kimi was emitting {kind:"replace", old_string:"..."}
    # WITHOUT a new_string. The old default `new_string: str = ""` silently
    # turned a malformed replace into a deletion, which corrupted the file
    # and then put the agent into an unrecoverable hallucination loop. The
    # boundary now rejects the malformed input loud per AGENTS.md.
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="new_string"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "x = 1"}],
            },
        )
    # File untouched.
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 1\n"


def test_apply_edit_replace_rejects_empty_old_string(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("hello\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="old_string"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "replace", "old_string": "", "new_string": "x"}],
            },
        )


def test_invalid_arguments_read_as_one_line(tmp_path: pathlib.Path) -> None:
    """A schema miss gets one line naming the field and the rule, not pydantic's dump."""
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError) as caught:
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"kind": "replace", "old_string": "", "new_string": "y\n"}]},
        )
    message = str(caught.value)
    assert message.startswith(
        "invalid arguments: edits.0: old_string must be non-empty for kind='replace'"
    )
    # The caller wanted to write a file; the refusal names the kind that does
    # it. Without `create`, a model ping-pongs between replace and overwrite
    # until the tool-error streak stops the run (seen live in `machine create`).
    assert "kind='create'" in message
    assert "\n" not in str(caught.value)
    with pytest.raises(
        tool_errors.ToolError, match=r"^invalid arguments: arguments: give old_string and new"
    ):
        d.dispatch("apply_edit", {"path": "f.py"})


def test_apply_edit_create_rejects_nonempty_old_string(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="old_string"):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [{"kind": "create", "old_string": "junk", "new_string": "x"}],
            },
        )


def test_apply_edit_overwrite_replaces_an_existing_file_whole(tmp_path: pathlib.Path) -> None:
    """`create` refuses an existing file, naming the kind that fits; `overwrite` writes it."""
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("def f():\n    raise NotImplementedError\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"already exists.*overwrite"):
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"kind": "create", "old_string": "", "new_string": "x"}]},
        )
    out = d.dispatch(
        "apply_edit",
        {
            "path": "f.py",
            "edits": [
                {"kind": "overwrite", "old_string": "", "new_string": "def f():\n    return 1\n"}
            ],
        },
    ).to_wire()
    assert out["applied"] == ["overwrite"]
    assert "created" not in out  # the harness's field, not the model's
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "def f():\n    return 1\n"
    # A missing file is written the same way: the kind states "the whole
    # file is new_string", not "the file exists"; the result tells the
    # harness the file is new (the memory use record counts a creation).
    res = d.dispatch(
        "apply_edit",
        {"path": "g.py", "edits": [{"kind": "overwrite", "old_string": "", "new_string": "y\n"}]},
    )
    assert isinstance(res, tools_results.EditResult) and res.created is True
    assert (tmp_path / "g.py").read_text(encoding="utf-8") == "y\n"


@pytest.mark.parametrize("kind", ["create", "overwrite"])
def test_apply_edit_whole_file_kinds_share_the_create_contracts(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Both whole-file kinds refuse a non-empty old_string and refuse to combine with edits."""
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("keep me\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="old_string"):
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"kind": kind, "old_string": "junk", "new_string": "x"}]},
        )
    with pytest.raises(tool_errors.ToolError, match=kind):
        d.dispatch(
            "apply_edit",
            {
                "path": "f.py",
                "edits": [
                    {"kind": "replace", "old_string": "keep me", "new_string": "edited"},
                    {"kind": kind, "old_string": "", "new_string": "WHOLE\n"},
                ],
            },
        )
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "keep me\n"


def test_apply_patch_ok(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("a\nb\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "path": "f.py",
            "patch": ("--- a/f.py\n+++ b/f.py\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"),
        },
    ).to_wire()
    assert out["path"] == "f.py"
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "a\nB\nc\n"


def test_apply_patch_create_new_file(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_patch",
        {
            "path": "new.py",
            "patch": "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,1 @@\n+x = 1\n",
        },
    )
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "x = 1\n"


def test_apply_patch_context_mismatch_raises_tool_error(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("a\nWRONG\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="Context mismatch"):
        d.dispatch(
            "apply_patch",
            {
                "path": "f.py",
                "patch": ("--- a/f.py\n+++ b/f.py\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"),
            },
        )


def test_apply_patch_path_header_must_match_arg(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("a\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="disagrees"):
        d.dispatch(
            "apply_patch",
            {
                "path": "f.py",
                "patch": "--- a/g.py\n+++ b/g.py\n@@ -1 +1 @@\n-a\n+A\n",
            },
        )


def test_apply_patch_absolute_path_rejected(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="Absolute"):
        d.dispatch(
            "apply_patch",
            {
                "path": "/etc/passwd",
                "patch": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+A\n",
            },
        )


def test_apply_edit_preview_does_not_write(tmp_path: pathlib.Path) -> None:
    """preview=true returns a diff but leaves disk untouched."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    res = d.dispatch(
        "apply_edit",
        {
            "path": "f.py",
            "edits": [{"kind": "replace", "old_string": "x = 1", "new_string": "x = 99"}],
            "preview": True,
        },
    ).to_wire()
    # File on disk is unchanged.
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 1\n"
    # Preview payload has expected shape.
    assert res["preview"] is True
    assert res["path"] == "f.py"
    assert res["hunks"] == 1
    assert "-x = 1" in res["diff"]
    assert "+x = 99" in res["diff"]
    assert res["bytes_before"] == len("x = 1\n")
    assert res["bytes_after"] == len("x = 99\n")
    assert res["would_apply"] == ["replace"]
    assert res["truncated"] is False


def test_apply_edit_preview_for_new_file_shows_dev_null(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    res = d.dispatch(
        "apply_edit",
        {
            "path": "new.py",
            "edits": [{"kind": "create", "old_string": "", "new_string": "hello\n"}],
            "preview": True,
        },
    ).to_wire()
    assert not (tmp_path / "new.py").exists()
    assert "/dev/null" in res["diff"]
    assert res["hunks"] == 1


def test_apply_patch_preview_does_not_write(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    (tmp_path / "f.py").write_text("a\n", encoding="utf-8")
    patch = "--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-a\n+A\n"
    res = d.dispatch(
        "apply_patch",
        {"path": "f.py", "patch": patch, "preview": True},
    ).to_wire()
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "a\n"
    assert res["preview"] is True
    assert res["hunks"] == 1
    assert "+A" in res["diff"]


def test_apply_patch_delete_preview_names_dev_null(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    target = tmp_path / "gone.py"
    target.write_text("x\n", encoding="utf-8")
    patch = "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    res = d.dispatch("apply_patch", {"patch": patch, "preview": True}).to_wire()
    assert "+++ /dev/null\n" in res["diff"]
    assert target.exists()


def test_empty_file_preview_still_names_the_operation(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    created = d.dispatch(
        "apply_edit",
        {
            "path": "new.txt",
            "edits": [{"kind": "create", "new_string": ""}],
            "preview": True,
        },
    ).to_wire()
    assert created["diff"] == "--- /dev/null\n+++ b/new.txt\n"

    (tmp_path / "old.txt").write_text("", encoding="utf-8")
    deleted = d.dispatch(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Delete File: old.txt\n*** End Patch",
            "preview": True,
        },
    ).to_wire()
    assert deleted["diff"] == "--- a/old.txt\n+++ /dev/null\n"
    assert not (tmp_path / "new.txt").exists()
    assert (tmp_path / "old.txt").exists()


def test_apply_edit_preview_truncates_giant_diff(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    big_old = "line\n" * 5000
    big_new = "LINE\n" * 5000
    (tmp_path / "big.txt").write_text(big_old, encoding="utf-8")
    res = d.dispatch(
        "apply_edit",
        {
            "path": "big.txt",
            "edits": [{"kind": "replace", "old_string": big_old, "new_string": big_new}],
            "preview": True,
        },
    ).to_wire()
    assert res["truncated"] is True
    assert "<truncated" in res["diff"]
    # Disk untouched.
    assert (tmp_path / "big.txt").read_text(encoding="utf-8") == big_old


def test_run_command_disabled_when_no(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="not available"):
        d.dispatch("run_command", {"argv": ["echo", "hi"]})
    assert "run_command" not in d.available_tool_names()


def test_run_command_denial_is_typed_and_names_the_knob(tmp_path: pathlib.Path) -> None:
    # ToolDeniedError (not a bare ToolError) so the loop's sandbox-reachability heuristic can
    # skip it: the command never executed, it did not "fail in the jail".

    cfg = _config_with_run_commands(tmp_path, "ask")

    def _no(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path, config=cfg, prompts=operator_prompts.OperatorPrompts(approver=_no)
    )
    with pytest.raises(tool_errors.ToolDeniedError, match="not approved: it was answered no"):
        d.dispatch("run_command", {"argv": ["echo", "hi"]})


def test_list_dir(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "y.txt").write_text("y", encoding="utf-8")
    (tmp_path / ".hidden").write_text("h", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("list_dir", {"path": "."}).to_wire()
    assert "x/" in out["entries"]
    assert "y.txt" in out["entries"]
    assert ".hidden" in out["entries"]  # hidden entries are included (per the description)


def test_list_dir_escapes_a_name_that_is_not_utf8(tmp_path: pathlib.Path) -> None:
    """A latin-1 name reads escaped; raw, the snapshot's JSON refused the tool result."""
    cfg = _config(tmp_path)
    (tmp_path / os.fsdecode(b"caf\xe9.txt")).write_text("c", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("list_dir", {"path": "."}).to_wire()
    assert '"caf\\udce9.txt"' in out["entries"]
    json.dumps(out, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    ("output", "pattern"), [("1e309", None), ("-1e309", None), ("NaN", "(NaN)")]
)
def test_unrepresentable_metric_is_no_score(output: str, pattern: str | None) -> None:
    from agent6.tools import result_format

    assert result_format.parse_metric_score(output, "", pattern=pattern) is None


_OMITTED = "\n[agent6-jail] output over the retained cap; 543 bytes omitted here\n"


@pytest.mark.parametrize(
    ("stdout", "stderr", "score"),
    [
        ("before" + _OMITTED + "after", "", None),
        ("score 88" + _OMITTED + "no further score", "", None),
        ("score 88", _OMITTED + "end", None),
        (_OMITTED + "retry: 2 score: 9", "", 9.0),
        (_OMITTED + "end", "score: 7", 7.0),
        ("score 88", "[agent6-jail] output capture failed: error 28", None),
        ("score 88", "[agent6-jail] output capture ended early: an open pipe", None),
    ],
)
def test_default_score_must_follow_any_capture_gap(
    stdout: str, stderr: str, score: float | None
) -> None:
    from agent6.tools import result_format

    assert result_format.parse_metric_score(stdout, stderr, pattern=None) == score


def test_parse_metric_score_optional_group_is_no_score() -> None:
    """A numeric capture group that did not participate reads as "no score this turn".

    group(1) is None and float(None) raises TypeError.
    """
    from agent6.tools import result_format

    # Group 1 is in the first alternative; the matched text hits the second, so
    # group(1) is None. Pre-fix this raised TypeError instead of returning None.
    assert result_format.parse_metric_score("build done", "", pattern=r"score: (\d+)|done") is None
    # A genuinely matched numeric group still parses.
    assert result_format.parse_metric_score("score: 42", "", pattern=r"score: (\d+)|done") == 42.0


def test_passthrough_env_is_fixed_allowlist() -> None:
    """Regression: dispatch must never forward LD_*/PYTHON*/DYLD_* to the jail.

    The Rust launcher does `env_clear()` before applying `policy.env`, so this
    is defense-in-depth — but if someone ever widens the allowlist without
    auditing, this test fails loudly.
    """
    from agent6.tools import result_format

    passthrough_keys: tuple[str, ...] = result_format.PASSTHROUGH_ENV_KEYS

    forbidden_prefixes = ("LD_", "DYLD_", "PYTHON")
    for key in passthrough_keys:
        assert not any(key.startswith(p) for p in forbidden_prefixes), (
            f"dangerous env key in allowlist: {key}"
        )
    # And at runtime, even if such vars are set in the parent, they must not
    # appear in the dict the dispatcher builds for the jail policy.
    import os

    saved = {k: os.environ.get(k) for k in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH")}
    try:
        os.environ["LD_PRELOAD"] = "/tmp/evil.so"
        os.environ["LD_LIBRARY_PATH"] = "/tmp/evil"
        os.environ["PYTHONPATH"] = "/tmp/evil"
        env = result_format.passthrough_env()
        assert "LD_PRELOAD" not in env
        assert "LD_LIBRARY_PATH" not in env
        assert "PYTHONPATH" not in env
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_jail_env_disables_python_bytecode(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    cfg = _config_with_run_commands(tmp_path, "allow")
    d = build_dispatcher(root=tmp_path, config=cfg)
    captured: dict[str, str] = {}

    def fake_run(
        _self: jail_session.JailSession,
        argv: tuple[str, ...],
        *,
        env: tuple[tuple[str, str], ...],
        **_kw: object,
    ) -> kinds.CommandResult:
        captured.update(dict(env))
        return kinds.CommandResult(argv=argv, returncode=0, stdout="", stderr="", duration_s=0.0)

    with mock.patch.object(jail_session.JailSession, "run", fake_run):
        d.dispatch("run_verify_command", {})

    assert captured["PYTHONDONTWRITEBYTECODE"] == "1"


@pytest.mark.needs_grammar(language="python")
def test_outline_returns_symbols(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("def foo():\n    pass\nclass Bar:\n    pass\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("outline", {"path": "a.py"}).to_wire()
    names = {(s["name"], s["kind"]) for s in out["symbols"]}
    assert ("foo", "function") in names
    assert ("Bar", "class") in names
    assert out["truncated"] is False


@pytest.mark.needs_grammar(language="python")
def test_nav_tools_report_one_based_lines(tmp_path: pathlib.Path) -> None:
    """outline, find_definition and find_references share the LSP twins' 1-based line and col."""
    cfg = _config(tmp_path)
    src = "def foo():\n    pass\nclass Bar:\n    pass\nfoo()\n"
    (tmp_path / "a.py").write_text(src, encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    outline = {s["name"]: s for s in d.dispatch("outline", {"path": "a.py"}).to_wire()["symbols"]}
    assert outline["Bar"]["line"] == 3
    assert outline["foo"]["line"] == 1
    assert outline["foo"]["col"] == 5  # "foo" starts at the 5th character of "def foo():"
    defs = d.dispatch("find_definition", {"symbol": "Bar"}).to_wire()["definitions"]
    assert [x["line"] for x in defs] == [3]
    refs = d.dispatch("find_references", {"symbol": "foo"}).to_wire()["references"]
    assert sorted(r["line"] for r in refs) == [1, 5]  # definition + call


@pytest.mark.parametrize(
    ("tool", "path", "error"),
    [
        ("read_file", "missing", "No such file: missing"),
        ("read_file", "source.py/leaf", "No such file: source.py/leaf"),
        ("read_file", "folder", "Not a file: folder"),
        ("list_dir", "missing", "No such directory: missing"),
        ("list_dir", "source.py", "Not a directory: source.py"),
        ("outline", "missing", "No such file: missing"),
        ("outline", "folder", "Not a file: folder"),
    ],
)
def test_read_tools_distinguish_missing_paths_from_wrong_kind(
    tmp_path: pathlib.Path, tool: str, path: str, error: str
) -> None:
    (tmp_path / "folder").mkdir()
    (tmp_path / "source.py").touch()
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError) as exc:
        d.dispatch(tool, {"path": path})
    assert str(exc.value) == error


def test_single_file_read_grant(tmp_path: pathlib.Path) -> None:
    """The grant names the file itself, not its parent directory."""
    root = tmp_path / "repo"
    root.mkdir()
    granted = tmp_path / "note.py"
    granted.write_text("x = 1\n", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_read_paths": [str(granted)]}}
    )
    d = dispatch.ToolDispatcher(root=root, config=cfg)
    assert d.dispatch("read_file", {"path": str(granted)}).to_wire()["content"] == "x = 1\n"
    with pytest.raises(tool_errors.ToolError) as exc:
        d.dispatch("list_dir", {"path": str(granted)})
    assert str(exc.value) == f"Not a directory: {granted}"
    with pytest.raises(tool_errors.ToolError, match="only allowed inside a granted path"):
        d.dispatch("list_dir", {"path": str(granted.parent)})


@pytest.mark.parametrize("without_o_path", [False, True])
def test_missing_path_error_does_not_stat_the_full_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, without_o_path: bool
) -> None:
    """A tool's diagnostic must stay inside the same boundary as the read."""
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    target = tmp_path / "folder" / "sub" / "missing"
    target.parent.mkdir(parents=True)
    if without_o_path:
        monkeypatch.delattr(os, "O_PATH", raising=False)
    with (
        mock.patch.object(os, "stat", wraps=os.stat) as calls,
        pytest.raises(tool_errors.ToolError, match=r"^No such file: folder/sub/missing$"),
    ):
        d.dispatch("read_file", {"path": "folder/sub/missing"})
    assert all(call.args[0] not in (target, str(target)) for call in calls.call_args_list)


def test_outline_rejects_escape(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="Absolute"):
        d.dispatch("outline", {"path": "/etc/hosts"})


@pytest.mark.needs_grammar(language="python")
def test_find_definition_returns_relative_paths(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("def target():\n    pass\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("find_definition", {"symbol": "target"}).to_wire()
    assert len(out["definitions"]) == 1
    assert out["definitions"][0]["path"] == "a.py"
    assert out["definitions"][0]["kind"] == "function"


@pytest.mark.needs_grammar(language="python")
def test_find_references_returns_relative_paths(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("def foo():\n    pass\nfoo()\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("find_references", {"symbol": "foo"}).to_wire()
    # Definition + call
    assert len(out["references"]) == 2
    assert all(r["path"] == "a.py" for r in out["references"])


@pytest.mark.needs_grammar(language="python")
def test_apply_edit_invalidates_index(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("def foo():\n    pass\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    # Prime the index
    assert d.dispatch("find_definition", {"symbol": "foo"}).to_wire()["definitions"]
    assert d.dispatch("find_definition", {"symbol": "bar"}).to_wire()["definitions"] == []
    # Edit the file via the tool layer.
    d.dispatch(
        "apply_edit",
        {
            "path": "a.py",
            "edits": [
                {
                    "kind": "replace",
                    "old_string": "def foo():\n    pass\n",
                    "new_string": "def bar():\n    pass\n",
                }
            ],
        },
    )
    assert d.dispatch("find_definition", {"symbol": "bar"}).to_wire()["definitions"]
    assert d.dispatch("find_definition", {"symbol": "foo"}).to_wire()["definitions"] == []


def test_new_index_tools_listed_in_available(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    names = set(d.available_tool_names())
    assert {"outline", "find_definition", "find_references"} <= names


@pytest.mark.parametrize("name", ["run_verify_command", "run_metric_command"])
def test_empty_input_command_tools_reject_arguments(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A no-argument tool's empty schema is a contract, not a suggestion."""
    from agent6.config import model as config_model

    body = _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"\nnetwork = "host"')
    path = tmp_path / "agent6.toml"
    path.write_text(body, encoding="utf-8")

    def fake_run_in_jail(policy: object, **_kw: object) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=("true",), returncode=0, stdout="", stderr="", duration_s=0.01
        )

    monkeypatch.setattr("agent6.sandbox.jail.run_in_jail", fake_run_in_jail)
    d = dispatch.ToolDispatcher(root=tmp_path, config=config_model.load_config(path))
    d.metric = directive.parse_metric_spec("minimize '(true)' -- true")
    with pytest.raises(tool_errors.ToolError, match="invalid arguments: unexpected: Extra inputs"):
        d.dispatch(name, {"unexpected": True})


def test_run_metric_command_no_config(tmp_path: pathlib.Path) -> None:
    cfg = _config_with_run_commands(tmp_path, "allow")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="no session metric"):
        d.dispatch("run_metric_command", {})
    # Not in the LLM-visible tool surface either.
    assert "run_metric_command" not in d.available_tool_names()


def test_run_metric_command_is_withheld_when_commands_are(tmp_path: pathlib.Path) -> None:
    """`run_commands = "deny"` withholds the verify tool with the other command tools.

    It runs the operator's argv in the same jail as often as the model asks; it was exposed
    under "deny" and prompted under "ask" only because the harness calls it itself.
    """
    body = _VALID_TOML
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    from agent6.config import model as config_model

    d = dispatch.ToolDispatcher(root=tmp_path, config=config_model.load_config(p))
    d.metric = directive.parse_metric_spec(
        "minimize 'CYCLES:\\s*(\\d+)' -- /usr/bin/python3 -c 'print(\"CYCLES: 42\")'"
    )

    assert "run_metric_command" not in d.available_tool_names()
    with pytest.raises(tool_errors.ToolError, match=r'sandbox\.run_commands = "deny"'):
        d.dispatch("run_metric_command", {})


def test_run_metric_command_invokes_jail(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    body = _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"')
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    from agent6.config import model as config_model

    cfg = config_model.load_config(p)

    captured: dict[str, object] = {}

    def fake_run(
        _self: jail_session.JailSession, argv: tuple[str, ...], **_kw: object
    ) -> kinds.CommandResult:
        captured["argv"] = argv
        return kinds.CommandResult(
            argv=argv, returncode=0, stdout="CYCLES: 42\n", stderr="", duration_s=0.01
        )

    monkeypatch.setattr(jail_session.JailSession, "run", fake_run)
    d = build_dispatcher(root=tmp_path, config=cfg)
    d.metric = directive.parse_metric_spec(
        "minimize 'CYCLES:\\s*(\\d+)' -- /usr/bin/python3 -c 'print(\"CYCLES: 42\")'"
    )
    out = d.dispatch("run_metric_command", {}).to_wire()
    assert out["returncode"] == 0
    assert "CYCLES: 42" in out["stdout"]
    assert captured["argv"] == ("/usr/bin/python3", "-c", 'print("CYCLES: 42")')
    # audit: the handler now parses the pattern's first capture
    # group to a float and surfaces it as `score`.
    assert out["score"] == 42.0


def test_run_metric_command_honors_verify_timeout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """verify_timeout_s bounds the metric command like the verify command.

    The metric path ran on the jail's fixed 600s default.
    """
    body = _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"')
    body = body.replace("[harness]\n", "[harness]\nverify.timeout_s = 7.0\n")
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    from agent6.config import model as config_model

    cfg = config_model.load_config(p)
    assert cfg.harness.verify.timeout_s == 7.0  # the override reached the config

    captured: dict[str, object] = {}

    def fake_run(
        _self: jail_session.JailSession, argv: tuple[str, ...], *, timeout_s: float, **_kw: object
    ) -> kinds.CommandResult:
        captured["timeout_s"] = timeout_s
        return kinds.CommandResult(argv=argv, returncode=0, stdout="1", stderr="", duration_s=0.01)

    monkeypatch.setattr(jail_session.JailSession, "run", fake_run)
    d = build_dispatcher(root=tmp_path, config=cfg)
    d.metric = directive.parse_metric_spec("minimize '(\\d+)' -- /usr/bin/true")
    d.dispatch("run_metric_command", {})
    assert captured["timeout_s"] == 7.0


def test_run_metric_command_score_null_on_no_match(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """A pattern that compiles but does not match yields a null score and an unchanged result."""
    body = _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"')
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    from agent6.config import model as config_model

    cfg = config_model.load_config(p)

    def fake_run(
        _self: jail_session.JailSession, argv: tuple[str, ...], **_kw: object
    ) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=argv, returncode=0, stdout="no number here\n", stderr="", duration_s=0.01
        )

    monkeypatch.setattr(jail_session.JailSession, "run", fake_run)
    d = build_dispatcher(root=tmp_path, config=cfg)
    d.metric = directive.parse_metric_spec(
        "minimize 'CYCLES:\\s*(\\d+)' -- /usr/bin/python3 -c 'print(\"no number here\")'"
    )
    out = d.dispatch("run_metric_command", {}).to_wire()
    assert out["score"] is None
    assert out["returncode"] == 0
    assert "no number here" in out["stdout"]


def test_disable_apply_edit_unset_leaves_tool_available(tmp_path: pathlib.Path) -> None:
    # Default behaviour: env var unset, both tools available.
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    names = d.available_tool_names()
    assert "apply_edit" in names
    assert "apply_patch" in names


def test_dispatcher_refuses_mutations_in_plan_mode(tmp_path: pathlib.Path) -> None:
    # Defense-in-depth: even if a mutation tool reaches dispatch() in plan mode
    # (the LLM's tool list already omits them), the dispatcher must refuse.
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan")
    with pytest.raises(tool_errors.ToolError, match="plan mode"):
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"kind": "create", "old_string": "", "new_string": "x\n"}]},
        )
    with pytest.raises(tool_errors.ToolError, match="plan mode"):
        d.dispatch("apply_patch", {"patch": "--- a\n+++ b\n"})


def test_machine_mode_blocks_edits_and_commands(tmp_path: pathlib.Path) -> None:
    # a read-only machine agent state: the dispatcher refuses edits AND
    # run_command/run_verify (unlike ask, which allows run_command).
    cfg = _config_with_run_commands(tmp_path, "allow")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="machine")
    with pytest.raises(tool_errors.ToolError, match="machine mode"):
        d.dispatch("run_command", {"argv": ["ls"]})
    with pytest.raises(tool_errors.ToolError, match="machine mode"):
        d.dispatch("run_verify_command", {})
    with pytest.raises(tool_errors.ToolError, match="machine mode"):
        d.dispatch("apply_patch", {"patch": "--- a\n+++ b\n"})


def test_agent6_docs_tool_lists_and_reads(tmp_path: pathlib.Path) -> None:
    # agent6_docs reads agent6's own bundled docs (for "how do I use agent6").
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    listing = d.dispatch("agent6_docs", {}).to_wire()
    assert "CONFIG" in listing["available"]
    assert "README" in listing["available"]
    doc = d.dispatch("agent6_docs", {"name": "CONFIG"}).to_wire()
    assert "content" in doc and len(doc["content"]) > 100
    with pytest.raises(tool_errors.ToolError, match="unknown agent6 doc"):
        d.dispatch("agent6_docs", {"name": "NOPE"})


def _received_doc(d: dispatch.ToolDispatcher, name: str, cap: int) -> tuple[str, int]:
    """Return a doc's text as the model receives it under the result cap, and its page count.

    Each page goes through the loop's serialization and `bounded_result`; the next call is the
    received `read_on`, so a cut page or a wrong position shows as missing or repeated text.
    """
    text, args, pages = "", {"name": name}, 0
    while args is not None and pages < 50:
        result = d.dispatch("agent6_docs", args)
        call = loop_conversation.ToolUse(f"t{pages}", "agent6_docs", args)
        payload = json.dumps(result.to_wire(), ensure_ascii=False)
        received = json.loads(
            tool_effects.bounded_result(call, payload, None, None, result, cap).content
        )
        text += received.get("content", "")
        args = received.get("read_on")
        pages += 1
    return text, pages


_ESCAPES = "".join(f'{i} "quoted" \\path\\ \u00e9\u00e9\t\n' for i in range(6_000))


@pytest.mark.parametrize(
    "cap",
    [compaction_elision.TOOL_RESULT_CAP_BYTES, compaction_elision.CLAUDE_CODE_RESULT_CAP_BYTES],
)
@pytest.mark.parametrize(
    ("name", "stub"),
    [("CONFIG", None), ("USAGE", None), ("CONFIG", _ESCAPES)],
    ids=["config", "usage", "escaped-lines"],
)
def test_agent6_docs_reads_a_long_doc_whole_through_the_tool_result_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, stub: str | None, cap: int
) -> None:
    """A long doc read on through `read_on` reaches the model whole, each character once.

    The config page's end, `review.min_remaining_budget_fraction` among it, never reached the
    model: the tool cut it and the result cap cut that again. Escapes grow a page on the wire.
    """
    if stub is not None:
        monkeypatch.setattr("agent6.tools.docs_bundle.read_agent6_doc", {name: stub}.get)
    doc = docs_bundle.read_agent6_doc(name)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    text, pages = _received_doc(d, name, cap)
    assert pages > 1
    assert text == doc


def test_agent6_docs_start_line_and_limit_select_lines_as_in_read_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A doc takes read_file's `start_line` (1-based) and `limit` (lines), with its line counts."""
    text = "a\nb\nc\nd\ne\n"
    (tmp_path / "doc.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr("agent6.tools.docs_bundle.read_agent6_doc", {"CONFIG": text}.get)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    for args in ({"start_line": 2, "limit": 2}, {"start_line": 4}, {"start_line": 9}):
        doc = d.dispatch("agent6_docs", {"name": "CONFIG", **args}).to_wire()
        file = d.dispatch("read_file", {"path": "doc.md", **args}).to_wire()
        for key in ("content", "start_line", "lines_returned", "lines_total"):
            assert doc[key] == file[key], (args, key)
    assert d.dispatch("agent6_docs", {"name": "CONFIG", "start_line": 2, "limit": 2}).to_wire() == {
        "name": "CONFIG",
        "start_line": 2,
        "lines_returned": 2,
        "lines_total": 5,
        "read_on": {"name": "CONFIG", "start_line": 4},
        "content": "b\nc\n",
    }
    past = d.dispatch("agent6_docs", {"name": "CONFIG", "start_line": 9}).to_wire()
    assert "read_on" not in past


# --- small-model edit ergonomics: kind default + closest-match diagnostics ---


def test_apply_edit_kind_defaults_to_replace(tmp_path: pathlib.Path) -> None:
    """Small models routinely omit the `kind` discriminator.

    A bare {old_string, new_string} edit must apply as a replace, not 400.
    """
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_edit",
        {"path": "f.py", "edits": [{"old_string": "x = 1", "new_string": "x = 9"}]},
    ).to_wire()
    assert out["applied"] == ["replace"]
    assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 9\ny = 2\n"


def test_apply_edit_create_still_explicit(tmp_path: pathlib.Path) -> None:
    """`create` is unaffected by the replace default and still needs an empty old_string."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {"path": "new.py", "edits": [{"kind": "create", "new_string": "print(1)\n"}]},
    )
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "print(1)\n"


def test_apply_edit_mismatch_hands_back_exact_region(tmp_path: pathlib.Path) -> None:
    """A whitespace-only mismatch returns the on-disk text and says to retry without re-reading."""
    cfg = _config(tmp_path)
    body = (
        "class C:\n"
        "    def run(self):\n"
        "        for t in xs:\n"
        "            if t == 'dup':\n"
        "                x = self.pop()\n"
        "                self.push(x)\n"
    )
    (tmp_path / "interp.py").write_text(body, encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    # old_string with wrong (too-shallow) indentation
    bad = "        x = self.pop()\n        self.push(x)"
    with pytest.raises(tool_errors.ToolError) as exc:
        d.dispatch(
            "apply_edit", {"path": "interp.py", "edits": [{"old_string": bad, "new_string": "y"}]}
        )
    msg = str(exc.value)
    assert "do NOT call read_file" in msg
    assert "whitespace/indentation" in msg
    # the verbatim correct text is present so the model can copy it
    assert "                x = self.pop()\n                self.push(x)" in msg


def test_apply_edit_mismatch_unrelated_falls_back_to_shape(tmp_path: pathlib.Path) -> None:
    """An old_string with no similar region gets the file's shape and is told to re-read."""
    cfg = _config(tmp_path)
    (tmp_path / "f.py").write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError) as exc:
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"old_string": "zzz\nqqq\nwww\nvvv", "new_string": "y"}]},
        )
    msg = str(exc.value)
    assert "File shape" in msg
    assert "Re-read" in msg


# --- OpenAI V4A "*** Begin Patch" format (GPT / gpt-oss family) ---------------


def test_apply_patch_v4a_update_without_path_arg(tmp_path: pathlib.Path) -> None:
    """A V4A patch with `path` omitted is parsed, its path derived, and its hunk applied."""
    cfg = _config(tmp_path)
    (tmp_path / "m.py").write_text("def f():\n    x = 1\n    return x\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = (
        "*** Begin Patch\n"
        "*** Update File: m.py\n"
        "@@ def f():\n"
        "     x = 1\n"
        "-    return x\n"
        "+    return x + 1\n"
        "*** End Patch"
    )
    out = d.dispatch("apply_patch", {"patch": patch}).to_wire()
    assert out["path"] == "m.py"
    assert (tmp_path / "m.py").read_text(
        encoding="utf-8"
    ) == "def f():\n    x = 1\n    return x + 1\n"


def test_apply_patch_v4a_add_file(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = "*** Begin Patch\n*** Add File: new.py\n+print(1)\n+print(2)\n*** End Patch"
    d.dispatch("apply_patch", {"patch": patch})
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "print(1)\nprint(2)\n"


def test_apply_patch_v4a_path_into_git_still_refused(tmp_path: pathlib.Path) -> None:
    """A derived path never bypasses the protected-path guard."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = "*** Begin Patch\n*** Add File: .git/hooks/pre-commit\n+#!/bin/sh\n+id\n*** End Patch"
    with pytest.raises(tool_errors.ToolError, match=r"\.git"):
        d.dispatch("apply_patch", {"patch": patch})


def test_apply_patch_unified_still_works_and_path_optional(tmp_path: pathlib.Path) -> None:
    """The unified-diff path also accepts an omitted `path`, derived from the `+++` header."""
    cfg = _config(tmp_path)
    (tmp_path / "x.py").write_text("a\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch", {"patch": "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+A\n"}
    ).to_wire()
    assert out["path"] == "x.py"
    assert (tmp_path / "x.py").read_text(encoding="utf-8") == "A\n"


def test_rejected_tool_emits_call_and_result_pair(tmp_path: pathlib.Path) -> None:
    """A guard-rejected tool still emits a tool.call and tool.result(ok=false) pair.

    The reason is dispatcher-owned, so a prompt injection cannot fake success.
    """
    import json

    from agent6.sessions import event_log

    cfg = _config(tmp_path)  # run_commands = "deny"
    logs = tmp_path / "logs.jsonl"
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, events=event_log.EventSink(logs))

    with pytest.raises(tool_errors.ToolError):  # run_command disabled by config -> guard reject
        d.dispatch("run_command", {"argv": ["echo", "hi"]})
    with pytest.raises(tool_errors.ToolError):  # unknown tool name -> guard reject
        d.dispatch("totally_unknown_tool", {})

    events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    calls = [e for e in events if e["type"] == "tool.call"]
    results = [e for e in events if e["type"] == "tool.result"]
    assert [e["name"] for e in calls] == ["run_command", "totally_unknown_tool"]
    assert [(e["name"], e["ok"]) for e in results] == [
        ("run_command", False),
        ("totally_unknown_tool", False),
    ]
    # Reasons come from the dispatcher's own guard messages, not model content.
    assert "not available" in results[0]["summary"]
    assert "Unknown tool" in results[1]["summary"]


@pytest.mark.parametrize(
    "reason", ["stop now", "abort", "check-in", "after turn", "plain steer", "now steer"]
)
def test_command_hand_back_distinguishes_operator_stop_from_checkin(
    tmp_path: pathlib.Path, reason: str, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """An operator-ended command must not reach the model or journal as a live background job."""
    import json

    from agent6.sessions import event_log, ipc

    root = tmp_path / "repo"
    root.mkdir()
    session_dir = tmp_path / "session"
    logs = session_dir / "logs.jsonl"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "allow"}, "harness": {"command_checkin_s": 10.0}}
    )
    d = build_dispatcher(
        root=root, config=cfg, session_dir=session_dir, events=event_log.EventSink(logs)
    )
    session = mock.Mock(spec=jail_session.JailSession)
    session.status_background.return_value = jail_session.BackgroundStatus(
        running=True, returncode=None, error=""
    )
    session.stop_background.return_value = jail_session.Stopped(
        returncode=-15, survivors=frozenset()
    )

    def read_capture(handle: str, *, offset: int, limit: int) -> jail_session.BackgroundRead:
        data = b"starting\nwarning\n"
        chunk = data[offset : offset + limit]
        return jail_session.BackgroundRead(
            data=chunk, next_offset=offset + len(chunk), size=len(data)
        )

    session.read_background.side_effect = read_capture
    stopped = reason in ("stop now", "abort")
    duration = 8.0 if stopped else 10.0

    def run(
        argv: tuple[str, ...],
        *,
        env: tuple[tuple[str, str], ...],
        timeout_s: float,
        checkin_s: float,
        interrupted: Callable[[], bool],
    ) -> kinds.BackgroundHandoff:
        assert argv == ("sleep", "40") and timeout_s == 0.0 and checkin_s == 10.0
        if reason == "abort":
            process.write_worker_pid(session_dir, os.getpid(), d.execution_id)
            assert ipc.submit_steer(session_dir, "abort", now=True)
        elif reason == "stop now":
            ipc.request_stop(session_dir, d.execution_id, now=True)
        elif reason == "after turn":
            ipc.request_stop(session_dir, d.execution_id)
        elif reason in ("plain steer", "now steer"):
            ipc.submit_steer(session_dir, "inspect the output", now=reason == "now steer")
        assert interrupted() is stopped
        return kinds.BackgroundHandoff(
            argv=argv,
            handle="42",
            stdout="starting\n",
            stderr="warning\n",
            duration_s=duration,
        )

    session.run.side_effect = run
    try:
        with mock.patch.object(
            d,
            "_command_access",
            dataclasses.replace(d._jail_access("run_command"), session=session),
        ):
            result = d.dispatch("run_command", {"argv": ["sleep", "40"]})
        out = result.to_wire()
        assert out.get("stopped_by_operator", False) is stopped
        assert out["stdout"] == "starting\n" and out["stderr"] == "warning\n"
        assert out["duration_s"] == duration and out["exec_failed"] is False
        read = d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()
        assert read["output"] == "starting\nwarning"
        events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
        command_result = next(
            e for e in events if e["type"] == "tool.result" and e["name"] == "run_command"
        )
        if stopped:
            assert out["returncode"] == -15
            assert "still_running" not in out and "background_id" not in out
            assert "operator's stop ended the command before it finished" in result.summary()
            assert read["state"] == "stopped" and read["still_running"] is False
            assert command_result["stopped_by_operator"] is True
            assert command_result["exit_code"] == -15 and "background_id" not in command_result
            assert command_result["summary"] == result.summary()
            assert not any(e["type"] == "command.backgrounded" for e in events)
        else:
            assert "stopped_by_operator" not in out
            assert out["returncode"] is None and out["still_running"] is True
            assert out["background_id"] == "bg1"
            assert command_result["background_id"] == "bg1"
            assert command_result["exit_code"] is None
            assert read["still_running"] is True
            assert any(e["type"] == "command.backgrounded" for e in events)
        assert command_result["stdout_tail"] == "starting\n"
        assert command_result["stderr_tail"] == "warning\n"
    finally:
        d.close()

    record = json.loads((session_dir / "shells" / "bg1" / "result.json").read_text())
    assert record["returncode"] == -15
    resumed = dispatch.ToolDispatcher(root=root, config=cfg, session_dir=session_dir)
    try:
        with pytest.raises(tool_errors.ToolError, match=r"earlier execution.*ended with it"):
            resumed.dispatch("read_background", {"id": "bg1", "wait_s": 0})
    finally:
        resumed.close()


def test_an_operator_stop_that_fails_stays_reachable_for_teardown(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A failed stop must not claim the command ended, and teardown must retry its cleanup."""
    from agent6.sessions import ipc

    session_dir = tmp_path / "session"
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    d = build_dispatcher(root=tmp_path, config=cfg, session_dir=session_dir)
    session_dir.mkdir(exist_ok=True)
    ipc.request_stop(session_dir, d.execution_id, now=True)
    session = mock.Mock(spec=jail_session.JailSession)
    session.run.return_value = kinds.BackgroundHandoff(
        argv=("sleep", "40"),
        handle="42",
        stdout="starting\n",
        stderr="",
        duration_s=8.0,
    )
    session.status_background.return_value = jail_session.BackgroundStatus(
        running=True, returncode=None, error=""
    )

    def read_capture(handle: str, *, offset: int, limit: int) -> jail_session.BackgroundRead:
        data = b"starting\n"
        chunk = data[offset : offset + limit]
        return jail_session.BackgroundRead(
            data=chunk, next_offset=offset + len(chunk), size=len(data)
        )

    session.read_background.side_effect = read_capture
    session.stop_background.side_effect = [
        jail_session.Stopped(returncode=-15, survivors=frozenset({777})),
        jail_session.Stopped(returncode=-15, survivors=frozenset()),
    ]
    try:
        with (
            mock.patch.object(
                d,
                "_command_access",
                dataclasses.replace(d._jail_access("run_command"), session=session),
            ),
            pytest.raises(tool_errors.ToolError, match=r"operator's stop.*777"),
        ):
            d.dispatch("run_command", {"argv": ["sleep", "40"]})
        read = d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()
        assert read["state"] == "stop failed" and "777" in read["detail"]
        assert read["output"] == "starting"
    finally:
        d.close()
    roster = d.dispatch("read_background", {}).to_wire()["shells"]
    assert "stopped" in str(roster) and "stop failed" not in str(roster)


def test_run_command_result_carries_its_outcome_as_data(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """A command's tool.result carries its exit code, timing and cut tails; others their summary."""
    import json

    from agent6.sessions import event_log

    cfg = _config_with_run_commands(tmp_path, "allow")  # skip the approval prompt
    logs = tmp_path / "logs.jsonl"
    d = build_dispatcher(root=tmp_path, config=cfg, events=event_log.EventSink(logs))

    def _fake_run_argv(argv: object, **kw: object) -> object:

        return tools_results.ExecResult(
            returncode=1,
            stdout="OUT-X" * 500,
            stderr="ERR-Y" * 500,
            duration_s=0.1,
            exec_failed=False,
        )

    monkeypatch.setattr(command_tools, "run_argv_in_jail", _fake_run_argv)
    d.dispatch("run_command", {"argv": ["echo", "hi"]})
    (tmp_path / "f.txt").write_text("hi", encoding="utf-8")
    d.dispatch("read_file", {"path": "f.txt"})

    results = [
        e
        for e in (json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines())
        if e["type"] == "tool.result"
    ]
    run = next(e for e in results if e["name"] == "run_command")
    assert run["ok"] is True  # the handler returned; the command's failure is its exit code
    assert run["exit_code"] == 1 and run["duration_s"] == 0.1
    assert run["timed_out"] is False and run["exec_failed"] is False
    assert "background_id" not in run and "stopped_by_operator" not in run
    assert run["stdout_tail"].startswith("OUT-X") and len(run["stdout_tail"]) == 2000
    assert run["stderr_tail"].startswith("ERR-Y") and len(run["stderr_tail"]) == 2000
    assert run["stdout_truncated"] is True and run["stderr_truncated"] is True
    read = next(e for e in results if e["name"] == "read_file")
    assert "stdout_tail" not in read and "stderr_tail" not in read  # non-exec
    assert "exit_code" not in read and "duration_s" not in read
    # read_file carries its own excerpt instead: a head preview + the true
    # line count, so a transcript can show what was read.
    assert read["head_tail"] == "hi"
    assert read["lines_total"] == 1


@pytest.mark.needs_namespaces
def test_extra_read_paths_reach_the_command_policy(tmp_path: pathlib.Path) -> None:
    # sandbox.extra_read_paths must reach the JailPolicy as extra_ro_paths, so a
    # project whose toolchain/interpreter lives outside the repo (e.g. a conda
    # env at /opt) is usable under `partial`/`full`.
    from agent6.config import model as config_model

    body = _VALID_TOML.replace(
        'run_commands = "deny"',
        'run_commands = "allow"\nextra_read_paths = ["/opt/miniconda3"]',
    )
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    cfg = config_model.load_config(p)
    access = session_runtime.prepare_local_execution(cfg, tmp_path, "full")
    try:
        assert "/opt/miniconda3" in {str(path) for path in access.policy.extra_ro_paths}
    finally:
        access.close()


@pytest.mark.needs_namespaces
@pytest.mark.needs_namespaces
def test_extra_write_paths_reach_the_command_policy(tmp_path: pathlib.Path) -> None:
    # sandbox.extra_write_paths must reach the JailPolicy as extra_rw_paths (a
    # writable bind mount at the real location, so write implies read).
    from agent6.config import model as config_model

    body = _VALID_TOML.replace(
        'run_commands = "deny"',
        'run_commands = "allow"\nextra_write_paths = ["/var/cache/shared"]',
    )
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    cfg = config_model.load_config(p)
    access = session_runtime.prepare_local_execution(cfg, tmp_path, "full")
    try:
        assert "/var/cache/shared" in {str(path) for path in access.policy.extra_rw_paths}
    finally:
        access.close()


# --- stringified-JSON argument coercion --------------------------------------
# A weak model sends a structured argument as a JSON string (sometimes with
# trailing junk). The dispatcher parses the head and retries once instead of
# burning a round-trip on a validation error.


def test_stringified_edits_array_is_coerced(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.txt").write_text("old text\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    edits_str = '[{"old_string": "old text", "new_string": "new text"}]\n</invoke>'
    d.dispatch("apply_edit", {"path": "a.txt", "edits": edits_str})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new text\n"


def test_a_stringified_argument_with_a_regex_backslash_is_coerced(tmp_path: pathlib.Path) -> None:
    r"""A `\|` inside a JSON-string argument, an escape JSON does not define, is repaired.

    The call was refused ten times running in one session.
    """
    cfg = _config(tmp_path)
    (tmp_path / "a.txt").write_text("a\\|b\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch(
        "apply_edit",
        {"path": "a.txt", "edits": '[{"old_string": "a\\|b", "new_string": "c"}]'},
    )
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "c\n"


def test_stringified_coercion_surfaces_original_error_when_wrong(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    # Parses as JSON but has the wrong inner shape: re-validation fails and the
    # original tuple_type error (not the retry's) reaches the caller.
    with pytest.raises(tool_errors.ToolError, match="edits: expected an array"):
        d.dispatch("apply_edit", {"path": "a.txt", "edits": '[{"nope": 1}]'})


def test_non_json_string_still_fails_validation(tmp_path: pathlib.Path) -> None:
    """The tuple error names a JSON form; a model that read pydantic's resent the same string."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="edits: expected an array"):
        d.dispatch("apply_edit", {"path": "a.txt", "edits": "not json at all"})
    with pytest.raises(tool_errors.ToolError, match="one edit, or `edits`"):
        d.dispatch("apply_edit", {"path": "a.txt", "edits": []})


def test_a_stringified_argument_past_the_parse_limit_fails_validation(
    tmp_path: pathlib.Path,
) -> None:
    """A string argument nested past the parse limit is not coerced; it raised RecursionError."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    deep = "[" * 100_000 + "]" * 100_000
    with pytest.raises(tool_errors.ToolError, match="edits: expected an array"):
        d.dispatch("apply_edit", {"path": "a.txt", "edits": deep})


def test_under_system_root_classifies_bin_dirs() -> None:
    from agent6.sandbox import tool_paths

    assert tool_paths._under_system_root(
        pathlib.Path("/usr/local/bin")
    )  # under a mounted system root
    assert tool_paths._under_system_root(pathlib.Path("/usr/bin"))
    assert not tool_paths._under_system_root(pathlib.Path("/opt/pipx/venvs/uv/bin"))  # pipx target
    assert not tool_paths._under_system_root(pathlib.Path("/home/x/.local/bin"))


def test_operator_tool_paths_extends_path_and_mounts_are_nonsystem() -> None:
    from agent6.sandbox import tool_paths

    path, mounts = tool_paths.operator_tool_paths()
    # PATH always starts with the jail baseline, then any standard bin dirs.
    assert path.startswith("/usr/bin:/bin")
    # Mounts are only dirs OUTSIDE the system roots (those are already mounted via
    # /usr); a system dir here would be a redundant/failing re-bind.
    for m in mounts:
        assert not tool_paths._under_system_root(m), m
        assert m.is_dir()


def test_regular_path_tools_do_not_grant_the_install_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regular PATH tool grants neither its install root nor sibling credentials."""
    from agent6.sandbox import tool_paths

    root = tmp_path / "x"
    bins = root / "bin"
    bins.mkdir(parents=True)
    (bins / "tool").touch()
    (root / "credentials.toml").touch()
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    _, mounts = tool_paths.operator_tool_paths()

    assert mounts == (bins,)
    assert tool_paths.operator_tool_mounts() == (tool_paths.ToolMount(bins, on_path=True),)


@pytest.mark.parametrize("path_subdir", [None, ".", "bin", "other/bin"])
def test_linked_tool_widens_only_roots_without_path_directories(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path_subdir: str | None
) -> None:
    """A linked bin tool widens its grant only when its root contains no PATH directory."""
    from agent6.sandbox import tool_paths

    bins = tmp_path / "pathdir"
    bins.mkdir()
    root = tmp_path / "y"
    target = root / "bin" / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    link = bins / "py"
    link.symlink_to(target)
    path_dirs = [bins]
    if path_subdir is not None:
        path_dir = root / path_subdir
        path_dir.mkdir(parents=True, exist_ok=True)
        path_dirs.append(path_dir)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: tuple(path_dirs))

    _, mounts = tool_paths.operator_tool_paths()

    grant = root if path_subdir is None else target.parent
    assert mounts == tuple(sorted({*path_dirs, grant}))
    mount = next(m for m in tool_paths.operator_tool_mounts() if m.path == grant)
    assert mount.links == (tool_paths.ToolLink(link),)


@pytest.mark.parametrize("target_kind", ["plain", "directory-link", "shim-chain"])
def test_linked_tool_keeps_directory_links_visible(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, target_kind: str
) -> None:
    """Keep the directory link in the grant without widening a plain install target."""
    from agent6.sandbox import tool_paths

    bins = tmp_path / "pathdir"
    bins.mkdir()
    pythons = tmp_path / "data" / "python"
    root = pythons / "cpython-3.12.13-linux"
    target = root / "bin" / "py"
    target.parent.mkdir(parents=True)
    target.touch()
    directory = pythons / "cpython-3.12-linux"
    directory.symlink_to(root.name, target_is_directory=True)
    shim = bins / "py"
    if target_kind == "plain":
        shim.symlink_to(target)
    elif target_kind == "directory-link":
        shim.symlink_to(directory / "bin" / "py")
    else:
        launcher = tmp_path / "data" / "launcher"
        launcher.symlink_to(f"python/{directory.name}/bin/py")
        shim.symlink_to("../data/launcher")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    path, mounts = tool_paths.operator_tool_paths()

    grant = root if target_kind == "plain" else pythons
    assert mounts == tuple(sorted((bins, grant)))
    assert str(grant) not in path.split(":")


@pytest.mark.parametrize("linked", [False, True])
def test_operator_tool_paths_grants_uv_python_only_through_a_shim(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, linked: bool
) -> None:
    """An interpreter needs a PATH shim, not a grant of every uv Python installation."""
    from agent6.sandbox import tool_paths

    home = tmp_path / "home"
    bins = home / ".local" / "bin"
    bins.mkdir(parents=True)
    data = home / ".local" / "share"
    pythons = data / "uv" / "python"
    root = pythons / "cpython-3.12"
    target = root / "bin" / "python3.12"
    target.parent.mkdir(parents=True)
    target.touch()
    other = pythons / "cpython-3.13"
    other.mkdir()
    shim = bins / "python3.12"
    if linked:
        shim.symlink_to(target)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))

    path, mounts = tool_paths.operator_tool_paths()

    assert mounts == tuple(sorted((bins, root) if linked else (bins,)))
    assert str(root) not in path.split(":")
    if linked:
        mount = next(m for m in tool_paths.operator_tool_mounts() if m.path == root)
        assert mount.links == (tool_paths.ToolLink(shim),)


def test_tool_mounts_have_no_uv_specific_description() -> None:
    """Tool discovery and its documentation must not describe a uv-specific grant."""
    repo = pathlib.Path(__file__).resolve().parents[2]
    for directory, suffix in (("src", ".py"), ("docs", ".md")):
        for path in (repo / directory).rglob(f"*{suffix}"):
            assert "uv-managed interpreters" not in path.read_text(encoding="utf-8"), path


def test_ask_user_accepts_flat_single_question(tmp_path: pathlib.Path) -> None:
    # A model that sends a lone question flat (not wrapped in `questions`) still works.
    cfg = _config(tmp_path)

    def questioner(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        answers = tuple(q.options[0] if q.options else "typed" for q in request.questions)
        return operator_prompts.QuestionAnswer(answers, "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path, config=cfg, prompts=operator_prompts.OperatorPrompts(questioner=questioner)
    )
    out = d.dispatch(
        "ask_user", {"question": "Which theme?", "options": ["dark", "light"]}
    ).to_wire()
    assert out == {"id": "question-1", "status": "answered", "answers": ["dark"]}


@pytest.mark.parametrize(("isolation", "protected"), [("full", True), ("partial", False)])
@pytest.mark.needs_namespaces
def test_git_reaches_the_jail_as_a_protect_path_only_under_full(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, protected: bool
) -> None:
    """`protect_git` is a read-only bind, so it needs a mount namespace.

    The threat is real on `partial` too -- a jailed command can plant a
    `filter.<n>.clean` in .git/config with a matching .gitattributes, and
    agent6's own host-side auto-commit (`git add -A`, run OUTSIDE the jail)
    then executes it. But Landlock cannot express the protection: a grant on a
    directory is recursive and stacked rulesets only intersect, so denying
    `.git` means not granting the workspace root either -- which denied every
    `touch`/`mkdir` at the root. `partial` warns instead, and an explicitly-set
    `protect_git = "on"` refuses to run there.
    """
    (tmp_path / ".git").mkdir()
    cfg = _config_with_run_commands(tmp_path, "allow")
    access = session_runtime.prepare_local_execution(cfg, tmp_path, isolation)
    try:
        protect = access.policy.extra_protect_paths
    finally:
        access.close()
    assert ((tmp_path / ".git").resolve() in protect) is protected


def test_every_jail_tool_answers_to_run_commands(tmp_path: pathlib.Path) -> None:
    """run_verify_command answers to the same knob as run_command.

    Its argv is inferred from a file the model can edit whenever it is not configured.
    """
    gated = {"run_command", "run_verify_command", "stop_background"}
    denied = dispatch.ToolDispatcher(
        root=tmp_path, config=_config_with_run_commands(tmp_path, "deny")
    )
    assert gated.isdisjoint(denied.available_tool_names())
    for name in sorted(gated):
        with pytest.raises(tool_errors.ToolError, match="run_commands"):
            denied.dispatch(name, {"argv": ["true"], "id": "bg1"})
    allowed = dispatch.ToolDispatcher(
        root=tmp_path, config=_config_with_run_commands(tmp_path, "allow")
    )
    assert gated <= set(allowed.available_tool_names())


def test_ask_prompts_before_the_verify_gate_runs(tmp_path: pathlib.Path) -> None:
    """Under `ask` the operator approves the verify command like any other; a refusal denies it."""
    asked: list[str] = []

    def refuse(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=_config_with_run_commands(tmp_path, "ask"),
        prompts=operator_prompts.OperatorPrompts(approver=refuse),
    )
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch("run_verify_command", {})
    assert asked and asked[0].startswith("Allow run_verify_command: true")


def test_operator_tool_paths_never_mounts_agent6s_own_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool symlink must not drag agent6's private dirs into the jail."""
    from agent6.sandbox import tool_paths

    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local" / "state"))

    private = {
        "cfg": home / ".config" / "agent6",
        "state": home / ".local" / "state" / "agent6" / "repo-1",
        "ordinary": home / "tools" / "bin",
    }
    for name, d in private.items():
        d.mkdir(parents=True)
        exe = d / f"{name}-tool"
        exe.write_text("#!/bin/sh\n", encoding="utf-8")
        exe.chmod(0o755)
        (bin_dir / f"link-{name}").symlink_to(exe)

    _, mounts = tool_paths.operator_tool_paths()

    assert private["cfg"] not in mounts, "a symlink mounted the dir holding secrets.toml"
    assert private["state"] not in mounts, "a symlink mounted the per-repo state dir"
    # The converse, so the fix cannot degrade into "mount nothing": an ordinary
    # tool dir a symlink resolves into is still mounted.
    assert home / "tools" in mounts, "a legitimate tool mount was dropped"


def test_a_tool_mount_never_contains_a_private_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test above pins mounts INSIDE a private dir; containment fails the other way round too.

    A symlink out to `<dir>/x.sh` mounts `<dir>` whole, and a `<dir>` holding the config dir
    grants secrets.toml from above.
    """
    from agent6.sandbox import tool_paths

    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    holder = tmp_path / "xdg"  # not home and not an ancestor of it
    monkeypatch.setenv("XDG_CONFIG_HOME", str(holder / "agent6-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(holder / "agent6-state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(holder / "agent6-data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(holder / "agent6-cache"))
    (holder / "agent6-config" / "agent6").mkdir(parents=True, exist_ok=True)

    target = holder / "x.sh"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    target.chmod(0o755)
    (bin_dir / "x").symlink_to(target)

    _, mounts = tool_paths.operator_tool_paths()
    assert holder not in mounts, "a mount containing the config dir grants secrets.toml"


def test_home_and_its_ancestors_are_never_tool_mounts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink whose parent is $HOME or an ancestor of it is refused.

    $HOME holds ~/.ssh and every credential the operator owns.
    """
    from agent6.sandbox import tool_paths

    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(elsewhere / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(elsewhere / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(elsewhere / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(elsewhere / "cache"))

    for name, target_dir in {"home-tool": home, "ancestor-tool": tmp_path}.items():
        target = target_dir / f"{name}.sh"
        target.write_text("#!/bin/sh\n", encoding="utf-8")
        target.chmod(0o755)
        (bin_dir / name).symlink_to(target)

    _, mounts = tool_paths.operator_tool_paths()
    assert home not in mounts, "a symlink to ~/x.sh mounted the whole home dir"
    assert tmp_path not in mounts, "a symlink target above home mounted homes ancestor"


def test_edit_tools_name_a_directory_like_their_siblings_do(tmp_path: pathlib.Path) -> None:
    """The edit tools on a directory say "Not a file", never an errno with a host path."""
    cfg = _config(tmp_path)
    (tmp_path / "adir").mkdir()
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)

    for tool, args in (
        ("apply_edit", {"path": "adir", "edits": [{"old_string": "a", "new_string": "b"}]}),
        ("apply_patch", {"path": "adir", "patch": "--- a/adir\n+++ b/adir\n"}),
    ):
        with pytest.raises(tool_errors.ToolError) as exc:
            d.dispatch(tool, args)
        assert "Not a file: adir" in str(exc.value), f"{tool}: {exc.value}"
        assert "Errno" not in str(exc.value), f"{tool} leaked an errno: {exc.value}"


def test_read_file_refuses_a_binary_file_as_its_description_promises(
    tmp_path: pathlib.Path,
) -> None:
    """read_file refuses a file with a NUL byte, keeping the description's binary promise.

    Only UnicodeDecodeError was caught, so a NUL-bearing file that decoded went into the transcript.
    """
    cfg = _config(tmp_path)
    (tmp_path / "b.bin").write_bytes(b"text\x00\x01more\n")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)

    with pytest.raises(tool_errors.ToolError, match="binary"):
        d.dispatch("read_file", {"path": "b.bin"})

    # The converse: ordinary text still reads.
    (tmp_path / "ok.txt").write_text("hello\n", encoding="utf-8")
    assert d.dispatch("read_file", {"path": "ok.txt"}).to_wire()["content"] == "hello\n"


def test_apply_patch_multi_file_v4a(tmp_path: pathlib.Path) -> None:
    """A multi-file V4A patch applies every file all-or-nothing.

    SWE-bench transcripts showed models looping on the one-file-per-call rejection.
    """
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("p\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "patch": (
                "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                "*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
            ),
        },
    ).to_wire()
    assert out["files"] == [
        {"path": "a.py", "bytes_written": 2},
        {"path": "b.py", "bytes_written": 2},
    ]
    assert out["path"] == "a.py" and out["bytes_written"] == 4
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "y\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "q\n"


def test_apply_patch_multi_file_unified_diff_git(tmp_path: pathlib.Path) -> None:
    """git-style multi-file unified diffs split at `diff --git` boundaries."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "patch": (
                "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x\n+y\n"
                "diff --git a/new.py b/new.py\n--- /dev/null\n+++ b/new.py\n"
                "@@ -0,0 +1 @@\n+fresh\n"
            ),
        },
    ).to_wire()
    assert [f["path"] for f in out["files"]] == ["a.py", "new.py"]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "y\n"
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "fresh\n"


def test_apply_patch_multi_file_is_all_or_nothing(tmp_path: pathlib.Path) -> None:
    """A context miss in the SECOND file leaves the first unwritten."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("DIFFERENT\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"b\.py"):
        d.dispatch(
            "apply_patch",
            {
                "patch": (
                    "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                    "*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
                ),
            },
        )
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x\n"


def test_apply_patch_multi_file_protected_second_file_writes_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """The protected-path guard runs per file before any write; a .git target refuses the call."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"\.git"):
        d.dispatch(
            "apply_patch",
            {
                "patch": (
                    "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                    "*** Add File: .git/hooks/pre-commit\n+#!/bin/sh\n*** End Patch"
                ),
            },
        )
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x\n"


def test_apply_patch_multi_file_path_arg_rejected(tmp_path: pathlib.Path) -> None:
    """`path` cannot name the target of a multi-file patch."""
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="ambiguous"):
        d.dispatch(
            "apply_patch",
            {
                "path": "a.py",
                "patch": (
                    "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                    "*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
                ),
            },
        )


def test_apply_patch_deletes_a_file(tmp_path: pathlib.Path) -> None:
    """A patch deletes a file: unified `+++ /dev/null` asserts the content, V4A deletes by name."""
    cfg = _config(tmp_path)
    (tmp_path / "gone.py").write_text("a\nb\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {"patch": "--- a/gone.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"},
    ).to_wire()
    assert out == {"path": "gone.py", "bytes_written": 0, "deleted": ["gone.py"]}
    assert not (tmp_path / "gone.py").exists()


def test_apply_patch_v4a_delete_in_multi_file(tmp_path: pathlib.Path) -> None:
    """An update + a delete in one V4A patch apply all-or-nothing."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "old.py").write_text("junk\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "patch": (
                "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                "*** Delete File: old.py\n*** End Patch"
            ),
        },
    ).to_wire()
    assert out["files"] == [{"path": "a.py", "bytes_written": 2}]
    assert out["deleted"] == ["old.py"]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "y\n"
    assert not (tmp_path / "old.py").exists()


def test_multi_file_patch_path_is_the_first_target_when_it_is_deleted(
    tmp_path: pathlib.Path,
) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "old.py").write_text("junk\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "patch": (
                "*** Begin Patch\n*** Delete File: old.py\n"
                "*** Update File: a.py\n@@\n-x\n+y\n*** End Patch"
            ),
        },
    ).to_wire()
    assert out == {
        "path": "old.py",
        "bytes_written": 2,
        "files": [{"path": "a.py", "bytes_written": 2}],
        "deleted": ["old.py"],
    }


def test_apply_patch_delete_missing_file_refused(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="no such file"):
        d.dispatch(
            "apply_patch",
            {"patch": "*** Begin Patch\n*** Delete File: ghost.py\n*** End Patch"},
        )


def test_apply_patch_delete_protected_path_refused(tmp_path: pathlib.Path) -> None:
    """Deletion runs the same protected-path guard as writes."""
    cfg = _config(tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match=r"\.git"):
        d.dispatch(
            "apply_patch",
            {"patch": "*** Begin Patch\n*** Delete File: .git/config\n*** End Patch"},
        )
    assert (tmp_path / ".git" / "config").exists()


def test_apply_patch_multi_file_preview_concatenates(tmp_path: pathlib.Path) -> None:
    """preview=true over a multi-file patch returns every file's diff and writes nothing."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("p\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "preview": True,
            "patch": (
                "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                "*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
            ),
        },
    ).to_wire()
    assert out["preview"] is True
    assert out["files"] == ["a.py", "b.py"]
    assert "a/a.py" in out["diff"] and "a/b.py" in out["diff"]
    assert out["hunks"] == 2
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "p\n"


def test_apply_patch_multi_file_preview_reports_every_heal(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("    x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("p  \n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {
            "preview": True,
            "patch": (
                "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n"
                "*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
            ),
        },
    ).to_wire()
    assert out["healed"] == ["a.py ~indent", "b.py ~rstrip"]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "    x\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "p  \n"


def test_apply_patch_reports_heals_on_the_wire(tmp_path: pathlib.Path) -> None:
    """A healed hunk says so on the wire, so the model knows its context was off."""
    cfg = _config(tmp_path)
    (tmp_path / "a.py").write_text("def f():\n    a = 1\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch(
        "apply_patch",
        {"patch": ("*** Begin Patch\n*** Update File: a.py\n@@\n-a = 1\n+a = 10\n*** End Patch")},
    ).to_wire()
    assert out["healed"] == ["a.py ~indent"]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "def f():\n    a = 10\n"


def test_an_omitted_edit_kind_follows_the_pair_it_was_sent_with(tmp_path: pathlib.Path) -> None:
    """Small models send a bare {old_string, new_string}.

    An empty old_string can only mean "write this whole file", and defaulting it to `replace`
    refused the natural write-a-new-file call forever: a live `machine create` spent three attempts
    on it and stopped on the tool-error streak.

    It resolves to `create`, never `overwrite`, so a model that thinks a file
    is new still cannot clobber one that exists.
    """
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)

    d.dispatch("apply_edit", {"path": "new.py", "edits": [{"new_string": "x = 1\n"}]})
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "x = 1\n"

    # ... and the same call over an existing file refuses rather than clobbering
    with pytest.raises(tool_errors.ToolError, match="already exists"):
        d.dispatch("apply_edit", {"path": "new.py", "edits": [{"new_string": "y = 2\n"}]})
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "x = 1\n"

    # a non-empty old_string still means a replace
    d.dispatch(
        "apply_edit", {"path": "new.py", "edits": [{"old_string": "x = 1", "new_string": "z = 3"}]}
    )
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "z = 3\n"


def test_two_patch_sections_over_one_file_are_refused(tmp_path: pathlib.Path) -> None:
    """Two sections over one file apply in sequence, each against the previous result.

    Staged against the on-disk file, the earlier edit vanished while the result reported it
    applied and double-counted its bytes.
    """
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    (tmp_path / "m.py").write_text("A = 1\nB = 2\nC = 3\nD = 4\nE = 5\n", encoding="utf-8")
    patch = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -1,3 +1,3 @@\n A = 1\n-B = 2\n+B = 22\n C = 3\n"
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -3,3 +3,3 @@\n C = 3\n-D = 4\n+D = 44\n E = 5\n"
    )

    with pytest.raises(tool_errors.ToolError, match="appears in 2 sections"):
        d.dispatch("apply_patch", {"patch": patch})

    assert (tmp_path / "m.py").read_text(encoding="utf-8") == "A = 1\nB = 2\nC = 3\nD = 4\nE = 5\n"

    # The preview shows what the apply would do, so it refuses the same patch
    # instead of previewing a diff whose second section reads the ORIGINAL.
    with pytest.raises(tool_errors.ToolError, match="appears in 2 sections"):
        d.dispatch("apply_patch", {"patch": patch, "preview": True})

    # And the count names the repeated file, not the patch's section total.
    three = patch + ("diff --git a/o.py b/o.py\n--- /dev/null\n+++ b/o.py\n@@ -0,0 +1 @@\n+O = 1\n")
    with pytest.raises(tool_errors.ToolError, match=r"m\.py appears in 2 sections"):
        d.dispatch("apply_patch", {"patch": three})

    # By its repo path: two `m.py` under different directories are two files,
    # and a basename cannot tell the model which one it repeated.
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
    nested = (
        "diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n"
        "@@ -1,3 +1,3 @@\n A = 1\n-B = 2\n+B = 22\n C = 3\n"
    ) * 2
    with pytest.raises(tool_errors.ToolError, match=r"pkg/m\.py appears in 2 sections"):
        d.dispatch("apply_patch", {"patch": nested})


def test_a_patch_write_that_fails_part_way_names_what_changed(tmp_path: pathlib.Path) -> None:
    """The writes are all-or-nothing, like the staging.

    A second file the process could not write reported a failure over a first file already
    rewritten.
    """
    import os

    if os.geteuid() == 0:
        pytest.skip("root writes through a read-only mode")
    cfg = _config(tmp_path)
    (tmp_path / "one.txt").write_text("original one\n", encoding="utf-8")
    (tmp_path / "locked.txt").write_text("locked original\n", encoding="utf-8")
    (tmp_path / "locked.txt").chmod(0o444)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = (
        "diff --git a/one.txt b/one.txt\n--- a/one.txt\n+++ b/one.txt\n"
        "@@ -1,1 +1,1 @@\n-original one\n+PATCHED ONE\n"
        "diff --git a/locked.txt b/locked.txt\n--- a/locked.txt\n+++ b/locked.txt\n"
        "@@ -1,1 +1,1 @@\n-locked original\n+PATCHED LOCKED\n"
    )
    with pytest.raises(tool_errors.ToolError, match=r"locked\.txt.*already changed: one\.txt"):
        d.dispatch("apply_patch", {"patch": patch})
    assert (tmp_path / "one.txt").read_text(encoding="utf-8") == "PATCHED ONE\n"


def test_the_edit_tools_refuse_a_file_past_the_read_cap(tmp_path: pathlib.Path) -> None:
    """The edit tools refuse a file over MAX_READ_CHARS, never truncate it.

    Read whole, one `apply_edit` over a file a jailed command had made OOM-crashed the agent; a
    partial read must not become a whole-file write.
    """
    from agent6.tools import fs_tools

    cfg = _config(tmp_path)
    (tmp_path / "big.txt").write_text("x" * (fs_tools.MAX_READ_CHARS + 1), encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    with pytest.raises(tool_errors.ToolError, match="larger than the edit tools take"):
        d.dispatch(
            "apply_edit", {"path": "big.txt", "edits": [{"old_string": "x", "new_string": "y"}]}
        )


def test_list_dir_caps_a_huge_listing_and_says_so(tmp_path: pathlib.Path) -> None:
    """A directory listing caps and marks like every sibling result."""
    cfg = _config(tmp_path)
    big = tmp_path / "vendored"
    big.mkdir()
    for i in range(schema.LIST_DIR_CAP + 1):
        (big / f"f{i:05d}").write_text("", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("list_dir", {"path": "vendored"}).to_wire()
    assert len(out["entries"]) == schema.LIST_DIR_CAP
    assert out["truncated"] is True


def test_sizes_on_the_wire_are_bytes(tmp_path: pathlib.Path) -> None:
    """`size`, `bytes_written` and the "N bytes" summary count bytes, not characters."""
    cfg = _config(tmp_path)
    (tmp_path / "u.txt").write_text("é" * 10 + "\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    read = d.dispatch("read_file", {"path": "u.txt"})
    assert read.to_wire()["size"] == 21 and "21 bytes" in read.summary()
    patch = "--- a/u.txt\n+++ b/u.txt\n@@ -1,1 +1,1 @@\n-" + "é" * 10 + "\n+" + "é" * 10 + "!\n"
    preview = d.dispatch("apply_patch", {"patch": patch, "preview": True}).to_wire()
    assert preview["bytes_after"] == 22
    written = d.dispatch("apply_patch", {"patch": patch}).to_wire()
    assert written["bytes_written"] == 22


def test_the_argument_preview_clips_at_every_depth() -> None:
    """The `tool.call` preview clips nested strings, not just top-level ones.

    An apply_edit's `new_string` wrote a whole file into the durable event log per call.
    """
    from agent6.tools import result_format

    out = result_format.truncate_args(
        {"path": "a.py", "edits": [{"old_string": "x", "new_string": "y" * 5000}]}
    )
    clipped = out["edits"][0]["new_string"]
    assert len(clipped) < 300 and clipped.endswith("… (5000 chars)")
    assert out["path"] == "a.py"


def test_a_patch_refused_by_path_safety_part_way_names_what_changed(tmp_path: pathlib.Path) -> None:
    """A path-safety refusal mid-write reports what was already changed, like an OSError."""
    cfg = _config(tmp_path)
    (tmp_path / "a.txt").write_text("original a\n", encoding="utf-8")
    (tmp_path / "blocker.txt").write_text("a file, not a dir\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = (
        "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n"
        "@@ -1,1 +1,1 @@\n-original a\n+PATCHED A\n"
        "diff --git a/blocker.txt/new.txt b/blocker.txt/new.txt\n"
        "--- /dev/null\n+++ b/blocker.txt/new.txt\n"
        "@@ -0,0 +1,1 @@\n+new under a file\n"
    )
    with pytest.raises(
        tool_errors.ToolError, match=r"blocker\.txt/new\.txt.*already changed: a\.txt"
    ):
        d.dispatch("apply_patch", {"patch": patch})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "PATCHED A\n"


def test_a_patch_over_a_crlf_file_reports_the_bytes_on_disk(tmp_path: pathlib.Path) -> None:
    """bytes_written measures the CRLF text the write put on disk."""
    cfg = _config(tmp_path)
    (tmp_path / "w.txt").write_bytes(b"one\r\ntwo\r\n")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    patch = (
        "diff --git a/w.txt b/w.txt\n--- a/w.txt\n+++ b/w.txt\n@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
    )
    out = d.dispatch("apply_patch", {"patch": patch}).to_wire()
    assert (tmp_path / "w.txt").read_bytes() == b"one\r\nTWO\r\n"
    assert out["bytes_written"] == len(b"one\r\nTWO\r\n")


def test_a_preview_over_a_crlf_file_counts_the_bytes_the_apply_writes(
    tmp_path: pathlib.Path,
) -> None:
    """Preview's byte counts measure the CRLF text the write would put on disk."""
    cfg = _config(tmp_path)
    (tmp_path / "w.txt").write_bytes(b"one\r\ntwo\r\n")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    edit = {"kind": "replace", "old_string": "two", "new_string": "TWO"}
    seen = d.dispatch("apply_edit", {"path": "w.txt", "edits": [edit], "preview": True}).to_wire()
    d.dispatch("apply_edit", {"path": "w.txt", "edits": [edit]})
    assert seen["bytes_before"] == len(b"one\r\ntwo\r\n")
    assert seen["bytes_after"] == len((tmp_path / "w.txt").read_bytes()) == len(b"one\r\nTWO\r\n")


def test_an_edit_or_patch_result_names_the_paths_it_wrote(tmp_path: pathlib.Path) -> None:
    """The journal's tool.call names the files a patch wrote.

    The clipped args preview named none; a resume needs them to tell the run's own untracked
    files from the operator's.
    """
    import json

    from agent6.sessions import event_log

    cfg = _config(tmp_path)
    logs = tmp_path / "logs.jsonl"
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, events=event_log.EventSink(logs))
    d.dispatch(
        "apply_edit",
        {"path": "a.txt", "edits": [{"kind": "create", "old_string": "", "new_string": "a\n"}]},
    )
    patch = "diff --git a/b.txt b/b.txt\n--- /dev/null\n+++ b/b.txt\n@@ -0,0 +1 @@\n+b\n"
    d.dispatch("apply_patch", {"patch": patch})
    events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    results = [e for e in events if e["type"] == "tool.result"]
    assert [e.get("paths") for e in results] == [["a.txt"], ["b.txt"]]
    gone = "diff --git a/b.txt b/b.txt\n--- a/b.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-b\n"
    d.dispatch("apply_patch", {"patch": gone})
    last = json.loads(logs.read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "tool.result" and last.get("paths") == []  # a deletion wrote nothing


def test_a_too_long_array_is_named_in_json_words() -> None:
    """The size error names a JSON array, not pydantic's tuple."""
    with pytest.raises(pydantic.ValidationError) as info:
        schema.AskUserInput.model_validate({"questions": [{"question": f"q{i}"} for i in range(9)]})
    assert arguments.invalid_arguments(info.value) == (
        "invalid arguments: questions: expected at most 8 items in the array"
    )


def test_apply_edit_takes_one_edit_flat_the_way_the_claude_code_edit_tool_does(
    tmp_path: pathlib.Path,
) -> None:
    """The flat pair is one edit, `edits` carries several, and both or neither is refused.

    Sonnet on the Claude Code backend sent `edits` as a JSON string three times in one run, its
    own Edit tool being flat; an omitted old_string creates and only `path` stays required.
    """
    cfg = _config(tmp_path)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d.dispatch("apply_edit", {"path": "a.txt", "old_string": "x", "new_string": "y"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "y\n"
    d.dispatch("apply_edit", {"path": "b.txt", "new_string": "fresh\n"})
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "fresh\n"
    with pytest.raises(tool_errors.ToolError, match="not both"):
        d.dispatch(
            "apply_edit",
            {
                "path": "a.txt",
                "old_string": "y",
                "new_string": "z",
                "edits": [{"old_string": "y", "new_string": "q"}],
            },
        )
    with pytest.raises(tool_errors.ToolError, match="one edit, or `edits`"):
        d.dispatch("apply_edit", {"path": "a.txt"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "y\n"
    assert schema.wire_schema(schema.ApplyEditInput)["required"] == ["path"]


def test_a_bare_dispatchers_tree_is_unmeasured_when_heads_commit_does_not_read(
    tmp_path: pathlib.Path,
) -> None:
    """HEAD's missing commit read as an unborn branch, so the tree seeded from an empty index."""
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("tracked\n", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
    sha = git("rev-parse", "HEAD")
    (tmp_path / ".git" / "objects" / sha[:2] / sha[2:]).unlink()
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    assert d._verification_tree() == ""


def test_a_bare_dispatchers_tree_omits_hidden_paths(tmp_path: pathlib.Path) -> None:
    """Hidden paths are out of a bare dispatcher's identity; its own new files are in."""
    import subprocess

    cfg = _config(tmp_path)
    cfg = cfg.model_copy(
        update={
            "sandbox": cfg.sandbox.model_copy(update={"hide_paths": (str(tmp_path / "secrets"),)})
        }
    )
    subprocess.run(["git", "init", "-q", "-b", "main", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("tracked\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "-m",
            "a",
        ],
        check=True,
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    before = d._verification_tree()
    assert before
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "key").write_text("s3cret\n", encoding="utf-8")
    assert d._verification_tree() == before
    blob = subprocess.run(
        ["git", "-C", str(tmp_path), "hash-object", "secrets/key"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert (
        subprocess.run(["git", "-C", str(tmp_path), "cat-file", "-e", blob], check=False).returncode
        != 0
    )
    (tmp_path / "scratch.txt").write_text("written during a verify\n", encoding="utf-8")
    assert d._verification_tree() != before


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"%PDF-1.7\n%%EOF", "application/pdf"),
        (
            bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
            ),
            "image/png",
        ),
        (bytes.fromhex("ffd8ffc0000b080001000101011100ffda0008010100003f003fffd9"), "image/jpeg"),
        (
            bytes.fromhex("47494638396101000100800000000000ffffff2c00000000010001000002024401003b"),
            "image/gif",
        ),
        (
            b"RIFF"
            + (18).to_bytes(4, "little")
            + b"WEBPVP8L"
            + (5).to_bytes(4, "little")
            + b"\x2f\x00\x00\x00\x00\x00",
            "image/webp",
        ),
    ],
)
@pytest.mark.parametrize("via_tool", [False, True])
def test_media_inspection_uses_content_not_extension(
    tmp_path: pathlib.Path, data: bytes, expected: str, via_tool: bool
) -> None:
    """Inspection and read_file deliver each static format regardless of its filename."""
    from agent6.tools import media_files

    if via_tool:
        (tmp_path / "wrong.txt").write_bytes(data)
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        result = d.dispatch("read_file", {"path": "wrong.txt"})
        assert result.attachment is not None
        attachment = result.attachment
        assert attachment.data == data and attachment.source_path == "wrong.txt"
        assert result.to_wire() == {
            "content": f"{attachment.summary()}; the {attachment.modality} is attached below"
        }
    else:
        attachment = media_files.inspect_media(data, "wrong.txt")
    assert attachment.media_type == expected


@pytest.mark.parametrize(
    "data",
    [
        b"\x89PNG\r\n\x1a\n",
        b"GIF89a",
        b"\xff\xd8\xff",
        b"RIFFxxxxWEBP",
        b"\x00other binary",
        bytes.fromhex(
            "47494638396101000100800000000000ffffff2c00000000010001000002024401002c00000000010001000002024401003b"
        ),
    ],
)
def test_media_inspection_refuses_malformed_or_animated_files(data: bytes) -> None:
    """Invalid containers and multiple GIF frames refuse instead of reaching an upstream decoder."""
    from agent6.tools import media_files

    with pytest.raises(tool_errors.ToolError, match="jailed command"):
        media_files.inspect_media(data, "page.png")


def test_media_reads_ignore_a_limit_and_refuse_a_later_page(tmp_path: pathlib.Path) -> None:
    """A model's habitual `limit` still delivers media; a page other than the first refuses."""
    from agent6.tools import media_files

    data = b"%PDF-1.7\n%%EOF"
    with pytest.raises(tool_errors.ToolError, match="page of media"):
        media_files.inspect_media(data, "p.pdf", start_line=2)
    (tmp_path / "p.pdf").write_bytes(data)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError, match="page of media"):
        d.dispatch("read_file", {"path": "p.pdf", "start_line": 2})
    delivered = d.dispatch("read_file", {"path": "p.pdf", "start_line": 1, "limit": 1})
    assert delivered.attachment is not None and delivered.attachment.media_type == "application/pdf"


@pytest.mark.parametrize(
    "data", [b"\x89PNG\r\n\x1a\n", b"GIF89a", b"\xff\xd8\xff", b"RIFFxxxxWEBP"]
)
def test_read_file_refuses_malformed_media(tmp_path: pathlib.Path, data: bytes) -> None:
    """Malformed media reaches container validation instead of the text decoder."""
    (tmp_path / "bad.txt").write_bytes(data)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError, match="malformed or animated media"):
        d.dispatch("read_file", {"path": "bad.txt"})


@pytest.mark.parametrize("prefix, cap", [(b"%PDF-1.7\n", 10), (b"\x89PNG\r\n\x1a\n", 2)])
def test_read_file_bounds_media_before_validation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prefix: bytes, cap: int
) -> None:
    """Media reads stop at the document cap plus one byte and refuse oversized input."""
    from agent6 import media, path_safety

    real = path_safety.read_bytes_contained
    seen: list[int | None] = []

    def read(sp: path_safety.SafePath, *, limit_bytes: int | None = None) -> bytes:
        seen.append(limit_bytes)
        assert limit_bytes is not None and limit_bytes <= media.DOCUMENT_MAX_BYTES + 1
        return real(sp, limit_bytes=limit_bytes)

    monkeypatch.setattr(path_safety, "read_bytes_contained", read)
    (tmp_path / "large").write_bytes(prefix + b"x" * (cap * 1024 * 1024))
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError, match=f"exceeds {cap} MiB"):
        d.dispatch("read_file", {"path": "large"})
    assert media.DOCUMENT_MAX_BYTES + 1 in seen


@pytest.mark.parametrize("isolation", ["none", "partial"])
def test_command_temp_files_belong_to_session(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A short per-session temp dir, granted and removed with the prepared session.

    A directory under the session record is longer than a Unix socket path allows (108 bytes),
    so the directory lives in a short temp root and carries the first 12 characters of the id.
    """
    root = tmp_path / "repo"
    root.mkdir()
    access = session_runtime.prepare_local_execution(
        config_model.Config(), root, isolation, name="t" * 60
    )
    temp = pathlib.Path(dict(access.policy.env)["TMPDIR"])
    assert temp.name.startswith("agent6-" + "t" * 12 + "-")
    assert temp in access.policy.extra_rw_paths
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(temp / "s.sock"))  # the path fits a Unix socket
    sock.close()
    (temp / "leftover").write_text("test")
    access.close()
    assert not temp.exists()
    access.close()


@pytest.mark.parametrize("isolation", ["none", "partial"])
@pytest.mark.parametrize("long_root,long_session", [(True, False), (False, True), (True, True)])
def test_command_temp_socket_with_long_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    long_root: bool,
    long_session: bool,
) -> None:
    """Long inherited TMPDIRs and session IDs still allow sockets and private cleanup."""
    inherited = tmp_path / ("inherited-" + "x" * 100) if long_root else pathlib.Path("/tmp")
    inherited.mkdir(exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(inherited))
    monkeypatch.setattr(tempfile, "tempdir", None)
    name = "session-" + "s" * 180 if long_session else "session"
    sessions = [
        session_runtime.prepare_local_execution(
            config_model.Config(), tmp_path, isolation, name=name + suffix
        )
        for suffix in ("-a", "-b")
    ]
    temps: list[pathlib.Path] = []
    try:
        for access in sessions:
            temp = pathlib.Path(dict(access.policy.env)["TMPDIR"])
            temps.append(temp)
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind(str(temp / "command-server.sock"))
            assert temp in access.policy.extra_rw_paths
            assert temp.stat().st_mode & 0o777 == 0o700
            (temp / "leftover").write_text("owned")
        assert temps[0] != temps[1]
        sessions[0].close()
        assert not temps[0].exists()
        assert (temps[1] / "leftover").read_text() == "owned"
    finally:
        for access in sessions:
            access.close()
    assert all(not temp.exists() for temp in temps)


@pytest.mark.needs_namespaces
def test_full_isolation_leaves_tmpdir_to_the_jail(tmp_path: pathlib.Path) -> None:
    """Under `full` the jail's private tmpfs is the run's /tmp: no host directory, no TMPDIR."""
    root = tmp_path / "repo"
    root.mkdir()
    access = session_runtime.prepare_local_execution(
        config_model.Config(), root, "full", name="test"
    )
    try:
        assert "TMPDIR" not in dict(access.policy.env)
    finally:
        access.close()


def test_tool_rows_carry_the_execution_and_the_call_they_answer(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """tool.call and tool.result name the dispatching execution, the model call and the block."""
    import json

    from agent6 import kinds
    from agent6.sessions import event_log

    logs = tmp_path / "logs.jsonl"
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path), events=event_log.EventSink(logs))
    (tmp_path / "f.txt").write_text("hi", encoding="utf-8")
    call = kinds.CallContext(
        model_call_id="c1", panel_id="p", reviewer_index=2, execution_id="other"
    )
    d.dispatch("read_file", {"path": "f.txt"}, origin=kinds.ToolCallOrigin(call, "toolu_1"))
    d.dispatch("read_file", {"path": "f.txt"})
    rows = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    first_call, first_result, second_call, second_result = [
        row for row in rows if row["type"] in ("tool.call", "tool.result")
    ]
    for row in (first_call, first_result):
        assert row["execution_id"] == d.execution_id  # the dispatcher's, not the context's
        assert (
            row["model_call_id"] == "c1" and row["panel_id"] == "p" and row["reviewer_index"] == 2
        )
        assert row["provider_tool_call_id"] == "toolu_1"
    for row in (second_call, second_result):  # a harness-run tool names only its execution
        assert row["execution_id"] == d.execution_id
        assert "model_call_id" not in row and "provider_tool_call_id" not in row
