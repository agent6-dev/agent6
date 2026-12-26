# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A completer offers exactly what its argument accepts.

Offering less hides a valid input; offering more completes to one refused on Enter.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
from collections.abc import Callable

import pytest

from agent6 import paths
from agent6.context import memory
from agent6.sessions import layout, process
from agent6.ui.cli import completers
from agent6.ui.cli import parser as cli_parser
from tests import jail_cases

_TINY_MACHINE = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


def _seed(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    for bucket, mode, sid in (
        ("runs", "run", "runny-one-AAAAAA"),
        ("plans", "plan", "planny-two-BBBBB"),
        ("asks", "ask", "asky-three-CCCCC"),
        ("machines", "machine", "drafty-four-DDDD"),
    ):
        session = layout.bucket_dir(state, bucket) / sid
        session.mkdir(parents=True)
        (session / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "mode": mode}) + "\n", encoding="utf-8"
        )
    (state / "machines" / "live-machine").mkdir(parents=True)


def test_every_session_id_is_offered_where_any_is_accepted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sessions show|diff|transcript|...` resolve across every bucket."""
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    offered = set(completers._complete_session_ids(""))
    assert offered == {
        "runny-one-AAAAAA",
        "planny-two-BBBBB",
        "asky-three-CCCCC",
        "drafty-four-DDDD",
    }


def test_resume_offers_only_what_it_can_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume does not offer a machine draft, which it refuses."""
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    offered = set(completers._complete_resumable_ids(""))
    assert offered == {"runny-one-AAAAAA", "planny-two-BBBBB", "asky-three-CCCCC"}


def test_attach_offers_every_session_and_every_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    offered = set(completers._complete_watch_targets(""))
    assert "live-machine" in offered
    assert {"runny-one-AAAAAA", "planny-two-BBBBB", "asky-three-CCCCC"} <= offered


def test_enum_value_completion_is_derived_from_the_schema(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enum value completion comes from the schema, so a new Literal leaf completes for free."""
    import argparse

    from agent6.config import layer
    from agent6.config import model as config_model
    from agent6.viewmodel import config_view

    monkeypatch.chdir(tmp_path)
    schema_enums = {
        s.key
        for s in config_view.build_config_view(layer.load_effective(tmp_path)).settings
        if s.choices and s.py_type == "choice"
    }
    assert len(schema_enums) > 10, "expected many enum leaves in the schema"
    for key in sorted(schema_enums):
        offered = completers._complete_config_values("", argparse.Namespace(key=key))
        assert offered, f"{key} offers no values on TAB"

    # A bool is as closed a set as any enum; `config set` takes exactly `true` or `false`.
    bools = {
        s.key
        for s in config_view.build_config_view(layer.load_effective(tmp_path)).settings
        if s.py_type == "bool"
    }
    assert len(bools) > 10, "expected many bool leaves in the schema"
    for key in sorted(bools):
        offered = completers._complete_config_values("", argparse.Namespace(key=key))
        assert set(offered) == {"true", "false"}, f"{key} offers {offered}"

    # Every schema value, `none` included: the CLI offers what the TUI and web choosers offer.
    iso = completers._complete_config_values("", argparse.Namespace(key="sandbox.isolation"))
    schema = next(
        s.choices or ()
        for s in config_view.build_config_view(layer.load_effective(tmp_path)).settings
        if s.key == "sandbox.isolation"
    )
    assert "none" in iso
    assert set(iso) == set(schema) == {"auto", "full", "partial", "none", "container"}
    assert config_model.Config()  # the schema loaded


def test_live_only_verbs_offer_only_live_sessions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """steer, stop, exec and forward offer only live sessions."""
    import argparse
    import os

    from agent6.ui.cli import parser as cli_parser

    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    live = layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "runny-one-AAAAAA"
    process.write_worker_pid(live, os.getpid())
    offered = completers._complete_live_session_ids("")
    assert offered == ["runny-one-AAAAAA"]

    parser = cli_parser.build_parser()
    subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for verb in ("steer", "forward"):
        target = next(a for a in subs.choices[verb]._actions if a.dest == "target")
        completer = getattr(target, "completer", None)
        assert callable(completer)
        assert completer("") == offered, verb
    # `exec` takes a session first, and none after `--new`.
    exec_rest = completers._complete_exec_rest
    assert exec_rest("", parsed_args=argparse.Namespace(new=False)) == ["runny-one-AAAAAA"]
    assert exec_rest("", parsed_args=argparse.Namespace(new=True)) == []


def test_live_only_verbs_do_not_offer_a_finished_run_in_its_teardown_window(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live-only completers gate on `session_is_live`, as the verbs do.

    A run that ended while its worker pid was still up is not offered.
    """
    import json
    import os

    monkeypatch.chdir(tmp_path)
    ended = layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "ended-one-EEEEEE"
    ended.mkdir(parents=True)
    (ended / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run"})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(ended, os.getpid())
    assert completers._complete_live_session_ids("") == []


def test_config_list_edit_completion_offers_only_list_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`config add` and `remove` complete only the list leaves they edit."""
    import argparse

    monkeypatch.chdir(tmp_path)
    for verb in ("add", "remove"):
        offered = completers._complete_config_keys(
            prefix="sandbox.",
            parsed_args=argparse.Namespace(config_command=verb, config=None, machine_file=None),
            action=object(),
        )
        assert "sandbox.extra_read_paths" in offered
        assert "sandbox.network" not in offered


def test_config_list_edit_value_completion_omits_scalar_choices(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scalar key typed on `config add` or `remove` gets no enum completions."""
    import argparse

    monkeypatch.chdir(tmp_path)
    offered = completers._complete_config_values(
        prefix="",
        parsed_args=argparse.Namespace(
            config_command="add", key="sandbox.network", config=None, machine_file=None
        ),
        action=object(),
    )

    assert offered == []


@pytest.mark.parametrize("section", ["sandbox", "compaction"])
def test_config_show_completion_offers_accepted_section_prefixes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, section: str
) -> None:
    """`config show` completion offers editable sections and their leaves."""
    import argparse

    monkeypatch.chdir(tmp_path)
    offered = completers._complete_config_keys(
        prefix=section[:4],
        parsed_args=argparse.Namespace(config_command="show", config=None),
        action=object(),
        settable=False,
        sections=True,
    )

    assert section in offered
    assert any(key.startswith(section + ".") for key in offered)


def test_config_set_completes_acp_mcp_switches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(config_command="set", config=None, machine_file=None)
    offered = completers._complete_config_keys("mcp.acp_", parsed_args=args, action=object())
    for key in ("mcp.acp_stdio_servers", "mcp.acp_http_servers"):
        assert key in offered
        args.key = key
        assert set(completers._complete_config_values("", args)) == {"true", "false"}


def test_machine_overlay_key_completion_omits_operator_only_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`config set --machine-file` completes no MCP leaf, which no overlay may carry.

    `config get --machine-file` keeps every key.
    """
    import argparse

    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "m.asm.toml"
    offered = completers._complete_config_keys(
        prefix="mcp.",
        parsed_args=argparse.Namespace(config=None, machine_file=machine, config_command="set"),
        action=object(),
    )
    assert offered == []

    readable = completers._complete_config_keys(
        prefix="mcp.",
        parsed_args=argparse.Namespace(config=None, machine_file=machine, config_command="get"),
        action=object(),
        settable=False,
    )
    assert "mcp.enabled" in readable


def test_machine_overlay_value_completion_omits_operator_only_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A protected machine-overlay key typed by hand gets no completion the write rejects."""
    import argparse

    monkeypatch.chdir(tmp_path)
    offered = completers._complete_config_values(
        prefix="",
        parsed_args=argparse.Namespace(
            key="machine.allowed_env", config=None, machine_file=tmp_path / "m.asm.toml"
        ),
        action=object(),
    )

    assert offered == []


def test_config_key_completion_reads_user_presets_from_the_typed_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Presets from every typed config file complete as writable key namespaces."""
    import argparse

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    explicit = tmp_path / "explicit.toml"
    explicit.write_text('[presets.team.review]\nwhen = "finish"\n', encoding="utf-8")

    later = tmp_path / "later.toml"
    later.write_text("[presets.later.review]\ninterval_turns = 9\n", encoding="utf-8")

    offered = completers._complete_config_keys(
        prefix="presets.",
        parsed_args=argparse.Namespace(config=[explicit, later]),
        action=object(),
    )

    assert "presets.team.review.when" in offered
    assert "presets.later.review.interval_turns" in offered


def test_config_value_completion_under_a_preset_uses_the_leafs_choices(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `presets.<name>.<leaf>` key completes the leaf's own closed values."""
    import argparse

    monkeypatch.chdir(tmp_path)
    offered = completers._complete_config_values(
        prefix="s",
        parsed_args=argparse.Namespace(key="presets.team.sandbox.network", config=None),
        action=object(),
    )

    assert offered == ["session"]


def test_mcp_remove_offers_only_servers_in_the_selected_layer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mcp remove` completes only servers in the layer it edits."""
    import argparse

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text('[mcp.servers.global_only]\ncommand = ["true"]\n', encoding="utf-8")
    repo_path = paths.repo_config_path(tmp_path)
    repo_path.parent.mkdir(parents=True)
    repo_path.write_text('[mcp.servers.repo_only]\ncommand = ["true"]\n', encoding="utf-8")

    global_names = completers._complete_mcp_servers(
        prefix="", parsed_args=argparse.Namespace(to_repo=False, config=None), action=object()
    )
    repo_names = completers._complete_mcp_servers(
        prefix="", parsed_args=argparse.Namespace(to_repo=True, config=None), action=object()
    )

    assert global_names == ["global_only"]
    assert repo_names == ["repo_only"]


def test_model_provider_completion_reads_the_typed_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model completion offers the typed config's provider.

    Disconnected provider presets, which only `connect` accepts, are not offered.
    """
    import argparse

    from agent6.ui.cli import model

    monkeypatch.chdir(tmp_path)
    custom = tmp_path / "custom.toml"
    custom.write_text(
        '[providers.myprovider]\nbackend = "openai"\nbase_url = "https://example.invalid/v1"\n',
        encoding="utf-8",
    )
    assert "myprovider" in model._connected_providers((custom,))
    offered = completers._complete_model_verb_values(
        "my", argparse.Namespace(role="worker", config=[custom])
    )
    assert offered == ["myprovider"]
    assert not completers._complete_model_verb_values(
        "open", argparse.Namespace(role="worker", config=[custom])
    )
    # No role typed yet: nothing, so the role slot stays the role choices.
    assert not completers._complete_model_verb_values(
        "my", argparse.Namespace(role=None, config=[custom])
    )


def test_a_role_the_operator_added_completes_in_the_shell(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The five role names were typed out, so `--parallel sm` and `model sm` offered nothing."""
    import argparse

    monkeypatch.chdir(tmp_path)
    custom = tmp_path / "custom.toml"
    custom.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        '[models.default]\nmodel = "p/smart"\n[models.small]\neffort = "low"\n'
    )
    typed = argparse.Namespace(role=None, config=[custom])
    assert completers._complete_parallel_models("sm", parsed_args=typed) == ["small"]
    assert completers._complete_parallel_models("p/smart,low:sm", parsed_args=typed) == [
        "p/smart,low:small"
    ]
    roles = ["default", "helper", "planner", "reviewer", "small", "worker"]
    assert completers._complete_parallel_models("", parsed_args=typed) == [*roles, "p/smart"]
    assert completers._complete_model_roles("sm", parsed_args=typed) == ["small"]
    assert completers._complete_model_roles("", parsed_args=typed) == [*roles, "all"]
    # A new role takes a route too; a name no role can have takes none.
    for role, offers in (("small", True), ("new", True), ("2", False), ("sm all", False)):
        chosen = argparse.Namespace(role=role, config=[custom])
        routes = completers._complete_model_verb_values("p/", chosen)
        assert routes == (["p/smart"] if offers else []), role


def test_the_built_in_roles_complete_while_the_config_does_not_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    monkeypatch.chdir(tmp_path)
    broken = tmp_path / "broken.toml"
    broken.write_text("[models.all]\n")
    typed = argparse.Namespace(role=None, config=[broken])
    assert completers._complete_parallel_models("wo", parsed_args=typed) == ["worker"]
    assert completers._complete_model_roles("wo", parsed_args=typed) == ["worker"]


def test_model_verb_completion_offers_the_typed_configs_routes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 --config F model worker <TAB>` offers F's provider/model routes."""
    import argparse
    import json

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache = tmp_path / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "anthropic.json").write_text(json.dumps({"models": ["claude-a"]}), encoding="utf-8")
    custom = tmp_path / "custom.toml"
    custom.write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.worker]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    offered = completers._complete_model_verb_values(
        "anthropic/", argparse.Namespace(role="worker", config=[custom])
    )
    assert offered == ["anthropic/claude-a", "anthropic/claude-x"]


def test_forward_offers_the_newest_sessions_ports_in_its_first_slot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`forward`'s first slot completes the newest session's ports.

    A bare number means one.
    """
    import argparse

    monkeypatch.chdir(tmp_path)
    session = layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "runny-one-AAAAAA"
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text("{}\n", encoding="utf-8")

    def _ports(_path: pathlib.Path) -> list[int]:
        return [8000, 9000]

    monkeypatch.setattr("agent6.sessions.process.listening_ports", _ports)

    offered = completers._complete_session_ports(
        prefix="8",
        parsed_args=argparse.Namespace(target=""),
        action=object(),
    )

    assert offered == ["8000"]


def test_state_restricted_machine_verbs_offer_only_machines_they_accept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`machine poke` offers only open waits and `machine stop` only running instances."""
    import argparse
    from collections.abc import Callable
    from typing import cast

    from agent6.machine import journal as machine_journal
    from agent6.ui.cli import parser as cli_parser

    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    waiting = layout.machines_root(paths.state_dir(tmp_path)) / "live-machine"
    (waiting / "machine.asm.toml").write_text(_TINY_MACHINE, encoding="utf-8")
    machine_journal.MachineJournal(waiting).begin(machine="tiny", version=1)
    machine_journal.MachineJournal(waiting).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    ended = layout.machines_root(paths.state_dir(tmp_path)) / "ended-machine-FFFFF"
    ended.mkdir(parents=True)
    journal = machine_journal.MachineJournal(ended)
    journal.begin(machine="demo", version=1)
    journal.append(
        machine_journal.MachineEnd(
            ts="2026-01-01T00:00:00Z",
            status="ok",
            reason="finish_machine",
            state="done",
            transitions=1,
        )
    )

    def offered(verb: str) -> list[str]:
        parser = cli_parser.build_parser()
        subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        machine_subs = next(
            a for a in subs.choices["machine"]._actions if isinstance(a, argparse._SubParsersAction)
        )
        action = next(a for a in machine_subs.choices[verb]._actions if a.dest == "machine_id")
        completer = cast(
            Callable[[str], list[str]],
            action.completer,
        )
        return sorted(completer(""))

    assert offered("status") == ["ended-machine-FFFFF", "live-machine"]
    assert offered("replay") == ["ended-machine-FFFFF", "live-machine"]
    assert offered("poke") == ["live-machine"]
    assert offered("stop") == []


def test_machine_files_complete_relative_to_the_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--machine-file` completes paths relative to cwd, matching the prefix the operator types."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "demo.asm.toml").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "inner.asm.toml").write_text("", encoding="utf-8")
    instance = paths.state_dir(tmp_path) / "machines" / "demo-ok"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text("", encoding="utf-8")

    assert completers._complete_machine_files("de") == ["demo.asm.toml"]
    assert completers._complete_machine_files("sub/") == ["sub/inner.asm.toml"]
    assert completers._complete_machine_files("./de") == ["./demo.asm.toml"]
    assert completers._complete_machine_files(str(tmp_path / "de")) == [
        str(tmp_path / "demo.asm.toml")
    ]
    assert completers._complete_machine_files(str(instance)) == [str(instance / "machine.asm.toml")]


def test_finding_steer_completion_includes_stopped_resumable_sessions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from agent6.ui.cli import parser as cli_parser

    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    parser = cli_parser.build_parser()
    subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    target = next(a for a in subs.choices["steer"]._actions if a.dest == "target")
    complete = getattr(target, "completer", None)
    assert callable(complete)
    assert complete("", parsed_args=argparse.Namespace(finding="f1", resume=True)) == [
        "asky-three-CCCCC",
        "planny-two-BBBBB",
        "runny-one-AAAAAA",
    ]


def test_answer_offers_the_sessions_holding_a_pending_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`answer` completes to the runs with a question nobody answered, ended or live."""
    import argparse

    from agent6.ui.cli import parser as cli_parser

    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    ended = layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "asked-five-EEEEEE"
    ended.mkdir(parents=True)
    (ended / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "mode": "run"},
                {
                    "type": "question.prompt",
                    "id": "question-1",
                    "questions": list[str](),
                    "wait": False,
                },
                {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            )
        ),
        encoding="utf-8",
    )
    offered = completers._complete_answerable_ids("")
    assert offered == ["asked-five-EEEEEE"]
    parser = cli_parser.build_parser()
    subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    target = next(a for a in subs.choices["answer"]._actions if a.dest == "target")
    completer = getattr(target, "completer", None)
    assert callable(completer) and completer("") == offered


def _completer(verb: str, dest: str) -> Callable[..., list[str]]:
    """Return the completer of one argument of a verb; argcomplete offers files without one."""
    parser = cli_parser.build_parser()
    for word in verb.split():
        subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = subs.choices[word]
    completer = getattr(next(a for a in parser._actions if a.dest == dest), "completer", None)
    assert callable(completer), f"`{verb}` completes files for {dest}"
    return completer


_BRANCH_FLAGS = [("sessions merge", "into"), ("resume", "merge_from")]


def _repo_with_branches(root: pathlib.Path) -> None:
    for args in (
        ("init", "-q", "-b", "main"),
        ("commit", "-q", "--allow-empty", "-m", "seed"),
        ("branch", "feature/x"),
        ("branch", "agent6/run-AAAAAA"),
        ("tag", "v1"),
        ("update-ref", "refs/remotes/origin/theirs", "HEAD"),
    ):
        subprocess.run(["git", *args], cwd=root, check=True)


@pytest.mark.parametrize("verb", ["memory show", "memory remove"])
def test_memory_verbs_offer_the_stores_facts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    """Tab listed files where a memory's name goes."""
    monkeypatch.chdir(tmp_path)
    state = paths.state_dir(tmp_path)
    for name in ("build-notes", "ci"):
        memory.add(state, name, "a fact")
    (memory.memory_dir(state) / "README.txt").write_text("no fact\n", encoding="utf-8")
    complete = _completer(verb, "name")
    assert complete("") == ["build-notes", "ci"]
    assert complete("b") == ["build-notes"]


@pytest.mark.parametrize(("verb", "dest"), _BRANCH_FLAGS)
def test_branch_flags_offer_the_local_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, verb: str, dest: str
) -> None:
    """Tab listed files where a branch goes. Both flags refuse a tag and a remote's branch."""
    monkeypatch.chdir(tmp_path)
    _repo_with_branches(tmp_path)
    complete = _completer(verb, dest)
    assert complete("") == ["agent6/run-AAAAAA", "feature/x", "main"]
    assert complete("fea") == ["feature/x"]


@pytest.mark.parametrize("broken", ["no repository", "config"])
@pytest.mark.parametrize(("verb", "dest"), _BRANCH_FLAGS)
def test_a_branch_that_cannot_be_read_completes_to_nothing_in_silence(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    verb: str,
    dest: str,
    broken: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    if broken == "config":
        _repo_with_branches(tmp_path)
        path = paths.global_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("[git\n", encoding="utf-8")
    assert _completer(verb, dest)("") == []
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("isolation", [jail_cases.PARTIAL])
def test_branches_of_a_recorded_checkout_are_read_in_its_jail_which_is_closed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A Tab leaves no jail folder: argcomplete ends the process without its exit handlers."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _repo_with_branches(repo)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'[sandbox]\nisolation = "{isolation}"\n', encoding="utf-8")
    paths.write_git_exposure(repo, paths.GitExposure(isolation, None))
    assert "main" in _completer("resume", "merge_from")("")
    assert list((paths.state_base() / "git-jail").iterdir()) == []
