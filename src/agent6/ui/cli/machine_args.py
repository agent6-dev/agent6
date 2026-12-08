# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the `machine` parser and its subcommands."""

from __future__ import annotations

import argparse
import pathlib

from agent6.ui.cli import common, completers

_MACHINE_FILE_HELP = "A machine's name, or the path of its .asm.toml (a path holds a `/` or a `.`)."


def _add_file(parser: argparse.ArgumentParser) -> None:
    """Add the positional a file-taking machine verb reads: a machine's name, or a path."""
    arg = parser.add_argument("file", help=_MACHINE_FILE_HELP)
    common.bind_completer(arg, completers._complete_machine_targets)


def _add_machine_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `machine` and its subcommands over `.asm.toml` state machines."""
    machine_p = common._sub(
        sub,
        "machine",
        help=(
            "Author and run agent6 state machines (.asm.toml); bare `machine`"
            " lists this repo's machines."
        ),
    )
    machine_sub = machine_p.add_subparsers(
        dest="machine_command", required=True, metavar="<subcommand>"
    )
    common._sub(
        machine_sub,
        "list",
        help=(
            "List this repo's machines (`agent6 machine`, or `machine list`): each"
            " instance's status and state, and each authored .asm.toml's spec validity."
        ),
    )
    machine_check = common._sub(
        machine_sub,
        "check",
        help=(
            "Validate a .asm.toml machine file: parse, type-check, reachability and"
            " bundle paths. Script lint and type findings (ruff + pyrefly) are warnings."
            " No execution."
        ),
    )
    _add_file(machine_check)
    machine_test = common._sub(
        machine_sub,
        "test",
        help=(
            "Simulate a machine offline: everything `check` does, plus run the"
            " bundle's scripts/**/*_test.py mocks in a no-network jail, plus a pure"
            " dry-run (synthesized facts, branch routing against a fixture)."
            " No provider calls, no real network."
        ),
    )
    _add_file(machine_test)
    machine_test.add_argument(
        "--blackboard",
        type=pathlib.Path,
        default=None,
        metavar="FIXTURE.toml",
        help="TOML fixture of variable values, overlaid on each state's dry-run blackboard.",
    )
    machine_graph = common._sub(
        machine_sub,
        "graph",
        help="Emit the machine as a state diagram (mermaid or Graphviz dot).",
    )
    _add_file(machine_graph)
    machine_graph.add_argument(
        "--format",
        choices=("mermaid", "dot"),
        default="mermaid",
        help="Diagram format (default: mermaid).",
    )
    machine_run = common._sub(
        machine_sub,
        "run",
        help="Run (or resume) a machine, driving its states to a terminal one.",
    )
    _add_file(machine_run)
    machine_run.add_argument(
        "--exit-on-wait",
        action="store_true",
        help=(
            "Persist the next wake instant and exit 0 (status 'waiting') at the first"
            " not-ready wait instead of blocking, for an external scheduler to resume."
        ),
    )
    machine_run.add_argument(
        "--restart",
        action="store_true",
        help="Archive the stopped instance, if any, and start a fresh run.",
    )
    # An overlay never widens the sandbox past the operator's config, so the grant comes here.
    common._add_sandbox_flags(machine_run)
    machine_status = common._sub(
        machine_sub,
        "status",
        help="Report a machine instance's current state, spend, and next wake. Read-only.",
    )
    machine_status_id = machine_status.add_argument("machine_id", help=common.MACHINE_ID_HELP)
    common.bind_completer(machine_status_id, completers._complete_machine_ids)
    machine_poke = common._sub(
        machine_sub,
        "poke",
        help="Signal a waiting machine to wake on its next check (drops a signal file).",
    )
    machine_poke_id = machine_poke.add_argument("machine_id", help=common.MACHINE_ID_HELP)
    common.bind_completer(machine_poke_id, completers._complete_pokable_machine_ids)
    machine_poke_payload = machine_poke.add_mutually_exclusive_group()
    machine_poke_payload.add_argument(
        "--data",
        metavar="JSON",
        help="A JSON value delivered to the waking wait as its poke payload"
        " (readable by the next tool at $AGENT6_MACHINE_DATA_DIR/poke.json).",
    )
    machine_poke_payload.add_argument(
        "--message",
        metavar="TEXT",
        help="Shorthand for --data with a JSON string payload.",
    )
    machine_stop = common._sub(
        machine_sub,
        "stop",
        help=(
            "Park a running machine at its next transition boundary; it finishes the step"
            " in flight."
        ),
    )
    machine_stop_id = machine_stop.add_argument("machine_id", help=common.MACHINE_ID_HELP)
    common.bind_completer(machine_stop_id, completers._complete_stoppable_machine_ids)
    machine_replay = common._sub(
        machine_sub,
        "replay",
        help="Deterministically replay a machine's journal offline (no world I/O).",
    )
    machine_replay_id = machine_replay.add_argument("machine_id", help=common.MACHINE_ID_HELP)
    common.bind_completer(machine_replay_id, completers._complete_machine_ids)

    machine_create = common._sub(
        machine_sub,
        "create",
        help="Draft a .asm.toml machine from a natural-language task (LLM-assisted).",
    )
    machine_create.add_argument("task", help="Natural-language description of the loop to author.")
    machine_create.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=None,
        help=(
            "Write the draft here; overwrites the file and same-named files in the scripts/"
            " directory beside it. Default: <machine-name>.asm.toml in cwd,"
            " with no existing file or script overwritten."
        ),
    )
    machine_create.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        metavar="N",
        help="Maximum draft->check->fix attempts before giving up (default: 3).",
    )
    common._add_budget_flags(machine_create)
    machine_install = common._sub(
        machine_sub,
        "install",
        help=(
            "Install machines any repository runs by name: a .asm.toml with the scripts/ beside"
            " it, a folder, or a git repository URL. Runs nothing; prints what each can do."
        ),
    )
    machine_install.add_argument(
        "source", help="A .asm.toml file, a folder, or a git repository URL."
    )
    machine_install.add_argument(
        "--force", action="store_true", help="Replace an installed machine of the same name."
    )
    machine_update = common._sub(
        machine_sub, "update", help="Fetch installed machines again from their origins."
    )
    machine_update_name = machine_update.add_argument(
        "name", nargs="?", default="", help="Machine to update (default: every installed one)."
    )
    common.bind_completer(machine_update_name, completers._complete_installed_machines)
    machine_remove = common._sub(
        machine_sub, "remove", help="Delete an installed machine from the data dir."
    )
    machine_remove_name = machine_remove.add_argument("name", help="Installed machine name.")
    common.bind_completer(machine_remove_name, completers._complete_installed_machines)
