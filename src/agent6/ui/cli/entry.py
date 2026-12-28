# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
# PYTHON_ARGCOMPLETE_OK
"""The CLI entry point and command table.

Every dispatcher imports its command module inside the function, so `agent6 --help`
and completion start without importing the engine; the per-file `PLC0415` waiver
in pyproject.toml states that once.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tempfile
import traceback
from collections.abc import Callable

import argcomplete

from agent6 import errors, host_path, paths
from agent6.app import reporter as app_reporter
from agent6.sandbox import jail_launcher
from agent6.sessions import event_log, ipc
from agent6.ui.cli import common, entry_sessions, entry_work, terminal_guard
from agent6.ui.cli import parser as cli_parser


def cli_main(argv: list[str] | None = None) -> int:
    """Run the CLI, sorting failures by fault (`run_guarded`).

    `main` stays unguarded so tests see real tracebacks.

    Args:
        argv: The arguments; `sys.argv[1:]` when None.

    Returns:
        The exit code.
    """
    return run_guarded(lambda: main(argv))


def run_guarded(
    body: Callable[[], int], *, reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER
) -> int:
    """Run an entry point, sorting failures by fault.

    An `OperatorError` or a jail that refuses, agent6's git's included, prints as a refusal at
    exit 2, no traceback. A damaged stop record that an execution read prints its path, the
    reason and the fix, exit 1. A closed output pipe (`agent6 ... | head`) ends quietly at 141,
    as SIGPIPE would. Anything else is a bug: one line plus a saved traceback, exit 1;
    `AGENT6_DEBUG=1` re-raises it.

    Args:
        body: The entry point.
        reporter: Receives the reason when the entry point raises.

    Returns:
        The exit code.
    """
    # What belongs to one command: the session a crash names, the warnings it gives once.
    common.crash_session.set(None)
    app_reporter.STDIO_REPORTER.warned.clear()
    with terminal_guard.guarded_terminal():
        try:
            try:
                _set_aside_a_sessions_pack()
                return body()
            finally:
                # A short answer still sits in stdout's buffer: a closed pipe fails it here, in
                # the handler's reach, not at the interpreter's exit (120 and a diagnostic).
                sys.stdout.flush()
        except KeyboardInterrupt:
            reporter.err("\nagent6: interrupted.")
            return 130
        except (
            errors.OperatorError,
            jail_launcher.JailUnavailableError,
            errors.GitJailUnavailableError,
        ) as exc:
            # A sandbox or container that refuses names its own fix: no traceback, no report.
            reporter.error(str(exc))
            return 2
        except ipc.DamagedStopError as exc:
            # The file is the operator's to remove: the execution that read it has failed.
            reporter.error(exc.remedy)
            return 1
        except BrokenPipeError:
            # The interpreter flushes both streams at exit, and a failed flush turns the exit
            # into 120: /dev/null takes what the closed pipe cannot.
            sink = os.open(os.devnull, os.O_WRONLY)
            os.dup2(sink, sys.stdout.fileno())
            os.dup2(sink, sys.stderr.fileno())
            return 141
        except Exception as exc:  # the last resort; re-raised under AGENT6_DEBUG
            if os.environ.get("AGENT6_DEBUG") == "1":
                raise
            reporter.error(f"unexpected {type(exc).__name__}: {exc}")
            try:
                fd, path = tempfile.mkstemp(
                    prefix="agent6-crash-", suffix=".log", dir=common.crash_session.get()
                )
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    traceback.print_exc(file=fh)
                print(f"  full traceback: {path}", file=sys.stderr)
            except OSError:
                pass  # crash reporting never crashes the exit path
            print(
                "  re-run with AGENT6_DEBUG=1 to see it inline; if it persists, report it:"
                " https://github.com/agent6-dev/agent6/issues",
                file=sys.stderr,
            )
            return 1


def _set_aside_a_sessions_pack() -> None:
    """Apply the pack rule where `paths.project_root` refuses, before the command meets it.

    A pack that a session of the checkout wrote is set aside and the command starts
    (`pack.check_start`); any other pack stays, and the command refuses beside it.
    """
    try:
        cwd = pathlib.Path.cwd()
    except OSError:
        return  # no working directory: a command that needs one says so
    try:
        paths.project_root(cwd)
    except errors.PackError:
        from agent6 import pack

        pack.check_start(paths.project_root(cwd, allow_pack=True), warn=common.warn)


def _dispatch_tui(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 tui`: the hub, or a target's dashboard."""
    from agent6.ui.cli import (
        plan_watch,
        watch,
    )

    if args.target:
        return watch._cmd_watch_target(
            args.target, tui=True, json_out=False, since=None, raw=False, config_paths=args.config
        )
    return plan_watch._cmd_tui(args.config)


def _dispatch_completions(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 completions`."""
    from agent6.ui.cli import completions_cmd

    return completions_cmd.cmd_completions(args.shell, print_only=args.print_only)


def _dispatch_web(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 web`."""
    from agent6.ui.cli import web_cmds

    return web_cmds._cmd_web(
        args.target,
        config_paths=args.config,
        host=args.host,
        port=args.port,
        allow_non_loopback=args.allow_non_loopback,
        secret=args.secret,
    )


def _dispatch_prompt(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 prompt` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import prompt_cmds

    if args.prompt_command == "show":
        return prompt_cmds._cmd_prompt_show(args.config, mode=args.mode, as_json=args.json)
    raise AssertionError("unreachable")  # pragma: no cover -- prompt subparser is required


def _dispatch_config(args: argparse.Namespace) -> int:  # noqa: PLR0911
    """Return the exit code of a `agent6 config` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import config_cmds, config_secrets

    if args.config_command in ("set", "unset") and args.secret:
        return config_secrets.write_value(
            args.key, args.value if args.config_command == "set" else None, args.config
        )
    if args.config_command == "show":
        return config_cmds._cmd_config_show(
            args.config,
            as_json=args.as_json,
            keys=args.keys,
            descriptions=args.descriptions,
            machine=args.machine_file,
        )
    if args.config_command == "fill":
        return config_cmds._cmd_config_fill(force=args.force)
    if args.config_command == "path":
        return config_cmds._cmd_config_path()
    if args.config_command == "presets":
        return config_cmds._cmd_config_presets(args.config)
    if args.config_command == "get":
        return config_cmds._cmd_config_get(args.config, args.key, machine=args.machine_file)
    if args.config_command == "set":
        return config_cmds._cmd_config_set(
            args.key,
            args.value,
            repo=args.repo,
            machine=args.machine_file,
            config_paths=args.config,
        )
    if args.config_command == "unset":
        return config_cmds._cmd_config_unset(
            args.key, repo=args.repo, machine=args.machine_file, config_paths=args.config
        )
    if args.config_command in ("add", "remove"):
        return config_cmds._config_list_edit(
            args.key,
            args.value,
            repo=args.repo,
            machine=args.machine_file,
            add=args.config_command == "add",
            config_paths=args.config,
        )
    if args.config_command == "fix":
        return config_cmds._cmd_config_fix(machine=args.machine_file)
    raise AssertionError("unreachable")  # pragma: no cover -- config subparser is required


def _dispatch_check(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 check`."""
    from agent6.ui.cli import check_cmds

    return check_cmds._cmd_check(args.config, section=args.section)


def _dispatch_connect(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 connect`."""
    from agent6.ui.cli import connect

    return connect._cmd_connect(
        provider=args.provider,
        to_repo=args.repo,
        verify=args.verify,
        logout=args.logout,
        flow=args.flow,
        status=args.status,
        config_paths=args.config,
    )


def _dispatch_model(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 model`."""
    from agent6.ui.cli import model

    return model._cmd_model(
        args.config,
        role=args.role,
        route=args.route,
        effort=args.effort,
        to_repo=args.repo,
    )


def _dispatch_memory(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 memory` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import memory_cmds

    if args.memory_command == "add":
        return memory_cmds._cmd_memory_add(args.name, args.body)
    if args.memory_command == "list":
        return memory_cmds._cmd_memory_list(as_json=args.json)
    if args.memory_command == "show":
        return memory_cmds._cmd_memory_show(args.name, as_json=args.json)
    if args.memory_command == "remove":
        return memory_cmds._cmd_memory_remove(args.name, yes=args.yes)
    raise AssertionError("unreachable")  # pragma: no cover -- memory subparser is required


def _dispatch_skills(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 skills` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import skills_cmds

    if args.skills_command == "install":
        return skills_cmds._cmd_skills_install(args.url, force=args.force, config_paths=args.config)
    if args.skills_command == "update":
        return skills_cmds._cmd_skills_update(args.name)
    if args.skills_command == "list":
        return skills_cmds._cmd_skills_list(args.config)
    if args.skills_command == "enable":
        return skills_cmds._cmd_skills_enable(
            args.name, always=args.always, repo=args.repo, config_paths=args.config
        )
    if args.skills_command == "disable":
        return skills_cmds._cmd_skills_disable(args.name, repo=args.repo, config_paths=args.config)
    if args.skills_command == "remove":
        return skills_cmds._cmd_skills_remove(args.name, args.config)
    raise AssertionError("unreachable")  # pragma: no cover -- skills subparser is required


def _dispatch_ps(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 ps`."""
    from agent6.ui.cli import ps_cmd

    return ps_cmd.cmd_ps(as_json=args.json, children=args.children)


def _dispatch_telemetry(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 telemetry export`."""
    from agent6.ui.cli import telemetry_cmds

    return telemetry_cmds.cmd_export(args.config, args.session, follow=args.follow)


def _dispatch_history(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 history` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import history_cmds

    if args.history_command == "search":
        if not args.query:
            common.error("'history' needs a query, the pattern to search for.")
            return 2
        return history_cmds._cmd_history_search(
            args.query, fixed=not args.regex, session_id=args.session
        )
    raise AssertionError("unreachable")  # pragma: no cover -- history subparser is required


def _dispatch_init(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 init`."""
    from agent6.ui.cli import init_cmds

    return init_cmds._cmd_init(
        ecosystem=args.ecosystem, assume_yes=args.yes, config_paths=args.config
    )


def _dispatch_mcp(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 mcp` verb."""
    from agent6.ui import mcp_server
    from agent6.ui.cli import mcp_add

    if args.mcp_command == "serve":
        return mcp_server.run_server(args.config)
    if args.mcp_command == "add":
        return mcp_add.cmd_mcp_add(
            args.name,
            command=args.server_command,
            url=args.url,
            token_env=args.token_env,
            pass_env=args.pass_env,
            to_repo=args.to_repo,
            config_paths=args.config,
            oauth_client_id=args.oauth_client_id,
        )
    if args.mcp_command == "remove":
        return mcp_add.cmd_mcp_remove(args.name, to_repo=args.to_repo, config_paths=args.config)
    return mcp_add.cmd_mcp_list(args.config)


def _dispatch_machine(args: argparse.Namespace) -> int:  # noqa: PLR0911
    """Return the exit code of a `agent6 machine` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.app.machine import create
    from agent6.app.machine import listing as machine_listing
    from agent6.app.machine import run as machine_run
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import (
        machine_check,
        machine_cmds,
        machine_install,
        preflight_prompts,
    )

    if args.machine_command == "list":
        return machine_cmds._cmd_machine_list(args.config)
    cwd = pathlib.Path.cwd()
    if args.machine_command == "check":
        machine = machine_listing.machine_file(args.file, cwd)
        return machine_check._cmd_machine_check(machine, config_paths=args.config)
    if args.machine_command == "test":
        machine = machine_listing.machine_file(args.file, cwd)
        return machine_check._cmd_machine_test(
            machine, blackboard=args.blackboard, config_paths=args.config
        )
    if args.machine_command == "graph":
        machine = machine_listing.machine_file(args.file, cwd)
        return machine_check._cmd_machine_graph(machine, fmt=args.format)
    if args.machine_command == "run":
        return machine_run.run_machine(
            machine_listing.machine_file(args.file, cwd),
            app_reporter.STDIO_REPORTER,
            invoked_as=args.file,
            config_paths=args.config,
            exit_on_wait=args.exit_on_wait,
            restart=args.restart,
            disable_sandbox=args.disable_sandbox,
            auto_approve=args.auto_approve,
            no_commands=args.no_commands,
        )
    by_id = {
        "replay": machine_cmds._cmd_machine_replay,
        "status": machine_cmds._cmd_machine_status,
        "stop": machine_cmds._cmd_machine_stop,
    }
    if args.machine_command in by_id:
        return by_id[args.machine_command](args.machine_id)
    if args.machine_command == "poke":
        return machine_cmds._cmd_machine_poke(args.machine_id, data=args.data, message=args.message)
    if args.machine_command == "create":
        return create.create_machine(
            args.task,
            app_reporter.STDIO_REPORTER,
            output=args.output,
            max_attempts=args.max_attempts,
            confirm_unconfined=preflight_prompts.confirm_unconfined_autorun,
            config_paths=args.config,
            budget_overrides=session_setup.BudgetOverrides.from_args(args),
        )
    if args.machine_command == "install":
        return machine_install.cmd_install(args.source, force=args.force, config_paths=args.config)
    if args.machine_command == "update":
        return machine_install.cmd_update(args.name, config_paths=args.config)
    if args.machine_command == "remove":
        return machine_install.cmd_remove(args.name)
    raise AssertionError("unreachable")  # pragma: no cover -- machine subparser is required


def _dispatch_acp(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 acp`."""
    if args.acp_command == "connect":
        from agent6.ui.acp import auth
        from agent6.ui.cli import connect

        rc = connect._cmd_connect(provider="", to_repo=False, config_paths=args.config)
        if rc == 0 and (refusal := auth.status(pathlib.Path.cwd(), args.config).refusal):
            common.error(refusal)
            return 2
        return rc

    from agent6.ui.acp import runner

    return runner.serve_acp(config_paths=args.config)


def _dispatch_pack(args: argparse.Namespace) -> int:
    """Return the exit code of a state transfer command."""
    from agent6.ui.cli import pack_cmds

    return (
        pack_cmds.cmd_unpack(yes=args.yes)
        if args.command == "unpack"
        else pack_cmds.cmd_pack(repo_config=args.repo_config)
    )


def _dispatch_system(args: argparse.Namespace) -> int:
    """Return the exit code of a `agent6 system` verb."""  # noqa: DOC501  # the last raise is unreachable
    from agent6.ui.cli import system_cmds

    if args.system_command == "apparmor":
        return system_cmds._cmd_system_apparmor(args.action)
    raise AssertionError("unreachable")  # pragma: no cover -- system subparser is required


# One handler per top-level command, mirroring the `*_args.py` parser grouping.
_DISPATCH: dict[str, Callable[[argparse.Namespace], int]] = {
    "run": entry_work.dispatch_run,
    "plan": entry_work.dispatch_plan,
    "ask": entry_work.dispatch_ask,
    "attach": entry_sessions.dispatch_attach,
    "steer": entry_sessions.dispatch_steer,
    "stop": entry_sessions.dispatch_stop,
    "answer": entry_sessions.dispatch_answer,
    "exec": entry_sessions.dispatch_exec,
    "forward": entry_sessions.dispatch_forward,
    "sessions": entry_sessions.dispatch_sessions,
    "tui": _dispatch_tui,
    "completions": _dispatch_completions,
    "web": _dispatch_web,
    "prompt": _dispatch_prompt,
    "resume": entry_work.dispatch_resume,
    "fork": entry_work.dispatch_fork,
    "config": _dispatch_config,
    "check": _dispatch_check,
    "connect": _dispatch_connect,
    "model": _dispatch_model,
    "memory": _dispatch_memory,
    "skills": _dispatch_skills,
    "history": _dispatch_history,
    "telemetry": _dispatch_telemetry,
    "ps": _dispatch_ps,
    "init": _dispatch_init,
    "pack": _dispatch_pack,
    "unpack": _dispatch_pack,
    "machine": _dispatch_machine,
    "mcp": _dispatch_mcp,
    "acp": _dispatch_acp,
    "system": _dispatch_system,
}


def main(argv: list[str] | None = None) -> int:
    """Return the handler's exit code for the command line; unguarded, so tests see tracebacks."""
    # Before a completer, the config or a handler starts a program by name.
    host_path.drop_workspace(pathlib.Path.cwd())
    parser = cli_parser.build_parser()
    if "_ARGCOMPLETE" in os.environ:
        cursor, first = os.environ.get("COMP_POINT", ""), os.environ["_ARGCOMPLETE"]
        # argcomplete converts both with `int` too; past 6 digits an index is past any line.
        if not all(v.isascii() and v.isdigit() and len(v) <= 6 for v in (cursor, first)):
            return 1  # no completion point: nothing offered, as argcomplete quits on a bad value
        line, point = cli_parser.completion_line(os.environ["COMP_LINE"], int(cursor), int(first))
        os.environ["COMP_LINE"], os.environ["COMP_POINT"] = line, str(point)
    argcomplete.autocomplete(parser)
    raw = sys.argv[1:] if argv is None else argv
    # A bare `agent6` prints help rather than argparse's "required: <command>".
    if not raw:
        parser.print_help()
        return 0
    args = parser.parse_args(cli_parser._inject_default_verb(raw))
    args.config = cli_parser.config_files(args)
    if args.allow_workspace_install:
        os.environ[host_path.ALLOW_INSTALL_ENV] = "1"
    from agent6.app.session import setup as session_setup

    session_setup.defer_git_ops_policy(pathlib.Path.cwd(), args.config)
    # `system` is host setup that runs as root and runs no LLM, so the root gate exempts it.
    if args.command != "system":
        root_rc = common._enforce_root_policy(getattr(args, "allow_root", False))
        if root_rc is not None:
            return root_rc
    handler = _DISPATCH.get(args.command)
    if handler is None:  # pragma: no cover -- the top-level subparser is required
        parser.error("unknown command")
    try:
        if args.command in {"ask", "attach", "fork", "plan", "resume", "run", "tui"}:
            from agent6.ui import notify

            with notify.foreground(args.config, preset=getattr(args, "preset", "")):
                return handler(args)
        return handler(args)
    except event_log.EventWriteError as exc:
        # The run journal could not be appended; the lifecycle's finally already cleaned up.
        common.error(f"{exc}")
        return 1
