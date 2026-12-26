# SPDX-License-Identifier: Apache-2.0
"""Dispatch session controls, sandbox commands and `agent6 sessions` verbs."""

from __future__ import annotations

import argparse
import pathlib

from agent6 import paths
from agent6.sessions import process
from agent6.ui.cli import common


def dispatch_attach(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 attach`."""
    from agent6.ui.cli import watch

    return watch._cmd_watch_target(
        args.target,
        tui=args.tui,
        json_out=args.json,
        since=args.since,
        raw=args.raw,
        config_paths=args.config,
    )


def dispatch_steer(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 steer`."""
    from agent6.ui.cli import sessions_findings, steer_cmd

    if args.finding or args.all_findings:
        if args.now:
            common.error("a Fix waits for a safe boundary; it cannot be used with --now")
            return 2
        if args.expected_version is not None:
            common.error("a Fix names its findings, not a review version; drop --expected-version")
            return 2
        return sessions_findings.cmd_fix(
            args.target,
            tuple(args.finding or ()),
            all_open=args.all_findings,
            resume=args.resume,
            request_id=args.request_id,
            config_paths=args.config,
        )
    if args.resume or args.request_id or args.expected_version is not None:
        common.error("--resume, --request-id and --expected-version require --finding")
        return 2
    return steer_cmd._cmd_steer(args.target, args.text, now=args.now, config_paths=args.config)


def dispatch_stop(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 stop`."""
    from agent6.ui.cli import stop_cmd

    return stop_cmd._cmd_stop(args.session_id, all_sessions=args.all, after_turn=args.after_turn)


def dispatch_answer(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 answer`."""
    from agent6.ui.cli import answer_cmd

    if args.target is None:
        return answer_cmd._cmd_answer_open(args.question, args.approval)
    return answer_cmd._cmd_answer(
        args.target, tuple(args.answers), question_id=args.question, approval_id=args.approval
    )


def dispatch_exec_new(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 exec --new [CMD...]`, run in a fresh sandbox."""
    from agent6.config import layer, validation
    from agent6.ui.cli import exec_cmds

    rest: list[str] = list(args.rest)
    if len(rest) > 1 and rest[0] != "--" and rest[1] == "--":
        common.error(
            f"`--new` takes no session, and {rest[0]!r} before `--` reads as one: run the"
            " command as `agent6 exec --new -- CMD...`, or in a session as"
            " `agent6 exec ID -- CMD...`."
        )
        return 2
    try:
        eff = layer.load_effective(pathlib.Path.cwd(), args.config)
    except validation.ConfigError as exc:
        common.error(f"{exc}")
        return 2
    argv = tuple(rest[1:] if rest[:1] == ["--"] else rest)
    cfg = (
        eff.config.with_sandbox_overrides(disable_sandbox=True)
        if args.disable_sandbox
        else eff.config
    )
    return exec_cmds.exec_new(cfg, pathlib.Path.cwd(), argv)


def dispatch_exec(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 exec [ID --] CMD...`, run in the session's sandbox.

    Args:
        args: The parsed command line; `--new` runs the command in a fresh sandbox instead.

    Returns:
        The command's exit code; 2 when agent6 cannot run it.
    """
    from agent6.config import layer, validation
    from agent6.ui.cli import net_cmds

    if args.new:
        return dispatch_exec_new(args)
    # Only the first `--` separates the optional session; a later one belongs to the command.
    rest: list[str] = list(args.rest)
    target = ""
    if "--" in rest:
        split = rest.index("--")
        before, argv = rest[:split], tuple(rest[split + 1 :])
        if len(before) > 1:
            common.error(f"at most one session id before `--`, got {' '.join(before)!r}.")
            return 2
        target = before[0] if before else ""
    else:
        argv = tuple(rest)
    if not argv:
        common.error("give a command (after `--` when naming a session).")
        return 2

    layout = common.resolve_target(target)
    if layout is None:
        return 2
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), args.config).config
    except validation.ConfigError as exc:
        common.error(f"{exc}")
        return 2
    return net_cmds.exec_in_session(
        layout, cfg, pathlib.Path.cwd(), argv, disable_sandbox=args.disable_sandbox
    )


def dispatch_forward(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 forward`, a port of the session's network."""
    from agent6.ui.cli import net_cmds

    target, port = args.target, args.port
    if port is None and target.isascii() and target.isdigit() and len(target) <= 5:
        # A bare port of the newest session has at most 5 digits; a numeric session id needs both.
        target, port = "", int(target)

    layout = common.resolve_target(target)
    if layout is None:
        return 2
    if port is None:
        ports = process.listening_ports(layout.session_dir)
        if not ports:
            reason = (
                f"{layout.session_id} is listening on nothing yet."
                if process.read_session_netns_pid(layout.session_dir) is not None
                else net_cmds.no_session_network_reason(layout)
            )
            common.refuse(f"{reason}")
            return 2
        print(f"{layout.session_id} is listening on: {', '.join(str(p) for p in ports)}")
        return 0
    return net_cmds.forward(layout, port, args.local_port)


def dispatch_sessions(args: argparse.Namespace) -> int:  # noqa: PLR0911, PLR0912  # one branch per verb
    """Return the exit code of a `agent6 sessions` verb."""  # noqa: DOC501  # the last raise is unreachable
    if args.sessions_command == "list":
        from agent6.ui.cli import sessions_list

        return sessions_list.cmd_list(as_json=args.list_json, children=args.list_children)

    from agent6.ui.cli import (
        history_cmds,
        sessions_cmds,
        sessions_compare,
        sessions_findings,
        sessions_merge,
        sessions_prune,
        sessions_show,
        sessions_transcript,
    )

    if args.sessions_command == "findings":
        return sessions_findings.cmd_findings(
            args.session_id, all_findings=args.all, as_json=args.json
        )
    if args.sessions_command in {"resolve", "reopen"}:
        return sessions_findings.cmd_action(
            args.session_id,
            args.finding_id,
            args.sessions_command,
            reason=args.reason,
            disposition=getattr(args, "disposition", ""),
            duplicate_of=getattr(args, "duplicate_of", None),
            request_id=args.request_id,
            expected_version=args.expected_version,
        )
    if args.sessions_command == "show":
        return sessions_show._cmd_status(
            args.session_id, as_json=args.json, config_paths=args.config
        )
    if args.sessions_command == "diff":
        return sessions_cmds._cmd_diff(
            session_id=args.session_id, stat=args.stat, paths=tuple(args.paths)
        )
    if args.sessions_command == "merge":
        return sessions_merge._cmd_merge(
            session_id=args.session_id,
            method=args.method,
            into=args.into,
            message=args.message,
            config_paths=args.config,
        )
    if args.sessions_command == "compare":
        return sessions_compare._cmd_compare(
            session_ids=tuple(args.session_ids),
            config_paths=args.config,
            rejudge=args.rejudge,
        )
    if args.sessions_command == "receipt":
        from agent6.ui.cli import sessions_receipt

        return sessions_receipt.cmd_receipt(args.session_id, as_json=args.json)
    if args.sessions_command == "review":
        from agent6.ui.cli import sessions_review

        return sessions_review._cmd_sessions_review(
            args.config, session_id=args.session_id, model=args.model
        )
    if args.sessions_command == "commits":
        return sessions_cmds._cmd_commits(session_id=args.session_id)
    if args.sessions_command == "prune":
        if args.older_than is not None and not args.history:
            common.error("--older-than DAYS prunes session history, not git data; add --history")
            return 2
        if args.history:
            if args.older_than is None:
                common.error("--history needs --older-than DAYS")
                return 2
            if args.delete_squashed:
                common.error("--delete-squashed is git cleanup; it does not combine with --history")
                return 2
            from agent6.app.session import prune as session_prune

            return session_prune.prune_artifacts(
                paths.state_dir(pathlib.Path.cwd()), args.older_than
            )
        return sessions_prune.cmd_prune(
            delete_squashed=args.delete_squashed, config_paths=args.config
        )
    if args.sessions_command == "dir":
        return sessions_cmds._cmd_sessions_dir(args.session_id)
    if args.sessions_command == "remove":
        return sessions_cmds._cmd_sessions_remove(
            session_id=args.session_id, asks=args.asks, yes=args.yes
        )
    if args.sessions_command == "transcript":
        return sessions_transcript.cmd_transcript(
            args.session_id,
            as_json=args.as_json,
            no_thinking=args.no_thinking,
            tools=args.tools,
            seq=args.seq,
        )
    if args.sessions_command == "graph":
        return history_cmds._cmd_history_graph(args.session_id)
    raise AssertionError("unreachable")  # pragma: no cover -- earlier branches cover every verb
