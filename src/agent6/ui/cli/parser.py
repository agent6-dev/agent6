# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Assemble the `agent6` argparse parser: subcommands, flags, completers."""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Iterable
from typing import Any, override

import argcomplete

from agent6 import __version__, paths
from agent6.ui.cli import (
    check_args,
    common,
    completers,
    config_args,
    machine_args,
    mcp_args,
    plan_args,
    run_args,
    sessions_args,
    skills_args,
    watch_args,
)

# Commands with a default verb (`plan <task>` is `plan run <task>`, a bare `skills` lists); the
# explicit form covers a query whose first word is a verb name. A test pins each verb set.
_DEFAULT_VERBS: dict[str, tuple[str, frozenset[str]]] = {
    "plan": ("run", frozenset({"run", "show", "edit"})),
    "ask": ("query", frozenset({"query"})),
    "history": ("search", frozenset({"search"})),
    "telemetry": ("export", frozenset({"export"})),
    "skills": ("list", frozenset({"install", "update", "list", "enable", "disable", "remove"})),
    "memory": ("list", frozenset({"add", "list", "show", "remove"})),
    "mcp": ("list", frozenset({"add", "list", "remove", "serve"})),
    "config": (
        "show",
        frozenset(
            {"show", "fill", "path", "presets", "get", "set", "unset", "add", "remove", "fix"}
        ),
    ),
    "prompt": ("show", frozenset({"show"})),
    "sessions": (
        "list",
        frozenset(
            {
                "commits",
                "compare",
                "diff",
                "dir",
                "findings",
                "graph",
                "list",
                "merge",
                "prune",
                "receipt",
                "remove",
                "reopen",
                "resolve",
                "review",
                "show",
                "transcript",
            }
        ),
    ),
    "machine": (
        "list",
        frozenset(
            {
                "check",
                "create",
                "graph",
                "install",
                "list",
                "poke",
                "remove",
                "replay",
                "run",
                "status",
                "stop",
                "test",
                "update",
            }
        ),
    ),
}

# Groups whose default verb takes no positional: a bare word after them is a mistyped verb.
_BARE_DEFAULT_GROUPS: frozenset[str] = frozenset(
    {"skills", "memory", "mcp", "prompt", "machine", "sessions"}
)


# Top-level options that may precede the subcommand; `--config` takes a value, the rest are flags.
_GLOBAL_VALUE_OPTS = frozenset({"--config"})
_GLOBAL_FLAG_OPTS = frozenset({"--allow-root", "--allow-workspace-install"})


def config_files(args: argparse.Namespace) -> tuple[pathlib.Path, ...]:
    """Return every `--config FILE` in command-line order.

    The top-level flag appends to `config`.
    A verb's flag appends to `config_after` (absent when no verb saw one).
    The merge happens once, at dispatch, and the app layer below sees one tuple.

    Args:
        args: The parsed command line.

    Returns:
        The files.
    """
    return (*(args.config or []), *getattr(args, "config_after", ()))


def _shell_default_help() -> str:
    """Return the completions `shell` help, naming what detection resolves to.

    Detection walks the process tree (a fish inside bash detects fish).

    Returns:
        The help naming the detected shell; an unknown shell keeps the generic wording.
    """
    from agent6.ui.cli import completions_cmd  # noqa: PLC0415

    detected = completions_cmd.detect_shell()
    if detected in ("bash", "zsh", "fish", "xonsh"):
        return f"Target shell (default: detected {detected})."
    return "Target shell (default: detect the running shell)."


def _command_index(argv: list[str]) -> int | None:
    """Return the index of the subcommand token, skipping leading global options.

    `["--config", "c.toml", "plan", ...]` gives 2.

    Args:
        argv: The command line after the program name.

    Returns:
        The index, or None when a global help or version flag comes first or no command
        is found.
    """
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("-h", "--help", "--version"):
            return None
        if tok in _GLOBAL_VALUE_OPTS:
            i += 2
            continue
        if tok.startswith("--") and "=" in tok and tok.split("=", 1)[0] in _GLOBAL_VALUE_OPTS:
            i += 1
            continue
        if tok in _GLOBAL_FLAG_OPTS:
            i += 1
            continue
        return i
    return None


def _inject_default_verb(argv: list[str]) -> list[str]:
    """Return argv with a group's implicit verb inserted when the next token is not one.

    `["plan", "fix the bug"]` becomes `["plan", "run", "fix the bug"]`. Leading global
    options are skipped to find the command.

    Args:
        argv: The command line after the program name.

    Returns:
        The argv with the verb after the command. An explicit verb, group help (except
        `ask`, which shows the query flags), or a non-option word after a group in
        `_BARE_DEFAULT_GROUPS` is left as is.
    """
    ci = _command_index(argv)
    if ci is None or argv[ci] not in _DEFAULT_VERBS:
        return argv
    default_verb, verbs = _DEFAULT_VERBS[argv[ci]]
    rest = argv[ci + 1 :]
    # A bare `plan` or `ask` gets the verb too, so the no-task path still runs.
    if rest and (rest[0] in verbs or (argv[ci] != "ask" and rest[0] in ("-h", "--help"))):
        return argv
    if rest and argv[ci] in _BARE_DEFAULT_GROUPS and not rest[0].startswith("-"):
        return argv
    return [*argv[: ci + 1], default_verb, *rest]


def completion_line(line: str, point: int, first_arg: int) -> tuple[str, int]:
    """Return the completion line and cursor with the verb `_inject_default_verb` gives argv.

    `agent6 ask --image sh<TAB>` completes as `agent6 ask query --image sh<TAB>`. While the
    cursor is on the verb itself, as in `agent6 plan sh<TAB>`, the verbs complete.

    Args:
        line: The shell's `COMP_LINE`.
        point: The shell's `COMP_POINT`, the cursor's index in the line.
        first_arg: The index of the first argument among the line's words, as argcomplete's
            `_ARGCOMPLETE` gives it.

    Returns:
        The line and cursor to complete.
    """
    _, current, _, words, _ = argcomplete.split_line(line, point)
    typed = words[first_arg:]
    ci = _command_index(typed)
    if ci is None or typed[ci] not in _DEFAULT_VERBS:
        return line, point
    on_verb = ci == len(typed) - 1
    if on_verb and not current.startswith("-"):
        return line, point
    probe = [*typed, current] if on_verb else typed
    if _inject_default_verb(probe) == probe:
        return line, point
    command = typed[ci]
    # Insert at the end of the command's own word, quoted or not, as the shell splits the line.
    for end in range(1, point):
        if not line[end].isspace() or line[end - 1].isspace():
            continue
        prequote, word, _, before, _ = argcomplete.split_line(line, end)
        if not prequote and word == command and len(before) == first_arg + ci:
            verb = f" {_DEFAULT_VERBS[command][0]}"
            return line[:end] + verb + line[end:], point + len(verb)
    return line, point


def _directories_epilog() -> str:
    """Return where agent6 keeps things, resolved, for the bottom of `--help`.

    Paths only, each a plain env or home lookup, so building the parser stays cheap.

    Returns:
        The epilog: one row per directory (config, state, data, cache) with what it holds,
        then the `agent6 config path` hint.
    """
    user = paths.effective_user()
    rows = (
        ("config", paths.global_config_path(user).parent, "config.toml, secrets.toml (0600)"),
        ("state", paths.state_base(user), "per-repo session history, memory, reviews"),
        ("data", paths.data_dir(user), "installed skill packs (skills/)"),
        ("cache", paths.cache_dir(user), "regenerable model lists"),
    )
    width = max(len(str(p)) for _n, p, _w in rows)
    lines = [f"  {name:<6} {path!s:<{width}}  {what}" for name, path, what in rows]
    return "\n".join(
        [
            "directories (XDG):",
            *lines,
            "",
            "`agent6 config path` shows this repo's own state dir and the config files.",
        ]
    )


COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "setup",
        ("init", "connect", "model", "config", "check", "completions", "system", "pack", "unpack"),
    ),
    ("work", ("run", "plan", "ask", "resume", "fork", "machine")),
    ("control", ("attach", "steer", "stop", "answer", "exec", "forward")),
    ("front-ends", ("tui", "web", "acp")),
    ("sessions", ("sessions", "ps", "history", "telemetry")),
    ("context", ("prompt", "skills", "memory")),
    ("tools", ("mcp",)),
)


class _GroupedCommandsHelp(argparse.RawDescriptionHelpFormatter):
    """Render the top-level command list by `COMMAND_GROUPS`, each group a titled block."""

    @override
    def _format_action(self, action: argparse.Action) -> str:
        """Return the grouped rendering for the subparsers action, argparse's for every other."""
        if not isinstance(action, argparse._SubParsersAction) or action.dest != "command":
            return super()._format_action(action)
        entries = {a.dest: a for a in action._choices_actions}
        parts: list[str] = []
        for title, names in COMMAND_GROUPS:
            parts.append(f"{'':{self._current_indent}}{title}:\n")
            self._indent()
            for name in names:
                parts.append(super()._format_action(entries[name]))
            self._dedent()
        return "".join(parts)


class _Parser(argparse.ArgumentParser):
    """A parser whose own usage heads the error for an argument it does not know.

    argparse hands a subparser's leftover arguments up to the root, which reports them under the
    root's usage. A subparser takes the class of its parent.
    """

    @override
    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: Any = None
    ) -> tuple[Any, list[str]]:
        """Return the namespace and no leftover argument: one is an error, exit 2."""
        parsed, unknown = super().parse_known_args(args, namespace)
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        return parsed, unknown


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    """Return the `agent6` parser."""
    parser: argparse.ArgumentParser = _Parser(
        prog="agent6",
        description="Sandboxed coding agent.",
        epilog=_directories_epilog(),
        formatter_class=_GroupedCommandsHelp,
        allow_abbrev=False,  # a subparser does not inherit it: `common._sub` sets it too
    )
    parser.add_argument("--version", action="version", version=f"agent6 {__version__}")
    parser.add_argument(
        "--config",
        action="append",
        type=pathlib.Path,
        default=None,
        metavar="FILE",
        help=(
            "A config file layered over the global config (its path is below) and"
            " the per-repo config (kept under the state dir, out of the workspace)."
            " Repeatable; later files win. Default: those two and the built-in defaults."
        ),
    )
    parser.add_argument(
        "--allow-root",
        action="store_true",
        help=(
            "Permit running as root (also AGENT6_ALLOW_ROOT=1). Off by default:"
            " running an LLM-driven agent as root is dangerous. Under sudo,"
            " agent6 reads your config and secrets. It chowns config and secrets writes"
            " back to you, and the state dir at run teardown, not workspace files."
        ),
    )
    parser.add_argument(
        "--allow-workspace-install",
        action="store_true",
        help=(
            "Permit a run from an agent6 installed inside its workspace (also"
            " AGENT6_ALLOW_WORKSPACE_INSTALL=1). Off by default: a jailed command can rewrite"
            " that install, and what it writes runs outside the jail when agent6 next starts."
            " For work on agent6 from its own checkout."
        ),
    )
    sub = parser.add_subparsers(
        dest="command", required=True, metavar="<command>", title="commands"
    )
    # The commands lead the help page; the options follow them.
    groups = parser._action_groups
    groups.insert(0, groups.pop())

    run_args._add_run_parser(sub)

    run_args._add_resume_parser(sub)

    run_args._add_fork_parser(sub)

    plan_args._add_plan_parser(sub)

    plan_args._add_ask_parser(sub)

    watch_args._add_attach_parser(sub)
    watch_args._add_steer_parser(sub)

    watch_args._add_stop_parser(sub)
    watch_args._add_answer_parser(sub)
    watch_args._add_net_parsers(sub)

    sessions_args._add_sessions_parser(sub)

    ps_p = common._sub(
        sub,
        "ps",
        help=(
            "The live sessions of every repository on this machine: directory, id,"
            " mode, status, pid, front-end (`sessions` lists one repository's)."
        ),
    )
    ps_p.add_argument(
        "--json",
        action="store_true",
        help="Emit the rows as a JSON array (directory, repo_id, id, mode, status, pid, attached,"
        " parent, worktree, children).",
    )
    ps_p.add_argument(
        "--children",
        action="store_true",
        help="List each group's live children under its row (folded into a count otherwise;"
        " the JSON form nests them always).",
    )

    hist_p = common._sub(
        sub,
        "history",
        help=(
            "Search this repository's sessions' transcripts and records (`sessions show`"
            " prints one session)."
        ),
    )
    hist_sub = hist_p.add_subparsers(dest="history_command", required=True, metavar="<subcommand>")
    hist_search = common._sub(
        hist_sub, "search", help="ripgrep-backed search over this repository's sessions."
    )
    hist_search.add_argument(
        "query",
        nargs="?",
        default="",
        help="Pattern (passed to rg --fixed-strings by default).",
    )
    hist_search.add_argument(
        "--regex", action="store_true", help="Interpret query as a regex instead of fixed string."
    )
    hist_search_session = hist_search.add_argument(
        "--session",
        default="",
        metavar="SESSION_ID",
        help="Restrict to a single session id (default: every session of this repository).",
    )
    common.bind_completer(hist_search_session, completers._complete_session_ids)

    tele_p = common._sub(
        sub,
        "telemetry",
        help=(
            "Export this repository's session journals as OpenTelemetry signals or a"
            " Prometheus textfile, as `[telemetry]` selects."
        ),
    )
    tele_sub = tele_p.add_subparsers(
        dest="telemetry_command", required=True, metavar="<subcommand>"
    )
    tele_export = common._sub(
        tele_sub,
        "export",
        help="Read the journals once and deliver their spans, metrics and log records.",
    )
    tele_session = tele_export.add_argument(
        "session",
        nargs="?",
        default="",
        metavar="SESSION_ID",
        help="One session to export (default: every session with a journal).",
    )
    common.bind_completer(tele_session, completers._complete_session_ids)
    tele_export.add_argument(
        "--follow",
        action="store_true",
        help="Keep reading the named session's journal as it grows, until interrupted.",
    )

    watch_args._add_tui_parser(sub)

    watch_args._add_web_parser(sub)

    acp_p = common._sub(
        sub,
        "acp",
        help=(
            "Run agent6 as an ACP (Agent Client Protocol) agent, driven by an"
            " editor. With no argument, speaks line-delimited JSON-RPC on stdin/stdout; the"
            " editor spawns this, so nothing else may write to stdout. Config"
            " comes from each session's own directory."
        ),
    )
    acp_p.add_argument(
        "acp_command",
        nargs="?",
        choices=("connect",),
        help="Run agent6 connect in the editor's terminal and check the default model here.",
    )

    pack_p = common._sub(
        sub, "pack", help="Copy this home's state into .agent6/ for workspace sync."
    )
    pack_p.add_argument(
        "--repo-config",
        action="store_true",
        help="Fold global config into repo config; omit global config.toml and ui.toml.",
    )
    unpack_p = common._sub(
        sub,
        "unpack",
        help="List what .agent6/ would install into this home, ask, then move it in.",
    )
    unpack_p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Install what is listed without asking; without a terminal, unpack refuses"
        " unless this is given.",
    )

    init_p = common._sub(
        sub,
        "init",
        help="Optional setup wizard: per-repo config, verify command, AGENTS.md.",
    )
    init_p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the interactive prompts and accept the defaults for every step"
        " (nothing existing is ever overwritten).",
    )
    init_p.add_argument(
        # `--ecosystem`, since `--preset` is the strategy preset on run, plan and ask.
        "--ecosystem",
        dest="ecosystem",
        choices=("go", "node", "py", "rust"),
        default="",
        help=(
            "Ecosystem for the AGENTS.md advice."
            " Auto-detected from the repo's manifests when omitted."
        ),
    )

    config_args._add_connect_parser(sub)

    config_args._add_model_parser(sub)

    config_args._add_config_parser(sub)

    check_args.add_check_parser(sub)

    prompt_p = common._sub(
        sub,
        "prompt",
        help="Inspect the assembled system prompt for this repo + config.",
    )
    prompt_sub = prompt_p.add_subparsers(
        dest="prompt_command", required=True, metavar="<subcommand>"
    )
    prompt_show = common._sub(
        prompt_sub,
        "show",
        help=(
            "Preview a run's first model call for this repo: the system prompt (static blocks"
            " + the per-repo <repo-priors> block), the built-in tool definitions this"
            " config exposes, and the first user message with a task placeholder."
            " MCP tools are not included; they are discovered at run start."
            " Text that a claude_code provider adds is not included either."
        ),
    )
    prompt_show.add_argument(
        "--mode",
        choices=("run", "plan", "ask", "read_only"),
        default="run",
        help="Which mode's exchange to assemble (default: run).",
    )
    prompt_show.add_argument(
        "--json",
        action="store_true",
        help=(
            "One JSON object (mode, system, tools, first_message, mcp_tools_pending)"
            " instead of text."
        ),
    )

    completions_p = common._sub(
        sub,
        "completions",
        help=(
            "Install shell tab-completion for agent6 (detects the shell you"
            " are running; bash/zsh get a guarded source line in their rc, fish and"
            " xonsh a native auto-loaded file). --print emits the script"
            " instead, for `eval` or manual setup."
        ),
    )
    completions_p.add_argument(
        "shell",
        nargs="?",
        # None, not "": argparse checks a string default against choices; "" leaks into completion.
        default=None,
        choices=["bash", "zsh", "fish", "xonsh"],
        metavar="{bash,zsh,fish,xonsh}",
        help=_shell_default_help(),
    )
    completions_p.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="Print the completion script to stdout instead of installing it.",
    )

    check_args.add_system_parser(sub)

    skills_args._add_skills_parser(sub)

    mcp_p = common._sub(
        sub,
        "mcp",
        help=(
            "MCP (Model Context Protocol): add or remove a server, list them, or serve; a bare"
            " `agent6 mcp` lists them."
        ),
    )
    mcp_sub = mcp_p.add_subparsers(dest="mcp_command", required=True, metavar="<subcommand>")
    mcp_args._add_mcp_server_parsers(mcp_sub)
    mcp_serve = common._sub(
        mcp_sub,
        "serve",
        help=(
            "Run agent6 as an MCP stdio server over this directory's agent6 config, for an MCP"
            " client to spawn; it speaks line-delimited JSON-RPC on stdin and stdout. It offers"
            " get_task_graph and list_sessions; run_in_sandbox only where sandbox.run_commands"
            ' resolves to "allow" (nothing here can answer an approval); run_verify_command and'
            " apply_patch_and_verify where a verify command is also set."
        ),
    )
    common._add_config_flag(mcp_serve)

    mem_p = common._sub(
        sub,
        "memory",
        help=(
            "Manage the repo's agent memory (one fact per file + index); a bare"
            " `agent6 memory` lists it."
            " Memory holds facts the model may correct; rules go in AGENTS.md."
        ),
    )
    mem_sub = mem_p.add_subparsers(dest="memory_command", required=True, metavar="<subcommand>")
    mem_add = common._sub(
        mem_sub,
        "add",
        help="Write <name>.md: a fact the model may correct.",
    )
    mem_add.add_argument(
        "name",
        help=(
            "Memory name: 1-64 characters (lowercase letters, digits, dashes);"
            " start with a letter or digit. A trailing dash is allowed."
        ),
    )
    mem_add.add_argument("body", help="The fact (in quotes; the index shows its first line).")
    mem_list = common._sub(mem_sub, "list", help="Print the rendered memory index.")
    mem_list.add_argument("--json", action="store_true", help="Print facts as a JSON array.")
    mem_show = common._sub(mem_sub, "show", help="Print one memory file.")
    mem_show.add_argument("--json", action="store_true", help="Print the fact as a JSON object.")
    mem_show_name = mem_show.add_argument("name", help="Memory name.")
    common.bind_completer(mem_show_name, completers._complete_memory_names)
    mem_remove = common._sub(
        mem_sub,
        "remove",
        help=(
            "Delete a memory file. On a terminal it shows the memory and"
            " asks [y/N] first; with no terminal it deletes without asking."
        ),
    )
    mem_remove_name = mem_remove.add_argument("name", help="Memory name.")
    common.bind_completer(mem_remove_name, completers._complete_memory_names)
    mem_remove.add_argument("-y", "--yes", action="store_true", help="Delete without asking.")

    machine_args._add_machine_parser(sub)

    return parser
