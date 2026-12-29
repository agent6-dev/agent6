# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Parser UX guards.

Leaf --help descriptions, subcommand metavars, terminology (machine *id*), completers and
metavars on options, and plain punctuation.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
from collections.abc import Iterator

import pytest

from agent6 import paths
from agent6.ui.cli import common, completers
from agent6.ui.cli import parser as cli_parser


def _subparsers(parser: argparse.ArgumentParser) -> Iterator[tuple[str, argparse.ArgumentParser]]:
    """Yield (name, parser) for every subparser, recursively."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield name, sub
                yield from _subparsers(sub)


def _find(parser: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser:
    for n, sub in _subparsers(parser):
        if n == name:
            return sub
    raise AssertionError(f"no subparser named {name!r}")


def _option(parser: argparse.ArgumentParser, flag: str) -> argparse.Action:
    for action in parser._actions:
        if flag in action.option_strings:
            return action
    raise AssertionError(f"no option {flag!r}")


def _positional(parser: argparse.ArgumentParser, dest: str) -> argparse.Action:
    for action in parser._actions:
        if not action.option_strings and action.dest == dest:
            return action
    raise AssertionError(f"no positional {dest!r}")


def test_root_banner_names_only_the_writes_handed_back(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """The sudo banner promises no ownership handback for workspace or git writes."""
    monkeypatch.setattr(paths, "is_root", lambda: True)
    user = paths.RealUser(1234, 5678, "operator", tmp_path, via_sudo=True)
    monkeypatch.setattr(paths, "effective_user", lambda: user)
    assert common._enforce_root_policy(True) is None
    text = capsys.readouterr().err
    assert "config and secrets writes" in text
    assert "state dir at run teardown" in text
    assert "not workspace files" in text
    assert "files agent6 writes under the repo are chowned" not in text


def test_the_workspace_install_flag_precedes_the_command_and_names_its_variable() -> None:
    """`--allow-workspace-install` is a top-level flag, as `--allow-root` is."""
    parser = cli_parser.build_parser()
    text = _option(parser, "--allow-workspace-install").help or ""
    assert "AGENT6_ALLOW_WORKSPACE_INSTALL=1" in text
    args = parser.parse_args(
        cli_parser._inject_default_verb(["--allow-workspace-install", "sessions", "list"])
    )
    assert args.allow_workspace_install is True and args.command == "sessions"


def test_the_workspace_install_flag_sets_the_variable_child_sessions_inherit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child session is another agent6 process: it reads the opt-in from its environment."""
    from agent6 import host_path
    from agent6.ui.cli import entry

    monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, "")
    monkeypatch.chdir(tmp_path)
    entry.main(["config", "path"])
    assert os.environ[host_path.ALLOW_INSTALL_ENV] == ""
    entry.main(["--allow-workspace-install", "config", "path"])
    assert os.environ[host_path.ALLOW_INSTALL_ENV] == "1"


def test_allow_root_help_names_only_the_writes_handed_back() -> None:
    """The opt-in help does not promise to chown all new files."""
    text = _option(cli_parser.build_parser(), "--allow-root").help or ""
    assert "config and secrets writes" in text
    assert "state dir at run teardown" in text
    assert "not workspace files" in text
    assert "chowns new files" not in text


_COMMAND_APPROVAL = (
    "without edit tools or automatic commits. Approved commands can change workspace files unless"
    " sandbox.protect_workspace keeps the workspace read-only.",
    "In a writable workspace, agent6 asks before running commands even if sandbox.run_commands"
    " is `allow` or `auto`.",
    "--auto-approve skips command prompts for this invocation without changing workspace"
    " protection.",
)


@pytest.mark.parametrize(
    ("command", "phrases"),
    [
        (("config", "fix"), ("Keep removals even if other errors remain (exit 2).",)),
        (("connect",), ("How ChatGPT or a provider", "a configured issuer needs a fixed port")),
        (("connect",), ("newly saved key or configured-issuer sign-in",)),
        (("mcp", "add"), ("If no jail is in force, or a run would refuse the config",)),
        (
            ("mcp", "serve"),
            (
                'run_in_sandbox only where sandbox.run_commands resolves to "allow" (nothing here'
                " can answer an approval)",
            ),
        ),
        (("web",), ("non-loopback `--host`", "a non-loopback `[web].host` needs")),
        (("run",), ("Without a terminal the run continues in CLI mode", "cannot be used with -i")),
        (("plan", "run"), ("Without a terminal the plan continues in CLI mode",)),
        (("plan",), _COMMAND_APPROVAL),
        (("ask", "query"), _COMMAND_APPROVAL),
        (("history",), ("records (`sessions show` prints one session).",)),
        (
            ("sessions", "compare"),
            ("[harness.parallel].judges rank their changes", "with no ranking from a judge"),
        ),
        (
            ("sessions", "remove"),
            ("this repository (outside one, this directory)", "Asks of other repositories remain"),
        ),
    ],
    ids=[
        "config-fix-partial",
        "connect-flow",
        "connect-verify",
        "mcp-probe",
        "mcp-serve-commands",
        "web-bind",
        "run-tui",
        "plan-tui",
        "plan-commands",
        "ask-commands",
        "history-show",
        "compare-judge",
        "remove-asks",
    ],
)
def test_help_states_the_current_scope(
    monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...], phrases: tuple[str, ...]
) -> None:
    """Help names the supported scope rather than promising a broader operation."""
    # On one line: a wrap can split a word at its hyphen.
    monkeypatch.setenv("COLUMNS", "10000")
    parser = cli_parser.build_parser()
    for name in command:
        parser = _find(parser, name)
    text = " ".join(parser.format_help().split())
    for phrase in phrases:
        assert phrase in text


def test_resume_interactive_help_matches_run() -> None:
    """Resume -i and run -i share one hook, so their help is one string."""
    parser = cli_parser.build_parser()
    run_help = _option(_find(parser, "run"), "-i").help or ""
    resume_help = _option(_find(parser, "resume"), "-i").help or ""
    assert "Pause for input after each automatic commit" in run_help
    assert resume_help == run_help


def test_graph_help_names_its_artifact_aware_default() -> None:
    """Graph help states the artifact-aware default."""
    command = _find(_find(cli_parser.build_parser(), "sessions"), "graph")
    text = " ".join(command.format_help().split())
    assert "omit for the newest session with a graph directory" in text


def test_transcript_help_names_its_artifact_aware_default() -> None:
    """Transcript help states the artifact-aware default."""
    command = _find(_find(cli_parser.build_parser(), "sessions"), "transcript")
    text = " ".join(command.format_help().split())
    assert "omit for the newest session with a transcripts directory" in text


def test_prompt_show_help_names_pending_mcp_tools() -> None:
    """Prompt show help names the pending MCP tools."""
    command = _find(_find(cli_parser.build_parser(), "prompt"), "show")
    text = " ".join(command.format_help().split())
    assert "Preview a run's first model call for this repo" in text
    assert "MCP tools are not included; they are discovered at run start" in text
    assert "Print everything" not in text


def test_memory_add_help_states_name_limits() -> None:
    """Memory add names the length and first-character restrictions."""
    command = _find(_find(cli_parser.build_parser(), "memory"), "add")
    text = " ".join(command.format_help().split())
    assert "1-64 characters" in text
    assert "lowercase letters, digits, dashes" in text
    assert "start with a letter or digit" in text
    assert "A trailing dash is allowed" in text


def test_the_command_list_is_grouped_and_complete() -> None:
    """`agent6 --help` lists each command once, with setup first."""
    parser = cli_parser.build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    text = parser.format_help()
    assert "\ncommands:\n" in text and "positional arguments" not in text
    assert text.index("\ncommands:\n") < text.index("\noptions:\n")  # the commands lead
    commands = text.split("\ncommands:\n")[1].split("\noptions:\n")[0]
    entries = re.findall(r"^ {2,4}(\S+)", commands, re.MULTILINE)
    assert " ".join(entries) == (
        "setup: init connect model config check completions system pack unpack "
        "work: run plan ask resume fork machine "
        "control: attach steer stop answer exec forward "
        "front-ends: tui web acp "
        "sessions: sessions ps history telemetry "
        "context: prompt skills memory "
        "tools: mcp"
    )
    assert sorted(name for name in entries if not name.endswith(":")) == sorted(action.choices)


@pytest.mark.parametrize("command", ["ask", "plan"])
def test_the_command_list_leaves_workspace_writes_to_the_commands_own_help(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The first screen a newcomer reads carried a clause about a config key, twice."""
    monkeypatch.setenv("COLUMNS", "10000")
    lines = cli_parser.build_parser().format_help().splitlines()
    entry = next(line for line in lines if line.lstrip().startswith(f"{command} "))
    assert entry.endswith(" without edit tools or automatic commits.")


def test_sessions_help_follows_the_order_of_work() -> None:
    """List and inspect a session before merging it or handling findings."""
    parser = cli_parser.build_parser()
    sessions = _find(parser, "sessions")
    expected = (
        "list show diff commits merge findings resolve reopen receipt review compare "
        "dir remove prune transcript graph"
    )
    listed = re.findall(r"^    (\S+)", sessions.format_help(), re.MULTILINE)
    assert " ".join(listed) == expected
    assert [name for name, _ in _subparsers(sessions)] == listed
    args = parser.parse_args(cli_parser._inject_default_verb(["sessions"]))
    assert args.sessions_command == "list"


@pytest.mark.parametrize("args", [["review"], ["review", "--help"]])
def test_review_is_only_a_sessions_subcommand(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Review must not be accepted or advertised as a top-level command."""
    parser = cli_parser.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(args)
    assert exc.value.code == 2
    assert "invalid choice: 'review'" in capsys.readouterr().err
    assert "\n    review " not in parser.format_help()
    parsed = parser.parse_args(["sessions", "review", "run-AAAA11"])
    assert parsed.sessions_command == "review"
    assert parsed.session_id == "run-AAAA11"


def test_every_subparser_has_a_description() -> None:
    # Each add_parser carries its whole help string as the description.
    parser = cli_parser.build_parser()
    missing = [name for name, sub in _subparsers(parser) if not sub.description]
    assert missing == []


def test_the_command_list_shows_one_sentence_per_command() -> None:
    """Each entry in `agent6 --help` is its command's first sentence."""
    parser = cli_parser.build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    listed = {c.dest: c.help or "" for c in action._choices_actions}
    assert listed, "no commands listed"
    for name, entry in listed.items():
        description = action.choices[name].description or ""
        assert ". " not in entry, f"{name} lists more than its first sentence"
        assert description.startswith(entry.rstrip(".")), name
        # An abbreviation's period would cut the first sentence at "(e.g.", bracket unbalanced.
        assert not entry.rstrip().endswith(("e.g.", "i.e.", "etc.")), f"{name}: {entry}"
        assert entry.count("(") == entry.count(")"), f"{name}: {entry}"


def test_bare_parent_command_error_names_subcommand_not_dest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A required subcommand is named "<subcommand>", never the argparse dest.
    with pytest.raises(SystemExit):
        cli_parser.build_parser().parse_args(["plan"])
    err = capsys.readouterr().err
    assert "<subcommand>" in err
    assert "plan_command" not in err


def test_bare_agent6_prints_help_not_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    from agent6.ui.cli import entry as cli_entry

    rc = cli_entry.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "usage: agent6" in out
    assert "<command>" in out


def test_global_config_without_a_value_is_an_argparse_error() -> None:
    from agent6.ui.cli import entry as cli_entry

    with pytest.raises(SystemExit) as exc:
        cli_entry.main(["--config"])
    assert exc.value.code == 2


def test_no_em_dashes_in_parser_help() -> None:
    parser = cli_parser.build_parser()
    offenders: list[str] = []
    for _name, sub in [("agent6", parser), *_subparsers(parser)]:
        if "—" in (sub.description or ""):
            offenders.append(sub.prog)
        for action in sub._actions:
            if "—" in (action.help or ""):
                offenders.append(f"{sub.prog} {action.dest}")
    assert offenders == []


def test_run_tui_help_does_not_claim_an_extra() -> None:
    # textual is a base dependency; there is no `tui` extra.
    help_text = _option(_find(cli_parser.build_parser(), "run"), "--tui").help or ""
    assert "extra" not in help_text


def test_plan_task_help_does_not_promise_omission() -> None:
    # plan always requires a task (omission is `run` behavior).
    plan = _find(cli_parser.build_parser(), "plan")
    plan_run = _find(plan, "run")
    help_text = _positional(plan_run, "task").help or ""
    assert help_text == "Task to plan, usually in quotes."
    assert "agent6 run --from ID" in (plan.description or "")


def test_fork_help_covers_read_only_session_modes() -> None:
    # Fork preserves its source mode: run forks get worktrees, plan and ask forks stay read-only.
    fork = _find(cli_parser.build_parser(), "fork")
    assert (fork.description or "").startswith("Copy a session at one of its saved turns")
    assert "A run copy gets its own git worktree" in (fork.description or "")
    session_help = _positional(fork, "session_id").help or ""
    assert session_help == (
        "Source session id or unambiguous prefix. Default: newest resumable session."
    )
    assert "worktree" not in (_option(fork, "--no-run").help or "")


def test_resume_help_covers_plans_and_asks() -> None:
    # Resume resolves all resumable buckets, including plans and asks.
    resume = _find(cli_parser.build_parser(), "resume")
    assert resume.description == "Continue a paused or interrupted session from its saved state."


def test_run_family_help_explains_actions_in_user_terms() -> None:
    parser = cli_parser.build_parser()
    run = _find(parser, "run")
    assert run.description == "Work on a coding task in a new session."
    assert _positional(run, "task").help == (
        "Task for the agent, usually in quotes. On a terminal, omit it to choose whether to run "
        "the newest plan."
    )
    assert _option(run, "--model").help == (
        "Run the session as SELECTOR, over every config file. A role name takes that role's"
        " model, effort, temperature and settings. PROVIDER/MODEL takes that model with the"
        " settings of the mode's own role: worker, or planner for plan. The session keeps the"
        " choice until another --model."
    )
    parallel = _option(run, "--parallel").help or ""
    assert parallel.startswith("Run the task in isolated children")
    assert 'git.control = "model"' in parallel and "refs" in parallel
    assert "0 refuses metered calls and calls that would spend purchased credits" in (
        _option(run, "--max-usd").help or ""
    )
    assert (_option(run, "--max-plan-points").help or "").startswith(
        "Limit the plan percentage points this command uses"
    )
    assert (_option(run, "--disable-sandbox").help or "").startswith(
        "Run the agent's commands directly on the host"
    )
    assert (_option(run, "--no-commands").help or "").startswith(
        "Do not let this session run commands"
    )

    resume = _find(parser, "resume")
    assert (_option(resume, "--steer").help or "").startswith(
        "Give TEXT to the resumed agent before it next starts work"
    )
    assert "saved commit" in (_option(resume, "--force").help or "")

    plan_run = _find(_find(parser, "plan"), "run")
    assert plan_run.description == "Create a plan for a task."
    ask = _find(parser, "ask")
    assert (ask.description or "").startswith("Ask for a prose answer")
    query = _find(ask, "query")
    assert query.description == ask.description
    assert (_option(query, "--interactive").help or "").startswith(
        "Keep accepting follow-up questions with earlier answers as context"
    )


def test_attach_and_web_say_machine_id() -> None:
    parser = cli_parser.build_parser()
    attach = _find(parser, "attach")
    assert (attach.description or "").startswith("Attach to a session or machine")
    assert "newest session" in (attach.description or "")
    assert "exit non-zero" in (attach.description or "")
    for cmd in ("attach", "web"):
        help_text = _positional(_find(parser, cmd), "target").help or ""
        assert "machine id" in help_text
        assert "machine name" not in help_text


def test_web_non_loopback_help_names_both_opt_ins() -> None:
    web = _find(cli_parser.build_parser(), "web")
    help_text = _option(web, "--allow-non-loopback").help or ""
    assert "[web].allow_non_loopback" in help_text


def test_sessions_help_matches_each_commands_target_scope() -> None:
    parser = cli_parser.build_parser()
    sessions = _find(parser, "sessions")
    description = sessions.description or ""
    assert description.startswith("List sessions for this repository")
    assert "Most subcommands take a session id" in description
    assert "`sessions dir` without an id" in description

    listing = _find(sessions, "list")
    json_help = _option(listing, "--json").help or ""
    for field in (
        "session_id",
        "task_line",
        "cost",
        "plan_observed_points",
        "plan_cap",
        "model",
        "role",
        "id_cell",
        "number",
        "children",
    ):
        assert field in json_help
    assert "child," not in json_help
    show_help = _option(_find(sessions, "show"), "--json").help or ""
    assert "budget" in show_help and "cost_usd" not in show_help

    diff = _find(sessions, "diff")
    assert diff.description == "Print the committed changes a session made."
    commits = _find(sessions, "commits")
    assert commits.description == "List the commits a session made."
    prune = _find(sessions, "prune")
    squashed = _option(prune, "--delete-squashed").help or ""
    assert "recorded target" in squashed
    assert "recovery command" in squashed
    history_search = _find(_find(parser, "history"), "search")
    assert history_search.description == "ripgrep-backed search over this repository's sessions."


def test_sessions_help_calls_a_chain_ref_by_its_name() -> None:
    """The help said "internal commit reference" where the docs and the output say "chain ref"."""
    sessions = _find(cli_parser.build_parser(), "sessions")
    pages = {name: " ".join(sub.format_help().split()) for name, sub in _subparsers(sessions)}
    assert not [name for name, page in pages.items() if "commit reference" in page]
    assert "saved history, chain ref, and worktree" in pages["remove"]
    assert "agent6/* branches and chain refs whose work their target holds" in pages["prune"]
    assert "Also force-delete branches and chain refs whose session records" in pages["prune"]


def test_machine_help_covers_running() -> None:
    machine = _find(cli_parser.build_parser(), "machine")
    assert (machine.description or "").startswith("Author and run agent6 state machines")


def test_config_and_provider_help_cover_all_supported_shapes() -> None:
    parser = cli_parser.build_parser()
    config = _find(parser, "config")
    assert (config.description or "").startswith("Show or change agent6 settings")
    show = _find(config, "show")
    for source in ("default", "global", "repo", "preset", "flag", "machine"):
        assert source in (show.description or "")
    set_command = _find(config, "set")
    assert (set_command.description or "").startswith("Save a setting")
    assert "TOML" in (_positional(set_command, "value").help or "")
    path = _find(config, "path")
    assert "config, secrets, state, skills, and cache" in (path.description or "")

    connect = _find(parser, "connect")
    assert (connect.description or "").startswith("Set up a model provider")
    assert "tries to revoke" in (_option(connect, "--logout").help or "")

    model = _find(parser, "model")
    assert (model.description or "").startswith("Show or set the model")
    assert "On a terminal" in (_positional(model, "route").help or "")


def test_mcp_help_explains_server_setup_in_user_terms() -> None:
    mcp = _find(cli_parser.build_parser(), "mcp")
    add = _find(mcp, "add")
    assert (add.description or "").startswith("Add an MCP server")
    assert "without testing it" in (add.description or "")
    assert (_positional(add, "name").help or "").startswith("Server name")
    listing = _find(mcp, "list")
    assert "does not start or test" in (listing.description or "")


def test_every_preset_flag_completes_and_names_the_command_that_lists_presets() -> None:
    """One flag had three texts, and two of them named no such command."""
    parser = cli_parser.build_parser()
    listed = " `agent6 config presets` lists the choices."
    start = f"Apply a preset, or none to select no preset.{listed}"
    carriers = (
        (_find(parser, "run"), start),
        (_find(_find(parser, "plan"), "run"), start),
        (_find(parser, "query"), start),  # `query` is ask's default verb
        (_find(parser, "resume"), f"Use another strategy preset from this resume on.{listed}"),
    )
    for sub, text in carriers:
        action = _option(sub, "--preset")
        assert action.help == text
        assert getattr(action, "completer", None) is completers._complete_presets


def test_the_model_flag_rides_every_session_verb_with_its_completer() -> None:
    """`--model SELECTOR` rides run, resume, fork, plan run and ask query.

    Completing the roles and the routes.
    """
    parser = cli_parser.build_parser()
    carriers = (
        _find(parser, "run"),
        _find(parser, "resume"),
        _find(parser, "fork"),
        _find(_find(parser, "plan"), "run"),
        _find(parser, "query"),
    )
    for sub in carriers:
        action = _option(sub, "--model")
        assert action.metavar == "SELECTOR"
        assert getattr(action, "completer", None) is completers._complete_selectors
    assert parser.parse_args(["run", "--model", "p/m", "t"]).model == "p/m"
    assert parser.parse_args(["resume", "--model", "m", "sid"]).model == "m"


def test_config_show_keys_complete_like_config_get() -> None:
    """`config show KEY...` completes the same pool `config get` does."""
    parser = cli_parser.build_parser()
    action = _positional(_find(_find(parser, "config"), "show"), "keys")
    assert action.nargs == "*"
    completer = getattr(action, "completer", None)
    assert completer is not None
    assert completer.func is completers._complete_config_keys
    assert completer.keywords == {"settable": False, "sections": True}


def test_option_metavars() -> None:
    parser = cli_parser.build_parser()
    assert _option(_find(parser, "create"), "--max-attempts").metavar == "N"
    assert _option(_find(parser, "search"), "--session").metavar == "SESSION_ID"


def test_model_header_names_reviewer_fallback(capsys: pytest.CaptureFixture[str]) -> None:
    # Every role inherits its unset fields from the default.
    from agent6.ui.cli import entry as cli_entry

    assert cli_entry.main(["model"]) == 0
    out = capsys.readouterr().out
    assert "unset fields inherit models.default" in out


def test_the_directories_epilog_offers_no_env_override() -> None:
    """The directories epilog offers no `AGENT6_*_HOME` override; `XDG_*` alone decides them."""
    epilog = cli_parser.build_parser().epilog or ""
    assert "AGENT6_" not in epilog
    listed = [line.split()[0] for line in epilog.splitlines() if line.startswith("  ")]
    assert listed == ["config", "state", "data", "cache"]
