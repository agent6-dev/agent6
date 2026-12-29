# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Cross-cutting CLI helpers: parser builders, session resolution, messages and styling."""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import getpass
import os
import pathlib
import shlex
import sys
from collections.abc import Callable

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None

from agent6 import directive, errors, paths
from agent6.app import reporter
from agent6.sessions import id, manifest
from agent6.sessions import layout as sessions_layout
from agent6.ui import keymap
from agent6.ui.cli import terminal_guard
from agent6.viewmodel import format

crash_session: contextvars.ContextVar[pathlib.Path | None] = contextvars.ContextVar(
    "crash_session", default=None
)


class NoInputError(errors.OperatorError):
    """The input ended at a prompt that needs an answer: no Enter, so no default."""

    def __init__(self) -> None:
        super().__init__("no input.")


def _sub(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    *,
    help: str,
) -> argparse.ArgumentParser:
    """Add a subparser whose help is also its description; the parent lists its first sentence.

    Args:
        subparsers: The parent's subparsers.
        name: The command.
        help: The command's help.

    Returns:
        The subparser.
    """
    summary, _, rest = help.partition(". ")
    return subparsers.add_parser(
        name,
        help=summary + "." if rest else summary,
        description=help,
        allow_abbrev=False,
    )


SESSION_ID = "Session id or unambiguous prefix"
SESSION_ID_HELP = f"{SESSION_ID}; omit for the newest."


def bind_completer(action: argparse.Action, completer: Callable[..., list[str]]) -> None:
    """Set the callback argcomplete looks up on the argparse action.

    Args:
        action: The argument to complete.
        completer: Offers values for the prefix.
    """
    action.completer = completer  # pyrefly: ignore[missing-attribute]


def _add_session_id(
    parser: argparse.ArgumentParser,
    completer: Callable[..., list[str]],
    *,
    help_text: str = SESSION_ID_HELP,
) -> None:
    """Add the session positional: an id or prefix, omitted for the newest.

    Args:
        parser: The verb's parser.
        completer: Offers the ids the verb accepts; passed in, since `completers` imports this.
        help_text: The argument's help.
    """
    arg = parser.add_argument("session_id", nargs="?", default="", help=help_text)
    bind_completer(arg, completer)


def _add_config_flag(parser: argparse.ArgumentParser) -> None:
    """Add a subcommand's `--config FILE`.

    It lands in `config_after`, so a file typed after the verb never replaces the top-level
    list; `parser.config_files` appends it at dispatch. The default is SUPPRESS because
    argparse copies a nested verb's whole namespace upward: a leaf that saw no `--config`
    would otherwise write None over what a parent collected.

    Args:
        parser: The verb's parser.
    """
    parser.add_argument(
        "--config",
        dest="config_after",
        action="append",
        type=pathlib.Path,
        default=argparse.SUPPRESS,
        metavar="FILE",
        help=(
            "Load FILE after the global and per-repository config files."
            " Repeatable; later files win."
        ),
    )


def add_image_flag(parser: argparse.ArgumentParser, message: str) -> None:
    """Add `--image PATH`, which sends an image file with the command's message.

    Args:
        parser: The command's parser.
        message: What the image goes with: "task" or "question".
    """
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        default=[],
        type=pathlib.Path,
        metavar="PATH",
        help=(
            f"Send the image at PATH with the {message}: a static PNG, JPEG, GIF or WebP of at"
            " most 2MiB. Repeat for up to four images, 4MiB together."
        ),
    )


def add_git_init_flag(parser: argparse.ArgumentParser) -> None:
    """Add `--git-init`, which sets `[git].auto_init` for one start."""
    parser.add_argument(
        "--git-init",
        action="store_true",
        help=(
            "In a directory outside every git repository, run `git init` and commit every file"
            " there except `.agent6/`, the sandbox.hide_paths entries and what an ignore rule"
            " excludes, as `initial commit`, before the session starts."
            " Inside a repository, change nothing. Default: [git].auto_init."
        ),
    )


def _add_budget_flags(parser: argparse.ArgumentParser) -> None:
    """Add the per-run `[budget]` override flags."""
    group = parser.add_argument_group("budget", "-1 removes a limit.")
    group.add_argument(
        "--max-usd",
        type=float,
        default=None,
        metavar="USD",
        help=(
            "Limit this command's metered spending, in US dollars;"
            " 0 refuses metered calls and calls that would spend purchased credits."
            " Default: [budget].max_usd."
        ),
    )
    group.add_argument(
        "--max-plan-points",
        type=float,
        default=None,
        metavar="POINTS",
        help=(
            "Limit the plan percentage points this command uses on a subscription provider;"
            " 0 refuses plan-metered calls. Default: [budget].max_plan_points."
        ),
    )
    group.add_argument(
        "--max-tokens-fallback",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Limit the input plus output tokens of calls with no price data; 0 refuses those"
            " calls. Default: [budget].max_tokens_fallback."
        ),
    )


def _add_sandbox_flags(parser: argparse.ArgumentParser, *, approvals: bool = True) -> None:
    """Add per-invocation sandbox overrides for commands that can run commands.

    `--disable-sandbox` is a one-off `sandbox.isolation = "none"`.
    `--auto-approve` sets `sandbox.run_commands` to `allow` unless it is `deny`.

    Args:
        parser: The verb's parser.
        approvals: Include the model command approval flags.
    """
    group = parser.add_argument_group("sandbox")
    group.add_argument(
        "--disable-sandbox",
        action="store_true",
        help=(
            "Run the agent's commands directly on the host with no sandbox. Use only on a"
            " disposable or already-isolated machine; the host becomes the only boundary."
        ),
    )
    if not approvals:
        return
    approval = group.add_mutually_exclusive_group()
    approval.add_argument(
        "--auto-approve",
        action="store_true",
        help=(
            "Approve every sandboxed command and MCP tool call for this invocation without"
            " prompting; sandbox.run_commands = `deny` still refuses commands."
            " With --disable-sandbox, this gives the agent unprompted host access."
        ),
    )
    approval.add_argument(
        "--no-commands",
        action="store_true",
        help=(
            "Do not let this session run commands: no run_command, verify gate, or background"
            " commands. Sets sandbox.run_commands to `deny`."
        ),
    )


def prompt_input(prompt: str) -> str:
    """Return a non-secret line from `input()` with terminal editing where available."""
    if sys.stdin.isatty():
        with contextlib.suppress(ImportError):
            import readline  # noqa: F401, PLC0415

    return input(prompt)


def safe_input(prompt: str) -> str | None:
    """Return the stripped input, or None on EOF or an unreadable stdin; an interrupt propagates."""
    try:
        return prompt_input(prompt).strip()
    except (EOFError, OSError):
        return None


def read_line(prompt: str) -> str:
    """Return the stripped line typed at a free-text prompt, "" for Enter.

    Args:
        prompt: The prompt.

    Returns:
        The line.

    Raises:
        NoInputError: The input ended.
    """
    if (line := safe_input(prompt)) is None:
        raise NoInputError
    return line


def prompt_choice(
    prompt: str,
    *,
    read: Callable[[str], str | None] = prompt_input,
    default: str | None = "no",
    words: tuple[str, ...] = (),
) -> str | None:
    """Ask until a line gives an answer the prompt takes.

    Args:
        prompt: The first line asked, its choices and default included.
        read: Returns the line typed at a prompt; None or an `EOFError` is the end of input.
            Any other error it raises passes through.
        default: The answer of an empty line; None asks again at one.
        words: The answers the prompt takes; empty for a yes-or-no question.

    Returns:
        "yes" or "no", or one of the words; None at the end of input, whatever the default.
    """
    if words:
        choices = tuple(keymap.Answer(None, word, word) for word in words)
        suffix = f"({'/'.join(words)}){f' [{default}]' if default else ''}: "
    else:
        choices = keymap.YES_NO
        suffix = keymap.approval_prompt_suffix(choices, default or "")
    while True:
        try:
            line = read(prompt)
        except EOFError:
            line = None
        if line is None:
            return None
        # `answer_for` reads an empty line as a no.
        word = line.strip() or default
        if word and (answer := keymap.answer_for(word, choices)) is not None:
            return answer
        prompt = f"{keymap.ASK_AGAIN} {suffix}"


def recorded_mode(session_id: str) -> str:
    """Return the mode in a session's record, "" where none reads; an empty id is the newest."""
    try:
        layout = resolve_or_newest_layout(pathlib.Path.cwd(), session_id)
        return manifest.read_manifest(layout.session_dir).mode if layout is not None else ""
    except (id.SessionIdError, manifest.ManifestError):
        return ""


def steer_problem(text: str, surface: directive.Surface = "start", mode: str = "") -> str | None:
    """Return a steer refusal with the terminal's remedy, or None for valid text."""
    problem = directive.steer_problem(text, surface, mode)
    if problem is not None and "composer command" in problem:
        return f"{problem}; start this session, then type it in the composer"
    return problem


def editor_argv() -> list[str] | None:
    """Return `$EDITOR` as argv (default vi), or None after naming its unbalanced quoting."""
    editor = os.environ.get("EDITOR", "vi")
    try:
        return shlex.split(editor) or ["vi"]
    except ValueError as exc:
        error(f"$EDITOR {editor!r} is not a valid command: {exc}")
        return None


def sgr(text: str, code: str) -> str:
    """Return the text in an ANSI style on a tty, plain otherwise; blank text stays bare."""
    if not text.strip() or not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _runs_dir(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the `runs/` directory under the per-repo state dir."""
    return sessions_layout.bucket_dir(paths.state_dir(repo_root), "runs")


def _plans_dir(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the `plans/` directory under the per-repo state dir."""
    return sessions_layout.bucket_dir(paths.state_dir(repo_root), "plans")


def nothing_yet(what: str = "sessions") -> str:
    """Return the one first-contact line for a fresh install, naming the way out."""
    return f'no {what} yet. Start one with `agent6 run "<task>"`.'


# The stderr conventions belong to app.reporter; every CLI message goes through these.
error = reporter.STDIO_REPORTER.error
note = reporter.STDIO_REPORTER.note
refuse = reporter.STDIO_REPORTER.refuse
warn = reporter.STDIO_REPORTER.warn


def note_removed_cwd(checkout: pathlib.Path) -> None:
    """Say the shell's directory is gone when the command removed the worktree it was typed in.

    Args:
        checkout: The checkout the note says to `cd` into.
    """
    try:
        pathlib.Path.cwd()
    except FileNotFoundError:
        note(f"this shell's directory is gone; cd {checkout}")


# The one sentence every command's id argument prints.
MACHINE_ID_HELP = "Machine id (a directory under the per-repo state dir's machines/)."
REPO_FLAG_HELP = "Write to the per-repo config instead of the global config."


def print_nothing_yet(what: str = "sessions") -> None:
    """Print that there is nothing yet and how to change that; an empty state dir is no fault."""
    print(nothing_yet(what), file=sys.stderr)


def session_bucket_dirs(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return every session bucket dir, present or not; iterators skip the missing ones."""
    state = paths.state_dir(repo_root)
    return [sessions_layout.bucket_dir(state, subdir) for subdir in sessions_layout.SESSION_BUCKETS]


def all_session_dirs(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return every session directory across all buckets, so a bare `attach` finds an ask too."""
    dirs: list[pathlib.Path] = []
    for bucket in session_bucket_dirs(repo_root):
        if bucket.is_dir():
            dirs.extend(p for p in bucket.iterdir() if p.is_dir())
    return dirs


def _default_bucket_dirs(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return the buckets a bare command chooses from: every one but the reviewers'."""
    return [
        bucket
        for bucket in session_bucket_dirs(repo_root)
        if bucket.name != sessions_layout.EVIDENCE_BUCKET
    ]


def resolve_session_layout(
    repo_root: pathlib.Path, query: str, *, allow_husk: bool = False
) -> sessions_layout.SessionLayout:
    """Resolve a session id or unique prefix across every bucket.

    Args:
        repo_root: The repo.
        query: The id or prefix.
        allow_husk: Accept a session with no manifest and no log, for `sessions remove`.

    Returns:
        The session's layout.

    Raises:
        SessionIdError: No session matches, several do, or the match is a husk. A miss that is
            live in other directories names them.
    """
    try:
        layout = id.resolve_session(paths.state_dir(repo_root), query)
    except id.SessionIdError as exc:
        if exc.no_match and (refusal := id.live_elsewhere(query)):
            raise id.SessionIdError(refusal, no_match=True) from exc
        raise
    from agent6.viewmodel import listing  # noqa: PLC0415

    if not allow_husk and listing.is_session_husk(layout.session_dir):
        raise id.SessionIdError(
            f"session {layout.session_id} crashed before it ever started (no log, nothing"
            f" to resume); `agent6 sessions remove {layout.session_id}` removes it"
        )
    return layout


def resolve_target(target: str) -> sessions_layout.SessionLayout | None:
    """Return the named session, or the newest when none was named, printing why when neither."""
    try:
        layout = resolve_or_newest_layout(pathlib.Path.cwd(), target)
    except id.SessionIdError as exc:
        error(f"{exc}")
        return None
    if layout is None:
        print_nothing_yet()
    return layout


def newest_layout_holding(
    repo_root: pathlib.Path, *children: str
) -> sessions_layout.SessionLayout | None:
    """Return the newest session holding any named child, or None."""
    candidates = [
        d
        for bucket in _default_bucket_dirs(repo_root)
        if bucket.is_dir()
        for d in bucket.iterdir()
        if d.is_dir() and any((d / c).exists() for c in children)
    ]
    if not candidates:
        return None
    from agent6.viewmodel import listing  # noqa: PLC0415

    return sessions_layout.layout_of(max(candidates, key=listing.session_mtime))


def resolve_or_newest_layout(
    repo_root: pathlib.Path, session_id: str, *, allow_husk: bool = False
) -> sessions_layout.SessionLayout | None:
    """Resolve an explicit session id, or the newest session when the id is empty.

    Args:
        repo_root: The repo.
        session_id: The id or prefix, or "".
        allow_husk: Accept a session with no manifest and no log.

    Returns:
        The layout; None only when the id is empty and no session exists.

    Raises:
        SessionIdError: An explicit id has no match (`.no_match` set) or several.
    """
    if session_id:
        return resolve_session_layout(repo_root, session_id, allow_husk=allow_husk)
    from agent6.viewmodel import listing  # noqa: PLC0415

    newest = listing.newest_session_dir(_default_bucket_dirs(repo_root))
    if newest is None:
        return None
    return sessions_layout.layout_of(newest)


def _enforce_root_policy(allow_root: bool) -> int | None:
    """Refuse to run as root without `--allow-root` or `AGENT6_ALLOW_ROOT=1`.

    Privileges are never dropped: under sudo the jailed commands run as root, and the
    jail is the boundary.

    Args:
        allow_root: The opt-in.

    Returns:
        The exit code to refuse with, or None to proceed (with a loud banner as root).
    """
    if not paths.is_root():
        return None
    if not paths.root_optin_enabled(allow_root):
        print(
            "REFUSING: running as root. An LLM-driven agent as root is dangerous;"
            " if a task genuinely needs it, re-run as `agent6 --allow-root <command> ...`"
            " (the flag goes before the command), or set AGENT6_ALLOW_ROOT=1.",
            file=sys.stderr,
        )
        return 2
    user = paths.effective_user()
    who = f" on behalf of {user.name} (uid {user.uid})" if user.via_sudo else ""
    print(
        f"[agent6] WARNING: running as root{who}. The LLM's commands execute as"
        " root. Under sudo, agent6 chowns config and secrets writes back to you,"
        " and the state dir at run teardown, not workspace files. Proceed with care.",
        file=sys.stderr,
    )
    return None


# The ANSI SGR per `viewmodel.format.status_level`; the TUI's Rich map is the sibling.
_LEVEL_SGR: dict[format.StatusLevel, str] = {
    "ok": "",
    "info": "",
    "active": "1;36",
    "warn": "33",
    "error": "1;31",
    "neutral": "",
}


def styled_status(
    status: str, reason: format.StatusReason, *, color: bool, label: str | None = None
) -> tuple[str, str]:
    """Return a listing row's status as (styled label, plain label); the plain one drives widths.

    Args:
        status: The status word, which picks the colour.
        reason: The status's reason, folded into the label.
        color: Style the label.
        label: Overrides the text.

    Returns:
        The styled and plain labels.
    """
    text = format.status_label(status, reason) if label is None else label
    sgr_code = _LEVEL_SGR[format.status_level(status)]
    if color and sgr_code:
        return f"\x1b[{sgr_code}m{text}\x1b[0m", text
    return text, text


def read_secret(prompt: str) -> str:
    """Read one secret line: stars on a terminal, a plain line off one.

    Args:
        prompt: The text before the hidden input.

    Returns:
        The line as entered, without its newline.

    Raises:
        EOFError: The stream ended or Ctrl-D cancelled input.
        KeyboardInterrupt: Ctrl-C cancelled input.
    """
    if not sys.stdin.isatty():
        print(prompt, end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        return line.rstrip("\r\n")
    if termios is None or tty is None:
        return getpass.getpass(prompt)
    try:
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
    except (OSError, ValueError, termios.error):
        return getpass.getpass(prompt)
    out = terminal_guard.raw_stream(sys.stderr)
    try:
        print(prompt, end="", file=out, flush=True)
        characters: list[str] = []
        while True:
            char = sys.stdin.read(1)
            if char in ("", "\x04"):
                raise EOFError
            if char == "\x03":
                raise KeyboardInterrupt
            if char in ("\r", "\n"):
                return "".join(characters)
            if char in ("\b", "\x7f"):
                if characters:
                    characters.pop()
                    out.write("\b \b")
            else:
                characters.append(char)
                out.write("*")
            out.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        print(file=out, flush=True)
