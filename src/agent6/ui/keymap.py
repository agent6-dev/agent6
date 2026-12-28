# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold every key agent6 answers to, in one table.

The same key often means the same thing on several surfaces; spelling them
once keeps them from drifting and makes a collision visible in one file. A
leaf with no agent6 or textual imports, so every front-end can read it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection


@dataclasses.dataclass(frozen=True, slots=True)
class Answer:
    """One answer to an approval.

    Attributes:
        key: The letter; None for an answer typed as its word, clicked, or chosen as a tab stop.
        answer: The value written to the answer bridge.
        label: The short label without the duration.
        aliases: The words the CLI prompt also takes.
        standing: The answer stands for the rest of the session.
        grants: Allows the call; the bridge's rule, pinned to this table.
        host_label: The word a host's ask shows in place of `label`; "" keeps `label`.
    """

    key: str | None
    answer: str
    label: str
    aliases: tuple[str, ...] = ()
    standing: bool = False
    grants: bool = False
    host_label: str = ""

    @property
    def display_label(self) -> str:
        """Name the duration of a standing answer."""
        return f"{self.label} for this session" if self.standing else self.label


# The order they are offered in, everywhere.
APPROVAL_ANSWERS: tuple[Answer, ...] = (
    Answer("y", "yes", "allow", ("yes",), grants=True),
    Answer(
        "a",
        "session",
        "allow all",
        ("all", "always", "session"),
        standing=True,
        grants=True,
        host_label="allow host",
    ),
    Answer("n", "no", "deny", ("no",)),
    Answer("d", "session-deny", "deny all", ("never",), standing=True, host_label="deny host"),
    Answer(None, "deny-unlisted", "deny unlisted", ("unlisted",), standing=True),
)


def offered(answers: Collection[str], *, host: bool = False) -> tuple[Answer, ...]:
    """Return the rows for the answers a prompt offers, in table order.

    Args:
        answers: The prompt's answers, as the bridge spells them.
        host: The prompt asks about one host, so its standing answers name the host.

    Returns:
        The rows, each carrying the label its prompt shows.
    """
    return tuple(
        dataclasses.replace(entry, label=entry.host_label) if host and entry.host_label else entry
        for entry in APPROVAL_ANSWERS
        if entry.answer in answers
    )


def answer_entry(answer: str) -> Answer:
    """Return the table's row for a bridge value; one outside the table is a programming error."""
    return next(entry for entry in APPROVAL_ANSWERS if entry.answer == answer)


# A yes-or-no question's rows.
YES_NO = offered(("yes", "no"))

# What a CLI prompt starts with when it asks again, after a line that matched no answer.
ASK_AGAIN = "give one option:"


def answer_for(typed: str, choices: tuple[Answer, ...]) -> str | None:
    """Match an offered letter, label or alias.

    Args:
        typed: The operator's reply; case and surrounding whitespace are ignored.
        choices: The rows the prompt offers.

    Returns:
        The bridge value, "no" for an empty line; None for a line that matches no row.
    """
    word = typed.strip().lower()
    if not word:
        return "no"
    for entry in choices:
        if word in (entry.key, entry.label, entry.display_label, *entry.aliases):
            return entry.answer
    return None


def approval_prompt_suffix(choices: tuple[Answer, ...], default: str = "no") -> str:
    """Return the `[y/N/a/d]` suffix the CLI prompt ends with, the default's letter a capital."""
    # The plain answers first, then the standing ones the line goes on to explain.
    ordered = [e for e in choices if not e.standing] + [e for e in choices if e.standing]
    letters = "/".join(k.upper() if e.answer == default else k for e in ordered if (k := e.key))
    # An answer with no letter is explained by the word that answers it.
    scoped = ", ".join(
        f"{e.key or e.aliases[0]} = {e.display_label}" for e in choices if e.standing
    )
    return f"[{letters}]  ({scoped}): " if scoped else f"[{letters}]: "


TUI_SEND_KEY = "Enter"
WEB_SEND_NOW_KEY = "Ctrl+Enter"


def composer_help(name: str, help_text: str, *, web: bool) -> str:
    """Return command help with the immediate steer keys the composer accepts."""
    if name != "/now":
        return help_text
    keys = f"{WEB_SEND_NOW_KEY} with plain text" if web else f"/now <text>, then {TUI_SEND_KEY}"
    return f"{help_text}: {keys}"


FINDINGS = "Findings"
ANSWER_QUESTION = "Answer a question…"
PRUNE_MERGED_CONFIRM = (
    "Prune merged sessions?",
    "Runs `agent6 sessions prune`: deletes run branches git can remove as merged"
    " (reachable from the checked-out branch), merged sessions' chain refs, the"
    " worktrees of merged forks and group clone dirs whose children are all here."
    " A session whose base branch already holds its work is recorded as merged first."
    " Squash-merged branches and ones merged elsewhere are kept and named;"
    " unmerged ones are never touched.",
    "Prune",
)
STOP_TURN_CONFIRM = (
    "Stop after this turn?",
    "The current turn finishes (its tool results and auto-commit land), "
    "then the session stops. A session `agent6 resume` accepts stays resumable.",
    "Stop",
)
REVIEW_TEXT = {
    "back": "Back",
    "fix": "Fix",
    "fix_all": "Fix all open",
    "resolve": "Resolve",
    "reopen": "Reopen",
    "refresh": "Refresh",
    "receipt": "Receipt",
    "revert": "Ask a session to revert…",
    "help": "Help",
    "keys": "Keys & actions",
    "palette": "Command palette",
    "reason": "Reason (required, at most 2,000 characters)",
    "reason_length": "The reason must have 1 to 2,000 characters.",
    "duplicate": "Duplicate finding ID (for duplicate only)",
    "submit": "Submit",
    "cancel": "Cancel",
    "resume": "Resume to fix",
    "confirm": "Resume this session to reproduce finding {finding_id}? The finding stays open.",
    "confirm_all": "Resume this session to reproduce every open finding? They stay open.",
    "steer": "Steer to fix",
    "confirm_live": "Steer this session to reproduce finding {finding_id}? The finding stays open.",
    "confirm_all_live": "Steer this session to reproduce every open finding? They stay open.",
    "nothing_to_fix": "No open finding without a queued Fix.",
    "empty": "No recorded findings.",
    "summary": "Open: {block} block, {warn} warn, {nit} nit. Review: {completion}.",
    "detail": (
        "{finding_id} · {status} · {severity}\n{location}\n{title}\n{detail}\nFix: {fix_state}"
    ),
    "pre_existing": "  Pre-existing line: {base_location}. {reason}\n  Blame: {commits}",
    "history": "{action}: {reason}",
    "result": "{message} (request {request_id})",
    "preview": "Reviewed diff: {location}",
    "missing": "No recorded review target.",
    "trees_missing": (
        "The reviewed trees are not in this repository: the review ran on another checkout."
    ),
    "no_hunk": "No cited hunk is available in this preview.",
    "truncated": "\n… (truncated)",
}
REVIEW_COLUMNS = ("Status", "Severity", "Title", "Location", "ID")
REVIEW_HINTS = ("↑↓ selects a finding; Tab focuses its detail or read-only diff.",)
REVIEW_DISPOSITIONS = (
    ("Fixed", "fixed"),
    ("False positive", "false_positive"),
    ("Intentional", "intentional"),
    ("Won't fix", "wont_fix"),
    ("Duplicate", "duplicate"),
    ("Pre-existing line", "pre_existing"),
)


# Every key a TUI screen binds to a menu action, by screen; an action absent here is reachable
# from the menu and the palette only. Commas join one action's aliases; the first carries the
# footer entry. A destructive letter is confirmed before it acts.
SCREEN_KEYS: dict[str, dict[str, str]] = {
    "hub": {
        "new_work": "n",
        "open_selected": "enter",
        "merge_selected": "m",
        "review_selected": "R",
        "delete_selected": "d",
        "refresh": "r",
        "quit": "q",
        "open_config": "c",
        "open_machines": "M",
        "open_files": "F",
        "view_logs": "l",
        "view_findings": "v",
        "toggle_children": "space",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    # The run views carry no bare letters: the composer has the keyboard. Ctrl+K returns to
    # the hub, the session switcher, as the web's Ctrl-K opens its switcher.
    "conversation": {
        "background_command": "ctrl+b",
        "close": "escape,ctrl+k",
        "quit_hub": "ctrl+q",
        "history_search": "ctrl+r",
        "cycle_detail": "ctrl+t",
        "find": "ctrl+f",
        "page_up": "pageup",
        "page_down": "pagedown",
        "scroll_top": "ctrl+home",
        "scroll_bottom": "ctrl+end",
        "copy": "ctrl+c",
        "toggle_dashboard": "ctrl+d",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "dashboard": {
        "background_command": "ctrl+b",
        "to_hub": "escape,ctrl+k",
        "quit_hub": "ctrl+q",
        "stop_child": "x",
        "message_child": "m",
        "retire_task": "r",
        "history_search": "ctrl+r",
        "focus_next_pane": "tab",
        "focus_prev_pane": "shift+tab",
        "page_up": "pageup",
        "page_down": "pagedown",
        "scroll_top": "ctrl+home",
        "scroll_bottom": "ctrl+end",
        "copy": "ctrl+c",
        "toggle_dashboard": "ctrl+d",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "findings": {
        "close": "escape,q",
        "fix": "f",
        "fix_all": "F",
        "resolve": "s",
        "reopen": "o",
        "receipt": "e",
        "refresh": "r",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "files": {
        "close": "escape,q",
        "toggle_tree": "t",
        "toggle_outline": "o",
        "toggle_source": "s",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "finding disposition": {"submit": "ctrl+s", "close": "escape"},
    "receipt": {"close": "escape,q", "revert": "r"},
    "new work": {
        "close": "escape",
        "quit_hub": "ctrl+q",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    # `l` closes the log too: the key that opened it toggles it shut.
    "event log": {
        "close": "escape,q,l",
        "page_up": "pageup",
        "page_down": "pagedown",
        "scroll_top": "ctrl+home",
        "scroll_bottom": "ctrl+end",
        "reload": "r",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "config": {
        "reload": "r",
        "close": "escape,q",
        "quit": "ctrl+q",
        "edit": "e",
        "add_provider": "a",
        "add_mcp_server": "c",
        "add_skill": "s",
        "add_reviewer": "v",
        "remove_entry": "x",
        "choose_preset": "p",
        "add_preset": "P",
        "reset": "d",
        "search": "/",
        "toggle_modified": "m",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    # `r` refreshes on every screen that refreshes, so running a machine takes the shifted letter.
    "machines": {
        "close": "escape,q",
        "quit": "ctrl+q",
        "view": "v",
        "run": "R",
        "resume": "u",
        "restart": "S",
        "watch": "w",
        "create": "c",
        "refresh": "r",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "machine watch": {
        "close": "escape,q",
        "steer": "s",
        "poke": "m",
        "stop": "x",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
    "questions": {
        "close": "escape,q",
        "quit": "ctrl+q",
        "answer_question": "enter",
        "refresh": "r",
        "help": "question_mark",
        "command_palette": "ctrl+p",
    },
}
