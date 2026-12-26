# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One table for the approval letters, read by every surface that offers them."""

from __future__ import annotations

from importlib import resources

from agent6.sessions import ipc_approvals
from agent6.tools import fetch
from agent6.ui import keymap

_SCOPED = keymap.offered(ipc_approvals.SCOPE_ANSWERS)


def test_the_answers_and_their_order() -> None:
    assert [(e.key, e.answer) for e in keymap.APPROVAL_ANSWERS] == [
        ("y", "yes"),
        ("a", "session"),
        ("n", "no"),
        ("d", "session-deny"),
        (None, "deny-unlisted"),
    ]
    assert [e.answer for e in keymap.APPROVAL_ANSWERS if e.standing] == [
        "session",
        "session-deny",
        "deny-unlisted",
    ]


def test_the_cli_names_the_duration_of_each_standing_answer() -> None:
    assert keymap.approval_prompt_suffix(_SCOPED) == (
        "[y/N/a/d]  (a = allow all for this session, d = deny all for this session): "
    )
    assert keymap.approval_prompt_suffix(keymap.YES_NO) == "[y/N]: "
    assert keymap.approval_prompt_suffix(keymap.YES_NO, "yes") == "[Y/n]: "


def test_stdin_accepts_the_displayed_label_only_where_offered() -> None:
    assert [e.display_label for e in keymap.YES_NO] == ["allow", "deny"]
    host = keymap.offered(fetch.ANSWERS, host=True)
    for choices in (_SCOPED, host):
        for entry in choices:
            assert keymap.answer_for(f" {entry.display_label.upper()} ", choices) == entry.answer
    assert keymap.answer_for("allow all for this session", host) is None
    assert keymap.answer_for("deny host for this session", _SCOPED) is None
    assert keymap.answer_for("allow all for this session", keymap.YES_NO) is None


def test_a_hosts_ask_names_the_host_on_its_standing_answers() -> None:
    """A host's standing answers say "host": "allow all" beside a host reads as every host."""
    host = keymap.offered(fetch.ANSWERS, host=True)
    assert keymap.approval_prompt_suffix(host) == (
        "[y/N/a/d]  (a = allow host for this session, d = deny host for this session, "
        "unlisted = deny unlisted for this session): "
    )
    assert [e.answer for e in host] == [*ipc_approvals.SCOPE_ANSWERS, "deny-unlisted"]
    assert keymap.answer_for("allow host", host) == "session"
    assert keymap.answer_for("deny host", host) == "session-deny"
    assert keymap.answer_for("deny unlisted", host) == "deny-unlisted"
    assert keymap.answer_for("allow all", host) is None
    assert keymap.answer_for("deny all", host) is None
    assert keymap.answer_for("unlisted", host) == "deny-unlisted"
    assert keymap.answer_for("unlisted", _SCOPED) is None


def test_deny_unlisted_has_no_letter_and_a_bare_enter_never_means_it() -> None:
    """The fifth answer is typed as its word; an empty line stays the safe "no"."""
    host = keymap.offered(fetch.ANSWERS, host=True)
    assert keymap.answer_for("u", host) is None
    for typed in ("", " ", "\n"):
        assert keymap.answer_for(typed, host) == "no", repr(typed)


def test_a_prompt_offers_only_the_answers_it_lists() -> None:
    """A prompt with no "allow once" shows no `y`, and its letter answers nothing."""
    choices = keymap.offered(("session", "no", "session-deny"), host=True)
    assert keymap.approval_prompt_suffix(choices) == (
        "[N/a/d]  (a = allow host for this session, d = deny host for this session): "
    )
    assert keymap.answer_for("y", choices) is None
    assert keymap.answer_for("allow", choices) is None
    assert keymap.answer_for("allow host", choices) == "session"


def test_a_letter_or_its_word_answers() -> None:
    for typed in ("y", "Y", " yes ", "YES"):
        assert keymap.answer_for(typed, _SCOPED) == "yes"
    for typed in ("a", "all", "always", "session"):
        assert keymap.answer_for(typed, _SCOPED) == "session"
    for typed in ("d", "never"):
        assert keymap.answer_for(typed, _SCOPED) == "session-deny"


def test_typed_labels_keep_the_scope_of_the_offered_answer() -> None:
    """Typing 'deny' must not deny later calls, even when only 'deny all' is offered."""
    assert keymap.answer_for("allow", _SCOPED) == "yes"
    assert keymap.answer_for(" Allow All ", _SCOPED) == "session"
    assert keymap.answer_for("deny", _SCOPED) == "no"
    assert keymap.answer_for("deny all", _SCOPED) == "session-deny"
    assert keymap.answer_for("deny", keymap.offered(("session-deny",))) is None
    assert keymap.answer_for("allow host", _SCOPED) is None


def test_an_empty_line_denies_and_an_unknown_word_answers_nothing() -> None:
    """`[y/N]` names the default, the safe answer; a word it does not offer read as that no."""
    for typed in ("n", "", "   "):
        assert keymap.answer_for(typed, _SCOPED) == "no"
    for typed in ("maybe", "yolo", "yse", "y please"):
        assert keymap.answer_for(typed, _SCOPED) is None


def test_a_scoped_answer_needs_a_scoped_prompt() -> None:
    """At a prompt nobody may answer for the session, `a` and `d` answer nothing."""
    assert keymap.answer_for("a", keymap.YES_NO) is None
    assert keymap.answer_for("d", keymap.YES_NO) is None
    assert keymap.answer_for("y", keymap.YES_NO) == "yes"
    assert keymap.answer_for("allow", keymap.YES_NO) == "yes"
    assert keymap.answer_for("allow all", keymap.YES_NO) is None
    assert keymap.answer_for("deny all", keymap.YES_NO) is None


def test_the_web_draws_the_answers_from_the_table() -> None:
    """The web's buttons and labels come from this table, not from words of its own."""
    from agent6.ui.web import page

    js = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    for label in ("'Allow all'", "'Deny all'", "'session-deny'"):
        assert label not in js
    assert '"hostLabel": "Allow host for this session"' in page.CLIENT_JS
    assert '"label": "Deny unlisted for this session"' in page.CLIENT_JS


def test_the_keymap_and_the_bridge_agree_on_the_values() -> None:
    """`record_answer` decides an answer's meaning without `ui.keymap`; the two are pinned here."""
    import pathlib
    from tempfile import mkdtemp

    values = [entry.answer for entry in keymap.APPROVAL_ANSWERS]
    assert values == ["yes", "session", "no", "session-deny", "deny-unlisted"]

    # Which answers grant this call, and which persist for the scope.
    grants = {
        v
        for v in values
        if ipc_approvals.record_answer(pathlib.Path(mkdtemp()), v, None, values).approved
    }
    assert grants == {"yes", "session"}
    assert {entry.answer for entry in keymap.APPROVAL_ANSWERS if entry.grants} == grants
    # The marker each standing answer on a host's ask writes; "deny-unlisted" covers every host.
    markers = {
        "session": ["session.allow.host.pypi.org"],
        "session-deny": ["session.deny.host.pypi.org"],
        "deny-unlisted": ["session.deny.host"],
    }
    for entry in keymap.APPROVAL_ANSWERS:
        d = pathlib.Path(mkdtemp())
        verdict = ipc_approvals.record_answer(d, entry.answer, "host.pypi.org", fetch.ANSWERS)
        written = sorted(path.name for path in ipc_approvals.approvals_path(d).glob("session.*"))
        assert written == markers.get(entry.answer, []), entry.answer
        assert verdict.standing == entry.standing == bool(written), entry.answer


def test_an_unrecognised_answer_denies_and_persists_nothing() -> None:
    import pathlib
    from tempfile import mkdtemp

    d = pathlib.Path(mkdtemp())
    assert ipc_approvals.record_answer(
        d, "truncated", "command", ipc_approvals.SCOPE_ANSWERS
    ) == ipc_approvals.Verdict(False, False)
    assert not ipc_approvals.session_allow_set(d, "command") and not ipc_approvals.session_deny_set(
        d, "command"
    )


def test_an_answer_the_prompt_did_not_offer_denies_and_persists_nothing() -> None:
    """A bridge file may hold any word; only the prompt's own answers count."""
    import pathlib
    from tempfile import mkdtemp

    d = pathlib.Path(mkdtemp())
    offered = ("session", "no", "session-deny")
    for answer in ("yes", "session"):
        verdict = ipc_approvals.record_answer(d, answer, "host.pypi.org", ("no",))
        assert verdict == ipc_approvals.Verdict(False, False), answer
    assert ipc_approvals.record_answer(d, "yes", "host.pypi.org", offered) == ipc_approvals.Verdict(
        False, False
    )
    assert not ipc_approvals.session_allow_set(d, "host.pypi.org")


def test_command_word_completion_never_fires_inside_an_instruction() -> None:
    """A line with spaces completes only a registered argument."""
    from agent6.ui.cli import menu_input
    from agent6.ui.tui import composer
    from agent6.ui.web import page

    assert [c for c, _ in composer.steer_completion_rows("/t", mode="steer")] == ["/task"]
    for line in ("fix it /t", "please /ta", "/task already typed "):
        assert composer.steer_completion_rows(line, mode="steer") == [], line

        reader = menu_input._Reader("", {"/task": "task"}, [])
        reader.insert(line)
        output: list[str] = []
        reader.open_menu(output.append)
        assert output == ["\a"] and reader.line == line

    # The web asks the same of the textarea's whole value.
    assert "v.startsWith('/') && !/\\s/.test(v)" in page.CLIENT_JS


def test_one_key_never_means_two_things_on_one_screen() -> None:
    """No key, alias included, serves two actions."""
    for screen, table in keymap.SCREEN_KEYS.items():
        keys = [key for spec in table.values() for key in spec.split(",")]
        assert len(keys) == len(set(keys)), f"{screen} binds a key twice"


def test_refresh_is_r_wherever_a_screen_refreshes() -> None:
    """One letter, one meaning across screens."""
    for screen, table in keymap.SCREEN_KEYS.items():
        refreshers = [key for action, key in table.items() if action in ("refresh", "reload")]
        assert refreshers in ([], ["r"]), f"{screen} refreshes on {refreshers}, not r"


def test_the_approval_letters_are_free_on_every_view_of_a_session() -> None:
    """The four answer letters bind beside a run view's table; no table letter shadows an answer."""
    letters = {e.key for e in keymap.APPROVAL_ANSWERS if e.key is not None}
    assert letters == {"y", "a", "n", "d"}
    for screen in ("conversation", "dashboard", "machine watch"):
        taken = {key for spec in keymap.SCREEN_KEYS[screen].values() for key in spec.split(",")}
        assert not (taken & letters), f"{screen} takes an approval letter"


def test_danger_controls_match_across_interfaces() -> None:
    """Compare marked openers and confirmations, including actions offered in several places."""
    import ast
    import collections
    import pathlib

    ui = pathlib.Path(keymap.__file__).parent
    marked: list[str] = []
    for path in (ui / "tui").glob("*.py"):
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(call, ast.Call):
                continue
            args = {k.arg: k.value for k in call.keywords}
            if "danger" not in args or ast.unparse(args["danger"]) not in ("True", "restart"):
                continue
            if "confirm_label" in args:
                label = ast.unparse(args["confirm_label"]).strip("'")
                marked.append(f"{path.stem}:{label}")
            else:
                marked.append(ast.unparse(call.args[1]).strip("'"))

    # A web button may serve several TUI controls. Discard and Run scripts are web-only.
    counterparts = {
        "children": {"'danger', 'Stop…'": "stop_child"},
        "config": {
            "'danger', 'Remove preset…'": "remove_preset",
            "'danger', 'Remove ' +": "remove_entry remove_entry",
            "'danger', 'Remove…'": "remove",
            "'danger', 'Remove')": "config_forms:Remove config_page:Remove",
            "'Remove', true)": "config_page:Remove",
        },
        "hub": {
            "'mini quiet danger'": "prune prune_squashed clear_asks",
            "...pruneMergedConfirm, true)": "home:action",
            "'Force-delete', true)": "home:Prune",
            "'Delete', true)": "home:Clear",
            "label, restart)": "machines:label",
        },
        "machine": {"'button', 'danger')": "stop", "'Stop', true)": "machines:Stop"},
        "run": {
            "'button', 'danger')": "stop_now",
            "'danger delete-btn'": "delete_selected delete_session",
            "'Stop now', true)": "app:Stop_now dashboard_children:Stop_child",
            "...stopTurnConfirm, true)": "app:action",
            "'Delete', true)": "app:Delete home:Delete",
            "'Skip', true)": "modals:Skip",
        },
        "tasks": {"'Retire task', true)": "dashboard:Retire_task"},
    }
    expected: list[str] = []
    for page, controls in counterparts.items():
        js = (ui / "web" / f"client_{page}.js").read_text(encoding="utf-8")
        for button, actions in controls.items():
            assert js.count(button) == 1, button
            expected.extend(actions.split())
    assert collections.Counter(a.replace(" ", "_") for a in marked) == collections.Counter(expected)
