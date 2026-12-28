# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The fish-style CLI message reader.

Tab previews and cycles commands, typing steers, history recalls; input()'s EOF/interrupt contract
holds.
"""

from __future__ import annotations

import io
import os
import re
import sys

import pytest

from agent6.ui.cli import menu_input, steer_menu, terminal_guard


def _chars(text: str) -> list[str]:
    return [f"char:{c}" for c in text]


def _run(keys: list[str], history: list[str] | None = None) -> tuple[str, str]:
    """Drive menu_input with scripted keys; returns (line, everything written)."""
    out: list[str] = []
    it = iter(keys)
    line = menu_input.read_line(
        "P> ",
        steer_menu.MENU_COMMANDS,
        history if history is not None else [],
        read_key=lambda: next(it),
        write=out.append,
    )
    return line, "".join(out)


def _typed(data: bytes, history: list[str]) -> tuple[str, str]:
    """Feed terminal bytes through the key decoder and return the line and display."""
    out: list[str] = []
    r, w = os.pipe()
    try:
        os.write(w, data)
        line = menu_input.read_line(
            "P> ", {}, history, read_key=lambda: menu_input._read_key(r), write=out.append
        )
        return line, "".join(out)
    finally:
        os.close(r)
        os.close(w)


@pytest.mark.parametrize("breaks", [(b"\n", b"\n"), (b"\r\n", b"\r")])
def test_only_enter_after_the_paste_submits(breaks: tuple[bytes, bytes]) -> None:
    """Three pasted lines started three executions instead of one."""
    first, second = breaks
    history: list[str] = []
    line, shown = _typed(b"\x1b[200~one" + first + b"two" + second + b"three\x1b[201~!\r", history)
    assert line == "one\ntwo\nthree!"
    assert history == [line]
    assert "P> one↵two↵three!" in shown
    assert shown.count("\n") == 1
    recalled, shown = _run(["up", "enter"], history)
    assert recalled == line and "P> one↵two↵three!" in shown


def test_a_paste_is_one_insert_at_the_cursor_not_editing_keys() -> None:
    """A pasted Tab opened the menu and pasted controls could edit or end the line."""
    data = b"ac\x1b[D\x1b[200~\xc3\xa9\t\n\x00\x15\x7f\x03\x04\xc2\x9bb\x1b[201~!\r"
    line, shown = _typed(data, [])
    assert line == "aé \nb!c"
    assert "P> aé ↵bc" in shown and "P> aéc" not in shown


def test_long_paste_and_recall_stay_in_the_cursor_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing the editor reprinted the full line, wrapping past its last row."""
    monkeypatch.setattr(menu_input, "_width", lambda: 14)
    history: list[str] = []
    line, shown = _typed(b"\x1b[200~abcdefghijklm\nend\x1b[201~\r", history)
    recalled, again = _run(["up", "home", "enter"], history)
    assert line == recalled == "abcdefghijklm\nend"
    assert "P> ijklm↵end" in shown and "P> ijklm↵end" in again
    assert "P> abcdefghij" in again
    for output in (shown, again):
        assert output.count("\n") == 1 and "abcdefghijk" not in output


def test_history_search_shows_each_message_on_one_row() -> None:
    """A break in a search result moved the cursor past the rows the editor counts."""
    line, shown = _run(["history-search", "enter", "enter"], ["first\nsecond"])
    assert line == "first\nsecond"
    assert "  first↵second" in shown and "first\nsecond" not in shown


def test_typed_line_returns_verbatim_and_lands_in_history() -> None:
    history: list[str] = []
    line, _ = _run([*_chars("focus on tests"), "enter"], history)
    assert line == "focus on tests"
    assert history == ["focus on tests"]
    # Accepting the same line again does not duplicate the history entry.
    line, _ = _run([*_chars("focus on tests"), "enter"], history)
    assert history == ["focus on tests"]


def test_tab_on_empty_line_previews_all_commands_and_cycles() -> None:
    line, out = _run(["tab", "enter"])
    assert line == "/status"  # first candidate selected
    # The menu rendered every command with its description.
    assert "/detach" in out and steer_menu.MENU_COMMANDS["/detach"] in out
    assert "\x1b[7m" in out  # the selection is highlighted
    line, _ = _run(["tab", "tab", "enter"])
    assert line == "/tasks"  # second candidate
    line, _ = _run(["tab", "backtab", "enter"])
    assert line == "/help"  # backwards wraps to the last


def test_tab_prefix_filters_and_arrows_move_selection() -> None:
    line, out = _run([*_chars("/st"), "tab", "enter"])
    assert line == "/status"  # the first match in menu order
    assert "/standing" in out and "/stop" in out  # every match was previewed
    assert "/tasks" not in out  # non-matches stay out of the menu
    line, _ = _run([*_chars("/st"), "tab", "down", "enter"])
    assert line == "/standing"
    line, _ = _run([*_chars("/st"), "tab", "down", "up", "enter"])
    assert line == "/status"


def test_tab_completes_the_immediate_steer() -> None:
    """The pause menu acts on `/now <text>` and Tab offers its word."""
    line, _ = _run([*_chars("/no"), "tab", *_chars(" go"), "enter"])
    assert line == "/now go"


def test_unique_prefix_completes_without_a_menu() -> None:
    line, out = _run([*_chars("/stat"), "tab", "enter"])
    assert line == "/status"
    assert "\x1b[7m" not in out  # no menu, no highlight


def test_esc_restores_the_typed_stem_and_typing_keeps_the_candidate() -> None:
    line, _ = _run([*_chars("/st"), "tab", "esc", "enter"])
    assert line == "/st"
    # Typing after cycling keeps the selected candidate and edits from there.
    line, _ = _run(["tab", *_chars("x"), "enter"])
    assert line == "/statusx"


def test_tab_is_inert_inside_steer_text() -> None:
    line, out = _run([*_chars("fix it"), "tab", "enter"])
    assert line == "fix it"
    assert "\a" in out  # rang the bell instead of opening a menu
    line, out = _run([*_chars("q"), "tab", "enter"])
    assert line == "q"  # a non-slash word never completes
    assert "\a" in out


def test_editing_keys() -> None:
    line, _ = _run([*_chars("ab"), "left", *_chars("X"), "enter"])
    assert line == "aXb"
    line, _ = _run([*_chars("ab"), "backspace", "enter"])
    assert line == "a"
    line, _ = _run([*_chars("ab"), "kill-line", *_chars("c"), "enter"])
    assert line == "c"
    line, _ = _run([*_chars("keep this word"), "kill-word", "enter"])
    assert line == "keep this "
    line, _ = _run([*_chars("ab"), "home", "delete", "enter"])
    assert line == "b"


def test_history_recall_with_draft() -> None:
    history = ["first", "second"]
    line, _ = _run(["up", "enter"], history)
    assert line == "second"
    line, _ = _run(["up", "up", "enter"], history)
    assert line == "first"
    # Down past the newest entry restores the unsubmitted draft.
    line, _ = _run([*_chars("dra"), "up", "down", *_chars("ft"), "enter"], history)
    assert line == "draft"


def test_ctrl_r_searches_history_and_fills_the_line() -> None:
    entries = ["fix the parser", "run the suite", "fix the tests"]
    # Newest match first; Enter keeps it for editing (a second Enter sends).
    line, out = _run(
        ["history-search", *_chars("fix"), "enter", *_chars("!"), "enter"], list(entries)
    )
    assert line == "fix the tests!"
    assert "search: " in out
    assert "\x1b[7m" in out  # the selected match is highlighted
    # Ctrl-R again moves to the next older match, skipping the non-match.
    line, _ = _run(
        ["history-search", *_chars("fix"), "history-search", "enter", "enter"], list(entries)
    )
    assert line == "fix the parser"


def test_search_esc_restores_and_no_match_keeps_the_query() -> None:
    history = ["deploy it"]
    line, _ = _run([*_chars("draft"), "history-search", *_chars("dep"), "esc", "enter"], history)
    assert line == "draft"
    line, out = _run(["history-search", *_chars("zzz"), "enter", "enter"], history)
    assert line == "zzz"
    assert "(no match)" in out


def test_search_needs_history_and_caps_the_rows() -> None:
    line, out = _run(["history-search", *_chars("x"), "enter"], [])
    assert line == "x" and "\a" in out  # no history: bell, stay in normal input
    many = [f"steer {i}" for i in range(12)]
    _, out = _run(["history-search", "esc", "enter"], many)
    assert "steer 11" in out  # newest first
    assert "… 4 more" in out  # 12 matches, 8 rendered
    assert "steer 3" not in out
    # Repeats collapse to their newest occurrence: one match, no overflow row.
    _, out = _run(["history-search", "esc", "enter"], ["same"] * 12)
    assert "more" not in out


def test_eof_contract() -> None:
    with pytest.raises(EOFError):
        _run(["eof"])
    # Ctrl-D on a non-empty line is a bell, not EOF.
    line, out = _run([*_chars("x"), "eof", "enter"])
    assert line == "x" and "\a" in out


def test_interrupt_raises_keyboard_interrupt() -> None:
    with pytest.raises(KeyboardInterrupt):
        _run([*_chars("half typed"), "interrupt"])


def test_byte_decoded_ctrl_c_cleans_the_terminal_once() -> None:
    out: list[str] = []
    keys = iter([*_chars("half typed"), "interrupt"])
    with pytest.raises(KeyboardInterrupt):
        menu_input.read_line(
            "P> ", steer_menu.MENU_COMMANDS, [], read_key=lambda: next(keys), write=out.append
        )
    assert "".join(out).count("\r\n\x1b[J") == 1


def test_menu_rows_clamp_to_narrow_terminals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Menu rows clamp to narrow terminals.

    Rows stay one terminal row wide (wrapping breaks the cursor-up math): descriptions truncate, the
    command labels survive.
    """
    monkeypatch.setattr("agent6.ui.cli.menu_input._width", lambda: 20)
    _, out = _run(["tab", "enter"])
    assert "/detach" in out  # labels intact
    for row in out.split("\r\n")[1:]:
        visible = row.split("\x1b[2m")[-1].split("\x1b[22m")[0]
        assert len(visible) < 20  # descriptions clamped


def test_input_row_never_exceeds_the_terminal_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """The input row never exceeds the terminal width.

    The whole row, prompt clamped first and the line windowed into the remainder, fits width-1 like
    the menu rows; a 57-column prompt with only the typed line windowed (an 8-column floor) wraps,
    breaks the cursor-up math, and every keystroke walks a garbled menu down the screen.
    """
    for width in (20, 50, 60, 67, 120):
        monkeypatch.setattr("agent6.ui.cli.menu_input._width", lambda w=width: w)
        r = menu_input._Reader(steer_menu.PROMPT, steer_menu.MENU_COMMANDS, [])
        r.line = "/status"
        r.cur = len(r.line)
        out: list[str] = []
        r.render(out.append)
        first = "".join(out).split("\r\n")[0]
        printable = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", first).replace("\r", "")
        assert len(printable) <= width - 1, (width, len(printable), printable)


def test_a_completed_piped_line_wins_when_the_prompt_is_superseded() -> None:
    r, w = os.pipe()
    try:
        os.write(w, b"typed here\n")
        assert menu_input.read_line_until(r, lambda: True) == "typed here"
    finally:
        os.close(r)
        os.close(w)


def test_a_partial_line_is_dropped_once_the_prompt_is_over() -> None:
    """A partial line is dropped once the prompt is over.

    Reading through the stream's own buffer blocks on a partial line the moment the descriptor reads
    as ready, so a prompt answered from another surface hangs until the operator finishes typing.
    """
    import threading

    r, w = os.pipe()
    got: list[str | None] = []
    try:
        os.write(w, b"parti")
        thread = threading.Thread(
            target=lambda: got.append(menu_input.read_line_until(r, lambda: True))
        )
        thread.daemon = True
        thread.start()
        thread.join(2.0)
        assert not thread.is_alive() and got == [None]
    finally:
        os.close(r)
        os.close(w)


def test_a_pasted_second_line_is_the_next_prompts() -> None:
    """A pasted second line is the next prompt's.

    The stream's buffer must not swallow a paste's later lines past the poll, or the next prompt
    reads nothing was typed.
    """
    r, w = os.pipe()
    try:
        os.write(w, b"one\ntwo\n")
        assert menu_input.read_line_until(r, lambda: False) == "one"
        assert menu_input.read_line_until(r, lambda: False) == "two"
    finally:
        os.close(r)
        os.close(w)


def test_read_key_decodes_bytes_from_a_pipe() -> None:
    """The raw decoder: control keys, CSI sequences, bare Esc, UTF-8 text."""
    r, w = os.pipe()
    try:
        cases = [
            (b"\t", "tab"),
            (b"\r", "enter"),
            (b"\x7f", "backspace"),
            (b"\x03", "interrupt"),
            (b"\x1b[A", "up"),
            (b"\x1b[Z", "backtab"),
            (b"\x1b[3~", "delete"),
            (b"\x12", "history-search"),
            (b"q", "char:q"),
            ("é".encode(), "char:é"),
        ]
        for raw, expected in cases:
            os.write(w, raw)
            assert menu_input._read_key(r) == expected, raw
        os.write(w, b"\x1b")  # bare Esc: resolved by the 30ms poll timing out
        assert menu_input._read_key(r) == "esc"
    finally:
        os.close(r)
        os.close(w)


def test_unknown_escape_sequence_does_not_leak_bytes_into_the_line() -> None:
    r, w = os.pipe()
    try:
        os.write(w, b"\x1b[123456789~q")
        assert menu_input._read_key(r) == ""
        assert menu_input._read_key(r) == "char:q"
    finally:
        os.close(r)
        os.close(w)


def test_multibyte_alt_chord_does_not_leak_continuation_bytes() -> None:
    r, w = os.pipe()
    try:
        os.write(w, b"\x1b" + "éq".encode())
        assert menu_input._read_key(r) == "esc"
        assert menu_input._read_key(r) == "char:q"
    finally:
        os.close(r)
        os.close(w)


def test_a_character_split_across_reads_decodes_whole() -> None:
    """One `os.read` returns what has arrived, not the count asked.

    A character whose bytes came in two pieces left its tail to be decoded as a key of its own.
    """
    import threading
    import time

    r, w = os.pipe()

    def _slowly() -> None:
        for piece in (b"\xe2", b"\x82", b"\xacq"):
            os.write(w, piece)
            time.sleep(0.05)

    try:
        threading.Thread(target=_slowly, daemon=True).start()
        assert menu_input._read_key(r) == "char:\u20ac"
        assert menu_input._read_key(r) == "char:q"
    finally:
        os.close(r)
        os.close(w)


def test_the_default_writer_reaches_the_terminal_under_the_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default writer reaches the terminal under the guard.

    `cli_main` wraps stdout in a scrubber that drops cursor movement; the composer writes to the
    stream under the wrapper, or its menu loses its cursor-up and every render garbles.
    """
    raw = io.StringIO()
    monkeypatch.setattr(sys, "stdout", terminal_guard.ScrubbedStream(raw))
    it = iter(["tab", "enter"])
    menu_input.read_line(
        "P> ", {"/a": "x\x1b]52;c;aGVsbG8=\x07y", "/b": "z"}, [], read_key=lambda: next(it)
    )
    out = raw.getvalue()
    assert re.search(r"\x1b\[\d+A", out), out
    assert "xy" in out and "\x1b]" not in out and "\x07" not in out
