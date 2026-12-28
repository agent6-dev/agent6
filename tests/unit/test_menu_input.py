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
from rich import cells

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
    assert line == "aé\t\nb!c"
    assert "P> aé⇥↵bc" in shown and "P> aéc" not in shown


def test_a_paste_keeps_its_tabs_through_recall_and_search() -> None:
    """A pasted tab became a space, so a Makefile recipe came back as another text."""
    recipe = "all:\n\tgo build ./...\n\t\t@echo ok"
    history: list[str] = []
    line, shown = _typed(b"\x1b[200~" + recipe.encode() + b"\x1b[201~\r", history)
    assert line == recipe and history == [recipe]
    assert "P> all:↵⇥go build ./...↵⇥⇥@echo ok" in shown and "\t" not in shown
    recalled, shown = _run(["up", "enter"], history)
    assert recalled == recipe and "↵⇥go" in shown and "\t" not in shown
    found, shown = _run(["history-search", *_chars("build"), "enter", "enter"], history)
    assert found == recipe
    assert "  all:↵⇥go build ./...↵⇥⇥@echo ok" in shown and "\t" not in shown


def test_ctrl_w_stops_at_a_pasted_tab() -> None:
    """A kept tab still ends a word for Ctrl-W, as the space that it used to become did."""
    line, _ = _run(["char:keep\tthis", "kill-word", "enter"])
    assert line == "keep\t"
    line, _ = _run(["char:keep this\tword \t", "kill-word", "enter"])
    assert line == "keep this\t"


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


def _frame(
    monkeypatch: pytest.MonkeyPatch,
    keys: list[str],
    *,
    prompt: str = "ask> ",
    commands: dict[str, str] | None = None,
    history: list[str] | None = None,
    width: int = 80,
) -> tuple[list[str], int]:
    """Draw the reader once the keys are typed.

    Returns:
        Each row's text without its escapes, the input row first, and the cursor's column.
    """
    monkeypatch.setattr(menu_input, "_width", lambda: width)
    reader = menu_input._Reader(prompt, commands or {}, history or [])
    for key in keys:
        reader.handle_key(key, lambda _text: None)
    out: list[str] = []
    reader.render(out.append)
    frame = "".join(out)
    up = re.search(r"\x1b\[(\d+)A", frame)
    column = re.search(r"\r(?:\x1b\[(\d+)C)?\Z", frame)
    assert column is not None, frame
    rows = [re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", row).strip("\r") for row in frame.split("\r\n")]
    # The cursor returns over as many rows as were drawn under the input row.
    assert (int(up[1]) if up else 0) == len(rows) - 1, frame
    return rows, int(column[1] or 0)


def test_wide_characters_draw_inside_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """44 `中` at `ask> ` in 80 columns drew a row of 93 cells with the cursor at column 49."""
    rows, column = _frame(monkeypatch, _chars("中" * 44))
    # The cursor has the cell after the text, so 36 of them fit in the 79 cells: 5 + 72 + 1.
    assert rows == ["ask> " + "中" * 36]
    assert cells.cell_len(rows[0]) == column == 77


@pytest.mark.parametrize("lefts", [0, 1, 3, 4, 5, 20, 40, 45])
def test_the_cursor_column_counts_the_cells_drawn_before_it(
    monkeypatch: pytest.MonkeyPatch, lefts: int
) -> None:
    """The cursor moved one column for each character before it, also for a wide one."""
    # 44 wide characters that all differ, and a narrow one that makes the cells before it odd.
    line = "".join(chr(ord("中") + i) for i in range(44))
    line = line[:40] + "a" + line[40:]
    cur = len(line) - lefts

    rows, column = _frame(monkeypatch, [*_chars(line), *["left"] * lefts])

    drawn = rows[0].removeprefix("ask> ")
    start = line.index(drawn[0])
    assert drawn == line[start : start + len(drawn)]
    assert cells.cell_len(rows[0]) <= 79
    assert column == cells.cell_len("ask> " + line[start:cur])
    # The character under the cursor is drawn whole.
    assert start <= cur and (cur == len(line) or cur < start + len(drawn))


def test_a_joined_emoji_counts_as_the_cells_it_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    """A family of three joined emoji fills two cells, and the sum over its characters is six."""
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    assert cells.cell_len(family) == 2
    rows, column = _frame(monkeypatch, _chars(family * 40))
    assert rows == ["ask> " + family * 36]
    assert column == 77


@pytest.mark.parametrize(
    "drawn_as_one",
    ["\U0001f44b\U0001f3fd", "e\u0301", "\U0001f3f3\ufe0f\u200d\U0001f308"],
    ids=["skin-tone", "accent", "flag"],
)
def test_the_window_starts_at_a_whole_character(
    monkeypatch: pytest.MonkeyPatch, drawn_as_one: str
) -> None:
    """A window that began at a skin tone or an accent drew it without its character.

    `cell_len` gives a skin tone alone no cell, and a terminal draws it on two.
    """
    each = cells.cell_len(drawn_as_one)
    rows, column = _frame(monkeypatch, _chars(drawn_as_one * 100))
    assert rows == ["ask> " + drawn_as_one * (73 // each)]
    assert column == 5 + 73 // each * each


def test_a_cursor_inside_a_joined_emoji_keeps_the_emoji_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cursor moves by character, into a joined emoji, whose rest drew as another emoji."""
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    on_the_woman = [*_chars(family), "left", "left", "left"]
    # Two cells follow `ask> `: the family fills both, and the cursor follows the man.
    rows, column = _frame(monkeypatch, on_the_woman, width=8)
    assert rows == ["ask> " + family] and column == 7
    # One cell follows: the family is left out, and the cursor stays in the row.
    rows, column = _frame(monkeypatch, on_the_woman, width=7)
    assert rows == ["ask> "] and column == 5


def test_a_wide_search_hit_is_cut_at_a_whole_character(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search hit was cut at 79 characters, which 60 `中` never reach in their 120 cells."""
    rows, column = _frame(monkeypatch, ["history-search"], history=["中" * 60])
    # Of the two spaces after a label, one fits beside 38 of them: 2 + 76 + 1 cells.
    assert rows == ["search: ", "  " + "中" * 38 + " "]
    assert [cells.cell_len(row) for row in rows] == [8, 79] and column == 8


def test_descriptions_start_in_one_column_beside_a_wide_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label was padded to the longest label's characters, so a wide one pushed its text right."""
    rows, _column = _frame(monkeypatch, ["tab"], commands={"/中文": "wide", "/ab": "narrow"})
    assert rows == ["ask> /中文", "  /中文  wide", "  /ab    narrow"]
    starts = [
        cells.cell_len(row[: row.index(text)])
        for row, text in zip(rows[1:], ("wide", "narrow"), strict=True)
    ]
    assert starts == [9, 9]


def test_a_wide_description_is_cut_at_a_whole_character(monkeypatch: pytest.MonkeyPatch) -> None:
    """A description was cut at the characters left on its row, which wide ones overfill."""
    rows, _column = _frame(monkeypatch, ["tab"], commands={"/a": "中" * 60, "/b": "z"})
    # 73 cells are left after the indent, the label and its two spaces: 36 fit whole.
    assert rows == ["ask> /a", "  /a  " + "中" * 36, "  /b  z"]


def test_a_wide_prompt_is_clamped_at_a_whole_character(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt was clamped to the width in characters, so a wide one wrapped a narrow terminal."""
    rows, column = _frame(monkeypatch, _chars("ab"), prompt="中文中文> ", width=8)
    assert rows == ["中文中"] and column == 6


def test_marks_are_measured_not_the_line_breaks_they_stand_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line break fills no cell and its mark fills one: the marks go in before the measure."""
    rows, column = _frame(monkeypatch, ["char:" + "a\n" * 60])
    assert rows == ["ask> ↵" + "a↵" * 36] and column == 78
    rows, _column = _frame(monkeypatch, ["history-search"], history=["\n" * 100])
    assert rows == ["search: ", "  " + "↵" * 77]


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 9, 40])
@pytest.mark.parametrize("keys", [[], ["tab"], ["history-search"], ["history-search", "char:q"]])
def test_no_row_is_wider_than_the_terminal_less_one_cell(
    monkeypatch: pytest.MonkeyPatch, width: int, keys: list[str]
) -> None:
    """Rows under the input kept their two leading spaces in a terminal one or two cells wide."""
    rows, column = _frame(
        monkeypatch,
        ["char:中a文", *keys],
        prompt="中> ",
        commands={"/中文": "文" * 9, "/ab": "narrow"},
        history=["中" * 9, "abc"],
        width=width,
    )
    assert all(cells.cell_len(row) <= width - 1 for row in rows), rows
    assert column <= width - 1


def test_a_line_break_in_a_description_stays_on_its_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A skill's description may hold a line break, which drew its row as two."""
    rows, _column = _frame(monkeypatch, ["tab"], commands={"/a": "one\ntwo", "/b": "z"})
    assert rows == ["ask> /a", "  /a  one↵two", "  /b  z"]


def test_a_tab_fills_the_one_cell_of_its_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    """A raw tab is measured as no cell and moves a terminal to its next tab stop."""
    rows, column = _frame(monkeypatch, ["char:" + "a\t" * 60])
    assert rows == ["ask> ⇥" + "a⇥" * 36] and column == 78
    rows, _column = _frame(monkeypatch, ["history-search"], history=["\t" * 100])
    assert rows == ["search: ", "  " + "⇥" * 77]
    rows, _column = _frame(monkeypatch, ["tab"], commands={"/a": "one\ttwo", "/b": "z"})
    assert rows == ["ask> /a", "  /a  one⇥two", "  /b  z"]


@pytest.mark.parametrize(("key", "column"), [("left", 77), ("home", 5)])
def test_a_key_press_in_a_long_line_measures_only_near_its_window(
    monkeypatch: pytest.MonkeyPatch, key: str, column: int
) -> None:
    """A redraw must not measure a pasted line of 100,000 characters once for each of them."""
    measured = 0
    cell_len = cells.cell_len

    def counted(text: str) -> int:
        nonlocal measured
        measured += len(text)
        return cell_len(text)

    monkeypatch.setattr(cells, "cell_len", counted)
    # The window is at the line's end, where the text before it is long, or at its start.
    assert _frame(monkeypatch, ["char:" + "中" * 100_000, key]) == (["ask> " + "中" * 37], column)
    assert measured < 10_000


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
