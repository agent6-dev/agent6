from __future__ import annotations

import json
import sys
from html import parser
from typing import override

import pytest

from agent6.ui.web import form_fill


def filled(page: str, answers: object, *, scripting: bool = False) -> str:
    return form_fill.fill(page, json.dumps(answers), scripting=scripting).text


def form(body: str) -> str:
    return f'<form method="post">{body}</form>'


@pytest.mark.parametrize(
    "kind",
    [
        "",
        ' type="text"',
        ' type="search"',
        ' type="url"',
        ' type="tel"',
        ' type="email"',
        ' type="number"',
        ' type="range"',
        ' type="color"',
        ' type="date"',
        ' type="month"',
        ' type="week"',
        ' type="time"',
        ' type="datetime-local"',
        ' type="DateTime"',
    ],
)
def test_a_text_like_input_takes_its_saved_value(kind: str) -> None:
    """A reopened page showed an input's default; an unknown type is text, as browsers read it."""
    page = form(f'<input{kind} name="a" value="old"><input{kind} name="b" value="kept">')
    assert filled(page, {"a": "new"}) == form(
        f'<input{kind} name="a" value="new"><input{kind} name="b" value="kept">'
    )


def test_a_textarea_takes_its_saved_text_escaped() -> None:
    """A reopened page showed a textarea's default text; a name the file lacks keeps it."""
    page = form('<textarea name="a">old</textarea><textarea name="b">kept</textarea>')
    assert filled(page, {"a": "x < y & z > w"}) == form(
        '<textarea name="a">x &lt; y &amp; z &gt; w</textarea><textarea name="b">kept</textarea>'
    )


def test_a_saved_text_starting_with_a_newline_keeps_it() -> None:
    """The parser drops the newline right after `<textarea>`, so a saved first newline needs two."""
    page = form('<textarea name="a"></textarea>')
    assert filled(page, {"a": "\nfirst"}) == form('<textarea name="a">\n\nfirst</textarea>')
    assert filled(page, {"a": "\r\nfirst"}) == form('<textarea name="a">\n\r\nfirst</textarea>')


def test_a_checkbox_is_ticked_only_when_the_file_holds_its_value() -> None:
    """An unticked box sends nothing, so a name the file lacks unticks it; no value reads `on`."""
    page = form(
        '<input type="checkbox" name="c" value="a" checked>'
        '<input type="checkbox" name="c" value="b">'
        '<input type="checkbox" name="d" checked>'
        '<input type="CheckBox" name="e">'
    )
    assert filled(page, {"c": ["b"], "e": "on"}) == form(
        '<input type="checkbox" name="c" value="a">'
        '<input type="checkbox" name="c" value="b" checked="">'
        '<input type="checkbox" name="d">'
        '<input type="CheckBox" name="e" checked="">'
    )


def test_a_radio_group_follows_the_file_only_when_it_holds_the_name() -> None:
    """A group with a choice always sends it, so a name the file lacks is a new group."""
    page = form(
        '<input type="radio" name="r" value="1" checked><input type="radio" name="r" value="2">'
        '<input type="radio" name="s" value="1" checked>'
    )
    assert filled(page, {"r": "2"}) == form(
        '<input type="radio" name="r" value="1"><input type="radio" name="r" value="2" checked="">'
        '<input type="radio" name="s" value="1" checked>'
    )


def test_a_select_selects_the_saved_option_by_value_or_text() -> None:
    """An option without `value` sends its text, whitespace stripped and collapsed."""
    page = form(
        '<select name="s"><option value="a">A</option><option selected>B</option></select>'
        '<select name="t"><option> Two\n  <b>words</b> </option><option selected>x</select>'
    )
    assert filled(page, {"s": "a", "t": "Two words"}) == form(
        '<select name="s"><option value="a" selected="">A</option><option>B</option></select>'
        '<select name="t"><option selected=""> Two\n  <b>words</b> </option><option>x</select>'
    )


def test_a_single_select_keeps_its_choice_without_a_saved_match() -> None:
    """A single select always sends an option, so none chosen would read as its first one."""
    page = form('<select name="s"><option>a<option selected>b</select>')
    assert filled(page, {"s": "gone"}) == page
    assert filled(page, {}) == page


def test_a_multiple_select_the_file_lacks_has_nothing_selected() -> None:
    """A multiple select with nothing chosen sends nothing, as an unticked box does."""
    page = form(
        '<select name="m" multiple><option value="a" selected>A<option value="b">B'
        '<optgroup label="g"><option value="c" selected>C</optgroup></select>'
    )
    assert filled(page, {"m": ["b", "c"]}) == form(
        '<select name="m" multiple><option value="a">A<option value="b" selected="">B'
        '<optgroup label="g"><option value="c" selected>C</optgroup></select>'
    )
    assert filled(page, {}) == form(
        '<select name="m" multiple><option value="a">A<option value="b">B'
        '<optgroup label="g"><option value="c">C</optgroup></select>'
    )


def test_a_repeated_name_fills_text_in_document_order_and_boxes_by_value() -> None:
    """A list's items go to the name's text fields in order; fields past its end keep defaults."""
    page = form(
        '<input name="n" value="1"><textarea name="n">2</textarea><input name="n" value="3">'
        '<input type="checkbox" name="b" value="x"><input type="checkbox" name="b" value="y">'
    )
    assert filled(page, {"n": ["one", "two"], "b": ["y", "x"]}) == form(
        '<input name="n" value="one"><textarea name="n">two</textarea><input name="n" value="3">'
        '<input type="checkbox" name="b" value="x" checked="">'
        '<input type="checkbox" name="b" value="y" checked="">'
    )


@pytest.mark.parametrize(
    "control",
    [
        '<input type="hidden" name="a" value="page">',
        '<input type="HIDDEN" name="a" value="page">',
        '<input type="password" name="a">',
        '<input type="file" name="a">',
        '<input type="submit" name="a" value="Send">',
        '<input type="button" name="a" value="Go">',
        '<input type="reset" name="a" value="Clear">',
        '<input type="image" name="a" src="send.png">',
        '<input name="a" value="page" form="other">',
        '<textarea name="a" form="other">page</textarea>',
        '<input name="a" value="page" disabled>',
        '<input type="checkbox" name="a" checked disabled>',
        '<select name="a" disabled><option selected>page<option>saved</select>',
        '<input name="" value="page">',
        '<input value="page">',
        "<button name=a>Send</button>",
    ],
)
def test_a_control_the_fill_never_touches_keeps_the_page_bytes(control: str) -> None:
    """Hidden data, passwords, buttons, and other forms', disabled or unnamed fields stay as is."""
    page = form(control)
    result = form_fill.fill(page, json.dumps({"a": "saved", "": "saved"}), scripting=False)
    assert (result.text, result.controls) == (page, 0)


@pytest.mark.parametrize(
    ("control", "answers"),
    [
        ('<input name="q" data-url="?id=1&section=2&copy=3">', {"q": "x"}),
        ('<input name="q" data-url="?a&b&copy=3">', {"q": "x"}),
        ('<input name="q" data-url="?a=1&amp&copy=3">', {"q": "x"}),
        ('<input type="checkbox" name="t" value="a&ampb">', {"t": "a&ampb"}),
        ('<input type="radio" name="r&notx" value="1">', {"r&notx": "1"}),
        ('<select name="s"><option value="x&copy=1">x</select>', {"s": "x&copy=1"}),
        ('<select name="s&lt2"><option>x</select>', {"s&lt2": "x"}),
        ('<textarea name="n" title="&amp=">x</textarea>', {"n": "v"}),
    ],
)
def test_a_control_holding_a_reference_readers_disagree_on_is_not_filled(
    control: str, answers: dict[str, str]
) -> None:
    """CPython 3.13.0 read `&section=` as `§ion=`, so a filled tag changed an attribute it kept."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form("\n" + control), json.dumps(answers), scripting=False)
    assert str(raised.value) == "line 2 holds a character reference without its semicolon"


@pytest.mark.parametrize(
    ("source", "written"),
    [
        ("?a=1&b=2", "?a=1&amp;b=2"),
        ("AT&T", "AT&amp;T"),
        ("?x=1&lang=en", "?x=1&amp;lang=en"),
        ("&copy;2026", "\u00a92026"),
        ("&copy", "\u00a9"),
        ("&copy 2026", "\u00a9 2026"),
        ("&notin;", "\u2209"),
        ("&#169=", "\u00a9="),
        ("&#x41z", "Az"),
        ("a&#0;b", "a\ufffdb"),
        ("a&#9;b&#10;c&#12;d", "a\tb\nc\x0cd"),
        ("a&#x80;b&#x81;c", "a\u20acb\x81c"),
        ("a&#xD800;b&#x110000;c", "a\ufffdb\ufffdc"),
        ("a&#x10FFFD;b", "a\U0010fffdb"),
        ("a&#" + "9" * 9 + ";b", "a\ufffdb"),
        pytest.param(
            "a&#" + "9" * sys.get_int_max_str_digits() + ";b",
            "a\ufffdb",
            id="a decimal reference at the reader's digit limit",
        ),
    ],
)
def test_a_reference_every_reader_reads_as_a_browser_does_is_filled(
    source: str, written: str
) -> None:
    """A filled tag keeps each other attribute's value as a browser reads it from the page."""
    page = form(f'<input name="q" data-x="{source}">')
    assert filled(page, {"q": "v"}) == form(f'<input name="q" data-x="{written}" value="v">')


@pytest.mark.parametrize(
    "control",
    [
        '<input name="q" data-url="a&#1;b">',
        '<input name="q" data-url="a&#x7f;b">',
        '<input name="q" data-url="a&#xFFFE;b">',
        '<input name="q" data-url="a&#11;b">',
        '<input name="q" data-url="a&#13;b">',
        '<input name="q" data-url="a&#x0001F;b&#1z">',
        '<input name="q" data-url="a&#x10FFFF;b">',
        '<input name="q&#1;">',
        '<input type="check&#1;box" name="q">',
        '<input type="checkbox" name="q" value="a&#1;">',
        '<select name="q"><option value="a&#1;">a</select>',
        '<select name="q"><option>a&#1;b</select>',
        '<textarea name="q" title="&#xFDD0;"></textarea>',
    ],
)
def test_a_control_holding_a_character_the_reader_drops_is_not_filled(control: str) -> None:
    """Every release's reader dropped a `&#1;` a browser keeps, so `a&#1;b` was rebuilt as `ab`."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form("\n" + control), json.dumps({"q": "x"}), scripting=False)
    assert str(raised.value) == "line 2 holds a reference to a character the fill cannot keep"


@pytest.mark.parametrize(
    ("tag", "reason"),
    [
        ('<form method="po&#1;st">', "holds a reference to a character the fill cannot keep"),
        ('<form method="post" id="&sect1">', "holds a character reference without its semicolon"),
    ],
)
def test_an_answer_form_whose_tag_readers_disagree_on_is_not_filled(tag: str, reason: str) -> None:
    """The reader read `po&#1;st` as `post`, so a form a browser sends by GET was filled."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(tag + '<input name="q">', '{"q": "x"}', scripting=False)
    assert str(raised.value) == f"line 1 {reason}"


@pytest.mark.parametrize(
    "control",
    [
        '<input name="&#1;">',
        '<input type="hidden&#1;" name="q">',
        '<select name="&#1;"><option>a</select>',
        '<textarea name="&#xFFFF;">t</textarea>',
    ],
)
def test_a_control_the_reader_reads_as_unnamed_or_hidden_stays_unfilled(control: str) -> None:
    """A browser reads these as named or as text fields; the fill leaves them as they are."""
    page = form(control)
    result = form_fill.fill(page, json.dumps({"q": "x", "\x01": "x"}), scripting=False)
    assert (result.text, result.controls) == (page, 0)


@pytest.mark.parametrize(
    "body",
    [
        '<input name="q">\n<a title="{}">a</a>',
        '\n<input name="q" title="{}">',
        '<input name="q">' + "x" * 9000 + "\n{}",
    ],
    ids=["a tag the fill does not read", "a control's tag", "text the reader reads whole"],
)
def test_a_numeric_reference_too_long_to_read_is_refused(body: str) -> None:
    """The reader's `int` raised `ValueError` past its digit limit, and the fill let it escape."""
    reference = "&#" + "9" * (sys.get_int_max_str_digits() + 1) + ";"
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form(body.format(reference)), '{"q": "x"}', scripting=False)
    assert str(raised.value) == "line 2 holds a numeric reference too long to read"


def test_option_text_holding_a_reference_the_read_window_can_split_is_refused() -> None:
    """`&#` and 2,000 zeros before `65;` split at a window's end and matched no saved answer."""
    page = form('\n<select name="q"><option>&#' + "0" * 2000 + "65;<option>B</select>")
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(page, '{"q": "A"}', scripting=False)
    assert str(raised.value) == "line 2 holds a numeric reference too long to read"


def test_option_text_holding_a_reference_the_reader_holds_back_whole_is_filled() -> None:
    """A reference of 34 characters, the most the reader holds back, still reads as its value."""
    reference = "&#" + "0" * 30 + "65;"
    page = form(f'<select name="q"><option>{reference}<option>B</select>')
    assert filled(page, {"q": "A"}) == page.replace("<option>&", '<option selected="">&')


def test_a_tag_the_fill_does_not_read_keeps_its_references() -> None:
    """Only a tag whose values the fill reads is checked for references."""
    other = '<input type="hidden" name="h" value="?id=1&section=2"><a href="?a&copy=1">a</a>'
    page = form(other + '<input name="q">')
    assert filled(page, {"q": "v", "h": "w"}) == form(other + '<input name="q" value="v">')


@pytest.mark.parametrize(
    "opening",
    [
        "<form>",
        '<form method="get">',
        '<form method="dialog">',
        '<form method="post ">',
        '<form method="post" action="">',
        '<form method="post" action="/elsewhere">',
    ],
)
def test_a_form_that_cannot_submit_answers_is_not_filled(opening: str) -> None:
    """Only `method="post"` with no `action` sends answers to the preview."""
    page = f'{opening}<input name="a" value="page"></form><input name="a" value="outside">'
    assert filled(page, {"a": "saved"}) == page


def test_an_answer_form_ends_at_its_end_tag_and_ignores_a_nested_form() -> None:
    """A browser ignores a form start tag inside a form, and its controls join the outer one."""
    page = '<FORM METHOD="Post"><input name="a"><form><input name="a"></form><input name="a">'
    assert filled(page, {"a": ["1", "2", "3"]}) == (
        '<FORM METHOD="Post"><input name="a" value="1"><form><input name="a" value="2"></form>'
        '<input name="a">'
    )


def test_a_form_in_a_table_keeps_its_controls() -> None:
    """A table drops a form's element but not its controls' owner."""
    page = '<table><form method="post"><tr><td><input name="a"></td></tr></form></table>'
    assert filled(page, {"a": "1"}) == page.replace('name="a"', 'name="a" value="1"')


@pytest.mark.parametrize(
    ("value", "attribute", "content"),
    [
        (
            '"><script>alert(1)</script>',
            "&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;",
            '"&gt;&lt;script&gt;alert(1)&lt;/script&gt;',
        ),
        (
            "</textarea><script>",
            "&lt;/textarea&gt;&lt;script&gt;",
            "&lt;/textarea&gt;&lt;script&gt;",
        ),
        ("&amp;", "&amp;amp;", "&amp;amp;"),
        ("line\nnext", "line\nnext", "line\nnext"),
        ("nul\x00here", "nul\x00here", "nul\x00here"),
        ("outside \U0001f600 BMP", "outside \U0001f600 BMP", "outside \U0001f600 BMP"),
    ],
)
def test_every_filled_value_is_escaped_for_where_it_goes(
    value: str, attribute: str, content: str
) -> None:
    """A saved value could close its attribute or textarea and add markup to the served page."""
    page = form('<input name="i"><textarea name="t"></textarea>')
    out = filled(page, {"i": value, "t": value})
    assert out == form(
        f'<input name="i" value="{attribute}"><textarea name="t">{content}</textarea>'
    )
    tags: list[tuple[str, list[tuple[str, str | None]]]] = []

    class Tags(parser.HTMLParser):
        @override
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            tags.append((tag, attrs))

    Tags().feed(out)
    assert [tag for tag, _ in tags] == ["form", "input", "textarea"]
    assert tags[1][1] == [("name", "i"), ("value", value)]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("not json", "the file is not JSON (Expecting value: line 1 column 1 (char 0))"),
        ("[1]", "the file is not a JSON object"),
        ('"text"', "the file is not a JSON object"),
        ('{"a": 1}', "a value in the file is not text or a list of text"),
        ('{"a": ["x", 2]}', "a value in the file is not text or a list of text"),
        ('{"a": {"b": "c"}}', "a value in the file is not text or a list of text"),
        ('{"a": null}', "a value in the file is not text or a list of text"),
        ('{"a": "\\ud800"}', "a value in the file is not text or a list of text"),
        (
            "[" * 200 + "]" * 200,
            "the file is not JSON (the value is nested 200 levels deep; the limit is 100)",
        ),
    ],
)
def test_an_answers_file_the_fill_cannot_use_says_why(text: str, reason: str) -> None:
    """Only a JSON object of strings and lists of strings, what a Save writes, fills a page."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form('<input name="a">'), text, scripting=False)
    assert str(raised.value) == reason


@pytest.mark.parametrize(
    "region",
    [
        # The fill finds the end of script and style text itself, as it does for each region.
        "<script>var s = '<input name=\"a\">';</script>",
        '<style>/* <input name="a"> */</style>',
        # CPython 3.12.3's parser ends a comment at `-- >`; the standard reads on.
        '<!-- <input name="a"> -->',
        '<!-- -- > <input name="a"> -->',
        # CPython 3.12.3's parser reads title and textarea content as markup.
        '<title><input name="a"></title>',
        '<textarea name="b"><input name="a"></textarea>',
        '<textarea name="b"/><input name="a"></textarea>',
        '<template><input name="a"></template>',
        '<template><template></template><input name="a"></template>',
        '<xmp><input name="a"></xmp>',
        '<iframe><input name="a"></iframe>',
        '<noembed><input name="a"></noembed>',
        '<noframes><input name="a"></noframes>',
        '<? <input name="a"> ?>',
        '</ <input name="a"> >',
        '<!DOCTYPE <input name="a"> >',
        # In SVG, CDATA runs to `]]>`, and style is markup whose input is not a form control.
        '<svg><![CDATA[ > </svg> <input name="a"> ]]></svg>',
        '<svg><style><input name="a"></style></svg>',
        '<svg><title>Close</title><path d="M0 0"/></svg>',
        "<math><mi>x</mi><mo>&lt;</mo></math>",
    ],
)
def test_text_that_is_not_markup_is_never_rewritten(region: str) -> None:
    """Script, style, comment, title, textarea and template text stays as is, whatever it holds.

    It holds a control the file names; the control after it is filled, so reading stays aligned.
    """
    page = form(region + '<input name="z">')
    assert filled(page, {"a": "FILLED", "z": "after"}) == form(
        region + '<input name="z" value="after">'
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # CPython 3.13.14's parser reads `<!--> ... -->` as one comment; `<!-->` closes at once.
        ("<!--> ", " -->"),
        ("<!---> ", " -->"),
        # CPython 3.12.3's parser reads on past `--!>`.
        ("<!-- --!> ", " -->"),
        # CPython 3.13.14 and 3.15 read `<![CDATA[` outside SVG as CDATA; it is a bogus comment.
        ("<![CDATA[ x > ", " ]]>"),
        # CPython 3.12.3's parser ends script text only at a `</script>` with no attributes.
        ("<script>x</script foo='1'>", ""),
        ("<script>x</SCRIPT/>", ""),
        ('<div title="<!-- <script>">', "</div>"),
        ("<svg/>", ""),
        ("<svg><p>", "</p>"),
        ("<svg><font size=3>", ""),
    ],
)
def test_markup_after_a_closed_region_is_filled(before: str, after: str) -> None:
    """A control the standard reads as markup is filled, whatever CPython's parser reads."""
    page = form(before + '<input name="a">' + after)
    assert filled(page, {"a": "FILLED"}) == form(before + '<input name="a" value="FILLED">' + after)


def test_plaintext_holds_the_rest_of_the_page() -> None:
    """Everything after `<plaintext>` is text."""
    page = form('<input name="a"><plaintext><input name="a">')
    assert filled(page, {"a": ["1", "2"]}) == form(
        '<input name="a" value="1"><plaintext><input name="a">'
    )


@pytest.mark.parametrize(("scripting", "value"), [(False, ' value="FILLED"'), (True, "")])
def test_noscript_content_is_text_only_when_scripts_run(scripting: bool, value: str) -> None:
    """With scripts on, `noscript` content is text; with them off, it is markup."""
    page = form('<noscript><input name="a"></noscript>')
    assert filled(page, {"a": "FILLED"}, scripting=scripting) == form(
        f'<noscript><input name="a"{value}></noscript>'
    )


@pytest.mark.parametrize(
    ("page", "reason"),
    [
        ('<select name="s"><option>x<textarea name="t"></textarea></select>', "<textarea>"),
        ('<select name="s"><option>x<input name="t"></select>', "<input>"),
        ('<select name="s"><option>x<select></select></select>', "<select>"),
        ('<select name="s"><option>x<script></script></select>', "<script>"),
        ('<select name="s"><option>x<svg></svg></select>', "<svg>"),
        ('<select name="s"><option>x<template></template></select>', "<template>"),
        ('<select name="s"><form></select>', "<form>"),
        ('<select name="s"></form></select>', "</form>"),
    ],
)
def test_a_select_holding_what_browsers_read_differently_is_not_filled(
    page: str, reason: str
) -> None:
    """Browsers older and newer than the select parsing change read these tags differently."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form("\n" + page), "{}", scripting=False)
    assert str(raised.value) == f"line 2 holds a {reason} inside a <select>"


@pytest.mark.parametrize(
    ("page", "reason"),
    [
        ("<svg><title><b>x</b></title></svg>", "line 1 holds HTML inside SVG or MathML"),
        (
            "<svg><foreignObject><p>x</p></foreignObject></svg>",
            "line 1 holds HTML inside SVG or MathML",
        ),
        ("<math><mtext><i>x</i></mtext></math>", "line 1 holds HTML inside SVG or MathML"),
        ("<svg><form></form></svg>", "line 1 holds a form tag inside SVG or MathML"),
        ("<svg></form></svg>", "line 1 holds a </form> inside SVG or MathML"),
        ("<svg></p></svg>", "line 1 holds a </p> inside SVG or MathML"),
        ('<textarea name="a">x', "the textarea at line 1 has no end tag"),
        ('\n\n<input name="a" value="x>', "line 3 holds a tag the fill cannot read"),
    ],
)
def test_markup_the_fill_does_not_follow_leaves_the_page_unfilled(page: str, reason: str) -> None:
    """The fill refuses the page rather than guess where SVG, MathML or a tag ends."""
    with pytest.raises(form_fill.FillError) as raised:
        form_fill.fill(form(page), json.dumps({"a": "y"}), scripting=False)
    assert str(raised.value) == reason


def test_a_page_that_ends_inside_a_tag_is_filled_before_it() -> None:
    """A browser drops a tag the page never ends."""
    page = '<form method="post"><input name="a"><input name="b" value="x'
    assert filled(page, {"a": "1", "b": "2"}) == page.replace('"a">', '"a" value="1">')


def test_only_changed_tags_and_textarea_content_differ_from_the_page() -> None:
    """Every character the fill does not change is the page's own, line endings and case kept."""
    page = (
        "<!DOCTYPE html>\r\n<FORM Method=POST>\r\n<P class=x>Caf&eacute; &amp; <B>tea</B></P>\r\n"
        "<INPUT Name=a Value='old' data-x=\"&lt;\">\r\n<TEXTAREA name=t>old</TEXTAREA>\r\n"
        "<input name=k value=same><input type=checkbox name=c checked>\r\n</FORM>\r\n"
    )
    result = form_fill.fill(
        page, json.dumps({"a": "new", "t": "text", "k": "same", "c": "on"}), scripting=False
    )
    assert result.controls == 4
    assert result.text == page.replace(
        "<INPUT Name=a Value='old' data-x=\"&lt;\">", '<input name="a" value="new" data-x="&lt;">'
    ).replace(">old</TEXTAREA>", ">text</TEXTAREA>")
    assert form_fill.fill(page, "{}", scripting=False).controls == 1  # the box: absence unticks
