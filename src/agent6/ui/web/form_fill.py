"""Fill a preview page's answer forms with the values its saved answers file holds.

Only a changed control's start tag and a changed textarea's content differ from the page.
`html.parser` reads each tag; this module finds where comments, raw text, templates, SVG and
MathML end, as the HTML standard does, since CPython releases differ on those.
"""

from __future__ import annotations

import bisect
import collections
import dataclasses
import functools
import html.entities
import html.parser
import json
import re
import string
import sys
from typing import TypeGuard, override

from agent6 import json_input, json_shape

# The tokenizer reads these elements' content as text up to their end tag; `noscript` too
# when scripts run.
_RAW_TEXT = frozenset(
    {"iframe", "noembed", "noframes", "plaintext", "script", "style", "textarea", "title", "xmp"}
)
_FOREIGN = frozenset({"math", "svg"})
# Inside SVG or MathML, these elements hold HTML.
_INTEGRATION_POINTS = frozenset(
    {"annotation-xml", "desc", "foreignobject", "mi", "mn", "mo", "ms", "mtext", "title"}
)
# These start tags leave SVG and MathML; `font` does with a color, face or size attribute.
_BREAKOUT = (
    frozenset({"b", "big", "blockquote", "body", "br", "center", "code", "dd", "div", "dl", "dt"})
    | {"em", "embed", "h1", "h2", "h3", "h4", "h5", "h6", "head", "hr", "i", "img", "li"}
    | {"listing", "menu", "meta", "nobr", "ol", "p", "pre", "ruby", "s", "small", "span"}
    | {"strike", "strong", "sub", "sup", "table", "tt", "u", "ul", "var"}
)
# Browsers differ on these inside a select; the fill refuses rather than guess.
_NOT_IN_SELECT = (
    _RAW_TEXT | _FOREIGN | {"form", "input", "keygen", "noscript", "select", "template"}
)
# Input types the fill never touches: the page's own data, a secret, or no typed value.
_NEVER_FILLED = frozenset({"button", "file", "hidden", "image", "password", "reset", "submit"})
# A comment, a declaration, a processing instruction or a bogus end tag starts here.
_DECLARATION = re.compile(r"<(?:[!?]|/(?![A-Za-z]))")
_TAG_START = re.compile(r"</?[A-Za-z]")
_COMMENT_END = re.compile(r"--!?>")
_ASCII_SPACE = re.compile(r"[\t\n\f\r ]+")
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
# Reference names the HTML standard also reads without their semicolon.
_LEGACY = frozenset(name for name in html.entities.html5 if not name.endswith(";"))
# The character after a name is looked at, not taken: another reference can start there.
_REFERENCE = re.compile(r"&([A-Za-z][A-Za-z0-9]*)(?=(.?))", re.DOTALL)
# Characters a numeric reference names that the fill cannot keep; see `_lost`.
_LOST = frozenset(
    {*range(0x01, 0x09), 0x0B, 0x0D, *range(0x0E, 0x20), 0x7F, *range(0xFDD0, 0xFDF0)}
    | {plane << 16 | low for plane in range(17) for low in (0xFFFE, 0xFFFF)}
)
_NUMERIC = re.compile(r"&#(?:([0-9]+)|[xX]([0-9A-Fa-f]+))")
_LOST_REASON = "holds a reference to a character the fill cannot keep"
_TOO_LONG_REASON = "holds a numeric reference too long to read"
# The reader holds back this much text at a window's end, so a longer reference can split.
_HELD_BACK = 34
# Characters handed to a fresh reader; the window doubles while reading runs on unbroken, so
# each restart copies about as much as was read since the last one.
_WINDOW = 1 << 10

type Attributes = list[tuple[str, str | None]]


class FillError(Exception):
    """The answers file or the page cannot be used for a fill."""


@dataclasses.dataclass(frozen=True, slots=True)
class Filled:
    """A page with its answer forms filled.

    Attributes:
        text: The page text.
        controls: How many controls took their state from the answers.
    """

    text: str
    controls: int


def fill(page: str, answers: str, *, scripting: bool) -> Filled:
    """Return the page with its answer forms showing the saved answers.

    An answer form has `method="post"` and no `action`. Inside one, a named, enabled control
    with no `form` attribute takes the saved state a browser would send back unchanged.

    Args:
        page: The page's HTML text.
        answers: The answers file's text: a JSON object of strings and lists of strings.
        scripting: Whether the page's scripts run, which makes `noscript` content text.

    Returns:
        The filled text and how many controls the answers set.

    Raises:
        FillError: The file is not such an object, or the page holds markup the fill does not
            follow.
    """
    reader = _Fill(page, _parsed(answers), scripting=scripting)
    reader.read()
    return Filled(reader.result(), reader.controls)


def _parsed(text: str) -> dict[str, tuple[str, ...]]:
    """Return each saved name's values.

    Args:
        text: The answers file's text.

    Returns:
        The values in submission order; a string is one value.

    Raises:
        FillError: The text is not a JSON object of strings and lists of strings.
    """
    try:
        value = json_input.loads(text)
    except json.JSONDecodeError as exc:
        raise FillError(f"the file is not JSON ({exc})") from exc
    if not json_shape.is_object(value):
        raise FillError("the file is not a JSON object")
    answers: dict[str, tuple[str, ...]] = {}
    for name, saved in value.items():
        values: list[str] = []
        for item in saved if json_shape.is_array(saved) else (saved,):
            if not _text(item):
                raise FillError("a value in the file is not text or a list of text")
            values.append(item)
        answers[name] = tuple(values)
    return answers


def _text(item: object) -> TypeGuard[str]:
    """Return whether a JSON value is a string the page can carry as UTF-8."""
    if not isinstance(item, str):
        return False
    try:
        item.encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate, which JSON escapes can name
        return False
    return True


def _rebuilt(tag: str, attrs: Attributes, name: str, value: str | None) -> str:
    """Return a start tag with one attribute set, or removed when `value` is None."""
    out: Attributes = []
    placed = False
    for key, old in attrs:
        if key != name:
            out.append((key, old))
        elif value is not None and not placed:
            out.append((key, value))
            placed = True
    if value is not None and not placed:
        out.append((name, value))
    rendered = "".join(
        f" {key}" if val is None else f' {key}="{html.escape(val)}"' for key, val in out
    )
    return f"<{tag}{rendered}>"


def _lost(text: str) -> int | None:
    """Return where text holds a numeric reference to a character the fill cannot keep.

    Every release's reader drops a C0 control other than U+0000, tab, line feed, form feed and
    carriage return, U+007F and a noncharacter, where a browser keeps each; a carriage return
    written back into a tag reads as a line feed.

    Args:
        text: Page text: a start tag, or the source of a select.

    Returns:
        The reference's offset in `text`, or None.
    """
    for match in _NUMERIC.finditer(text):
        digits = (match[1] or match[2]).lstrip("0")
        # Past seven digits a point is beyond U+10FFFF, read as U+FFFD; `int` refuses huge ones.
        if len(digits) <= 7 and int(digits or "0", 10 if match[1] else 16) in _LOST:
            return match.start()
    return None


def _misread(tag: str) -> str | None:
    """Return why the fill cannot trust a tag's attribute values as a browser reads them.

    In an attribute, a browser keeps a name read without its semicolon as text when a letter,
    digit or `=` follows it; the reader of CPython 3.13.0, among others, decodes it.

    Args:
        tag: The start tag as the page spells it.

    Returns:
        The reason, or None when the fill reads every value as a browser does.
    """
    if _lost(tag) is not None:
        return _LOST_REASON
    for name, after in _REFERENCE.findall(tag):
        if after == ";" and f"{name};" in html.entities.html5:
            continue
        if name in _LEGACY and after != "=":
            continue
        if any(name[:end] in _LEGACY for end in range(2, len(name) + 1)):
            return "holds a character reference without its semicolon"
    return None


def _value(option: _Option) -> str:
    """Return an option's value: its attribute, else its text with whitespace collapsed."""
    if option.value is not None:
        return option.value
    return _ASCII_SPACE.sub(" ", "".join(option.text)).strip("\t\n\f\r ")


@functools.cache
def _end_tag(tag: str) -> re.Pattern[str]:
    """Return the pattern of the end tag that closes a raw text element."""
    return re.compile(rf"</{re.escape(tag)}[\t\n\f\r />]", re.IGNORECASE | re.ASCII)


class _Resume(Exception):  # noqa: N818  # a signal, not an error
    """Stop the tag reader; reading goes on at `at` with a fresh reader."""

    def __init__(self, at: int) -> None:
        super().__init__(at)
        self.at = at


@dataclasses.dataclass(slots=True)
class _Option:
    """An option of an open select, with its start tag's place and its text so far."""

    at: int
    end: int
    attrs: Attributes
    value: str | None
    selected: bool
    text: list[str] = dataclasses.field(default_factory=list[str])


@dataclasses.dataclass(slots=True)
class _Select:
    """An open select: where it starts, its name when the fill sets it, and its options so far."""

    at: int
    name: str | None
    multiple: bool
    options: list[_Option] = dataclasses.field(default_factory=list[_Option])
    open: _Option | None = None


class _Tags(html.parser.HTMLParser):
    """Pass each tag and text run to the fill, with the reader's position."""

    def __init__(self, fill: _Fill) -> None:
        super().__init__(convert_charrefs=True)
        self._fill = fill

    @override
    def handle_starttag(self, tag: str, attrs: Attributes) -> None:
        self._fill.start(self.getpos(), tag, attrs, self.get_starttag_text() or "", closed=False)

    @override
    def handle_startendtag(self, tag: str, attrs: Attributes) -> None:
        self._fill.start(self.getpos(), tag, attrs, self.get_starttag_text() or "", closed=True)

    @override
    def handle_endtag(self, tag: str) -> None:
        self._fill.end(self.getpos(), tag)

    @override
    def handle_data(self, data: str) -> None:
        self._fill.data(self.getpos(), data)

    # The fill reads every comment and declaration itself, so the reader never meets one.
    @override
    def handle_comment(self, data: str) -> None:
        self._fill.unexpected(self.getpos())

    @override
    def handle_decl(self, decl: str) -> None:
        self._fill.unexpected(self.getpos())

    @override
    def handle_pi(self, data: str) -> None:
        self._fill.unexpected(self.getpos())

    @override
    def unknown_decl(self, data: str) -> None:
        self._fill.unexpected(self.getpos())


class _Fill:
    """Read a page as a browser does, recording the edits that fill its answer forms."""

    def __init__(self, page: str, answers: dict[str, tuple[str, ...]], *, scripting: bool) -> None:
        self.page = page
        self.answers = answers
        self.raw_text = _RAW_TEXT | {"noscript"} if scripting else _RAW_TEXT
        self.lines = [0, *(match.end() for match in re.finditer("\n", page))]
        self.base = self.base_line = 0
        self.tags = _Tags(self)
        self.edits: list[tuple[int, int, str]] = []
        self.controls = 0
        self.taken = collections.Counter[str]()
        self.form: bool | None = None  # whether the open form takes answers; None: none is open
        self.templates = 0
        self.foreign: list[str] = []
        self.select: _Select | None = None

    def read(self) -> None:
        """Read the page, handing the reader the markup between declarations a window at a time.

        Raises:
            FillError: A tag never ends although the page holds a later `>`, a select's option
                text holds a reference the reader drops, or a decimal reference is too long to read.
        """
        size = len(self.page)
        pos, window, declaration = 0, _WINDOW, self.next_declaration(0)
        while pos < size:
            stop = min(declaration, pos + window)
            try:
                at = self.feed(pos, stop)
            except _Resume as resume:
                pos, window = resume.at, _WINDOW
                if declaration < pos:
                    declaration = self.next_declaration(pos)
                continue
            if stop < declaration:  # the window ends first
                pos, window = at, window * 2
                continue
            if at < stop and _TAG_START.match(self.page, at):
                if stop < size:  # `<!`, `<?` or `</` inside an attribute value: read on
                    pos, declaration = at, self.next_declaration(stop + 1)
                    continue
                if ">" in self.page[at:]:
                    raise FillError(f"line {self.line(at)} holds a tag the fill cannot read")
                break  # the page ends inside a tag, which a browser drops
            if at < stop:  # text the reader holds back in case a reference continues
                self.text(html.unescape(self.page[at:stop]))
            if stop == size:
                break
            pos, window = self.declaration_end(stop), _WINDOW
            declaration = self.next_declaration(pos)
        self.close_select(size)

    def next_declaration(self, at: int) -> int:
        """Return where the next comment, declaration or processing instruction may start."""
        match = _DECLARATION.search(self.page, at)
        return match.start() if match else len(self.page)

    def feed(self, pos: int, stop: int) -> int:
        """Read the page from `pos` to `stop` with a fresh reader.

        Args:
            pos: Where reading starts.
            stop: Where the text handed to the reader ends.

        Returns:
            Where the reader stopped: `stop`, or the start of what it holds back.

        Raises:
            FillError: A decimal reference has more digits than the reader can convert.
            ValueError: The reader or the fill failed for another reason.
        """
        self.base, self.base_line = pos, bisect.bisect_right(self.lines, pos) - 1
        self.tags.reset()
        try:
            self.tags.feed(self.page[pos:stop])
        except ValueError as exc:
            # The reader's `int` refuses a reference past `sys.get_int_max_str_digits()` digits.
            limit = sys.get_int_max_str_digits()
            for match in _NUMERIC.finditer(self.page, self.offset(self.tags.getpos()), stop):
                if limit and len(match[1] or "") > limit:
                    raise FillError(f"line {self.line(match.start())} {_TOO_LONG_REASON}") from exc
            raise
        return self.offset(self.tags.getpos())

    def offset(self, pos: tuple[int, int]) -> int:
        """Return the page offset of a reader position, a line and column from `base`."""
        line, column = pos
        return self.base + column if line == 1 else self.lines[self.base_line + line - 1] + column

    def line(self, at: int) -> int:
        """Return the line number of a page offset, counting from 1."""
        return bisect.bisect_right(self.lines, at)

    def declaration_end(self, at: int) -> int:
        """Return where the comment, declaration or processing instruction at `at` ends."""
        page = self.page
        if page.startswith("<!--", at):
            if page.startswith(">", at + 4):  # `<!-->` and `<!--->` close at once
                return at + 5
            if page.startswith("->", at + 4):
                return at + 6
            match = _COMMENT_END.search(page, at + 4)
            return match.end() if match else len(page)
        if self.foreign and page.startswith("<![CDATA[", at):  # outside them, a bogus comment
            close = page.find("]]>", at + 9)
            return close + 3 if close >= 0 else len(page)
        if page.startswith("</>", at):
            return at + 3
        close = page.find(">", at + 2)
        return close + 1 if close >= 0 else len(page)

    def raw_end(self, tag: str, end: int) -> int:
        """Return where a raw text element's content ends: its end tag, or the page's end."""
        close = _end_tag(tag).search(self.page, end) if tag != "plaintext" else None
        return close.start() if close else len(self.page)

    def unexpected(self, pos: tuple[int, int]) -> None:
        """Refuse markup the reader should never meet.

        Args:
            pos: The reader's position.

        Raises:
            FillError: Always.
        """
        raise FillError(f"line {self.line(self.offset(pos))} holds markup the fill cannot read")

    def data(self, pos: tuple[int, int], text: str) -> None:
        """Take a text run the reader reports.

        Args:
            pos: The reader's position at the run's start.
            text: The run, with character references decoded.

        Raises:
            FillError: The run is a tag the reader could not read.
        """
        at = self.offset(pos)
        if _TAG_START.match(self.page, at):
            raise FillError(f"line {self.line(at)} holds a tag the fill cannot read")
        self.text(text)

    def text(self, text: str) -> None:
        """Add text to the open option, whose value it is when it has no `value` attribute."""
        if self.select is not None and self.select.open is not None:
            self.select.open.text.append(text)

    def start(
        self, pos: tuple[int, int], tag: str, attrs: Attributes, source: str, *, closed: bool
    ) -> None:
        """Take a start tag.

        Args:
            pos: The reader's position at the tag.
            tag: The tag name, lowercased.
            attrs: The attributes in page order, values decoded; None for a bare attribute.
            source: The tag as the page spells it.
            closed: Whether the tag ends with `/>`.

        Raises:
            FillError: The tag is not where the reader says.
        """
        at = self.offset(pos)
        if not source or not self.page.startswith(source, at):
            raise FillError(f"line {self.line(at)} holds a tag the fill cannot read")
        first: dict[str, str | None] = {}
        for name, value in attrs:
            first.setdefault(name, value)  # a browser keeps an attribute's first value
        if self.foreign and not self.leaves_foreign(tag, first):
            self.foreign_start(at, at + len(source), tag, closed=closed)
        else:
            self.html_start(at, at + len(source), tag, attrs, first, closed=closed)

    def leaves_foreign(self, tag: str, first: dict[str, str | None]) -> bool:
        """Return whether a start tag ends SVG and MathML, ending them when it does."""
        if tag in _BREAKOUT or (tag == "font" and {"color", "face", "size"} & first.keys()):
            self.foreign.clear()
            return True
        return False

    def foreign_start(self, at: int, end: int, tag: str, *, closed: bool) -> None:
        """Take a start tag inside SVG or MathML, where raw text elements hold markup.

        Args:
            at: The tag's offset.
            end: The offset after the tag.
            tag: The tag name.
            closed: Whether the tag ends with `/>`.

        Raises:
            FillError: A form tag, or HTML inside an element that holds it.
            _Resume: The tag names a raw text element; reading goes on after it as markup.
        """
        if tag in _FOREIGN and not closed:
            self.foreign.append(tag)
        elif tag == "form":
            raise FillError(f"line {self.line(at)} holds a form tag inside SVG or MathML")
        elif tag in _INTEGRATION_POINTS and "<" in self.page[end : self.raw_end(tag, end)]:
            raise FillError(f"line {self.line(at)} holds HTML inside SVG or MathML")
        if tag in _RAW_TEXT or tag == "noscript":
            raise _Resume(end)

    def html_start(
        self,
        at: int,
        end: int,
        tag: str,
        attrs: Attributes,
        first: dict[str, str | None],
        *,
        closed: bool,
    ) -> None:
        """Take a start tag in HTML.

        Args:
            at: The tag's offset.
            end: The offset after the tag.
            tag: The tag name.
            attrs: The attributes in page order.
            first: Each attribute's first value.
            closed: Whether the tag ends with `/>`.

        Raises:
            FillError: The tag is inside a select, where browsers differ.
            _Resume: Raw text follows the tag; reading goes on at its end tag.
        """
        if self.select is not None and tag in _NOT_IN_SELECT:
            raise FillError(f"line {self.line(at)} holds a <{tag}> inside a <select>")
        if tag in _FOREIGN:
            if not closed:
                self.foreign.append(tag)
        elif tag == "template":
            self.templates += 1
        elif tag == "textarea":
            self.textarea(at, end, first)
        elif tag in self.raw_text:
            raise _Resume(self.raw_end(tag, end))
        elif tag == "noscript":  # markup when scripts are off; a fresh reader reads it so
            raise _Resume(end)
        elif not self.templates:
            self.form_start(at, end, tag, attrs, first)

    def form_start(
        self, at: int, end: int, tag: str, attrs: Attributes, first: dict[str, str | None]
    ) -> None:
        """Take a form, input, select or option start tag outside templates.

        Args:
            at: The tag's offset.
            end: The offset after the tag.
            tag: The tag name.
            attrs: The attributes in page order.
            first: Each attribute's first value.

        Raises:
            FillError: An answer form, a named select or its option holds a reference the
                reader may read unlike a browser.
        """
        if tag == "form":
            if self.form is None:  # a browser ignores a form inside a form
                method = (first.get("method") or "").translate(_ASCII_LOWER)
                self.form = method == "post" and "action" not in first
                if self.form:
                    self.refuse_misread(at, end)
        elif tag == "input":
            self.input(at, end, attrs, first)
        elif tag == "select":
            name = self.name(first)
            if name is not None:
                self.refuse_misread(at, end)
            self.select = _Select(at, name, "multiple" in first)
        elif self.select is not None and tag in {"hr", "optgroup", "option"}:
            self.select.open = None
            if tag == "option":
                if self.select.name is not None:
                    self.refuse_misread(at, end)
                value = (first["value"] or "") if "value" in first else None
                option = _Option(at, end, attrs, value, "selected" in first)
                self.select.options.append(option)
                self.select.open = option

    def end(self, pos: tuple[int, int], tag: str) -> None:
        """Take an end tag.

        Args:
            pos: The reader's position at the tag.
            tag: The tag name, lowercased.

        Raises:
            FillError: A tag whose meaning browsers differ on, inside SVG, MathML or a select,
                or a select's option text holds a reference the reader drops.
        """
        at = self.offset(pos)
        if self.foreign:
            if tag in self.foreign:
                del self.foreign[len(self.foreign) - 1 - self.foreign[::-1].index(tag) :]
            elif tag in {"br", "form", "p"}:
                raise FillError(f"line {self.line(at)} holds a </{tag}> inside SVG or MathML")
        elif tag == "template":
            self.templates = max(self.templates - 1, 0)
        elif self.templates:
            return
        elif tag == "form":
            if self.select is not None:
                raise FillError(f"line {self.line(at)} holds a </form> inside a <select>")
            self.form = None
        elif self.select is not None and tag in {"optgroup", "option"}:
            self.select.open = None
        elif tag == "select":
            self.close_select(at)

    def name(self, first: dict[str, str | None]) -> str | None:
        """Return a control's name when the fill may set it: named, enabled, in an answer form."""
        name = first.get("name")
        if not self.form or self.templates or "form" in first or "disabled" in first:
            return None
        return name or None

    def refuse_misread(self, at: int, end: int) -> None:
        """Refuse a tag the fill reads when a CPython release may misread its references.

        Args:
            at: The tag's offset.
            end: The offset after it.

        Raises:
            FillError: The tag holds a reference the reader reads unlike a browser.
        """
        reason = _misread(self.page[at:end])
        if reason is not None:
            raise FillError(f"line {self.line(at)} {reason}")

    def textarea(self, at: int, end: int, first: dict[str, str | None]) -> None:
        """Fill a textarea with its saved text, then read on at its end tag.

        Args:
            at: The start tag's offset.
            end: The offset after it, where the content starts.
            first: Each attribute's first value.

        Raises:
            FillError: The tag holds a reference the reader may read unlike a browser, or the
                filled textarea has no end tag.
            _Resume: Always, at the end tag.
        """
        stop = self.raw_end("textarea", end)
        name = self.name(first)
        if name is not None:
            self.refuse_misread(at, end)
        saved = self.answers.get(name) if name is not None else None
        if name is not None and saved is not None:
            index = self.taken[name]
            self.taken[name] += 1
            if index < len(saved):
                if stop == len(self.page):
                    raise FillError(f"the textarea at line {self.line(at)} has no end tag")
                text = saved[index]
                # The parser drops one newline right after the start tag.
                lead = "\n" if text.startswith(("\n", "\r")) else ""
                content = lead + html.escape(text, quote=False)
                if content != self.page[end:stop]:
                    self.edits.append((end, stop, content))
                self.controls += 1
        raise _Resume(stop)

    def input(self, at: int, end: int, attrs: Attributes, first: dict[str, str | None]) -> None:
        """Set an input's value or checked state from the saved answers.

        Args:
            at: The tag's offset.
            end: The offset after it.
            attrs: The attributes in page order.
            first: Each attribute's first value.

        Raises:
            FillError: The tag holds a reference the reader may read unlike a browser.
        """
        name = self.name(first)
        kind = (first.get("type") or "").translate(_ASCII_LOWER)
        if name is None or kind in _NEVER_FILLED:
            return
        self.refuse_misread(at, end)
        saved = self.answers.get(name)
        if kind in {"checkbox", "radio"}:
            if saved is None and kind == "radio":  # a group with a choice always sends it
                return
            value = (first["value"] or "") if "value" in first else "on"
            on = saved is not None and value in saved
            if on != ("checked" in first):
                self.edits.append(
                    (at, end, _rebuilt("input", attrs, "checked", "" if on else None))
                )
        else:  # text-like, which includes a type the browser does not know
            if saved is None:
                return
            index = self.taken[name]
            self.taken[name] += 1
            if index >= len(saved):
                return
            if saved[index] != (first.get("value") or ""):
                self.edits.append((at, end, _rebuilt("input", attrs, "value", saved[index])))
        self.controls += 1

    def close_select(self, end: int) -> None:
        """End the open select, selecting the options whose values are saved.

        Args:
            end: Where the select ends: its end tag, or the page's end.

        Raises:
            FillError: Option text holds a reference whose character the reader drops, or one
                longer than the reader holds back at a window's end.
        """
        select, self.select = self.select, None
        if select is None or select.name is None:
            return
        lost = _lost(self.page[select.at : end])
        if lost is not None:
            raise FillError(f"line {self.line(select.at + lost)} {_LOST_REASON}")
        for match in _NUMERIC.finditer(self.page, select.at, end):
            if match.end() - match.start() > _HELD_BACK:
                raise FillError(f"line {self.line(match.start())} {_TOO_LONG_REASON}")
        saved = self.answers.get(select.name)
        if saved is None and not select.multiple:
            return
        chosen = [saved is not None and _value(option) in saved for option in select.options]
        if not select.multiple and not any(chosen):  # keep the page's choice
            return
        for option, on in zip(select.options, chosen, strict=True):
            if on != option.selected:
                tag = _rebuilt("option", option.attrs, "selected", "" if on else None)
                self.edits.append((option.at, option.end, tag))
        self.controls += 1

    def result(self) -> str:
        """Return the page with every edit applied."""
        parts: list[str] = []
        last = 0
        for start, stop, text in sorted(self.edits):
            parts += (self.page[last:start], text)
            last = stop
        parts.append(self.page[last:])
        return "".join(parts)
