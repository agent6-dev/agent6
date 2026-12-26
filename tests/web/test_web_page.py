# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render snapshot: the composed web page is pinned byte-for-byte.

`PAGE_HTML` splices the `client*.js` / `styles*.css` resources into the HTML
template at import time; pinning its sha256 makes any byte drift in the page or
its assets a deliberate, visible change reviewed alongside the edit that moved
it.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from importlib import resources
from xml.etree import ElementTree

import pytest

from agent6.ui.web import page
from tests.web import client_assets

# sha256 of PAGE_HTML; an edit to page.py or an asset file moves it in the same commit.
PAGE_SHA256 = "8d894a52a3dc1f37ccc59173533cb81899c1357176505762ef3fe5e34faf153a"


def test_rendered_page_bytes_are_pinned() -> None:
    got = hashlib.sha256(page.PAGE_HTML.encode("utf-8")).hexdigest()
    assert got == PAGE_SHA256, (
        f"page bytes changed (sha256 {got}); if intended, update PAGE_SHA256 in this test"
    )


def test_live_composer_invites_a_message_without_listing_directives() -> None:
    assert "ta.placeholder = 'message the session'" in client_assets.script("composer")


def test_only_a_bare_continuation_offers_resume() -> None:
    assert "finished && !needsWork ? 'Resume' : 'Send'" in client_assets.script("composer")


def test_new_session_hint_sticks_to_the_form_controls() -> None:
    """The static form hint singled out one command before the user typed anything."""
    docks = page.client_script("client_docks.js")
    assert "Ctrl+K switches sessions" in docks
    assert "previews child attempts" not in docks


def test_navigation_bars_share_order_labels_and_inline_svg_icons() -> None:
    """Both bars keep the requested order and a labelled, theme-coloured SVG per entry."""
    bars = re.findall(r'<nav class="(?:rail-nav|tabs)">.*?</nav>', page.PAGE_HTML, re.DOTALL)
    assert len(bars) == 2
    expected = [
        ("hub", "#/", "Sessions"),
        ("questions", "#/questions", "Questions"),
        ("git", "#/git", "Git"),
        ("files", "#/files", "Files"),
        ("machines", "#/machines", "State machines"),
        ("config", "#/config", "Config"),
    ]
    drawings: list[list[str]] = []
    for bar in bars:
        links = ElementTree.fromstring(bar).findall("a")
        assert [
            (link.get("data-tab"), link.get("href"), "".join(link.itertext()).strip())
            for link in links
        ] == expected
        icons: list[str] = []
        for link in links:
            svgs = link.findall("svg")
            assert len(svgs) == 1
            svg = svgs[0]
            for name, value in {
                "viewBox": "0 0 24 24",
                "stroke-width": "1.75",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "fill": "none",
                "stroke": "currentColor",
                "aria-hidden": "true",
            }.items():
                assert svg.get(name) == value
            assert len(svg) > 0
            icons.append(ElementTree.tostring(svg, encoding="unicode"))
        assert len(set(icons)) == 6
        drawings.append(icons)
    assert drawings[0] == drawings[1]


def _markup() -> str:
    """Return the page without its script and style blocks."""
    return re.sub(r"<(script|style)>.*?</\1>", "", page.PAGE_HTML, flags=re.DOTALL)


def test_the_markup_carries_no_inline_handlers() -> None:
    """The inline client sets every listener; the theme and collapse buttons had inline onclick."""
    assert not re.search(r"\son\w+\s*=", _markup())


def test_the_shell_buttons_draw_the_navs_line_icons() -> None:
    """The theme and collapse buttons draw an SVG like the nav links; they showed ◐, « and »."""
    markup = _markup()
    nav = re.search(r'<nav class="tabs">.*?</nav>', markup, re.DOTALL)
    assert nav is not None
    nav_icon = ElementTree.fromstring(nav.group()).find("a/svg")
    assert nav_icon is not None
    buttons = re.findall(r"<button .*?</button>", markup, re.DOTALL)
    assert len(buttons) == 4
    for button in buttons:
        icon = ElementTree.fromstring(button).find("svg")
        assert icon is not None and icon.attrib == nav_icon.attrib
    assert not set("◐«»") & set(markup)


@pytest.mark.parametrize("storage", ["blocked", "full"])
def test_page_startup_and_layout_storage_survive_storage_failure(storage: str) -> None:
    """Unavailable storage cannot stop startup or discard a token needed to read Files."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the web client")
    setup = (
        "const storageMode = "
        + repr(storage)
        + ";"
        + r"""
const assert = require('node:assert/strict');
let oldToken = 'expired';
const fullStorage = {
  getItem(key) { return key === 'a6-token' ? oldToken : null; },
  setItem() { throw new Error('storage full'); },
  removeItem() { oldToken = null; },
};
Object.defineProperty(globalThis, 'localStorage', {
  get() { if (storageMode === 'full') return fullStorage; throw new Error('storage blocked'); }
});
const classes = new Set();
const document = {
  getElementById() { return {setAttribute() {}}; },
  querySelectorAll() { return []; },
  documentElement: {classList: {
    add: c => classes.add(c), contains: c => classes.has(c),
    remove: (...cs) => cs.forEach(c => classes.delete(c)),
    toggle(c) { if (classes.has(c)) { classes.delete(c); return false; }
                classes.add(c); return true; }
  }},
};
const navigator = {}, window = {};
const matchMedia = () => ({matches: true, addEventListener() {}});  // the system is dark
let logins = 0;
"""
    )
    scenario = r"""
showLogin = () => logins++;
assert.equal(recall('width', 'default'), 'default');
remember('width', '400px');
toggleTheme(); cycleRail();
assert.ok(classes.has('light'));
assert.ok(classes.has('rail-min'));
saveToken({token: 'signed-in'});
assert.equal(authHeaders().Authorization, 'Bearer signed-in');
globalThis.fetch = async () => new Response(null, {status: 401});
serverFetch('/api/hub');  // never settles: the sign-in form takes the page
setTimeout(() => {
  assert.equal(logins, 1);
  assert.equal(authHeaders().Authorization, undefined);
});
"""
    client = client_assets.script("shell", "auth")
    result = subprocess.run(
        [node, "-"], input=setup + client + scenario, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_page_assets_load_non_empty() -> None:
    # An asset missing from the wheel would otherwise surface only at the release build.

    web = resources.files("agent6.ui.web")
    subjects = sorted(
        f.name for f in web.iterdir() if f.name.startswith("client") and f.name.endswith(".js")
    )
    assert sorted(page._CLIENT_FILES) == subjects
    for name in (*page._CLIENT_FILES, *page._STYLE_FILES):
        assert web.joinpath(name).read_text(encoding="utf-8").strip(), f"{name} is empty"
    body = page.PAGE_HTML.split("<body>", 1)[1]
    assert re.findall(r"<script\b.*?</script>", body, re.DOTALL) == [
        f"<script>\n{page.CLIENT_JS}</script>"
    ]


def test_the_plan_meter_reads_this_executions_points() -> None:
    """The run view's plan meter compares this execution's points against the cap it runs under.

    The session's points sum every execution; that sum against the cap a resume re-armed
    would read a resumed run as over it.
    """
    client = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    assert "const executionPt = run.plan_observed_points || 0;" in client
    assert "budgetRow('plan', executionPt, planCap, planText)" in client


def test_the_sessions_card_folds_a_groups_children() -> None:
    """The hub folds a group's child rows behind a `children: N` line."""
    client = client_assets.script("hub")
    assert "const children = r.children || [];" in client
    assert "children: ${children.length}" in client and "expandedGroups" in client


def test_a_session_row_shows_its_mode() -> None:
    """The Sessions page lists each session's mode, as docs/web.md promises."""
    client = client_assets.script("hub")
    paint = client[client.index("function paintSession") : client.index("function sessionsCard")]
    assert "esc(r.mode)" in paint


def test_ctrl_k_opens_the_session_switcher_and_drafts_wait_in_the_composer() -> None:
    """Ctrl+K lists the hub's rows with checkout and ref; a composer draft survives a switch."""
    switcher = client_assets.script("keyboard")
    assert "getJSON('/api/hub')" in switcher
    assert "'worktree ' + r.worktree : 'this checkout'" in switcher
    assert "'ref ' + r.branch" in switcher
    assert "toNewWork({ task: '/review ' + r.branch })" in switcher
    assert "const titles = await confirmMerge(r);" in switcher
    assert "if (titles) await postMerge(r, titles);" in switcher
    assert "e.key.toLowerCase() === 'k' && (e.ctrlKey || e.metaKey)" in switcher
    composer = client_assets.script("composer")
    assert "keepTyped(ta, 'a6-draft-' + id);" in composer
    assert composer.count("ta.value = '';") == 1  # inside clearDraft: every clear forgets too
    dock = client_assets.script("docks")
    assert "recall('a6-draft-new', '{}')" in dock and "forget('a6-draft-new')" in dock


def test_a_run_row_names_its_checkout_and_offers_review_and_merge() -> None:
    """A row shows the worktree and branch; Review fills the composer, Merge confirms and posts."""
    client = client_assets.script("hub")
    paint = client[client.index("function paintSession") : client.index("function sessionsCard")]
    assert "'worktree ' + r.worktree" in paint and "'branch ' + r.branch" in paint
    assert "fillAsEdit(view.querySelector('.dock textarea'), '/review ' + r.branch)" in paint
    assert "if (r.branch && !live)" in paint and "if (r.unmerged)" in paint
    assert "const titles = await confirmMerge(r);" in paint
    assert "if (titles) await postMerge(r, titles);" in paint
    steps = client[client.index("async function confirmMerge") : client.index("const focusables")]
    # GET previews the merge. POST to the same path merges the run.
    assert "getJSON('/api/session/' + encodeURIComponent(r.session_id) + '/merge')" in steps
    assert "(same ? '\\n\\n' + same : '')" in steps
    post = "postJSON('/api/session/' + encodeURIComponent(r.session_id) + '/merge', "
    assert post + "titles.length ? { titles } : {})" in steps


def test_new_work_route_refresh_clears_and_ignores_stale_models() -> None:
    """A pending route request cannot submit the previous pair's model or override a newer one."""
    refresh = client_assets.script("docks")
    request = refresh.index("const request = ++routeRequest;")
    cleared = refresh.index("model.value = '';")
    awaited = refresh.index("\n      d = await modelRows();")
    stale_guard = refresh.index("if (request !== routeRequest) return;")
    populated = refresh.index("fillRows(model, d.model_rows, draft.model);")
    assert request < cleared < awaited < stale_guard < populated


def test_the_pickers_sit_in_a_row_above_each_composer() -> None:
    """New work and resume put their dropdowns in one labelled row above the text."""
    dock = client_assets.script("docks")
    assert "row.appendChild(task); row.appendChild(go);" in dock
    picks = dock.index(
        "pickerRow([['mode', mode], ['worktree', worktree], ['preset', preset], ['model', model],"
        " ['effort', effort]])"
    )
    assert picks < dock.index("root.appendChild(row);")
    composer = client_assets.script("composer")
    assert (
        "pickerRow([['continue under preset', preset], ['model', model], ['effort', effort]])"
        in composer
    )
    assert "row.appendChild(ta); row.appendChild(sendBtn);" in composer
    assert composer.index("root.appendChild(presetRow);") < composer.index("root.appendChild(row);")


def test_the_policy_line_breaks_only_between_its_settings() -> None:
    """The run card wrapped `run_commands` on one line and `ask` on the next at 300 px.

    Later a reviewer's model line, wider than the card, was clipped: a setting is one inline block
    with its separator, so it wraps inside itself when it alone exceeds the card.
    """
    run = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    assert "const parts = s.policy.split(' · ');" in run
    assert r"el('span', 'setting', (i ? '·\u00a0' : '') + part)" in run
    # A space at an inline block's end collapses, so it stands between the blocks.
    assert "if (i) kv.lastElementChild.append(' ');" in run
    css = page.STYLES_CSS
    assert ".setting { display: inline-block; max-width: 100%; }" in css


def test_the_commit_step_row_is_a_picker_row() -> None:
    """The Latest commit card's dropdown shares the picker rows' style on the dark page."""
    run = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    assert "const nav = el('div', 'row pickers');" in run
    assert "const sel = el('select', 'field');" in run


def test_a_tool_call_clips_its_args_instead_of_breaking_words() -> None:
    """Each call in the details drawer is its name over one clipped line of args.

    Opening the row shows the recorded text; the summary clips long paths.
    """
    run = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    assert "const calls = el('div', 'calls');" in run and "const a = el('div', 'args');" in run
    css = page.STYLES_CSS
    rule = css[css.index(".calls .args {") :]
    rule = rule[: rule.index("}")]
    assert "white-space: nowrap" in rule and "text-overflow: ellipsis" in rule
    assert "break-word" not in rule


def test_native_controls_take_the_page_theme() -> None:
    """Native controls follow the page: the system's colour scheme, or the theme override."""
    css = page.STYLES_CSS
    root = css.index(":root {")
    assert "color-scheme: light dark;" in css[root : css.index("}", root)]
    assert ":root.light { color-scheme: light; }" in css
    assert ":root.dark { color-scheme: dark; }" in css
    assert "input[type=checkbox] { accent-color: var(--accent); }" in css


def test_the_stored_theme_applies_before_the_first_paint() -> None:
    """A stored theme is set from <head>: set from the body, a light page painted dark first."""
    html = page.PAGE_HTML
    assert html.index('localStorage.getItem("a6-theme")') < html.index("<style>")


def test_every_text_size_is_a_step_of_the_type_scale() -> None:
    """Text came in 11, 12, 12.5, 12.88, 13, 14 and 17px, each rule with a size of its own.

    The rail's brand keeps its own size, and a rendered markdown file sizes its headings and its
    code from its text, as a document does.
    """
    css = re.sub(r"/\*.*?\*/", "", page.STYLES_CSS, flags=re.DOTALL)
    assert "--fs-s: 0.75rem; --fs-m: 0.8125rem; --fs-l: 0.875rem;" in css
    loose = [
        (selector.strip(), value.strip())
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        for value in re.findall(r"\bfont(?:-size)?:\s*([^;]+)", body)
        if not re.match(r"var\(--fs-[sml]\)|inherit\b", value) and ".md-view" not in selector
    ]
    assert loose == [("aside.rail .rail-brand", "1.0625rem")]


def test_the_resume_row_asks_what_a_bare_resume_runs_under() -> None:
    """The resume row's first options name what a resume without flags runs under.

    Asked when the row appears and on a preset pick; a late answer never replaces a newer one.
    """
    composer = client_assets.script("composer")
    assert "'/resume_defaults?preset=' + encodeURIComponent(preset.value)" in composer
    assert "if (request !== rowRequest) return;" in composer
    assert "preset.onchange = model.onchange = readRows;" in composer
    assert "if (finished && !rowShown) { settlePicks(); readRows(); }" in composer
    assert "/api/model_routes" not in composer


def test_parallel_model_completion_handles_each_whole_fragment() -> None:
    """Model completion replaces a comma fragment before `--`, never task text."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the web composer")
    completions = client_assets.script("completions")
    scenario = r"""
const assert = require('node:assert/strict');
const getJSON = async () => ({values: ['o/alpha', 'o/beta', 'o/kimi-k2']});
function el(tag, cls, text = '') {
  return {
    text, children: [], removed: false,
    set textContent(value) { this.text = value; this.children = []; },
    appendChild(child) { this.children.push(child); },
    remove() { this.removed = true; },
    setAttribute() {},
  };
}
async function check(text, wanted, caret = text.length, replacement = null) {
  const listeners = {};
  const task = {
    value: text, selectionStart: caret,
    addEventListener(name, fn) { listeners[name] = fn; },
    dispatchEvent(e) { listeners[e.type]?.(e); },
    setSelectionRange(start) { this.selectionStart = start; },
    focus() {}, setAttribute() {}, getAttribute() {}, removeAttribute() {},
  };
  const root = el('div');
  attachDirectiveCompletion(task, root, () => composerCommands.start);
  listeners.input();
  await Promise.resolve();
  const rows = root.children.filter(box => !box.removed).flatMap(box => box.children);
  assert.deepEqual(rows.map(row => row.text), wanted, text);
  if (replacement !== null) {
    rows[0].onmousedown({preventDefault() {}});
    assert.equal(task.value, replacement);
  }
}
(async () => {
  await check('/parallel o/alpha, ', ['o/alpha', 'o/beta', 'o/kimi-k2']);
  await check('/parallel o/alpha,\n o/b', ['o/beta']);
  await check('/parallel o/beta -- o/', []);
  await check('/parallel o/beta --', []);
  await check('/parallel -- ', []);
  await check('/parallel 2 ', []);
  await check('/parallel 2 -- task /parallel o/beta', ['o/beta']);
  const text = '/parallel 2 -- task /parallel o/alpha, o/beTAIL -- task';
  await check(text, ['o/beta'], text.indexOf('TAIL'), text.replace('o/beTAIL', 'o/beta'));
  const mixed = '/parallel low:o/alpha, max:o/beTAIL -- task';
  await check(mixed, ['o/beta'], mixed.indexOf('TAIL'), mixed.replace('o/beTAIL', 'o/beta'));
  await check('/parallel low:o/a, o/vendor:b', []);
  const spaced = '/parallel o/beta -- task';
  await check(spaced, ['o/beta'], spaced.indexOf(' --') + 1, spaced);
  await check('  /PARALLEL o/b', ['o/beta']);
  await check('/parallel fix the parser', [], '/parallel '.length);
  await check('/parallel fix the login, o/', []);
  const counts = ['/parallel 2|,o/alpha -- fix', '/parallel o/a,2|,o/b -- fix'];
  counts.push('/parallel o/alpha,2| -- fix');
  for (const text of counts) await check(text.replace('|', ''), [], text.indexOf('|'));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        [node, "-"], input=completions + scenario, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_stop_completion_asks_again_for_the_running_ids() -> None:
    """The running ids were asked for once per fragment.

    A command started after an empty answer was never offered, and an ended one stayed on offer.
    The roles and model ids are asked for again only when the picked preset changes.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the web composer")
    completions = client_assets.script("completions")
    scenario = r"""
const assert = require('node:assert/strict');
let roster = [], asked = [];
const getJSON = async (url) => { asked.push(url); return {values: [...roster]}; };
const composing = () => false;
function el(tag, cls, text = '') {
  return {
    text, children: [], removed: false,
    set textContent(value) { this.text = value; this.children = []; },
    appendChild(child) { this.children.push(child); },
    remove() { this.removed = true; },
    setAttribute() {},
  };
}
const listeners = {};
const task = {
  value: '', selectionStart: 0,
  addEventListener(name, fn) { listeners[name] = fn; },
  dispatchEvent(e) { listeners[e.type]?.(e); },
  setSelectionRange(start) { this.selectionStart = start; },
  focus() {}, setAttribute() {}, getAttribute() {}, removeAttribute() {},
};
const root = el('div');
const rows = [['/stop', 'stop', 'running'], ['/parallel', 'fan out', 'models']];
let picked = '';
const keys = attachDirectiveCompletion(task, root, () => rows, () => 'root', () => picked);
const offered = () =>
  root.children.filter(box => !box.removed).flatMap(box => box.children).map(row => row.text);
const settled = () => new Promise(resolve => setTimeout(resolve, 150));
const type = async (text) => {
  task.value = text; task.selectionStart = text.length;
  listeners.input();
  await settled();
};
(async () => {
  await type('/stop ');
  assert.deepEqual(offered(), []);
  roster = ['bg1'];
  await type('/stop b');
  assert.deepEqual(offered(), ['bg1']);
  roster = ['bg2'];
  listeners.click();
  await settled();
  assert.deepEqual(offered(), ['bg2']);
  assert.equal(keys.onKeyDown({key: 'Tab', preventDefault() {}}), true);
  assert.equal(task.value, '/stop bg2');
  assert.ok(asked.every(url => url === '/api/directive/completion/running?session=root'), asked);
  asked = []; roster = ['reviewer', 'small', 'o/alpha', 'o/smart'];
  await type('/parallel ');
  await type('/parallel o');
  await type('/parallel o/');
  assert.deepEqual(offered(), ['o/alpha', 'o/smart']);
  await type('/parallel o/alpha, low:sm');
  assert.deepEqual(offered(), ['small', 'o/smart']);
  assert.equal(keys.onKeyDown({key: 'Tab', preventDefault() {}}), true);
  assert.equal(task.value, '/parallel o/alpha, low:small');
  assert.deepEqual(asked, ['/api/directive/completion/models?session=root']);
  asked = []; roster = ['tester']; picked = 'a team';
  await type('/parallel te');
  assert.deepEqual(offered(), ['tester']);
  assert.deepEqual(asked, ['/api/directive/completion/models?session=root&preset=a+team']);
  asked = []; roster = []; picked = '';
  await type('/parallel t');
  assert.deepEqual(offered(), []);
  assert.deepEqual(asked, ['/api/directive/completion/models?session=root']);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        [node, "-"], input=completions + scenario, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reviewer_controls_post_form_fields_and_position() -> None:
    """The roster controls send five fields on add and a zero-based position on removal."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the web config editor")
    source = client_assets.script("dialogs", "layout", "config")
    setup = r"""
const assert = require('node:assert/strict');
function el(tag, cls, text = '') {
  return {
    tag, cls, text, children: [], style: {}, value: '', checked: false, isConnected: true,
    listeners: {},
    replaceChildren(...children) { this.children = []; this.append(...children); },
    set textContent(value) { this.text = value; this.children = []; },
    set innerHTML(value) { this.children = []; },
    appendChild(child) { this.children.push(child); child.parent = this; return child; },
    append(...children) { children.forEach(child => this.appendChild(child)); },
    insertBefore(child, before) {
      this.children.splice(this.children.indexOf(before), 0, child); child.parent = this;
    },
    setAttribute(key, value) { this[key] = value; },
    getAttribute(key) { return this[key]; },
    removeAttribute(key) { delete this[key]; },
    remove() {
      this.isConnected = false; this.parent.children = this.parent.children.filter(c => c !== this);
    },
    focus() { document.activeElement = this; },
    addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); },
    showModal() { this.open = true; this.opener = document.activeElement; },
    close() {
      if (!this.open) return;
      this.open = false; this.opener?.focus();
      (this.listeners.close || []).forEach(fn => fn());
    },
  };
}
const document = {
  body: el('body'), activeElement: null, createTextNode: text => el('text', null, text),
  // openDialog's one question: is a dialog open?
  querySelector(selector) {
    assert.equal(selector, 'dialog[open]');
    return nodes().find(n => n.tag === 'dialog' && n.open) || null;
  },
  getElementById: () => el('div'),  // the messages, which ride in an open dialog
  documentElement: {clientWidth: 0, classList: {toggle() {}}},
};
const window = {scrollX: 0, scrollY: 0, scrollTo() {}}, innerWidth = 0;
const ResizeObserver = class { observe() {} };
const view = el('div'); document.body.appendChild(view);
const boot = () => {}, setCrumb = () => {}, esc = String, toast = () => {};
const withCode = text => el('text', null, text);
const actionable = (node, action) => { node.onclick = action; };
let routeGen = 0;
const setting = {
  type: 'list', source: 'repo', source_label: 'repo', input: '[]', display: 'tests, tests',
  value: [{focus: 'tests'}, {focus: 'tests'}],
};
const getJSON = async path => path === '/api/config/entry_tables' ? {tables: []}
  : path === '/api/config/presets' ? {names: ['none']}
  : path === '/api/config/reviewer_choices'
  ? {effort: ['off', 'low', 'medium', 'high', 'xhigh', 'max']}
  : path === '/api/config' ? {'review.reviewers': setting} : {values: []};
const posts = [];
const postJSON = async (path, body) => { posts.push({path, body}); return {ok: true}; };
function nodes(root = document.body) {
  return [root, ...root.children.flatMap(child => nodes(child))];
}
function button(text) { return nodes().find(n => n.tag === 'button' && n.text === text); }
function field(id) { return nodes().find(n => n.id === id); }
"""
    scenario = r"""
(async () => {
  await renderConfig();
  assert.ok(button('Add reviewer…'), 'the config bar offers Add reviewer');
  await button('Add reviewer…').onclick();
  field('reviewer-focus').value = 'security';
  field('reviewer-model').value = 'p/m';
  assert.deepEqual(field('reviewer-effort').children.map(n => n.value),
    ['', 'off', 'low', 'medium', 'high', 'xhigh', 'max']);
  field('reviewer-effort').value = 'off';
  assert.equal(field('reviewer-temperature'), undefined);
  field('reviewer-repo').checked = true;
  await button('Add').onclick();
  assert.deepEqual(posts.shift(), {path: '/api/config/reviewer', body: {
    focus: 'security', model: 'p/m', effort: 'off', repo: true,
  }});
  editConfig('review.reviewers', setting);
  const removes = nodes().filter(n => n.tag === 'button' && n.text === 'Remove…');
  assert.equal(removes.length, 2);
  assert.ok(nodes().some(n => n.text === '1: tests'));
  assert.ok(nodes().some(n => n.text === '2: tests'));
  const editor = document.querySelector('dialog[open]');
  removes[1].onclick();
  const open = nodes().filter(n => n.tag === 'dialog' && n.open);
  assert.deepEqual(open, [editor]);
  assert.equal(editor.role, 'alertdialog');
  button('Cancel').onclick();
  assert.equal(posts.length, 0, 'cancel does not write');
  removes[1].onclick();
  await button('Remove').onclick();
  assert.deepEqual(posts.shift(), {
    path: '/api/config/reviewer/remove', body: {
      index: 1, preset: '', repo: true,
      expected: {roster: [{focus: 'tests'}, {focus: 'tests'}], source: 'repo'},
    },
  });
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        [node, "-"], input=setup + source + scenario, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_config_editor_keeps_a_list_as_toml_on_an_untouched_save() -> None:
    """The edit field holds the server's round-trippable TOML value.

    Joining a list with commas turned an untouched Save into a rejected string.
    """
    config = resources.files("agent6.ui.web").joinpath("client_config.js")
    text = config.read_text(encoding="utf-8")
    assert "const cur = s.input;" in text
    assert "s.value.join(',')" not in text


def test_the_config_editor_sends_a_string_leaf_as_a_toml_string() -> None:
    """A str leaf is posted quoted, so a value that parses as another TOML type stays a string."""
    config = resources.files("agent6.ui.web").joinpath("client_config.js")
    assert "s.type === 'str' ? JSON.stringify(field.value) : field.value" in config.read_text(
        encoding="utf-8"
    )


def test_the_empty_machines_card_says_what_the_tui_says() -> None:
    """The web card says "no machines yet" and how to make one, as the TUI's machines list does."""
    assert "'no machines yet (" in page.CLIENT_JS and "no machine instances" not in page.CLIENT_JS


def test_the_hub_shows_its_maintenance_actions_in_one_toolbar() -> None:
    """The danger actions sit in one toolbar above the list; no fold hides them."""
    assert (
        "el('div', 'toolbar')" in page.CLIENT_JS and "el('details', 'more')" not in page.CLIENT_JS
    )
    for label in (
        "Prune merged sessions…",
        "Prune merged sessions, squash-merged too…",
        "Clear saved asks…",
    ):
        assert f"action('{label}'" in page.CLIENT_JS
    assert "also squash-merged branches" not in page.CLIENT_JS


def test_the_phone_widget_menu_can_show_the_run_review() -> None:
    """The review card has a menu entry, so a review that lands on a phone is visible."""
    client = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    assert "['review', 'Session review']" in client
    assert "setW('review')" in client


def test_every_global_key_is_listed_and_handled_from_one_table() -> None:
    """The handler and the `?` list read one KEYS table."""
    client = page.CLIENT_JS
    keys = client[
        client.index("const KEYS = [") : client.index(
            "document.addEventListener('keydown', (e) => {\n  for (const k of KEYS)"
        )
    ]
    for label in ("Ctrl+K", "'?'", "Ctrl+R", "sendNowKey", "Shift+Enter"):
        assert label in keys
    # Firefox opens a private window on Ctrl+Shift+P; `>` in Ctrl+K's box opens the palette.
    assert "Shift-P" not in client
    assert keys.count("run: () =>") == 3  # the global bindings; the rest are listed only
    assert "for (const k of KEYS) if (k.run && k.match(e))" in client
    assert "function openKeys()" in client and "el('table', 'keys')" in client


def test_the_session_pages_merge_confirms_as_a_row_does() -> None:
    """The session page merged on one click while a Sessions row asked first."""
    run = resources.files("agent6.ui.web").joinpath("client_run.js").read_text(encoding="utf-8")
    handler = run[run.index("mergeBtn.onclick") : run.index("cards._merge_btn = mergeBtn")]
    assert "const titles = await confirmMerge(r);" in handler
    assert "if (titles) await postMerge(r, titles);" in handler


def test_a_stop_is_announced_once_by_the_run_stream() -> None:
    """Both the stop response and the status transition raised a toast."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the web client")
    setup = """
const navigator = {}, phoneLayout = {addEventListener() {}};
const confirmDialog = async () => true;
const postJSON = async () => ({message: 'one stopped', how: 'stopped'});
"""
    scenario = """
const assert = require('node:assert/strict');
const messages = [], classes = new Set();
toast = text => { messages.push(text); return {classList: classes}; };
(async () => {
  await stopRun('/api/session/one');
  const row = {session_id: 'one', status: 'stopped', status_label: 'stopped · unmerged'};
  announceSessions({one: 'running'}, [row], false);
  assert.deepEqual(messages, ['one stopped · unmerged']);
  assert.ok(classes.has('run-stop'));
})();
"""
    result = subprocess.run(
        [node, "-"],
        input=setup + client_assets.script("notifications", "run") + scenario,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
