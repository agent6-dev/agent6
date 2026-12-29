"""Exercise Files request lifetimes through the client script without a browser."""

from __future__ import annotations

import shutil
import subprocess
from importlib import resources

import pytest

from agent6.ui.web import page
from tests.web import client_assets

_DOM = r"""
const assert = require('node:assert/strict');
let diffWidth = 1000;
class Element {
  constructor(tag, cls = '', text = '') {
    this.tag = tag; this.cls = new Set((cls || '').split(' ')); this.text = text;
    this.children = []; this.dataset = {}; this.value = ''; this.parent = null;
    this.style = {setProperty(k, v) { this[k] = v; }, removeProperty(k) { delete this[k]; }};
    this.classList = {
      add: c => this.cls.add(c), remove: c => this.cls.delete(c),
      contains: c => this.cls.has(c),
      toggle: (c, yes) => yes ? this.cls.add(c) : this.cls.delete(c),
    };
  }
  set innerHTML(_) {
    this.children.forEach(c => c.parent = null); this.children = []; this.text = '';
  }
  replaceChildren(...children) { this.innerHTML = ''; this.append(...children); }
  get firstChild() { return this.children[0] || null; }
  get parentElement() { return this.parent; }
  get textContent() { return this.text + this.children.map(c => c.textContent).join(''); }
  set textContent(t) { this.innerHTML = ''; this.text = t; }
  get isConnected() { return this === view || !!this.parent?.isConnected; }
  appendChild(c) { this.children.push(c); c.parent = this; return c; }
  append(...cs) {
    for (const c of cs) this.appendChild(typeof c === 'string' ? el('text', '', c) : c);
  }
  prepend(...cs) { this.children.unshift(...cs); for (const c of cs) c.parent = this; }
  insertBefore(c, before) {
    this.children.splice(this.children.indexOf(before), 0, c); c.parent = this;
  }
  after(c) {
    const kids = this.parent.children;
    kids.splice(kids.indexOf(this) + 1, 0, c); c.parent = this.parent;
  }
  remove() {
    if (!this.parent) return; // a detached element, as the DOM's remove() allows
    this.parent.children = this.parent.children.filter(c => c !== this); this.parent = null;
  }
  setAttribute(k, v) { this[k] = v; }
  getAttribute(k) { return Object.hasOwn(this, k) ? this[k] : null; }
  hasAttribute(k) { return Object.hasOwn(this, k); }
  contains(n) { for (; n; n = n.parent) if (n === this) return true; return false; }
  removeAttribute(k) { delete this[k]; }
  addEventListener(name, fn) { this['on' + name] = fn; }
  removeEventListener(name) { this['on' + name] = null; }
  getBoundingClientRect() {
    return {width: this.cls.has('git-diff') ? diffWidth : this.cls.has('files-body') ? 1000 : 360};
  }
  click() { return this.onclick({button: 0, shiftKey: false, preventDefault() {}}); }
  closest(selector) {
    for (let n = this; n; n = n.parent) if (n.cls.has(selector.slice(1))) return n;
    return null;
  }
  scrollIntoView() { this.scrolled = true; }
  checkVisibility() { return false; }
  querySelectorAll(selector) {
    const matches = n => selector.startsWith('.')
      ? selector.slice(1).split('.').every(c => n.cls.has(c))
      : selector === '[data-line]' ? n.dataset.line : n.tag === selector;
    return this.children.flatMap(c => [
      ...(matches(c) ? [c] : []), ...c.querySelectorAll(selector)
    ]);
  }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
}
const el = (tag, cls, text = '') => new Element(tag, cls, text);
const document = {
  documentElement: el('html'),
  createTextNode: text => el('text', '', text),
  createElementNS: (_, tag) => el(tag),
  querySelectorAll: s => view.querySelectorAll(s),
  querySelector: s => view.querySelector(s),
  addEventListener() {}, removeEventListener() {},
};
const location = {hash: '#/'};
const history = {
  pushState: (_, title, hash) => location.hash = hash,
  replaceState: (_, title, hash) => location.hash = hash,
};
const window = {isSecureContext: true, addEventListener() {}, removeEventListener() {},
  matchMedia: () => ({matches:false, addEventListener() {}, removeEventListener() {}})};
const getComputedStyle = () => ({fontSize: '16px'});
const phoneLayout = window.matchMedia(); // the page's narrow-screen query, a wide screen here
const MutationObserver = class { observe() {} disconnect() {} };
const ResizeObserver = class { observe() {} };
let activeTab = '';
const setTab = tab => activeTab = tab;
const closeLive = () => {};
let live = null;
const HUB_POLL_MS = 4000, setInterval = () => 0; // a page's poll would keep the script alive
const saved = new Map();
const recall = (key, fallback) => saved.get(key) ?? fallback;
const remember = (key, value) => saved.set(key, value);
const toast = message => { throw new Error(message); };
const view = el('main');
const setCrumb = () => {};
const crumb = el('h1');
const esc = x => x;
// The page's actionable hands its callback the click, here one without Shift.
const actionable = (node, fn) => node.onclick = (e = {}) => fn(e);
const tick = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
let postJSON = async () => ({key:'key', url:'/preview/key/README.md',
  rev:'old', kind:'markdown', images:[]});
let chooseRevision;
const picker = (_, value, choose) => {
  chooseRevision = choose;
  const root = el('div'); root.appendChild(el('input'));
  return {root, set() {}};
};
const pending = [];
let getJSON = async url => {
  if (url === '/api/git/refs') return {head: {sha: 'tip'}, refs: [], remotes: []};
  if (url.startsWith('/api/git/tree')) return {rev: url.includes('new') ? 'new' : 'old',
    files: [{path: 'a.txt', kind: 'file', size: 5}], truncated: false};
  return new Promise((resolve, reject) => pending.push({url, resolve, reject}));
};
"""
# The fixture supplies the shell DOM; its count formatter is the page's own.
_DOM += page.client_script("client_shell.js").split("const view =", 1)[0]


def _run(scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise the Files client")
    script = (
        _DOM
        + client_assets.script(
            "controls",
            "router",
            "layout",
            "source",
            "review",
            "git_diff",
            "git",
            "files_search",
            "files",
        )
        + "\ngitPicker = picker; routeGen = 1;\nlet finished = false;\n(async () => {\n"
        + scenario
        + "\nfinished = true;\n"
        + "})().finally(closeFilePreview)\n"
        + "  .catch(e => { console.error(e); process.exitCode = 1; });\n"
        + "process.on('beforeExit', () => { if (!finished && !process.exitCode) {"
        + " console.error('the scenario did not finish'); process.exitCode = 1; } });"
    )
    try:
        result = subprocess.run(
            [node, "-"], input=script, check=False, capture_output=True, text=True, timeout=5
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"") + (exc.stderr or b"")
        pytest.fail(
            f"Files client timed out after {exc.timeout} s:\n{output.decode(errors='replace')}"
        )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failed", [False, True])
def test_revision_change_discards_pending_content_and_errors(failed: bool) -> None:
    """A late response cannot paint over the file a revision change opened again."""
    reply = (
        "reject(new Error('stale error'))"
        if failed
        else "resolve({text: 'stale content', lines: 1, spans: []})"
    )
    _run(
        """
await renderFiles(1);
const opening = view.querySelector('.gf').click();
await tick();
chooseRevision({rev: 'new', label: 'new'});
await tick();
assert.equal(pending.length, 2, 'the listed file did not open again');
assert.ok(pending[1].url.includes('rev=new'));
pending[0]."""
        + reply
        + """;
await opening;
assert.ok(!view.querySelector('.files-view').textContent.includes('stale'), 'old response painted');
pending[1].resolve({text: 'new content', lines: 1, spans: []});
await tick();
assert.ok(view.querySelector('.files-view').textContent.includes('new content'));
assert.equal(location.hash, '#/files/new/a.txt');
"""
    )


def test_a_revision_change_closes_a_file_the_new_listing_lacks() -> None:
    """The open file stays open only where the new revision lists it."""
    _run("""
const listing = getJSON;
getJSON = async url => url.startsWith('/api/git/tree?rev=new')
  ? {rev: 'new', files: [{path: 'b.txt', kind: 'file', size: 5}], truncated: false}
  : listing(url);
await renderFiles(1);
const opening = view.querySelector('.gf').click();
await tick();
pending[0].resolve({text: 'a', lines: 1, spans: []});
await opening;
assert.ok(view.querySelector('.files-body').classList.contains('viewing'));
chooseRevision({rev: 'new', label: 'new'});
await tick();
assert.ok(!view.querySelector('.files-body').classList.contains('viewing'), 'a file stayed open');
assert.equal(pending.length, 1);
assert.equal(location.hash, '#/files/new');
""")


def test_file_links_decode_the_path_and_publish_selection() -> None:
    """The hash opens an encoded file path and a click publishes the revision picked."""
    _run("""
location.hash = '#/files/HEAD/dir/a%20%23%25.txt';
const opening = route();
await tick();
assert.equal(activeTab, 'files');
assert.equal(pending.length, 1, 'deep link did not open its file');
assert.ok(pending[0].url.includes('path=dir%2Fa%20%23%25.txt'));
pending[0].resolve({text: 'linked content', lines: 1, spans: []});
await opening;
assert.ok(view.querySelector('.files-view').textContent.includes('linked content'));
const next = view.querySelector('.gf').click();
await tick();
assert.equal(location.hash, '#/files/HEAD/a.txt');
pending[1].reject(new Error('no file'));
await next;
assert.ok(view.querySelector('.files-view').textContent.includes('no file'));
""")


def test_a_link_to_the_revision_picked_keeps_the_pickers_label() -> None:
    """A link naming the picked branch put its full ref name in the picker, in place of its name."""
    _run("""
let shown = null;
gitPicker = (name, value, choose) => { shown = value; return picker(name, value, choose); };
await renderFiles(1);
chooseRevision({rev: 'refs/heads/topic', label: 'topic'});
await tick();
view.innerHTML = ''; // another page in between, so the files page builds anew
const opening = renderFiles(1, 'refs/heads/topic', 'a.txt');
await tick();
pending[pending.length - 1].resolve({text: 'a', lines: 1, spans: []});
await opening;
assert.equal(shown.label, 'topic');
assert.equal(location.hash, '#/files/refs%2Fheads%2Ftopic/a.txt');
""")


def test_git_links_open_commit_compare_and_unknown_revision_errors() -> None:
    """The router opens and publishes commit and compare selections without replacing the graph."""
    _run("""
const sha = 'a'.repeat(40), base = 'b'.repeat(40);
const commit = {sha, short: sha.slice(0,7), subject: 'linked commit', parents: [], refs: [],
  author: {name:'t', email:'t@t', date:'2026-01-01'},
  committer: {name:'t', email:'t@t', date:'2026-01-01'}, files: [], base};
getJSON = async url => {
  if (url === '/api/git/refs') return {head: {sha}, refs: [], remotes: []};
  if (url === '/api/git/worktree') return {files: []};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits: [commit], tips:[sha], has_more:false};
  if (url === '/api/git/commit/' + sha) return commit;
  if (url.startsWith('/api/git/compare')) return {
    base:{sha:base,short:'bbbbbbb',subject:'base'},
    head:{sha,short:'aaaaaaa',subject:'head'}, files:[]};
  throw new Error('unknown revision');
};
location.hash = '#/git/commit/' + sha;
await route(); await tick();
assert.ok(view.querySelector('.git-side').textContent.includes('linked commit'),
  'commit link ignored');
assert.ok(view.querySelector('.gc-row').scrolled);
location.hash = '#/git/compare/' + base + '..' + sha;
await route(); await tick();
assert.ok(view.querySelector('.gcmp-result').textContent.includes('bbbbbbb'),
  'compare link ignored');
location.hash = '#/git';
await route(); await tick();
assert.equal(view.querySelector('.gcmp-result'), null, 'a bare #/git restored the comparison');
const graph = view.querySelector('.git-graph');
await view.querySelector('.gc-row').click();
assert.equal(location.hash, '#/git/commit/' + sha);
assert.equal(view.querySelector('.git-graph'), graph, 'selection replaced the graph');
location.hash = '#/git/commit/missing';
await route(); await tick();
assert.ok(view.querySelector('.git-side').textContent.includes('unknown revision'));
""")


def test_commit_route_selects_its_historical_file_and_back_restores_the_list() -> None:
    """A commit path query opens that file rather than stopping at the commit header."""
    _run("""
const sha = 'a'.repeat(40), base = 'b'.repeat(40);
const file = {path:'dir/a #.txt', status:'A', additions:1, deletions:0};
const commit = {sha, short:sha.slice(0,7), subject:'root', parents:[], refs:[], base,
  author:{name:'writer',email:'w@w',date:'2026'}, committer:{name:'writer',date:'2026'},
  files:[file]};
getJSON = async url => {
  if (url === '/api/git/refs') return {head:{sha},refs:[],remotes:[]};
  if (url === '/api/git/worktree') return {files:[]};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits:[],tips:[],has_more:false};
  if (url === '/api/git/commit/' + sha) return commit;
  if (url.startsWith('/api/git/diff')) return {base,head:sha,patch:'@@ -0,0 +1 @@\\n+text\\n'};
  if (url.startsWith('/api/git/findings')) return {findings:[],read_failures:[]};
  throw new Error(url);
};
location.hash = '#/git/commit/' + sha + '?path=dir%2Fa+%23.txt&line=1';
await route(); await tick();
assert.ok(view.querySelector('.git-body').classList.contains('diffing'));
assert.ok(view.querySelector('.git-diff').textContent.includes('text'));
assert.ok(location.hash.includes('path=dir%2Fa+%23.txt'));
view.querySelector('.git-diff-head').children[0].onclick();
assert.ok(!view.querySelector('.git-body').classList.contains('diffing'));
assert.equal(location.hash, '#/git/commit/' + sha);
assert.ok(view.querySelector('.gfiles').textContent.includes(file.path));
""")


_CUT_VIEWS = """
const end = sha => ({sha, short:sha, subject:sha}), who = {name:'t', email:'t@t', date:'2026'};
const files = ['a.txt', 'b.txt'].map(path => ({path, old_path:'', status:'M', additions:1,
  deletions:1, unstaged:true}));
const list = {files, total:3, truncated:true}, asked = [];
let patch = '@@ -0,0 +1 @@\\n+text\\n';
getJSON = async url => {
  if (url === '/api/git/refs') return {head:{sha:'v2'}, refs:[], remotes:[]};
  if (url === '/api/git/worktree') return {base:'v2', staged:0, ...list};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits:[], tips:[], has_more:false};
  if (url === '/api/git/commit/v2') return {sha:'v2', short:'v2', subject:'two', parents:[],
    refs:[], author:who, committer:who, base:'v1', ...list};
  if (url.startsWith('/api/git/compare')) return {base:end('v1'),
    head:end(new URLSearchParams(url.split('?')[1]).get('head')), ...list};
  if (url.startsWith('/api/git/findings')) return {findings:[], read_failures:[]};
  if (!url.startsWith('/api/git/diff')) throw new Error(url);
  asked.push(url);
  return {base:'v1', head:'v2', patch};
};
const views = {'#/git/commit/v2':'This commit', '#/git/compare/v1..v2':'This comparison',
  '#/git/worktree':'The working tree'};
const open = async hash => { location.hash = hash; await route(); await tick(); };
"""


def test_a_link_to_a_file_past_a_cut_list_opens_its_diff() -> None:
    """The view looked in the cut list alone, and said that it has no diff for the file."""
    _run(
        _CUT_VIEWS
        + """
for (const view_ in views) {
  await open(view_ + '?path=dir%2Fc.txt');
  assert.ok(asked.pop()?.includes('&path=dir%2Fc.txt&'), view_ + ': no diff was read');
  assert.equal(location.hash, view_ + '?path=dir%2Fc.txt');
  const head = view.querySelector('.git-diff-head');
  assert.equal(head.querySelector('.gf-path').textContent, 'dir/c.txt');
  assert.equal(head.querySelector('.gf-st'), null);
  assert.equal(head.querySelector('.gf-counts').textContent, '');
  head.children[0].onclick();
  assert.equal(location.hash, view_);
  const rows = view.querySelectorAll('.gf'), row = rows[2];
  assert.equal(rows.length, 3);
  assert.equal(row.querySelector('.gf-st').textContent, '');
  assert.equal(row.querySelector('.gf-counts').textContent, '');
  assert.equal(row.querySelector('.gf-open')['aria-label'], 'dir/c.txt');
  assert.ok(!row.querySelector('.gf-open').title);
  assert.equal(view.querySelector('.gf-count').textContent, '3 files changed');
  assert.equal(view.querySelector('.gf-note').textContent,
    'the list is cut: the first 2 files are shown');
  assert.equal(files.length, 2, 'the row went into the payload');
}
"""
    )


def test_the_position_counts_the_listed_files_alone() -> None:
    """The file that a link added read `3 / 3`, and a listed one counted against it."""
    _run(
        _CUT_VIEWS
        + """
for (const view_ in views) {
  await open(view_ + '?path=dir%2Fc.txt');
  assert.equal(view.querySelector('.git-diff-pos')?.textContent, undefined, view_);
  view.querySelectorAll('button').find(b => b['aria-label'] === 'Previous file').onclick();
  await tick();
  assert.equal(view.querySelector('.git-diff-pos').textContent, '2 / 2', view_);
  view.querySelectorAll('button').find(b => b['aria-label'] === 'Next file').onclick();
  await tick();
  const head = view.querySelector('.git-diff-head');
  assert.equal(head.querySelector('.gf-path').textContent, 'dir/c.txt', view_);
}
"""
    )


def test_the_patch_tells_which_side_a_file_past_a_cut_list_lacks() -> None:
    """An added file with `old` saved, and a deleted one with `new`, showed `no file` in REV.

    A file that became a link has a patch for each type, and both sides.
    """
    _run(
        _CUT_VIEWS
        + r"""
const added = 'diff --git a/dir/c.txt b/dir/c.txt\nnew file mode 100644\n--- /dev/null\n'
  + '+++ b/dir/c.txt\n@@ -0,0 +1 @@\n+text\n';
const deleted = 'diff --git a/dir/c.txt b/dir/c.txt\ndeleted file mode 100644\n'
  + '--- a/dir/c.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-text\n';
const cases = [
  [added, 'old', 'the file was added, so it has no old side'],
  [deleted, 'new', 'the file was deleted, so it has no new side'],
  [added, 'new', ''], [deleted, 'old', ''],
  [deleted + added, 'old', ''], [deleted + added, 'new', ''],
];
const answer = getJSON;
getJSON = async url => url.startsWith('/api/git/text')
  ? {text:'text\n', spans:[], truncated:false, binary:false} : answer(url);
for (const view_ in views) for (const [text, mode, gone] of cases) {
  patch = text; remember(DIFF_MODE_KEY, mode);
  view.innerHTML = ''; // another page in between, so the Git page builds anew
  asked.length = 0;
  await open(view_ + '?path=dir%2Fc.txt');
  const at = view_ + ' ' + mode + ' ' + gone;
  assert.equal(asked.length, 1, at + ': the diff is read once');
  const head = view.querySelector('.git-diff-head');
  const button = head.querySelectorAll('button').find(b => b.textContent === mode);
  const pressed = head.querySelector('.gview').children.filter(b => b['aria-pressed'] === 'true');
  assert.deepEqual(pressed.map(b => b.textContent), [gone ? 'inline' : mode], at);
  assert.equal(!!button.disabled, !!gone, at);
  if (gone) assert.equal(button.title, gone);
  const notes = view.querySelector('.git-diff-body').querySelectorAll('.gf-note');
  assert.deepEqual(notes.map(n => n.textContent), gone ? [gone + ': showing inline'] : [], at);
  assert.equal(view.querySelector('.git-diff-body').querySelectorAll('.err').length, 0, at);
  assert.equal(recall(DIFF_MODE_KEY), mode, at);
  assert.equal(head.querySelector('.gf-st'), null, at);
  assert.equal(head.querySelector('.gf-counts').textContent, '', at);
}
for (const [word, label] of [['new', 'after'], ['deleted', 'before']]) {
  patch = 'diff --git a/dir/c.png b/dir/c.png\n' + word + ' file mode 100644\n';
  await open('#/git/commit/v2?path=dir%2Fc.png');
  const sides = view.querySelector('.git-img').querySelectorAll('figcaption');
  assert.deepEqual(sides.map(s => s.dataset.label), [label]);
  view.innerHTML = '';
}
"""
    )


def test_a_folder_counts_no_lines_for_the_file_that_a_reviews_link_adds() -> None:
    """The page knows the path alone, and an unknown count would make the folder's sum `NaN`."""
    _run("""
const list = {files:[{path:'dir/a.txt', old_path:'', status:'M', additions:2, deletions:1},
  {path:'dir/b.bin', old_path:'', status:'M', additions:null, deletions:null, binary:true}],
  total:2, truncated:false};
const ctx = diffContext({holder:'This comparison', address:'#/git/compare/a..b', base:'a',
  head:'b', panel:'p'}, list, new URLSearchParams('path=dir/c.txt'));
remember('a6-files-view', 'tree');
const tree = fileList(ctx, list, () => {});
assert.equal(tree.querySelector('.gtree-note').textContent, '3 files · +2 \\u22121');
assert.equal(tree.querySelectorAll('.gf').length, 3);
""")


def test_a_linked_file_that_did_not_change_is_said_to_have_no_diff() -> None:
    """A cut list cannot tell that the file did not change, and its diff alone is an empty pane."""
    _run(
        _CUT_VIEWS
        + """
patch = '';
const said = () => view.querySelector('.git-diff-body').querySelectorAll('.err')
  .map(e => e.textContent);
for (const [view_, holder] of Object.entries(views)) {
  await open(view_ + '?path=dir%2Fc.txt');
  assert.deepEqual(said(), [holder + ' has no diff for dir/c.txt']);
}
list.truncated = false;
await open('#/git/commit/v2?path=dir%2Fc.txt');
assert.equal(view.querySelector('.git-diff-body'), null, 'a whole list has no row for it');
assert.ok(view.querySelector('.git-side').textContent.includes(
  'This commit has no diff for dir/c.txt'));
assert.equal(asked.length, 3);
"""
    )


def test_the_empty_diff_of_a_listed_file_does_not_deny_its_row() -> None:
    """The row says `M` in a view of commits, and no sentence stands beside it.

    Where the head is the working tree, the row is what the list read before: a file restored since
    says that it has no diff, where it opened an empty pane, and its header claims no change. A
    binary file and an image have their own lines.
    """
    _run(
        _CUT_VIEWS
        + """
patch = '';
files.push({...files[0], path:'c.bin', binary:true}, {...files[0], path:'d.png'},
  {...files[0], path:'e.txt', status:'D'});
const holders = {...views, '#/git/compare/v1..WORKTREE':'This comparison'};
for (const [view_, holder] of Object.entries(holders)) for (const {path, status} of files) {
  const at = view_ + ' ' + path;
  await open(view_ + '?path=' + path);
  assert.ok(asked.pop()?.includes('&path=' + path + '&'), at + ': no diff was read');
  assert.equal(asked.length, 0, at + ': the diff is read once');
  const head = view.querySelector('.git-diff-head');
  const said = view.querySelector('.git-diff-body').children.filter(e => e.cls.has('err'));
  const restored = /worktree$/i.test(view_) && path.endsWith('.txt');
  assert.deepEqual(said.map(e => e.textContent),
    restored ? [holder + ' has no diff for ' + path] : [], at);
  if (!restored) { assert.equal(head.querySelector('.gf-st').textContent, status, at); continue; }
  assert.equal(head.querySelector('.gf-st'), null, at);
  assert.equal(head.querySelector('.gf-counts').textContent, '', at);
  assert.ok(head.querySelector('.diff-open-file').href, at + ': Open in Files is no link');
  assert.ok(head.querySelector('.gview').children.every(b => !b.disabled), at);
  head.children[0].onclick();
  const row = view.querySelectorAll('.gf').find(r => r.dataset.path === path);
  assert.equal(row.querySelector('.gf-st').textContent, status, at + ': the row in the list');
  row.querySelector('.gf-open').click();
  await tick();
  assert.ok(asked.pop()?.includes('&path=' + path + '&'), at + ': its row read no diff');
}
"""
    )


def test_a_comparison_that_ended_opens_again_without_its_links_file() -> None:
    """Compare opened the diff of the file that the page's link had named."""
    _run("""
const end = sha => ({sha, short:sha, subject:sha});
const file = {path:'b.txt', old_path:'', status:'M', additions:1, deletions:0};
getJSON = async url => {
  if (url === '/api/git/refs') return {head:{sha:'v2'}, refs:[], remotes:[]};
  if (url === '/api/git/worktree') return {files:[]};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits:[], tips:[], has_more:false};
  if (url.startsWith('/api/git/compare')) return {base:end('v1'), head:end('v2'), files:[file],
    total:1, truncated:false};
  if (url.startsWith('/api/git/diff')) return {base:'v1', head:'v2', patch:''};
  if (url.startsWith('/api/git/findings')) return {findings:[], read_failures:[]};
  throw new Error(url);
};
const press = async name => {
  await view.querySelectorAll('button').find(b => b.textContent.trim() === name).click();
  await tick();
};
const diffing = () => view.querySelector('.git-body').classList.contains('diffing');
location.hash = '#/git/compare/v1..v2?path=b.txt&line=4';
await route(); await tick();
assert.ok(diffing(), 'the link did not open its file');
await press('Files');
await press('Close Compare');
assert.equal(location.hash, '#/git');
await press('Compare');
assert.equal(location.hash, '#/git/compare/v1..v2');
assert.ok(!diffing(), 'Compare opened the file of the old link');
assert.ok(view.querySelector('.gfiles').textContent.includes('b.txt'));
""")


def test_the_working_tree_panel_counts_the_staged_files_a_cut_list_leaves_out() -> None:
    """The panel said `Nothing staged` and refused a commit that git would make."""
    _run("""
const file = {path:'a.txt', old_path:'', status:'M', additions:1, deletions:0,
  staged:false, unstaged:true, untracked:false};
const wt = {base:'tip', files:[file], staged:1, total:2, truncated:true};
getJSON = async url => {
  if (url === '/api/git/refs') return {head:{sha:'tip'}, refs:[], remotes:[]};
  if (url === '/api/git/worktree') return wt;
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits:[], tips:[], has_more:false};
  throw new Error(url);
};
async function panel() {
  location.hash = '#/git/worktree';
  await route(); await tick();
  const box = view.querySelector('.git-commit');
  return [box.querySelector('textarea'), box.querySelector('button')];
}
let [message, commit] = await panel();
assert.equal(message.placeholder, 'commit message for 1 file staged…');
assert.equal(commit.title, '');
assert.equal(commit.disabled, true, 'no message yet');
message.value = 'Add b'; message.oninput();
assert.equal(commit.disabled, false, 'the button waits for more than a message');
wt.staged = 0;
[message, commit] = await panel();
assert.equal(message.placeholder, 'commit message…');
assert.equal(commit.title, 'Nothing staged');
message.value = 'Add b'; message.oninput();
assert.equal(commit.disabled, true);
""")


def test_blame_toggles_a_column_on_existing_numbered_lines() -> None:
    """Blame attaches by data-line without rebuilding highlights and links to its commit."""
    _run(
        r"""
await renderFiles(1);
const opening = view.querySelector('.gf').click();
await tick();
pending[0].resolve({text: 'one\ntwo\n', lines: 2, spans: [[[0,3,'keyword']],[]]});
await opening;
const source = view.querySelector('.src');
const first = source.querySelector('.sl');
const toggle = view.querySelector('.files-blame');
assert.ok(toggle, 'blame toggle missing');
const loading = toggle.onclick();
await tick();
assert.ok(pending[1].url.startsWith('/api/git/blame?rev=old&path=a.txt'));
pending[1].resolve({lines:[
  {line:1,sha:'a'.repeat(40),author:'writer',date:'2026-01-02T00:00:00+00:00',filename:'a.txt',original_line:1},
  {line:2,sha:'',author:'not committed',date:''}
]});
await loading;
assert.equal(source.querySelector('.sl'), first);
assert.equal(source.querySelectorAll('.hl-keyword').length, 1);
assert.equal(source.querySelectorAll('.blame-cell').length, 2);
assert.ok(first.firstChild.classList.contains('blame-cell'), 'blame does not lead the line');
assert.equal(first.querySelectorAll('.blame-label').length, 1);
assert.ok(first.textContent.includes('aaaaaaa'));
assert.ok(first.textContent.includes('writer'));
assert.ok(first.textContent.includes('2026-01-02'));
assert.equal(first.querySelector('.blame-commit').href,
  '#/git/commit/' + 'a'.repeat(40) + '?path=a.txt&line=1');
assert.ok(source.querySelectorAll('.blame-cell')[1].textContent.includes('not committed'));
await toggle.onclick();
assert.equal(source.querySelectorAll('.blame-cell').length, 0);
assert.equal(source.querySelector('.sl'), first);
const late = toggle.onclick(); await tick();
await toggle.onclick();
pending[2].reject(new Error('stale blame error'));
await late;
assert.ok(!view.textContent.includes('stale blame error'));
"""
    )


def test_file_sizes_attach_the_unit_at_each_scale() -> None:
    """File sizes keep their precision when the unit changes."""
    _run("""
assert.deepEqual([1023, 1024, 1536, 1048576].map(fmtBytes),
  ['1023B', '1.0KiB', '1.5KiB', '1.0MiB']);
""")


def test_files_tree_controls_resize_collapse_and_restore() -> None:
    """The Files controls change and retain width and visibility through a render."""
    _run("""
await renderFiles(1);
let tree = view.querySelector('.files-tree');
let handle = view.querySelector('.resize-handle');
let toggle = view.querySelector('.files-tree-toggle');
assert.ok(handle, 'file tree has no divider');
assert.ok(toggle, 'file tree has no collapse control');
handle.onkeydown({key: 'ArrowRight', preventDefault() {}});
assert.equal(tree.style['--files-tree-w'], '380px');
assert.equal(saved.get('a6-files-tree-w'), '380px');
toggle.onclick();
assert.ok(view.querySelector('.files-body').classList.contains('tree-closed'));
assert.equal(toggle['aria-expanded'], 'false');
await renderFiles(1);
tree = view.querySelector('.files-tree');
toggle = view.querySelector('.files-tree-toggle');
assert.equal(tree.style['--files-tree-w'], '380px');
assert.ok(view.querySelector('.files-body').classList.contains('tree-closed'));
toggle.onclick();
assert.ok(!view.querySelector('.files-body').classList.contains('tree-closed'));
assert.equal(toggle['aria-expanded'], 'true');
""")


def test_a_cut_tree_gives_its_total_and_a_saved_file_updates_it() -> None:
    """The head read `2+ files`, and the note said that there are more files than are shown."""
    _run("""
let total = 25000, failing = false, afterSave;
const files = ['page.html', 'z.txt'].map(path => ({path, kind:'file', size:5}));
getJSON = async url => {
  if (url === '/api/git/refs') return {head:{sha:'tip'}, refs:[], remotes:[]};
  if (url.startsWith('/api/git/text')) return {text:'<p>', lines:1, spans:[], truncated:false};
  if (failing) throw new Error('busy');
  return {rev:'WORKTREE', files, total, truncated:true};
};
openFilePreview = async (host, rev, path, ignored, options) => { afterSave = options.afterSave; };
await renderFiles(1, 'WORKTREE', 'page.html', new URLSearchParams('view=preview'));
const tree = view.querySelector('.files-tree');
const head = () => tree.querySelector('.files-counts')?.textContent;
const note = () => tree.querySelector('.gf-note')?.textContent;
assert.equal(head(), '25000 files');
assert.equal(note(), 'the list is cut: the first 2 files are shown');
total++;
await afterSave();
assert.equal(head(), '25001 files');
const filter = view.querySelectorAll('input').find(i => i['aria-label'] === 'filter files');
filter.value = 'z'; filter.oninput();
assert.equal(head(), '1 of 2+ files');
assert.equal(note(), 'the list is cut: the first 2 files are shown');
failing = true;
await view.querySelector('.files-refresh').onclick();
filter.oninput();
assert.equal(head(), undefined);
assert.equal(note(), undefined, 'a listing that failed reads as a cut one');
""")


def test_ignored_toggle_is_worktree_only_and_remembers_the_listing_and_read_option() -> None:
    """Ignored rows need a remembered opt-in; the same choice reaches file reads and badges."""
    _run(r"""
const requests = [];
getJSON = async url => {
  requests.push(url);
  if (url === '/api/git/refs') return {head:{sha:'tip'},refs:[],remotes:[]};
  if (url.startsWith('/api/git/tree')) {
    const ignored = url.includes('ignored=1'), worktree = url.includes('rev=WORKTREE');
    return {rev:worktree ? 'WORKTREE' : 'tip',ignored,
      files:ignored ? [{path:'plan.md',kind:'file',size:7,state:'ignored'}] : [],truncated:false};
  }
  return {text:'# Plan\n',lines:1,spans:[],digest:'same',
    binary:false,truncated:false};
};
await renderFiles(1, 'HEAD');
assert.equal(view.querySelector('.files-ignored').hidden, true);
await renderFiles(1, 'WORKTREE');
let toggle = view.querySelector('.files-ignored');
assert.equal(toggle.hidden, false);
assert.equal(toggle['aria-pressed'], 'false');
assert.equal(view.querySelector('.gf'), null);
await toggle.onclick();
assert.equal(toggle['aria-pressed'], 'true');
assert.equal(view.querySelector('.gf-st').textContent, 'I');
assert.equal(view.querySelector('.gf-st').title, '1 ignored');
await view.querySelector('.gf').click();
assert.ok(requests.some(url => url.startsWith('/api/git/text?') && url.includes('ignored=1')));
assert.ok(view.querySelector('.files-preview'));
await renderFiles(1, 'WORKTREE');
toggle = view.querySelector('.files-ignored');
assert.equal(toggle['aria-pressed'], 'true');
assert.equal(view.querySelector('.gf-st').textContent, 'I');
await toggle.onclick();
assert.equal(view.querySelector('.gf'), null);
await renderFiles(1, 'HEAD');
assert.equal(view.querySelector('.files-ignored').hidden, true);
assert.ok(!requests[requests.length-1].includes('ignored=1'));
""")


def test_a_binary_markdown_file_keeps_its_blame_button_and_drops_the_modes() -> None:
    """A binary Markdown file lost its mode buttons and left Blame hidden, as Rendered had it."""
    _run(r"""
const opening = renderFiles(1, 'HEAD', 'notes.md'); await tick();
const modes = view.querySelector('.files-md-mode');
assert.ok(modes && modes.children.every(b => b.disabled), 'mode buttons not held while loading');
assert.equal(view.querySelector('.files-blame').hidden, true);
pending[pending.length - 1].resolve({text:'', lines:0, spans:[], digest:'d',
  binary:true, truncated:false, language:''});
await opening;
assert.equal(view.querySelector('.files-md-mode'), null);
const blame = view.querySelector('.files-blame');
assert.equal(blame.hidden, false);
assert.equal(blame.disabled, true);
""")


def test_markdown_mode_switches_content_and_blame_and_survives_reopening() -> None:
    """The remembered markdown mode changes visibility without losing source or blame state."""
    _run(r"""
const answer = {text:'# Heading\n',lines:1,spans:[],digest:'same',
  binary:false,truncated:false};
async function open() {
  view.innerHTML = ''; // another page in between, so the file opens anew
  const opening = renderFiles(1, 'HEAD', 'README.md'); await tick();
  pending[pending.length - 1].resolve(answer); await opening;
}
await open();
let modes = view.querySelector('.files-md-mode');
assert.ok(modes, 'markdown toggle missing');
let [rendered, source] = modes.children;
assert.equal(rendered['aria-pressed'], 'true');
assert.equal(source['aria-pressed'], 'false');
assert.equal(view.querySelector('.files-preview').hidden, false);
assert.equal(view.querySelector('.files-source').hidden, true);
assert.equal(view.querySelector('.files-blame').hidden, true);
source.onclick();
assert.equal(source['aria-pressed'], 'true');
assert.equal(view.querySelector('.files-preview').hidden, true);
assert.equal(view.querySelector('.files-source').hidden, false);
assert.ok(view.querySelector('.src').textContent.includes('# Heading'));
assert.equal(view.querySelector('.files-blame').hidden, false);
const blaming = view.querySelector('.files-blame').onclick(); await tick();
rendered.onclick();
pending[pending.length - 1].resolve({digest:'same',lines:[]}); await blaming;
assert.equal(view.querySelector('.files-source').hidden, true);
source.onclick();
await open();
modes = view.querySelector('.files-md-mode');
[rendered, source] = modes.children;
assert.equal(source['aria-pressed'], 'true', 'source choice lost on reopening');
assert.equal(view.querySelector('.files-preview').hidden, true);
rendered.onclick();
await open();
assert.equal(view.querySelector('.files-md-mode').children[0]['aria-pressed'], 'true',
  'rendered choice lost on reopening');
assert.equal(view.querySelector('.files-preview').hidden, false);
""")


def test_markdown_uses_a_frame_bound_to_the_source_digest() -> None:
    """Rendered content stays out of the UI document and keeps the displayed snapshot."""
    _run(r"""
const opens = [];
postJSON = async (url, body) => {
  opens.push({url, body});
  return {key:'key', url:'/preview/key/README.md', rev:'old', kind:'markdown', images:[]};
};
const opening = renderFiles(1, 'HEAD', 'README.md'); await tick();
pending[0].resolve({text:'![Logo](logo.png)',lines:1,spans:[],digest:'displayed',
  binary:false,truncated:false});
await opening; await tick();
const frame = view.querySelector('iframe');
assert.equal(frame.sandbox, 'allow-scripts');
assert.equal(frame.src, '/preview/key/README.md');
assert.equal(opens[0].url, '/api/files/preview');
assert.equal(opens[0].body.digest, 'displayed');
assert.equal(opens[0].body.rev, 'old');
assert.equal(view.querySelector('.md-view'), null);
assert.equal(view.querySelector('img'), null);
""")


def test_markdown_anchor_query_survives_the_resolved_file_selection() -> None:
    """A heading link needs Rendered for this visit without overwriting Source."""
    _run(r"""
remember(MARKDOWN_MODE_KEY, 'source');
async function open(query) {
  const opening = renderFiles(1, 'HEAD', 'README.md', new URLSearchParams(query));
  await tick();
  pending.at(-1).resolve({text:'# Heading\n',lines:1,spans:[],binary:false,truncated:false});
  await opening;
  return view.querySelector('.files-md-mode').children;
}
const [rendered, source] = await open('anchor=heading');
assert.equal(location.hash, '#/files/HEAD/README.md?anchor=heading');
assert.equal(rendered['aria-pressed'], 'true');
assert.equal(source['aria-pressed'], 'false');
const [, reopened] = await open('');
assert.equal(reopened['aria-pressed'], 'true', 'an anchor discarded the remembered source choice');
""")


def test_blame_groups_stop_at_sides_paths_gaps_and_absent_cells() -> None:
    """Grouping never joins unrelated displayed lines, even when the sha matches."""
    _run("""
const source = renderLines(['a', 'b', 'c', 'd', 'e', 'f', 'g'], [], null);
view.appendChild(source);
const nodes = source.querySelectorAll('.sl');
const rows = nodes.map((node, i) => ({node, side:'head', segment:0, path:'new.txt',
  line:{line:i+1, sha:'a'.repeat(40), filename:'old.txt', original_line:i+1,
    author:'writer', date:'2026-01-01'}}));
rows[2].side = 'base';
rows[3].line.filename = 'another.txt';
rows[4].segment = 1;
rows[5].node = null;
renderBlame(rows);
assert.equal(source.querySelectorAll('.blame-label').length, 5);
assert.equal(nodes[1].querySelector('.blame-cell').textContent, '');
assert.equal(source.querySelectorAll('.blame-cell').length, 6);
assert.equal(pending.length, 0, 'commit details fetched before hover');
""")


def test_diff_controls_keep_paths_revisions_and_full_context_in_the_cache_key() -> None:
    """Files links preserve head identity, and full context makes a distinct request."""
    _run("""
const body = el('div'); view.appendChild(body);
const viewer = gitDiffViewer(body), requests = [];
getJSON = async url => {
  requests.push(url);
  return url.startsWith('/api/git/findings') ? {findings:[],read_failures:[]}
    : {base:'base',head:'head',patch:'@@ -1 +1 @@\\n-old\\n+new\\n'};
};
const f = {path:'dir/a #.txt',old_path:'old.txt',status:'M',additions:1,deletions:1};
await viewer.showDiff({base:'base',head:'WORKTREE',files:[f]}, 0);
assert.equal(body.querySelector('.diff-open-file').href, '#/files/WORKTREE/dir/a%20%23.txt');
await body.querySelector('.diff-context').onclick();
assert.ok(requests.some(url => url.includes('full_context=1')));
assert.equal(body.querySelector('.diff-context').textContent, 'Show full context');
assert.equal(body.querySelector('.diff-context')['aria-pressed'], 'true');
await viewer.showDiff({base:'base',head:'head',files:[{...f,status:'D'}]}, 0);
assert.equal(body.querySelector('.diff-open-file').disabled, true);
assert.equal(body.querySelector('.diff-open-base').href, '#/files/base/old.txt');
await viewer.showDiff({base:'tree1',head:'tree2',panel:'p',files:[f],
  query:new URLSearchParams('finding=keep')}, 0);
assert.equal(body.querySelector('.diff-open-file').href,
  '#/files/tree2/dir/a%20%23.txt?finding=keep&panel=p&side=head');
assert.equal(body.querySelector('.diff-context').disabled, true);
""")


@pytest.mark.parametrize("mode", ["inline", "split", "old", "new"])
def test_diff_blame_uses_each_displayed_lines_side(mode: str) -> None:
    """Equal context text can carry different attribution on each side."""
    _run(
        "remember(DIFF_MODE_KEY, "
        + repr(mode)
        + ");\n"
        + r"""
const body = el('div'); view.appendChild(body);
const viewer = gitDiffViewer(body), requests = [];
const sha = {base:'a'.repeat(40),head:'b'.repeat(40)};
getJSON = async url => {
  requests.push(url);
  const q = new URLSearchParams(url.split('?')[1]), side = q.get('rev');
  if (url.startsWith('/api/git/findings')) return {findings:[],read_failures:[]};
  if (url.startsWith('/api/git/text')) return {digest:side, text:'same\nsame\n'};
  if (url.startsWith('/api/git/blame')) return {digest:side,lines:[1,2].map(line => ({
    line,sha:sha[side],author:side,date:'2026-01-01',filename:'f.txt',original_line:line}))};
  return {base:'base',head:'head',base_digest:'base',head_digest:'head',
    patch:'@@ -1,2 +1,2 @@\n-old\n+new\n same\n'};
};
await viewer.showDiff({base:'base',head:'head',files:[
  {path:'f.txt',status:'M',additions:1,deletions:1}]}, 0);
const toggle = body.querySelector('.diff-blame');
assert.ok(toggle, 'missing diff blame toggle');
await toggle.onclick();
const mode = recall(DIFF_MODE_KEY);
const cells = body.querySelectorAll('.blame-cell');
assert.equal(cells.length, mode === 'split' ? 4 : mode === 'inline' ? 3 : 2);
for (const cell of cells) assert.equal(cell.dataset.sha, sha[cell.dataset.side]);
const sides = new Set(cells.map(c => c.dataset.side));
assert.deepEqual([...sides].sort(), mode === 'old' ? ['base'] : mode === 'new'
  ? ['head'] : ['base', 'head']);
assert.ok(requests.filter(u => u.startsWith('/api/git/blame')).every(u => u.includes('whole=1')));
await toggle.onclick();
assert.equal(body.querySelectorAll('.blame-cell').length, 0);
"""
    )


def test_diff_blame_refuses_other_bytes_and_ignores_late_responses() -> None:
    """Worktree attribution cannot attach to a changed file or a superseded mode."""
    _run(r"""
const body = el('div'); view.appendChild(body);
const viewer = gitDiffViewer(body), waiters = [];
getJSON = async url => {
  if (url.startsWith('/api/git/findings')) return {findings:[],read_failures:[]};
  if (url.startsWith('/api/git/blame')) return new Promise(resolve => waiters.push(resolve));
  return {base:'base',head:'WORKTREE',base_digest:'base',head_digest:'shown',
    patch:'@@ -0,0 +1 @@\n+new\n'};
};
const ctx = {base:'base',head:'WORKTREE',files:[
  {path:'f.txt',status:'A',additions:1,deletions:0}]};
await viewer.showDiff(ctx, 0);
let loading = body.querySelector('.diff-blame').onclick(); await tick();
waiters[0]({digest:'changed',lines:[]}); await loading;
assert.ok(body.querySelector('.blame-note').textContent.includes('changed'));
assert.equal(body.querySelectorAll('.blame-cell').length, 0);
await body.querySelector('.diff-blame').onclick();
loading = body.querySelector('.diff-blame').onclick(); await tick();
viewer.closeDiff();
waiters[1]({digest:'shown',lines:[{line:1,sha:'a'.repeat(40)}]}); await loading;
assert.equal(body.querySelectorAll('.blame-cell').length, 0);
await viewer.showDiff({...ctx, panel:'recorded'}, 0);
assert.ok(body.querySelector('.blame-note').textContent.includes('recorded'));
assert.equal(waiters.length, 2, 'recorded trees fell back to HEAD');
""")


def test_diff_blame_ignores_responses_after_a_mode_or_route_change() -> None:
    """A stale request cannot add gutters while the old DOM is still connected."""
    _run(r"""
const body = el('div'); view.appendChild(body);
const viewer = gitDiffViewer(body), waiters = [];
getJSON = async url => {
  if (url.startsWith('/api/git/findings')) return {findings:[],read_failures:[]};
  if (url.startsWith('/api/git/blame')) return new Promise(resolve => waiters.push(resolve));
  return {base:'base',head:'head',head_digest:'shown',patch:'@@ -0,0 +1 @@\n+new\n'};
};
const ctx = {base:'base',head:'head',files:[{path:'f.txt',status:'A'}]};
const answer = {digest:'shown',lines:[{line:1,sha:'a'.repeat(40),
  filename:'f.txt',original_line:1,author:'a',date:'2026'}]};
await viewer.showDiff(ctx, 0);
const old = body.querySelector('.diff-blame').onclick(); await tick();
remember(DIFF_MODE_KEY, 'split');
const next = viewer.showDiff(ctx, 0); await tick();
waiters[0](answer); await old;
assert.equal(body.querySelectorAll('.blame-cell').length, 0);
routeGen++;
waiters[1](answer); await next;
assert.equal(body.querySelectorAll('.blame-cell').length, 0);
""")


@pytest.mark.parametrize("subject", ["client", "markdown"])
def test_client_javascript_parses(subject: str) -> None:
    """The page script and the separate Markdown preview script each parse in Node."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to parse the client")
    source = (
        page.CLIENT_JS
        if subject == "client"
        else resources.files("agent6.ui.web").joinpath("markdown.js").read_text(encoding="utf-8")
    )
    result = subprocess.run(
        [node, "--check", "-"], input=source, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_a_scenario_that_never_finishes_fails() -> None:
    """A dangling await ends Node before its assertions ran; the harness reads that as red."""
    with pytest.raises(AssertionError, match="did not finish"):
        _run("await new Promise(() => {});")


def test_blame_of_other_bytes_than_the_text_shown_is_not_attached() -> None:
    """Blame rows whose digest differs from the text's are refused with a note, not attached."""
    _run(
        r"""
await renderFiles(1);
const opening = view.querySelector('.gf').click();
await tick();
pending[0].resolve({text: 'one\ntwo\n', lines: 2, spans: [[], []], digest: 'd1'});
await opening;
const toggle = view.querySelector('.files-blame');
const loading = toggle.onclick();
await tick();
pending[1].resolve({digest: 'd2', lines: [
  {line: 1, sha: 'a'.repeat(40), author: 'writer', date: '2026-01-02T00:00:00+00:00'}
]});
await loading;
assert.equal(view.querySelectorAll('.blame-cell').length, 0, 'blame attached to other bytes');
assert.ok(view.querySelector('.blame-note').textContent.includes('changed since'),
  'no note of the change');
"""
    )


def test_a_stale_commit_response_leaves_another_tabs_url_alone() -> None:
    """A commit response arriving after the user moved to Files rewrote the Files URL."""
    _run("""
const sha = 'a'.repeat(40);
const commit = {sha, short: sha.slice(0,7), subject: 'late commit', parents: [], refs: [],
  author: {name:'t', email:'t@t', date:'2026-01-01'},
  committer: {name:'t', email:'t@t', date:'2026-01-01'}, files: [], base: sha};
let holdRefs = false, releaseRefs;
getJSON = async url => {
  if (url === '/api/git/refs') {
    const refs = {head: {sha}, refs: [], remotes: []};
    if (!holdRefs) return refs;
    return new Promise(resolve => { releaseRefs = () => resolve(refs); });
  }
  if (url === '/api/git/worktree') return {files: []};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits: [commit], tips: [sha], has_more: false};
  if (url === '/api/git/commit/' + sha) return new Promise(resolve => pending.push({url, resolve}));
  if (url.startsWith('/api/git/tree')) return {rev: 'HEAD', files: [], truncated: false};
  throw new Error('unexpected ' + url);
};
location.hash = '#/git';
await route(); await tick();
holdRefs = true;
const opening = view.querySelector('.gc-row').click();
await tick();
assert.equal(location.hash, '#/git/commit/' + sha);
assert.equal(pending.length, 1, 'the commit request did not go out');
location.hash = '#/files';
const files = route();
await tick();
pending[0].resolve(commit);
await opening; await tick();
assert.equal(location.hash, '#/files', 'a stale commit response rewrote the Files URL');
releaseRefs(); await files; await tick();
assert.equal(activeTab, 'files');
""")
