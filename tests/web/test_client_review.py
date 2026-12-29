from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pytest

from agent6.viewmodel import review
from agent6.viewmodel.session import log as session_log
from tests.web import client_assets
from tests.web.test_web_files_client import _DOM


def _run(scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to exercise findings")
    scripts = client_assets.script(
        "controls",
        "router",
        "docks",
        "hub",
        "layout",
        "source",
        "review",
        "git_diff",
        "git",
        "files",
    )
    dom = (
        _DOM.replace(
            "const toast = message => { throw new Error(message); };",
            "const toast = message => notices.push(message);",
        )
        + r"""
Element.prototype.querySelectorAll = function(s) {
  const match = n => s.startsWith('.') ? s.slice(1).split('.').every(c => n.cls.has(c))
    : s.startsWith('[data-') ? (() => {
        const m = /^\[data-([^=\]]+)(?:="([^"]*)")?\]$/.exec(s);
        return m && n.dataset[m[1]] != null
          && (m[2] === undefined || String(n.dataset[m[1]]) === m[2]);
      })() : n.tag === s;
  return this.children.flatMap(c => [...(match(c) ? [c] : []), ...c.querySelectorAll(s)]);
};
Object.defineProperty(Element.prototype, 'parentElement', {get() { return this.parent; }});
const openDialog = () => { const d = el('dialog'); d.open = true; return view.appendChild(d); };
const notLive = s => s.finished;
let confirmations = 0, notices = [], posts = [];
const confirmDialog = async () => { confirmations++; return true; };
const crypto = {getRandomValues: array => array.fill(1)};
postJSON = async (url, body) => {
  posts.push({url, body}); return {message: 'steer submitted'};
};
const paintRun = () => {};
Element.prototype.focus = function() { this.focused = true; };
const matchMedia = () => ({matches: false, addEventListener() {}});
window.matchMedia = matchMedia;
const entry = (side = 'base', line = 2, path = 'old.txt') => ({
  session_id: 'run', version: 1, matches: true,
  panel: {panel_id: 'panel', target: {base_tree: 'bt', head_tree: 'ht'}},
  finding: {finding_id: 'f1', status: 'open', actions: [], fix_state: 'none'},
  observation: {panel_id: 'panel', finding: {severity: 'block',
    title: '<img src=x onerror=alert(1)>', detail: '<script>hostile()</script>',
    location: {path, side, start_line: line, end_line: line}}},
});
const patch = parseUnifiedDiff('diff --git a/old.txt b/new.txt\n'
  + '@@ -1,2 +1,2 @@\n first\n-old\n+new\n');
"""
    )
    # The script carries the client files, more than one 128 KiB argument holds: it goes on stdin.
    result = subprocess.run(
        [node, "-"],
        input=dom
        + scripts
        + "\nlet finished = false; (async () => {\n"
        + scenario
        + "\nfinished = true; })().catch(e => { console.error(e); process.exitCode = 1; });"
        + "process.on('beforeExit', () => { if (!finished && !process.exitCode) {"
        + " console.error('the scenario did not finish'); process.exitCode = 1; } });",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("unreadable", [False, True])
def test_findings_card_reports_an_absent_panel_or_the_read_error(
    tmp_path: pathlib.Path, unreadable: bool
) -> None:
    """The Findings card distinguishes an absent panel from unreadable journal evidence."""
    log = tmp_path / "logs.jsonl"
    log.write_text('{"type":' if unreadable else "")
    payload = review.as_dict(session_log.scan_session_log(log).review)
    expected = "Cannot read review evidence:" if unreadable else "No review ran."
    _run(
        f"const review = {json.dumps(payload)}; const expected = {json.dumps(expected)};"
        + """
const cards = {_id: 'run', _base: '/api/session/run', findings: el('div')};
paintFindings(cards, {finished: true, review});
assert.ok(cards.findings.textContent.includes(expected));
assert.ok(!cards.findings.textContent.includes('freshness:'));
"""
    )


def test_receipt_survives_findings_refresh_during_and_after_fetch() -> None:
    """A streamed review repaint keeps the pending and rendered receipt in its dialog."""
    _run("""
const cards = {_id: 'run', _base: '/api/session/run', findings: el('div')};
let resolve;
getJSON = async () => new Promise(r => { resolve = r; });
paintFindings(cards, {finished: true, review: {version: 1}});
const pending = cards.findings.querySelector('button').onclick();
paintFindings(cards, {finished: true, review: {version: 0}});
resolve({text: 'Receipt run', verifications: []});
await pending;
assert.ok(view.querySelector('dialog').textContent.includes('Receipt run'));
paintFindings(cards, {finished: true, review: {version: 1}});
assert.ok(view.querySelector('dialog').textContent.includes('Receipt run'));
""")


def test_card_shows_the_citation_and_optional_patch_as_text() -> None:
    _run(r"""
const e = entry(), f = e.observation.finding;
f.suggestion = '- upper\n+ upper + 1 <limit>';
const card = findingCard(e);
assert.equal(card.querySelector('.muted').textContent, 'f1 · base · old.txt:2');
assert.ok(card.textContent.includes(f.suggestion));
assert.equal(card.querySelector('limit'), null);
delete f.suggestion;
assert.ok(!findingCard(e).textContent.includes('Suggestion:'));
""")


def test_line_origin_badge_uses_the_observation_and_links_immutable_base_evidence() -> None:
    _run("""
const e = entry('head', 8, 'new.txt');
e.observation.line_origin = {kind: 'pre_existing',
  reason: 'The cited lines exist at the base. This does not date the defect.',
  base_location: {path: 'old name.txt', side: 'base', start_line: 2, end_line: 3},
  commits: ['abc1234']};
e.finding.line_origin = {kind: 'changed'};
const card = findingCard(e), badge = card.querySelector('.finding-origin');
assert.ok(badge, 'pre-existing badge missing');
assert.equal(badge.textContent, 'Pre-existing line');
assert.ok(badge.title.includes('exist at the base') && badge.title.includes('does not date'));
assert.ok(badge.href.startsWith('#/files/bt/old%20name.txt?'));
const q = new URLSearchParams(badge.href.split('?')[1]);
assert.equal(q.get('side'), 'base');
assert.equal(q.get('panel'), 'panel');
assert.equal(q.get('line'), '2');
assert.equal(q.get('end_line'), '3');
assert.ok(card.querySelectorAll('a').some(a => a.href === '#/git/commit/abc1234'));
assert.ok(card.textContent.includes('block · open'));
for (const kind of ['changed', 'unknown']) {
  e.observation.line_origin = {kind};
  assert.equal(findingCard(e).querySelector('.finding-origin'), null);
}
""")


@pytest.mark.parametrize("mode", ["inline", "split", "old", "new"])
def test_findings_attach_to_the_correct_side_without_interpreting_html(mode: str) -> None:
    _run(
        """
assert.equal(typeof drawDiffFindings, 'function', 'findings renderer is missing');
const mode = MODE;
const host = el('div'); view.appendChild(host);
host.appendChild(mode === 'inline' ? renderUnified(patch, true) : mode === 'split'
  ? renderSplit(patch[0]) : renderLines(['first', 'second'], []));
const e = entry(mode === 'new' ? 'head' : 'base', 2, mode === 'new' ? 'new.txt' : 'old.txt');
drawDiffFindings(host, [e], {path: 'new.txt', old_path: 'old.txt'}, mode);
const card = host.querySelector('.finding');
assert.ok(card, 'the finding disappeared');
assert.ok(card.textContent.includes('<script>hostile()</script>'));
assert.equal(card.querySelectorAll('script').length, 0);
const row = mode === 'split' ? card.parentElement.parentElement : card.parentElement;
assert.equal(Number(row.dataset[mode === 'old' || mode === 'new' ? 'line' : 'old']), 2);
if (mode === 'split') assert.equal(card.parentElement, row.children[0], 'wrong side');
""".replace("MODE", repr(mode))
    )


def test_actions_keep_versions_confirmation_reasons_and_history() -> None:
    _run("""
assert.equal(typeof paintFindings, 'function', 'Findings card is missing');
const e = entry();
e.finding.observations = [e.observation];
e.finding.actions = [{type: 'review.finding.resolved',
  resolution: {disposition: 'fixed', reason: '<b>operator</b>'}}];
const state = {finished: true, review: {panels: [e.panel], findings: [e.finding],
  version: 1, open_counts: {block: 1}, merge_guard: {open_block_ids: ['f1']}}};
const cards = {_id: 'run', _base: '/api/session/run', findings: el('div')};
view.appendChild(cards.findings);
paintFindings(cards, state);
assert.ok(cards.findings.textContent.includes('<b>operator</b>'));
assert.equal(cards.findings.querySelectorAll('b').length, 0);
assert.ok(cards.findings.textContent.includes('Open block findings: f1'));
assert.equal(reviewMergeReason(state.review), '');
assert.ok(reviewMergeReason({merge_guard: {read_failure: 'bad record'}}).includes('bad record'));
const button = name => cards.findings.querySelectorAll('button').find(b => b.textContent === name);
getJSON = async () => state;
await button('Resume to fix…').onclick();
assert.equal(confirmations, 1);
assert.equal(posts[0].url, '/api/session/run/findings/f1/fix');
assert.equal(posts[0].body.expected_version, 1);
assert.equal(posts[0].body.resume, true);
button('Resolve…').onclick();
const form = cards.findings.querySelector('form');
const reason = form.querySelector('textarea'); reason.value = '<b>intentional</b>';
form.querySelector('select').value = 'intentional';
await form.onsubmit({preventDefault() {}});
assert.equal(posts[1].url, '/api/session/run/findings/f1/resolve');
assert.equal(posts[1].body.resolution.reason, '<b>intentional</b>');
assert.equal(reason.maxLength, 2000);
paintFindings(cards, state);
assert.equal(cards.findings.querySelector('form'), form, 'SSE wiped an in-progress form');
e.finding.status = 'resolved'; state.review.version = 2;
e.finding.actions.push({type: 'review.finding.resolved', request_id: posts[1].body.request_id,
  resolution: posts[1].body.resolution});
paintFindings(cards, state);
const status = cards.findings.querySelector('select'); status.value = 'all'; status.onchange();
button('Reopen…').onclick();
const reopen = cards.findings.querySelector('form');
reopen.querySelector('textarea').value = 'Still reproducible';
await reopen.onsubmit({preventDefault() {}});
assert.equal(posts[2].url, '/api/session/run/findings/f1/reopen');
assert.equal(posts[2].body.reason, 'Still reproducible');
assert.equal(posts[2].body.expected_version, 2);
""")


@pytest.mark.parametrize("mode", ["inline", "split", "old", "new", "narrow", "truncated"])
def test_review_deep_link_reload_opens_diff_then_exact_file(mode: str) -> None:
    _run(
        "const mode = "
        + repr(mode)
        + ";"
        + """
remember(DIFF_MODE_KEY, ['narrow', 'truncated'].includes(mode) ? 'split' : mode);
diffWidth = mode === 'narrow' ? 360 : 1000;
const e = entry(mode === 'new' ? 'head' : 'base', 2, mode === 'new' ? 'new.txt' : 'old.txt');
e.finding.observations = [e.observation];
const reviewed = {session_id: 'run', panel: e.panel,
  review: {panels: [e.panel], findings: [e.finding], version: 1},
  files: [{path: 'new.txt', old_path: 'old.txt', status: 'R', additions: 1, deletions: 1}]};
const requests = [];
getJSON = async url => {
  requests.push(url);
  if (url === '/api/git/refs') return {refs: [], head: {sha: 'hc'}, remotes: []};
  if (url === '/api/git/worktree') return {base: 'bc', files: []};
  if (url === '/api/git/refusal') return {refusal: ''};
  if (url.startsWith('/api/git/graph')) return {commits: [], tips: [], has_more: false};
  if (url === '/api/reviews/panel') return reviewed;
  if (url.startsWith('/api/reviews/panel/diff')) return {
    base: 'bt', head: 'ht', truncated: mode === 'truncated', max_bytes: 1024,
    patch: mode === 'truncated' ? '@@ -1,2 +1,2 @@\\n first\\n'
      : '@@ -1,2 +1,2 @@\\n first\\n-old\\n+new\\n'};
  if (url.startsWith('/api/git/findings')) return {findings: [e], read_failures: []};
  if (url.startsWith('/api/reviews/panel/file')) return {
    rev: url.includes('side=head') ? 'ht' : 'bt', text: 'first\\nreviewed content\\n'};
  throw new Error('unexpected request ' + url);
};
location.hash = reviewLink(e);
await route();
assert.ok(view.querySelector('.finding'), view.textContent);
assert.equal(activeTab, 'git');
assert.ok(location.hash.includes('panel=panel') && location.hash.includes('path='));
if (mode === 'narrow') assert.ok(view.textContent.includes('showing inline'));
if (mode === 'truncated') assert.ok(view.textContent.includes('outside the displayed lines'));
await route();
assert.ok(view.querySelector('.finding').scrolled, 'reloaded link did not focus its finding');
location.hash = reviewFileLink(e);
await route();
assert.equal(activeTab, 'files');
assert.ok(view.querySelector('.files-text').textContent.includes('reviewed content'));
await route();
assert.ok(view.querySelector('.files-text').textContent.includes(
  'Reviewed tree: ' + (mode === 'new' ? 'ht' : 'bt')));
assert.ok(requests.some(url => url.includes('/file?path=' + e.observation.finding.location.path)
  && url.includes('side=' + e.observation.finding.location.side)));
"""
    )


def test_a_linked_line_that_a_reviewed_file_does_not_show_is_named() -> None:
    """A link past the cut, or past the file's end, stayed at the file's top without a word."""
    _run("""
const panel = entry().panel;
getJSON = async url => {
  const whole = url.includes('whole=1');
  return url === '/api/reviews/panel'
    ? {session_id: 'run', panel, review: {panels: [panel], findings: [], version: 1}, files: []}
    : {rev: 'bt', text: whole ? 'one\\ntwo\\nthree\\n' : 'one\\n', truncated: !whole};
};
const box = () => view.querySelector('.files-text'), note = () => box().querySelector('.gf-note');
const open = async line => {
  location.hash = '#/files/bt/old.txt?panel=panel&side=base&line=' + line; await route();
};
await open(1);
assert.equal(note(), null);
await open(3);
assert.equal(note().textContent, 'Line 3 is beyond the part shown.');
assert.ok(note().cls.has('err'));
const at = node => box().children.indexOf(node);
assert.equal(at(note()) + 1, at(box().querySelector('.src')));
await box().querySelector('button').onclick();
assert.equal(note(), null);
assert.ok(box().querySelector('[data-line="3"]').scrolled);
await open(4);
await box().querySelector('button').onclick();
assert.equal(note().textContent, 'Line 4 is not in this file.');
await open(1.5);
assert.equal(note(), null, 'half a line');
""")


def test_unpaired_deletion_stays_on_the_old_side() -> None:
    _run("""
assert.equal(typeof drawDiffFindings, 'function', 'findings renderer is missing');
const host = el('div'); view.appendChild(host);
const deleted = parseUnifiedDiff('@@ -2 +1,0 @@\\n-gone\\n');
host.appendChild(renderSplit(deleted[0]));
drawDiffFindings(host, [entry()], {path: 'old.txt'}, 'split');
const card = host.querySelector('.finding');
assert.equal(card.parentElement, host.querySelector('[data-old="2"]').children[0]);
assert.equal(host.querySelector('[data-new="2"]'), null);
""")


def test_file_level_missing_line_and_wrong_comparison_keep_reviewed_links() -> None:
    _run("""
assert.equal(typeof drawDiffFindings, 'function', 'findings renderer is missing');
const host = el('div'); view.appendChild(host); host.appendChild(renderUnified(patch, true));
const wrong = entry(); wrong.matches = false;
const file = entry('head', null, 'new.txt'); file.finding.finding_id = 'file';
const cut = entry('head', 200, 'new.txt'); cut.finding.finding_id = 'cut';
drawDiffFindings(host, [wrong, file, cut], {path: 'new.txt', old_path: 'old.txt'}, 'inline');
assert.equal(host.querySelectorAll('.finding').length, 3);
for (const card of host.querySelectorAll('.finding')) assert.equal(card.parentElement, host);
assert.ok(host.textContent.includes('different comparison'));
assert.ok(host.textContent.includes('outside the displayed lines'));
const links = host.querySelectorAll('a');
assert.ok(links.some(a => a.href.includes('panel=panel') && a.href.includes('side=base')));
assert.ok(links.some(a => a.href.startsWith('#/files/') && a.href.includes('side=head')));
""")


def test_history_keeps_an_unrecognized_action_type() -> None:
    _run("""
const e = entry(), card = el('div');
e.finding.actions = [{type: 'unrecognized', reason: 'from the record'}];
paintSessionFinding(card, e, {_readOnly: true});
assert.equal(card.querySelector('.finding-history').textContent, 'unrecognized: from the record');
""")
