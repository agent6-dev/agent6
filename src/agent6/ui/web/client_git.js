// --- git ---------------------------------------------------------------------
// The Git tab: the commit graph over the refs the filter keeps, the working tree's
// uncommitted files on top when there are any, a commit's files with each file's diff,
// and a compare of any two revisions. The server lists, verifies and caps (/api/git/*);
// this file lays out the columns and paints. Filter and compare state outlive a visit to
// another tab; the graph and the working tree are fetched again on return, and on ↻.

// A column draws in a 14-by-30 box the stylesheet scales to the row's height.
const GIT_COLUMN_W = 14, GIT_ROW_H = 30, GIT_COLUMNS_MAX = 16;
// The server's sentinel revision for the working tree, a diff or compare head.
const GIT_WORKTREE = 'WORKTREE';
// How a file's diff is shown; the choice is kept per browser.
const DIFF_MODE_KEY = 'a6-diff-mode';
const DIFF_MODES = ['inline', 'split', 'old', 'new'];
const GIT_WORKTREE_PICK = { rev: GIT_WORKTREE, label: 'working tree' };
// Column n draws in class `l<n mod 8>`, one of the theme's eight colours (styles_git.css).
const GIT_COLUMN_COLORS = 8;
const GIT_KIND_TITLE = { branch: 'branch', remote: 'remote-tracking branch', tag: 'tag', agent6: 'agent6 ref', head: 'detached HEAD' };
const gitState = {
  groupOn: { branch: true, remote: true, tag: true, agent6: false }, // agent6 chain refs are off until asked for
  refOff: new Set(),                 // refs unticked one by one, by full name
  compare: { base: null, head: null }, // each { rev, label } or null
};

// Columns, as git log --graph draws them: each slot waits for one sha, and several slots may
// wait for the same one. A commit takes the lowest slot waiting for it (or a free one when
// none was) and hands it on to its first parent, so a branch keeps its column down to its
// root; every other slot waiting for the commit curves into its dot. Each further parent
// gets the slot waiting for it, or a new one. The working tree lays out as a commit whose
// parent is HEAD; its line down to HEAD keeps a slot of its own, `wt` on each row it enters.
function gitLayout(commits) {
  const slots = [];
  const rows = [];
  let wt = -1;
  const free = () => { let i = slots.indexOf(null); if (i < 0) { slots.push(null); i = slots.length - 1; } return i; };
  for (const c of commits) {
    const before = slots.slice(), wtAbove = wt;
    let column = slots.indexOf(c.sha);
    if (column < 0) column = free();
    const joins = [];
    for (let i = column + 1; i < slots.length; i++) if (slots[i] === c.sha) { joins.push(i); slots[i] = null; }
    if (column === wt || joins.includes(wt)) wt = -1;
    slots[column] = c.parents[0] || null;
    if (c.sha === GIT_WORKTREE && c.parents.length) wt = column;
    const merges = [];
    for (const p of c.parents.slice(1)) {
      let k = slots.findIndex((s, i) => s === p && i !== wt);
      if (k < 0) { k = free(); slots[k] = p; }
      merges.push(k);
    }
    while (slots.length && slots[slots.length - 1] === null) slots.pop();
    rows.push({ column, before, after: slots.slice(), joins, merges, wt: wtAbove });
  }
  return rows;
}

// One row's columns and its dot: `dot` is '', 'merge' (hollow) or 'wt' (the working tree,
// dashed), and HEAD's is larger. The working tree's line down to HEAD is dashed.
function gitColumnsSvg(lay, cols, dot, isHead) {
  const NS = 'http://www.w3.org/2000/svg';
  // A line leaving the row runs one unit past its edge, so rows meeting mid-pixel show no seam.
  const W = GIT_COLUMN_W, H = GIT_ROW_H, mid = H / 2, top = -1, bottom = H + 1;
  const x = i => W / 2 + i * W;
  const color = i => 'l' + i % GIT_COLUMN_COLORS;
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${cols * W} ${H}`);
  svg.setAttribute('class', 'gc-columns'); svg.setAttribute('aria-hidden', 'true');
  const path = (d, column, dashed) => { const p = document.createElementNS(NS, 'path'); p.setAttribute('d', d); p.setAttribute('class', color(column) + (dashed ? ' wt' : '')); svg.appendChild(p); };
  // A merge curves down out of the dot into its parent's slot; a join curves down into the dot.
  const curve = (from, to) => `M${x(from)} ${mid} C${x(from)} ${H} ${x(to)} ${mid} ${x(to)} ${H} V${bottom}`;
  const join = (from, to) => `M${x(from)} ${top} V0 C${x(from)} ${mid} ${x(to)} 0 ${x(to)} ${mid}`;
  const n = Math.max(lay.before.length, lay.after.length);
  for (let i = 0; i < n && i < cols; i++) {
    if (i !== lay.column && lay.before[i] && lay.after[i] === lay.before[i]) path(`M${x(i)} ${top} V${bottom}`, i, i === lay.wt);
  }
  if (lay.column < cols) {
    if (lay.before[lay.column]) path(`M${x(lay.column)} ${top} V${mid}`, lay.column, lay.column === lay.wt);
    // It starts a unit up, under the dot, so a dashed line keeps its step into the next row.
    if (lay.after[lay.column]) path(`M${x(lay.column)} ${mid - 1} V${bottom}`, lay.column, dot === 'wt');
    for (const j of lay.joins) if (j < cols) path(join(j, lay.column), j, j === lay.wt);
    for (const k of lay.merges) if (k < cols) path(curve(lay.column, k), k);
  }
  // A commit on a column past the cap draws its dot in the last column, so every commit keeps one.
  const circle = document.createElementNS(NS, 'circle');
  circle.setAttribute('cx', x(Math.min(lay.column, cols - 1))); circle.setAttribute('cy', mid); circle.setAttribute('r', isHead ? 5 : 4);
  circle.setAttribute('class', 'gc-dot ' + color(lay.column) + (dot ? ' ' + dot : ''));
  svg.appendChild(circle);
  return svg;
}

function refBadge(r) {
  const b = el('span', 'gref ' + esc(r.kind) + (r.head ? ' head' : ''), r.name);
  b.title = r.name + ' · ' + (GIT_KIND_TITLE[r.kind] || r.kind);
  return b;
}
// A commit's refs as its row and panel list them: HEAD's first, then in the server's order.
function orderedRefs(refs) {
  return refs.toSorted((a, b) => Number(b.head) - Number(a.head));
}
// A file's letter, or its empty place where the page does not know the status.
function statusBadge(status) {
  if (!status) return el('span', 'gf-st');
  const s = el('span', 'gf-st st-' + esc(status), status);
  s.title = { A: 'added', M: 'modified', D: 'deleted', R: 'renamed', T: 'type changed', I: 'ignored', U: 'untracked' }[status] || status;
  return s;
}
function shortLabel(c) { return c.short + ' ' + c.subject; }
// Arrow keys move the focus between a list's rows (↑ ↓, Home, End, Page Up and Down), and Tab
// stops at one row. `stop(row)` makes `row` that one; the focused row becomes it too. The copy
// buttons in the `entry` that holds a row are Tab stops with it.
function rovingRows(list, selector, entry) {
  const stop = (row) => {
    for (const r of list.querySelectorAll(selector)) r.tabIndex = r === row ? 0 : -1;
    if (entry) for (const b of list.querySelectorAll(entry + ' .copy-button')) b.tabIndex = row && b.closest(entry).contains(row) ? 0 : -1;
  };
  list.addEventListener('focusin', (e) => { if (e.target.matches(selector)) stop(e.target); });
  list.addEventListener('keydown', (e) => {
    // The keys move from a row or from the copy buttons beside it, the row's other Tab stops.
    const from = e.target.matches(selector) ? e.target
      : entry && e.target.matches(entry + ' .copy-button') ? e.target.closest(entry).querySelector(selector) : null;
    if (!from || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const rows = [...list.querySelectorAll(selector)].filter(r => r.checkVisibility());
    const i = rows.indexOf(from);
    const step = rows.length > 1 ? rows[1].getBoundingClientRect().top - rows[0].getBoundingClientRect().top : 0;
    const page = step > 0 ? Math.max(1, Math.floor(Math.min(list.clientHeight, innerHeight) / step) - 1) : 1;
    const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: rows.length - 1, PageDown: i + page, PageUp: i - page }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    const row = rows[Math.max(0, Math.min(rows.length - 1, to))];
    row.focus({ preventScroll: true });
    // A file's link sits inside the row that draws its ring: the whole row scrolls into view.
    (row.closest('.gf') || row).scrollIntoView({ block: 'nearest' });
  });
  return stop;
}
// A commit's ISO date as git log --date=iso prints it ('2026-11-12 01:38:25 -05:00'): it may
// wrap before the zone, never inside the date or the time.
function gitDate(iso) {
  const m = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)(.*)$/.exec(iso);
  if (!m) return el('span', null, iso);
  const date = el('span', 'gd-date');
  date.appendChild(el('span', null, m[1] + ' ' + m[2]));
  date.appendChild(document.createTextNode(' '));
  date.appendChild(el('span', null, m[3]));
  return date;
}
// A commit body's hard-wrapped lines rejoined into blocks, so the panel wraps each once: a line
// joins the block before it unless either is blank or code (indented four columns past the text
// above), or the line starts a list item or a trailer ('Signed-off-by: …'). Each block is
// { lead, marker, text, code }; a blank line is a block with no text.
function bodyBlocks(body) {
  const blocks = [];
  let open = null, col = 0; // the block the next line may join; the column of the last text
  for (const line of body.split('\n')) {
    const text = line.trim(), lead = line.length - line.trimStart().length;
    const marker = /^(?:[-*+]|\d+[.)])\s+/.exec(text)?.[0] || '';
    const code = !!text && lead >= col + 4;
    if (open && text && !code && !marker && !/^[\w-]+: /.test(text)) { open.text += ' ' + text; continue; }
    open = text && !code ? { lead, marker, text: text.slice(marker.length), code: false } : null;
    blocks.push(open || { lead: 0, marker: '', text: code ? line : '', code });
    if (open) col = lead + marker.length;
  }
  return blocks;
}
// The body as one element per block; a list item's later lines hang under its text.
function commitBody(body) {
  const box = el('div', 'gd-body');
  for (const b of bodyBlocks(body.trimEnd())) {
    const line = el('div', b.code ? 'gd-code' : 'gd-line');
    if (b.marker) { line.appendChild(el('span', 'gd-marker', b.marker)); line.style.setProperty('--hang', b.marker.length); }
    if (b.lead) line.style.setProperty('--lead', b.lead);
    if (b.text) line.appendChild(document.createTextNode(b.text));
    box.appendChild(line);
  }
  return box;
}
function fmtBytes(n) { return n < 1024 ? n + 'B' : n < 1048576 ? (n / 1024).toFixed(1) + 'KiB' : (n / 1048576).toFixed(1) + 'MiB'; }

// An image's diff shows the file before and after, above git's "Binary files differ"
// line. The server types a blob by these extensions and sandboxes every blob response.
const IMAGE_EXTS = new Set(['avif', 'bmp', 'gif', 'ico', 'jpeg', 'jpg', 'png', 'svg', 'webp']);
function isImagePath(p) { const dot = p.lastIndexOf('.'); return dot >= 0 && IMAGE_EXTS.has(p.slice(dot + 1).toLowerCase()); }

// Fetch a blob with the token and show it in an <img> through a data: URL. A blob: URL
// would open under the page's origin, where the token lives, so an SVG's script opened
// from one could read it; a data: document has no origin.
async function blobImageData(path) {
  const blob = await getBlob(path);
  const url = await new Promise((res, rej) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.onerror = () => rej(fr.error); fr.readAsDataURL(blob); });
  return { url, size: blob.size };
}
async function blobImage(rev, path, fig, cap, ignored = false) {
  const image = await blobImageData('/api/git/blob?rev=' + encodeURIComponent(rev) + '&path=' + encodeURIComponent(path) + (ignored ? '&ignored=1' : ''));
  if (!fig.isConnected) return;
  const img = el('img'); img.alt = path;
  const size = cap.dataset.label + ' · ' + fmtBytes(image.size);
  // An SVG may set no size, and then the browser's default box would read as the file's.
  const svg = path.toLowerCase().endsWith('.svg');
  img.onload = () => { cap.textContent = svg ? size : size + ' · ' + img.naturalWidth + '\u00d7' + img.naturalHeight; };
  img.onerror = () => { cap.textContent = size + ' · the browser cannot show this image'; };
  img.src = image.url;
  fig.appendChild(img);
}

// The pair: "before" at the base unless the file was added, "after" at the head unless it
// was deleted; a rename's "before" is the old path.
function imagePair(ctx, f) {
  const sides = [];
  if (f.status !== 'A') sides.push(['before', ctx.base, f.old_path || f.path]);
  if (f.status !== 'D') sides.push(['after', ctx.head, f.path]);
  const wrap = el('div', 'git-img' + (sides.length === 1 ? ' one' : ''));
  for (const [label, rev, path] of sides) {
    const fig = el('figure', 'git-img-side');
    const cap = el('figcaption', 'muted'); cap.dataset.label = label; cap.textContent = label + ' · loading…';
    fig.appendChild(cap);
    wrap.appendChild(fig);
    blobImage(rev, path, fig, cap).catch(e => { cap.textContent = label + ' · ' + e.message; cap.classList.add('err'); });
  }
  return wrap;
}

// A changed-file list shared by the commit, working-tree and compare views, as a flat
// list or a folder tree (the choice kept per browser): a row per file of the view's context,
// reachable by `data-path`; a click opens the file's diff over the whole tab, `open(ctx, i)`.
// `listed` are the files that the server sent, and `total` counts those that a cut list leaves out too.
const FILES_VIEW_KEY = 'a6-files-view';
function fileList(ctx, {files: listed, total, truncated}, open, actions) {
  const files = ctx.files;
  const root = el('div', 'gfiles');
  const head = el('div', 'row gf-head'); root.appendChild(head);
  head.appendChild(el('div', 'muted gf-count', plural(total, 'file') + ' changed'));
  const view = el('span', 'gview'); head.appendChild(view);
  if (truncated) root.appendChild(el('div', 'err gf-note', 'the list is cut: the first ' + listed.length + ' files are shown'));
  const body = el('div'); root.appendChild(body);
  let mode = recall(FILES_VIEW_KEY, 'list');
  const stop = rovingRows(body, '.gf-open, .gtree-dir', '.gf');
  // A working-tree file reads U while untracked, and says when its changes are staged. The path
  // is the row's one control, and a click anywhere on the row opens the diff; a working-tree
  // row's buttons sit beside it. The control covers the letter, so its tooltip names the letter.
  const fileRow = (f, short) => {
    const row = el('div', 'gf');
    row.dataset.path = f.path;
    const status = f.untracked ? 'U' : f.status;
    const index = f.staged ? (f.unstaged ? 'partly staged' : 'staged') : '';
    // The link's name says the letter's word, so the letter stays out of the accessibility tree.
    const badge = statusBadge(status); badge.setAttribute('aria-hidden', 'true');
    row.appendChild(badge);
    const path = filePath(f, short);
    if (index) { path.appendChild(document.createTextNode(' ')); path.appendChild(el('span', 'gf-index', index)); }
    const link = row.appendChild(el('a', 'gf-open'));
    rowLink(link, f.path.isWellFormed() && diffHash(ctx, f),
      (status ? badge.title + ' ' : '') + f.path + (f.old_path ? ' from ' + f.old_path : '') + (index ? ', ' + index : ''), () => open(ctx, files.indexOf(f)));
    if (status) link.title = badge.title + (index ? ', ' + index : '');
    link.appendChild(path);
    // The row opens the diff, so its paths copy from buttons of their own, over the row's link.
    const copies = row.appendChild(el('span', 'gf-copy'));
    if (f.old_path) copyButton(copies, 'old path', f.old_path);
    copyButton(copies, 'path', f.path);
    row.appendChild(fileCounts(f));
    if (actions) { const acts = actions(f); if (acts) row.appendChild(acts); }
    return row;
  };
  const folderNote = (d) => {
    const under = treeFiles(d);
    if (truncated) return plural(under.length + '+', 'file');
    let add = 0, del = 0;
    for (const f of under) { add += f.additions || 0; del += f.deletions || 0; }
    return plural(under.length, 'file') + ' · +' + add + ' −' + del;
  };
  const paint = () => {
    body.innerHTML = '';
    for (const b of view.children) b.setAttribute('aria-pressed', String(b.textContent === mode));
    if (!files.length) { body.appendChild(el('div', 'muted gf-note', 'no files differ')); return; }
    if (mode === 'tree') body.appendChild(treeView(buildTree(files), (f) => fileRow(f, true), folderNote, false));
    else for (const f of files) body.appendChild(fileRow(f, false));
    stop(body.querySelector('.gf-open, .gtree-dir'));
  };
  for (const m of ['list', 'tree']) {
    const b = el('button', 'mini', m); b.title = m === 'tree' ? 'the files under their folders' : 'every file on one row';
    b.onclick = () => { mode = m; remember(FILES_VIEW_KEY, m); paint(); };
    view.appendChild(b);
  }
  paint();
  return root;
}
// The path, or in a tree the file's own name; a rename keeps its old path, shortened too
// when it sat in the same folder. A long path wraps after a slash, not inside a name.
// `copy` makes each path copy on a click.
function filePath(f, short, copy = false) {
  const p = el('span', 'gf-path');
  const dir = (s) => s.slice(0, s.lastIndexOf('/') + 1), base = (s) => s.slice(s.lastIndexOf('/') + 1);
  // Each folder with its slash, and the name, is a box that breaks inside only when wider than the line.
  const wrapping = (host, text, what, path) => {
    const parts = text.split('/');
    const into = copy ? host.appendChild(copyText(what, path, '')) : host;
    parts.forEach((part, i) => into.appendChild(el('span', 'gf-seg', i < parts.length - 1 ? part + '/' : part)));
    return host;
  };
  if (f.old_path) {
    const old = wrapping(el('span', 'muted'), short && dir(f.old_path) === dir(f.path) ? base(f.old_path) : f.old_path, 'old path', f.old_path);
    old.appendChild(document.createTextNode(' → '));
    p.appendChild(old);
  }
  wrapping(p, short ? base(f.path) : f.path, 'path', f.path);
  return p;
}
function fileCounts(f) {
  const counts = el('span', 'gf-counts');
  if (f.binary) counts.appendChild(el('span', 'muted', 'binary'));
  else if (f.status) {
    counts.appendChild(el('span', 'add', '+' + f.additions));
    counts.appendChild(el('span', 'del', ' −' + f.deletions));
  }
  return counts;
}

// A search box's `regex` control: while it is pressed, git reads the box's text as a pattern. A mouse
// press leaves the focus in the field, where Enter searches and a picker keeps its typed text.
function regexControl(changed) {
  let on = false;
  const button = el('button', null, 'regex'); button.type = 'button';
  button.setAttribute('aria-pressed', 'false');
  button.onmousedown = (e) => e.preventDefault();
  button.onclick = () => { on = !on; button.setAttribute('aria-pressed', String(on)); changed?.(); };
  return { button, on: () => on };
}

// A compare picker: typed text searched as you type (/api/git/search lists matching
// branches, tags and commits), one picked by click or Enter; Enter on free text keeps it
// as the revision for the server to verify. The results render into `listHost`, a
// full-width strip under the picker row the two pickers share. `fixed` choices (the
// working tree) come first whenever the text matches their label. With `regex` pressed the
// list holds commits alone, and Enter picks only a row the arrow keys reached.
function gitPicker(name, initial, onPick, listHost, fixed) {
  const root = el('div', 'gpick');
  const input = el('input', 'field');
  input.placeholder = name + ': branch, tag, sha…';
  input.setAttribute('aria-label', name);
  input.autocomplete = 'off';
  // `value` is the pick the field shows, null once text is typed; `picked` is the last pick made.
  let value = initial || null, picked = value;
  if (value) input.value = value.label;
  // The text is a search only once typed: a picked label opens the full list again.
  const query = () => value ? '' : input.value.trim();
  // A combobox: the list is a listbox, and the input names the option the arrow keys reached.
  const list = el('div', 'gpick-list'); list.id = 'gpick-' + name;
  list.tabIndex = -1; // a scroller is a Tab stop; the field's arrow keys move through the list
  list.setAttribute('role', 'listbox'); list.setAttribute('aria-label', name + ' choices');
  input.setAttribute('role', 'combobox'); input.setAttribute('aria-controls', list.id);
  input.setAttribute('aria-expanded', 'false');
  // `opened` holds from the search that opens the list, before its answer shows, until the close.
  let items = [], active = -1, request = 0, timer = null, opened = false;
  const regex = regexControl(() => { if (opened) search(); });
  const show = () => { listHost.innerHTML = ''; listHost.appendChild(list); input.setAttribute('aria-expanded', 'true'); };
  // The reached option reads selected and scrolls into the list's view.
  const reach = (i) => {
    active = i;
    items.forEach((it, k) => { it.node.classList.toggle('on', k === i); it.node.setAttribute('aria-selected', String(k === i)); });
    if (i < 0) { input.removeAttribute('aria-activedescendant'); return; }
    input.setAttribute('aria-activedescendant', items[i].node.id);
    items[i].node.scrollIntoView({ block: 'nearest' });
  };
  // A note row (no match, more, an error) is an option that cannot be picked.
  const note = (cls, text) => { const n = el('div', 'ac-item ' + cls, text); n.setAttribute('role', 'option'); n.setAttribute('aria-disabled', 'true'); return n; };
  // Closing drops the search still pending or in flight, so neither can reopen the list.
  const close = () => {
    opened = false; clearTimeout(timer); request++; list.remove(); list.innerHTML = ''; items = []; active = -1;
    input.setAttribute('aria-expanded', 'false'); input.removeAttribute('aria-activedescendant');
    // With nothing chosen the field shows the last pick again, never a revision not applied.
    if (!value) { value = picked; input.value = picked ? picked.label : ''; }
  };
  const choose = (v) => { value = picked = v; input.value = v.label; close(); onPick(v); };
  const paint = (d) => {
    list.innerHTML = ''; items = [];
    const q = query().toLowerCase();
    for (const f of regex.on() ? [] : fixed || []) if (f.label.includes(q)) items.push({ rev: f.rev, label: f.label, node: (() => { const o = el('div', 'ac-item'); o.appendChild(el('span', 'gref wt', f.label)); return o; })() });
    for (const r of d.refs) items.push({ rev: r.full, label: r.name, node: (() => { const o = el('div', 'ac-item'); o.appendChild(refBadge(r)); o.appendChild(el('span', 'muted mono', ' ' + r.sha.slice(0, 7))); return o; })() });
    for (const c of d.commits) items.push({ rev: c.sha, label: shortLabel(c), node: (() => { const o = el('div', 'ac-item'); o.appendChild(el('span', 'mono', c.short)); o.appendChild(el('span', null, ' ' + c.subject)); o.appendChild(el('span', 'muted', ' · ' + c.when)); return o; })() });
    items.forEach((it, i) => {
      it.node.id = list.id + '-' + i; it.node.setAttribute('role', 'option');
      it.node.onmousedown = (e) => { e.preventDefault(); choose(it); }; list.appendChild(it.node);
    });
    if (!items.length) list.appendChild(note('more-note', regex.on() ? '(no match)' : '(no match: Enter keeps the text as the revision)'));
    else if (d.truncated) list.appendChild(note('more-note', '… more; type to narrow'));
    show(); reach(-1);
  };
  const search = async () => {
    opened = true; clearTimeout(timer);
    const n = ++request;
    let d;
    try { d = await getJSON('/api/git/search?q=' + encodeURIComponent(query()) + (regex.on() ? '&regex=1' : '')); }
    catch (e) { if (n === request) { list.innerHTML = ''; items = []; list.appendChild(note('err', e.message)); show(); reach(-1); } return; }
    if (n !== request || !root.isConnected) return;
    paint(d);
  };
  input.oninput = () => { value = null; clearTimeout(timer); timer = setTimeout(search, 150); };
  input.onfocus = () => { if (!list.isConnected) search(); };
  // The field and its control share the focus: text that picks nothing goes when it leaves both.
  input.onblur = regex.button.onblur = (e) => { if (e.relatedTarget !== input && e.relatedTarget !== regex.button) setTimeout(close, 150); };
  regex.button.onkeydown = (e) => { if (e.key === 'Escape' && opened) { e.preventDefault(); close(); } };
  input.onkeydown = (e) => {
    if (composing(e)) return;
    if (e.key === 'ArrowDown' && !list.isConnected) { e.preventDefault(); search(); }
    else if (e.key === 'ArrowDown' && items.length) { e.preventDefault(); reach((active + 1) % items.length); }
    else if (e.key === 'ArrowUp' && items.length) { e.preventDefault(); reach((active - 1 + items.length) % items.length); }
    else if (e.key === 'Escape') { e.preventDefault(); close(); }
    else if (e.key === 'Enter') {
      e.preventDefault();
      if (active >= 0) choose(items[active]);
      else if (!regex.on()) { const t = input.value.trim(); if (t) choose({ rev: t, label: t }); }
    }
  };
  root.append(input, regex.button);
  return { root, get: () => value, set: (v) => { value = picked = v; input.value = v ? v.label : ''; } };
}

// The refs, the working tree, and why the server refuses writes to it now.
const readGit = () => Promise.all([getJSON('/api/git/refs'), getJSON('/api/git/worktree'), getJSON('/api/git/refusal')]);

async function renderGit(gen, link = [], query = new URLSearchParams()) {
  const [refsData, wtData, refusalData] = await readGit();
  if (gen !== undefined && gen !== routeGen) return; // superseded: don't paint
  view.innerHTML = '';
  const app = el('div', 'git-app'); view.appendChild(app);
  let refs = refsData.refs, head = refsData.head, wt = wtData, remotes = refsData.remotes, refusal = refusalData.refusal;
  const selectedRefs = () => refs.filter(r => gitState.groupOn[r.kind] && !gitState.refOff.has(r.full));

  // -- toolbar: the ref filter, the compare toggle, the refresh, the counts -----------
  const bar = el('div', 'git-bar page-pad row wrap'); app.appendChild(bar);
  const refsBtn = el('button', 'git-refs', 'Refs');
  const compareBtn = el('button', null, 'Compare');
  // A phone's ‹ Graph hides the compare panel and keeps the compare; Show Compare brings it back.
  const showBtn = el('button', 'git-show', 'Show Compare');
  const reloadBtn = el('button'); reloadBtn.appendChild(icon('refresh')); reloadBtn.title = 'refresh: re-read the refs, the graph and the working tree';
  reloadBtn.setAttribute('aria-label', 'refresh');
  const counts = el('span', 'muted git-counts');
  bar.append(refsBtn, compareBtn, showBtn, reloadBtn, counts);
  // A field and the buttons that act on it wrap as one group.
  const together = (...controls) => { const g = el('span', 'git-group'); for (const c of controls) g.appendChild(c); return g; };

  // A button that writes to the checkout waits for what it acts on (`ready`), and closes with the server's
  // reason while a session is live here. `field()` takes the focus that the button drops as it closes.
  const writeButton = (button, title, field, ready = () => true) => {
    button.dataset.write = '';
    button.sync = () => { disableButton(button, !!refusal || !ready(), field()); button.title = refusal || title; };
    button.sync();
  };

  // -- your branch: switch to one, start one at HEAD, review one ----------------------
  const branchRow = el('span', 'row git-branch');
  const branchSel = el('select', 'field'); branchSel.title = 'the branch to switch to or review; a remote-tracking ref is for review';
  const switchBtn = el('button', null, 'Switch');
  const reviewBtn = el('button', null, 'Review…');
  reviewBtn.title = 'start a review session over this branch: /review <branch> in the new-work composer';
  const newName = el('input', 'field'); newName.placeholder = 'new branch…';
  const createBtn = el('button', null, 'Create');
  // Create waits for a name, Switch for another local branch. A remote-tracking ref (a fetched pull
  // request among them) reviews only. `keep` names the ref to leave selected after a re-read.
  writeButton(createBtn, 'create the branch at HEAD and check it out', () => newName, () => !!newName.value.trim());
  const isLocal = () => branchSel.selectedOptions[0]?.dataset.kind === 'branch';
  writeButton(switchBtn, 'check this branch out (git switch); refused while a session is live here or local changes would be lost',
    () => branchSel, () => !!branchSel.value && isLocal() && branchSel.value !== head.branch);
  const gateBranch = () => { switchBtn.sync(); reviewBtn.disabled = !branchSel.value; };
  const paintBranches = (keep) => {
    branchSel.textContent = '';
    // A detached HEAD leads the list, so it never names a branch you are not on.
    if (head.sha && !head.branch) {
      const o = el('option', null, 'HEAD (detached at ' + head.sha.slice(0, 7) + ')'); o.value = '';
      branchSel.appendChild(o);
    }
    for (const [kind, label] of [['branch', 'branches'], ['remote', 'remote-tracking']]) {
      const rows = refs.filter(r => r.kind === kind && !r.name.endsWith('/HEAD'));
      if (!rows.length) continue;
      const group = el('optgroup'); group.label = label;
      for (const r of rows) {
        const o = el('option', null, r.name); o.value = r.name; o.dataset.kind = kind;
        if (keep ? r.name === keep : kind === 'branch' && r.name === head.branch) o.selected = true;
        group.appendChild(o);
      }
      branchSel.appendChild(group);
    }
    gateBranch();
  };
  branchSel.onchange = gateBranch;
  reviewBtn.onclick = () => { handToNewWork({ task: '/review ' + branchSel.value }); location.hash = '#/'; };
  branchRow.appendChild(together(branchSel, switchBtn, reviewBtn));
  branchRow.appendChild(together(newName, createBtn));
  bar.appendChild(branchRow);

  // -- your remotes: fetch one's branches, or one pull request, into its remote-tracking refs.
  // Nothing is merged and no branch of yours moves. A press sends the URL shown, and the server
  // fetches from no other.
  const fetchRow = el('span', 'row git-branch git-fetch');
  const remoteSel = el('select', 'field'); remoteSel.title = 'the remote to fetch from';
  const remoteUrl = el('span', 'muted git-counts');
  const fetchBtn = el('button', null, 'Fetch');
  fetchBtn.title = "fetch this remote's branches into <remote>/<branch>; nothing is merged, no branch of yours moves, tags and submodules are left alone";
  const pullNum = el('input', 'field'); pullNum.placeholder = 'PR #'; pullNum.inputMode = 'numeric';
  pullNum.title = 'a pull request number on this remote';
  const pullBtn = el('button', null, 'Fetch PR');
  pullBtn.title = "fetch that pull request (the remote's refs/pull/<number>/head) into <remote>/pr/<number>, then Review or Compare it";
  // The number typed, '#' allowed before it; 0, and Fetch PR waits, until it is a whole number above zero.
  const pullNumber = () => { const t = pullNum.value.trim().replace(/^#/, ''); return /^\d+$/.test(t) ? Number(t) : 0; };
  const gatePull = () => { pullBtn.disabled = !pullNumber(); };
  const shownUrl = () => remotes.find(r => r.name === remoteSel.value)?.url || '';
  const paintRemotes = () => {
    const kept = remoteSel.value;
    remoteSel.textContent = '';
    for (const r of remotes) { const o = el('option', null, r.name); o.value = r.name; if (r.name === kept) o.selected = true; remoteSel.appendChild(o); }
    fetchRow.hidden = !remotes.length;
    remoteSel.onchange();
  };
  remoteSel.onchange = () => { const url = shownUrl(); remoteUrl.textContent = url && 'from ' + url; };
  for (const x of [together(remoteSel, fetchBtn), together(pullNum, pullBtn), remoteUrl]) fetchRow.appendChild(x);
  bar.appendChild(fetchRow);

  const body = el('div', 'git-body'); app.appendChild(body);
  const graph = el('div', 'git-graph'); body.appendChild(graph);
  body.appendChild(resizeHandle(graph, {
    label: 'Graph width', key: 'a6-git-graph-w', property: '--git-graph-w',
    min: rem => 20 * rem, max: rem => body.getBoundingClientRect().width - 16.25 * rem,
  }));
  const side = el('div', 'git-side'); body.appendChild(side);

  const {closeDiff, showDiff} = gitDiffViewer(body);

  // -- the graph -------------------------------------------------------------------
  // A commit's refs as its row and its panel badge them; a detached HEAD's commit reads HEAD.
  const commitRefs = (c) => orderedRefs((c.sha === head.sha && !head.branch ? [{ name: 'HEAD', kind: 'head', head: true }] : []).concat(c.refs));
  // The full name of a ref a commit carries; none for a detached HEAD.
  const fullRef = (r) => refs.find(ref => ref.name === r.name && ref.kind === r.kind)?.full;
  // `selected` reads current; `anchor` is the commit opened last, the start of a Shift+click range,
  // and `opened` its commit as the panel read it.
  let commits = [], tips = null, hasMore = false, selected = null, anchor = null, opened = null, loadError = '';
  let compared = null, compareTips = [], walkTips = [], graphPage = null; // see showCompared
  // A compare that opens scrolls its head row into view at the next paint: { sha, top }, where
  // `top` is the graph's scroll offset when the compare started, to tell a reader's scroll.
  let reveal = null;
  // The graph scrolls in its own box, or with the page on a phone.
  const graphScroller = () => phoneLayout.matches ? document.scrollingElement : graph;
  const settle = rovingRows(graph, '.gc-row', '.gc-entry');
  // The selected row reads current, and Tab enters the graph there.
  const markRow = (sha) => {
    let hit = null;
    for (const r of graph.querySelectorAll('.gc-row')) {
      const on = r.dataset.sha === sha;
      if (on) { r.setAttribute('aria-current', 'true'); hit = r; } else r.removeAttribute('aria-current');
    }
    if (hit) settle(hit);
    return hit;
  };
  const graphUrl = (skip) => {
    const revs = tips === null ? selectedRefs().map(r => r.full).concat(head.sha ? ['HEAD'] : [], compareTips) : tips;
    const params = (revs.length ? revs : ['']).map(r => 'refs=' + encodeURIComponent(r));
    params.push('skip=' + skip);
    return '/api/git/graph?' + params.join('&');
  };
  // The loaded commits reachable from `sha`. The walk is in topological order, so every commit
  // on a path between two loaded commits is loaded too.
  const reachable = (sha, bySha) => {
    const seen = new Set(), todo = [sha];
    while (todo.length) {
      const s = todo.pop();
      if (seen.has(s) || !bySha.has(s)) continue;
      seen.add(s); todo.push(...bySha.get(s).parents);
    }
    return seen;
  };
  // The loaded commits Compare counts: those reachable from one end but not both. The loaded
  // rows are a prefix of the topological order, so the walk among them is exact.
  const countedCommits = () => {
    const r = compared?.range;
    if (!r) return new Set();
    const bySha = new Map(commits.map(c => [c.sha, c]));
    const fromBase = reachable(r.base, bySha), fromHead = reachable(r.head, bySha);
    return new Set(commits.filter(c => fromBase.has(c.sha) !== fromHead.has(c.sha)).map(c => c.sha));
  };
  // While comparing, a row reads its part: the base, the head, or a counted commit. Badges show
  // it, and the row's description says it.
  const markCompared = (row, sha, counted) => {
    if (!compared) return;
    const inRange = sha === GIT_WORKTREE ? compared.head === sha : counted.has(sha);
    const ends = ['base', 'head'].filter(end => compared[end] === sha);
    row.classList.toggle('compared', inRange);
    row.querySelector('.gc-subj').prepend(...ends.map(end => el('span', 'gc-end', end)));
    const says = ends.map(end => 'compare ' + end).concat(inRange ? ['in the compared range'] : []);
    if (says.length) row.setAttribute('aria-description', says.join(', '));
  };
  // A highlight that the unloaded pages cut short says so: an end not loaded, or the count of
  // compared commits loaded so far.
  const compareNote = (counted) => {
    const r = compared?.range;
    if (!r || !hasMore) return '';
    const below = ['base', 'head'].filter(end => !commits.some(c => c.sha === r[end]));
    if (below.length) return 'the ' + below.join(' and the ') + (below.length > 1 ? ' are' : ' is') + ' below the loaded commits: Load more';
    const total = r.ahead + r.behind;
    return counted.size < total ? counted.size + ' of ' + total + ' compared commits are loaded: Load more' : '';
  };
  const paintGraph = () => {
    // A repaint keeps the focus on the row that held it.
    const focused = graph.contains(document.activeElement) ? document.activeElement.dataset.sha : '';
    // Read before the rows change: a shorter graph would clamp the offset.
    const unscrolled = reveal && graphScroller().scrollTop === reveal.top;
    graph.innerHTML = '';
    // The working tree tops the graph as a commit whose parent is HEAD.
    const dirty = wt.files.length > 0;
    const counted = countedCommits();
    const lays = gitLayout(dirty ? [{ sha: GIT_WORKTREE, parents: head.sha ? [head.sha] : [] }, ...commits] : commits);
    let cols = 1;
    for (const l of lays) cols = Math.max(cols, l.before.length, l.after.length, l.column + 1);
    cols = Math.min(cols, GIT_COLUMNS_MAX);
    if (dirty) {
      const row = el('a', 'gc-row gc-wt');
      row.dataset.sha = GIT_WORKTREE;
      row.appendChild(gitColumnsSvg(lays.shift(), cols, 'wt', false));
      const n = plural(wt.total, 'uncommitted file');
      const subj = el('div', 'gc-subj');
      subj.appendChild(el('span', 'gc-text', 'Working tree · ' + n));
      row.appendChild(subj);
      rowLink(row, '#/git/worktree', 'working tree, ' + n, () => showWorktree(), () => pickRange(GIT_WORKTREE));
      markCompared(row, GIT_WORKTREE, counted);
      graph.appendChild(row);
    }
    commits.forEach((c, i) => {
      const row = el('a', 'gc-row');
      row.dataset.sha = c.sha;
      row.appendChild(gitColumnsSvg(lays[i], cols, c.is_merge ? 'merge' : '', c.sha === head.sha));
      const subj = el('div', 'gc-subj');
      // The row shows its first ref and counts the rest; its name and the commit panel list them all.
      const named = commitRefs(c);
      if (named.length) subj.appendChild(refBadge(named[0]));
      if (named.length > 1) {
        const more = el('span', 'gref more', '+' + (named.length - 1)); more.title = named.slice(1).map(r => r.name).join(', ');
        subj.appendChild(more);
      }
      subj.appendChild(el('span', 'gc-text', c.subject));
      row.appendChild(subj);
      row.appendChild(el('span', 'gc-author muted', c.author));
      row.appendChild(el('span', 'gc-when muted mono', c.when));
      row.appendChild(el('span', 'gc-sha muted mono', c.short));
      rowLink(row, '#/git/commit/' + c.sha, named.map(r => r.name).concat(c.subject, c.author, c.when, c.short).join(', '),
        () => showCommit(c.sha), () => pickRange(c.sha, c));
      markCompared(row, c.sha, counted);
      // The row is a link, so its copy button sits beside it in one entry.
      const entry = graph.appendChild(el('div', 'gc-entry'));
      entry.appendChild(row);
      copyButton(entry, 'commit hash', c.sha);
    });
    if (loadError) graph.appendChild(el('div', 'empty err', 'error: ' + loadError)).setAttribute('role', 'alert');
    else if (!commits.length) graph.appendChild(el('div', 'empty', refs.length && !selectedRefs().length ? 'no refs selected' : 'no commits yet'));
    if (hasMore) {
      // The next page waits on a disabled button; the focus it held goes to the first row it adds.
      const more = el('button', 'git-more', 'Load more');
      more.onclick = async () => {
        const had = document.activeElement === more, from = commits.length;
        more.disabled = true; more.textContent = 'Loading…';
        await loadGraph(false);
        if (had) (commits[from] ? graph.querySelector('[data-sha="' + commits[from].sha + '"]') : graph.querySelector('.git-more'))?.focus();
      };
      graph.appendChild(more);
    }
    if (!markRow(selected)) settle(graph.querySelector('.gc-row'));
    if (focused) graph.querySelector('.gc-row[data-sha="' + focused + '"]')?.focus({ preventScroll: true });
    if (unscrolled) graph.querySelector('.gc-row[data-sha="' + reveal.sha + '"]')?.scrollIntoView({ block: 'nearest' });
    reveal = null;
    const count = plural(hasMore ? commits.length + '+' : commits.length, 'commit');
    counts.textContent = [loadError ? '' : count, selectedRefs().length + ' of ' + refs.length + ' refs', compareNote(counted)].filter(Boolean).join(' · ');
  };
  // While a page loads, the graph reads busy and, past a moment, dims. A first page that fails
  // reads as the error in the graph; a later one keeps the rows it has and raises a toast.
  const loadGraph = (reset) => {
    if (reset) { commits = []; tips = null; hasMore = false; loadError = ''; walkTips = compareTips; }
    graph.setAttribute('aria-busy', 'true');
    const page = getJSON(graphUrl(commits.length)).then(d => {
      if (page !== graphPage || !app.isConnected) return;
      commits = commits.concat(d.commits); tips = d.tips; hasMore = d.has_more;
    }, e => {
      if (page !== graphPage || !app.isConnected) return;
      if (reset) loadError = e.message; else toast(e.message, true);
    }).then(() => {
      if (page !== graphPage || !app.isConnected) return;
      graph.setAttribute('aria-busy', 'false'); paintGraph();
    });
    graphPage = page;
    return page;
  };
  // Compare's ends ({ base, head, range, tips }) or null; `tips` are the ends that are commits.
  // Every fresh walk of the graph starts from them too, so one outside the selected refs shows;
  // `walkTips` are those the last fresh walk started from. The graph walks again for an end
  // neither loaded nor walked, and when the last walk started from a commit Compare has left;
  // otherwise it repaints, or a page in flight does.
  const showCompared = (next) => {
    compared = next;
    compareTips = next?.tips || [];
    const loaded = new Set(commits.map(c => c.sha));
    if (!graphPage || compareTips.some(s => !loaded.has(s) && !walkTips.includes(s)) || walkTips.some(s => !compareTips.includes(s))) {
      return loadGraph(true);
    }
    if (graph.getAttribute('aria-busy') === 'false') paintGraph();
    return graphPage;
  };
  // ↻: the refs, the working tree and the graph again; an open commit panel stays, an
  // open working-tree panel is painted afresh. ↻ waits until they are in, keeping its focus.
  const reload = async (keep) => {
    const had = document.activeElement === reloadBtn;
    reloadBtn.disabled = true;
    try {
      const [r, w, now] = await readGit();
      if (!app.isConnected) return;
      refs = r.refs; head = r.head; wt = w; remotes = r.remotes;
      setRefusal(now.refusal);
      paintBranches(typeof keep === 'string' ? keep : '');
      paintRemotes();
      if (selected === GIT_WORKTREE) showWorktree();
      await loadGraph(true);
    } catch (e) { toast(e.message, true); }
    finally {
      reloadBtn.disabled = false;
      if (had && document.activeElement === document.body) reloadBtn.focus();
    }
  };
  reloadBtn.onclick = reload;
  // One write, then the page re-reads what git now holds.
  const GIT_WRITES = {
    stage: '/api/git/stage', unstage: '/api/git/unstage', discard: '/api/git/discard',
    commit: '/api/git/commit', branch: '/api/git/branch', switch: '/api/git/switch',
  };
  // Keep the editor when staging repaints the working tree.
  const msg = el('textarea', 'field'); msg.setAttribute('aria-label', 'Commit message');
  const gitWrite = async (verb, body) => {
    try {
      const d = await postJSON(GIT_WRITES[verb], body);
      if (verb === 'switch' || (verb === 'commit' && body.message === msg.value)) msg.value = '';
      toast(d.message || verb); await reload();
    }
    catch (e) { toast(e.message, true); if (e.status === 409) setRefusal(e.message); }
  };
  // A fetch can take a network's time: its two buttons wait, the pressed one saying so. A
  // fetched pull request is left selected, so Review is the next click.
  fetchBtn.dataset.room = pullBtn.dataset.room = 'Fetching…';
  const gitFetch = async (pull) => {
    const remote = remoteSel.value, url = shownUrl(), button = pull ? pullBtn : fetchBtn, label = button.textContent;
    const had = document.activeElement === button;
    fetchBtn.disabled = pullBtn.disabled = true; button.textContent = 'Fetching…';
    try {
      const d = await postJSON('/api/git/fetch', pull ? { remote, url, pull } : { remote, url });
      toast(d.message || 'fetched');
      await reload(pull ? remote + '/pr/' + pull : '');
    } catch (e) {
      toast(e.message, true);
      // The remote's URL is no longer the one shown: show it, and keep the number for the next press.
      if (e.status === 409) { if (pull) pullNum.value ||= pull; await reload(); }
    }
    button.textContent = label; fetchBtn.disabled = false; gatePull();
    if (had && document.activeElement === document.body) (button.disabled ? pullNum : button).focus();
  };
  fetchBtn.onclick = () => gitFetch(0);
  pullBtn.onclick = () => { const n = pullNumber(); pullNum.value = ''; gitFetch(n); };
  pullNum.oninput = gatePull;
  pullNum.onkeydown = (e) => { if (e.key === 'Enter' && !composing(e)) { e.preventDefault(); pullBtn.click(); } };
  // Switch disables itself once its branch is checked out; the focus it held goes to the branch list.
  switchBtn.onclick = async () => {
    const had = document.activeElement === switchBtn;
    await gitWrite('switch', { name: branchSel.value });
    if (had && document.activeElement === document.body) branchSel.focus();
  };
  // The focus moves to the name field before Create disables itself to wait for the next name.
  createBtn.onclick = () => { const name = newName.value.trim(); newName.value = ''; newName.focus(); createBtn.sync(); gitWrite('branch', { name }); };
  newName.oninput = createBtn.sync;
  newName.onkeydown = (e) => { if (e.key === 'Enter' && !composing(e)) { e.preventDefault(); createBtn.click(); } };
  paintBranches();
  paintRemotes();
  gatePull();

  // -- a session that is live in this checkout ----------------------------------------
  // The reason stands once, under the toolbar; a phone's working-tree panel covers that, and shows it.
  const reason = el('div', 'refusals muted');
  const sayRefusal = () => {
    const box = phoneLayout.matches && side.querySelector('.git-commit');
    if (box) box.before(reason); else bar.appendChild(reason);
    paintRefusals(reason, app.querySelectorAll('[data-write]'), b => !!refusal && (!box || side.contains(b)));
  };
  const setRefusal = (words) => {
    if (words === refusal) return;
    refusal = words;
    for (const button of app.querySelectorAll('[data-write]')) button.sync();
    sayRefusal();
  };
  sayRefusal();
  new MutationObserver(sayRefusal).observe(side, { childList: true });
  phoneLayout.addEventListener('change', sayRefusal);
  const askRefusal = async () => {
    if (document.hidden) return;
    try { const { refusal: words } = await getJSON('/api/git/refusal'); if (app.isConnected) setRefusal(words); }
    catch (_) {} // the next poll asks again
  };
  const poll = setInterval(askRefusal, HUB_POLL_MS);
  document.addEventListener('visibilitychange', askRefusal);
  live = { close() {
    clearInterval(poll);
    document.removeEventListener('visibilitychange', askRefusal);
    phoneLayout.removeEventListener('change', sayRefusal);
  } };

  // -- the side panel: a commit, or the compare --------------------------------------
  // A phone's panel covers the graph; ‹ Graph closes it with its address, and the focus it held goes
  // to the graph, once its first page is in. A compare hides and keeps its address: the graph
  // highlights it, and Close Compare ends it.
  const emptySide = () => {
    side.replaceChildren(el('div', 'empty', 'click a commit for its files and diff, or Compare for any two revisions'));
    side.classList.remove('open');
  };
  // The end of a comparison ends its link: Compare opens it again without the file that the link
  // named. A review's panel stays, since it says what is compared.
  const endCompare = () => {
    const panel = compareQuery.get('panel');
    compareQuery = new URLSearchParams(panel === null ? {} : {panel});
    return showCompared(null);
  };
  const closeCompare = () => {
    emptySide(); compareBtn.textContent = 'Compare';
    setViewHash('#/git');
    return endCompare();
  };
  const sideHead = (title) => {
    const comparing = title === 'Compare';
    compareBtn.textContent = comparing ? 'Close Compare' : 'Compare';
    if (!comparing && compared) endCompare();
    const h = el('div', 'git-side-head row');
    const back = el('button', 'mini git-back');
    back.append(icon('back'), ' Graph');
    back.onclick = async () => {
      const had = document.activeElement === back;
      if (comparing) side.classList.remove('open');
      else { selected = null; markRow(null); emptySide(); setViewHash('#/git'); }
      if (!had) return;
      if (!graph.querySelector('.gc-row')) await graphPage;
      if (document.activeElement === back || document.activeElement === document.body) {
        (graph.querySelector('.gc-row[tabindex="0"]') || compareBtn).focus();
      }
    };
    const heading = el('h3', null, title); heading.tabIndex = -1;
    h.appendChild(back); h.appendChild(heading);
    return h;
  };
  const openSide = () => side.classList.add('open');
  // The focused control when the side panel holds it, else null.
  const focusInSide = () => { const a = document.activeElement; return a && side.contains(a) ? a : null; };
  // A panel painted over one that held the focus, or a phone's panel opening over the focused
  // control, takes the focus. Call keepFocus() before painting, then what it returns, given the
  // control to focus; without one, or when it is disabled, the heading takes it.
  const keepFocus = () => {
    const held = !!focusInSide();
    return (to) => {
      const a = document.activeElement;
      const covered = a && a !== document.body && !side.contains(a) && getComputedStyle(side).position === 'fixed';
      if (held || covered) (to && !to.disabled ? to : side.querySelector('.git-side-head h3')).focus();
    };
  };
  // The query of the comparison's own link; a pick empties it, and endCompare() keeps its panel.
  let compareQuery = link[0] === 'compare' ? query : new URLSearchParams();
  const setCompare = (which, v) => { compareQuery = new URLSearchParams(); gitState.compare[which] = v; showCompare(); };
  // The file that the view's address names opens over the view. The address first becomes the one
  // the file has in the view, so Back meets one spelling of it.
  const openLinked = (ctx, host) => {
    if (ctx.linked) { setViewHash(diffHash(ctx, ctx.linked), true); return showDiff(ctx, ctx.files.indexOf(ctx.linked)); }
    const path = ctx.query.get('path');
    if (path) host.appendChild(noDiff(ctx, path));
  };
  // Set a view's address. A link gives its query, and its address takes the place of the one it was
  // written with; a click gives null, and adds an entry.
  const viewHash = (address, link) => setViewHash(address + (link?.size ? '?' + link : ''), !!link);
  // The working tree's panel: no message; HEAD is the base every file diffs against. A write
  // repaints it, and the focus goes to the row of the file the write acted on. `link` is the query
  // of the address that opened it, null for a click.
  const showWorktree = (link = null) => {
    closeDiff();
    selected = anchor = GIT_WORKTREE;
    const ctx = diffContext({holder: 'The working tree', address: '#/git/worktree', base: wt.base, head: GIT_WORKTREE},
      wt, link || new URLSearchParams());
    viewHash(ctx.address, link);
    markRow(GIT_WORKTREE);
    const held = focusInSide(), path = held?.closest('.gf')?.dataset.path;
    const refocus = keepFocus();
    side.innerHTML = '';
    side.appendChild(sideHead('Working tree'));
    const pad = el('div', 'gd page-pad'); side.appendChild(pad);
    const kv = el('div', 'kv gd-meta');
    kv.appendChild(el('span', 'k', 'base'));
    const base = el('span', 'v');
    if (head.sha) {
      const b = el('button', 'mini mono', wt.base.slice(0, 7)); b.title = wt.base;
      b.onclick = () => showCommit(wt.base);
      base.appendChild(b); copyButton(base, 'commit hash', wt.base);
      base.appendChild(el('span', 'muted', 'HEAD' + (head.branch ? ' (' + head.branch + ')' : '')));
    } else base.appendChild(el('span', 'muted', 'the empty tree: no commits yet'));
    kv.appendChild(base);
    pad.appendChild(kv);
    const acts = el('div', 'row wrap gd-actions');
    const asHead = el('button', 'mini', 'Set as head'); asHead.onclick = () => setCompare('head', GIT_WORKTREE_PICK);
    acts.appendChild(asHead);
    pad.appendChild(acts);
    // Your own hands on the index: stage and unstage by file, discard one file's unstaged
    // edits after a confirm, commit what is staged. Nothing here touches an untracked file.
    const staged = wt.staged;
    const commitBox = el('div', 'row git-commit');
    msg.placeholder = staged ? 'commit message for ' + plural(staged, 'file') + ' staged…' : 'commit message…';
    // Commit staged waits for staged files and a message.
    const commitBtn = el('button', 'primary', 'Commit staged');
    writeButton(commitBtn, staged ? '' : 'Nothing staged', () => msg, () => !!staged && !!msg.value.trim());
    msg.oninput = commitBtn.sync;
    commitBtn.onclick = () => gitWrite('commit', { message: msg.value });
    commitBox.appendChild(msg); commitBox.appendChild(commitBtn);
    pad.appendChild(commitBox);
    const fileActions = (f) => {
      const row = el('span', 'gf-acts');
      const add = (act, label, title, run) => {
        const b = el('button', 'mini', label); b.dataset.act = act;
        b.onclick = run;
        row.appendChild(b);
        writeButton(b, title, () => row.closest('.gf')?.querySelector('.gf-open'));
      };
      if (f.unstaged || f.untracked) add('stage', 'Stage', 'add this file to the index (git add)', () => gitWrite('stage', { paths: [f.path] }));
      if (f.staged) add('unstage', 'Unstage', 'take this file out of the index; its content stays (git restore --staged)', () => gitWrite('unstage', { paths: [f.path] }));
      if (f.unstaged && !f.untracked) add('discard', 'Discard…', 'restore this file from the index, dropping its unstaged edits (git restore)', async () => {
        if (await confirmDialog('Discard the unstaged edits to ' + f.path + '?', 'The file is restored from the index; the edits are not kept anywhere.', 'Discard', true)) gitWrite('discard', { path: f.path });
      });
      return row.children.length ? row : null;
    };
    pad.appendChild(wt.files.length ? fileList(ctx, wt, showDiff, fileActions) : el('div', 'empty', 'no uncommitted changes in the working tree'));
    openSide();
    refocus(held === msg ? msg : [...pad.querySelectorAll('.gf')].find(r => r.dataset.path === path)?.querySelector('.gf-open'));
    return openLinked(ctx, pad);
  };
  // `link` is the query of the address that opened the commit, null for a click.
  const showCommit = async (sha, link = null) => {
    closeDiff();
    selected = anchor = sha;
    const gen = routeGen; // a response landing after a route change paints and publishes nothing
    viewHash('#/git/commit/' + encodeURIComponent(sha), link);
    markRow(sha);
    // The head stays while the commit loads, so the focus its heading takes stays too.
    const refocus = keepFocus();
    side.innerHTML = ''; side.appendChild(sideHead('Commit'));
    const wait = el('div', 'muted page-pad gd-status', 'loading…'); side.appendChild(wait);
    openSide();
    refocus();
    let c;
    try { c = await getJSON('/api/git/commit/' + encodeURIComponent(sha)); }
    catch (e) { if (selected === sha && wait.isConnected && gen === routeGen) { wait.remove(); side.appendChild(failure('err page-pad gd-status', e, () => showCommit(sha, link))); } return; }
    if (selected !== sha || !wait.isConnected || gen !== routeGen) return;
    selected = anchor = c.sha; opened = c;
    const ctx = diffContext({holder: 'This commit', address: '#/git/commit/' + encodeURIComponent(c.sha), base: c.base, head: c.sha},
      c, link || new URLSearchParams());
    viewHash(ctx.address, ctx.query);
    markRow(c.sha)?.scrollIntoView({ block: 'nearest' });
    wait.remove();
    const pad = el('div', 'gd page-pad'); side.appendChild(pad);
    const title = el('div', 'gd-subject');
    for (const r of commitRefs(c)) {
      const badge = title.appendChild(refBadge(r));
      if (fullRef(r)) badge.replaceChildren(copyText('ref name', fullRef(r), r.name));
    }
    title.appendChild(el('span', null, c.subject));
    pad.appendChild(title);
    const kv = el('div', 'kv gd-meta');
    const add = (k, v) => { kv.appendChild(el('span', 'k', k)); const node = typeof v === 'string' ? el('span', 'v', v) : v; node.classList.add('v'); kv.appendChild(node); };
    const full = copyText('commit hash', c.sha, c.sha, {stop: true}); full.classList.add('mono', 'gd-sha');
    add('commit', full);
    const who = (p) => {
      const v = el('span'); v.appendChild(document.createTextNode(p.name + ' <' + p.email + '> · '));
      v.appendChild(gitDate(p.date)); return v;
    };
    add('author', who(c.author));
    if (c.committer.name !== c.author.name || c.committer.email !== c.author.email || c.committer.date !== c.author.date) {
      add('committer', who(c.committer));
    }
    const parents = el('span');
    if (!c.parents.length) parents.appendChild(el('span', 'muted', 'none (root commit)'));
    for (const p of c.parents) {
      const b = el('button', 'mini mono', p.slice(0, 7)); b.title = p;
      b.onclick = () => showCommit(p);
      parents.appendChild(b); copyButton(parents, 'commit hash', p);
    }
    add(c.is_merge ? 'parents' : 'parent', parents);
    pad.appendChild(kv);
    const acts = el('div', 'row wrap gd-actions');
    const me = { rev: c.sha, label: shortLabel(c) };
    const asBase = el('button', 'mini', 'Set as base'); asBase.onclick = () => setCompare('base', me);
    const asHead = el('button', 'mini', 'Set as head'); asHead.onclick = () => setCompare('head', me);
    acts.appendChild(asBase); acts.appendChild(asHead);
    pad.appendChild(acts);
    if (c.body) pad.appendChild(commitBody(c.body));
    pad.appendChild(fileList(ctx, c, showDiff));
    await openLinked(ctx, pad);
  };

  let compareRun = 0;
  // `linked` says that an address opened the comparison.
  const showCompare = (linked = false) => {
    closeDiff();
    selected = null;
    markRow(null);
    const refocus = keepFocus();
    side.innerHTML = '';
    side.appendChild(sideHead('Compare'));
    const pad = el('div', 'gcmp page-pad'); side.appendChild(pad);
    const result = el('div', 'gcmp-result');
    const run = async (linked = false) => {
      const { base, head: h } = gitState.compare;
      result.innerHTML = '';
      const n = ++compareRun, top = graphScroller().scrollTop;
      const gen = routeGen; // as in showCommit
      if (!base || !h) { setViewHash('#/git'); result.appendChild(el('div', 'empty', 'pick a base and a head: a branch, a tag, a commit, or text from a commit message')); return showCompared(null); }
      const address = '#/git/compare/' + encodeURIComponent(base.rev) + '..' + encodeURIComponent(h.rev);
      setViewHash(address + (compareQuery.size ? '?' + compareQuery : ''), linked);
      result.appendChild(el('div', 'muted gcmp-status', 'comparing…'));
      try {
        const panel = compareQuery.has('panel') ? await getJSON('/api/reviews/' + encodeURIComponent(compareQuery.get('panel'))) : null;
        const target = panel?.panel.target;
        const reviewed = target && [target.base_tree, target.base_commit].includes(base.rev) && [target.head_tree, target.head_commit].includes(h.rev);
        const d = reviewed ? {base: {sha: target.base_tree, short: target.base_tree.slice(0, 7), subject: 'reviewed base'},
          head: {sha: target.head_tree, short: target.head_tree.slice(0, 7), subject: 'reviewed head'}, files: panel.files, total: panel.total, truncated: panel.truncated}
          : await getJSON('/api/git/compare?base=' + encodeURIComponent(base.rev) + '&head=' + encodeURIComponent(h.rev));
        // A working-tree head reads the status again, so the graph's working-tree row agrees with Compare.
        if (h.rev === GIT_WORKTREE) wt = await getJSON('/api/git/worktree');
        if (n !== compareRun || !result.isConnected || gen !== routeGen) return;
        result.innerHTML = '';
        const sum = el('div', 'gcmp-sum muted');
        // A side names its commit, or the working tree as the picker does.
        const endpoint = (e) => {
          if (e.sha === GIT_WORKTREE) return [GIT_WORKTREE_PICK.label];
          const hash = copyText(reviewed ? 'tree hash' : 'commit hash', e.sha, e.short); hash.classList.add('mono');
          return [hash, ' ' + e.subject];
        };
        sum.append(...endpoint(d.base), '  →  ', ...endpoint(d.head));
        if (d.commit_range) {
          const {ahead, behind} = d.commit_range;
          const count = behind ? (ahead ? ahead + ' ahead, ' : '') + behind + ' behind'
            : plural(ahead, 'commit');
          sum.appendChild(el('div', null, count + (d.worktree_dirty ? ' and uncommitted changes' : '')));
        }
        result.appendChild(sum);
        if (reviewed) result.appendChild(reviewRules(panel.panel));
        const ctx = diffContext({holder: 'This comparison', address, base: d.base.sha, head: d.head.sha,
          panel: reviewed ? compareQuery.get('panel') : ''}, d, compareQuery);
        result.appendChild(fileList(ctx, d, showDiff));
        reveal = { sha: d.head.sha, top };
        // Without a range (an empty-tree base or a recorded review tree), the head may still be a commit.
        const r = d.commit_range, tips = r ? [r.base, r.head] : reviewed || d.head.sha === GIT_WORKTREE ? [] : [d.head.sha];
        await Promise.all([
          showCompared({ base: d.base.sha, head: d.head.sha, range: r || null, tips }),
          openLinked(ctx, result),
        ]);
      } catch (e) {
        if (n !== compareRun || !result.isConnected) return;
        result.replaceChildren(failure('err gcmp-status', e, () => run()));
        await showCompared(null);
      }
    };
    const listHost = el('div', 'gpick-host');
    const pickBase = gitPicker('base', gitState.compare.base, (v) => { compareQuery = new URLSearchParams(); gitState.compare.base = v; run(); }, listHost);
    const pickHead = gitPicker('head', gitState.compare.head, (v) => { compareQuery = new URLSearchParams(); gitState.compare.head = v; run(); }, listHost, [GIT_WORKTREE_PICK]);
    for (const [pick, name] of [[pickBase, 'Base'], [pickHead, 'Head']]) {
      const input = pick.root.querySelector('input');
      input.removeAttribute('aria-label');
      pick.root.prepend(fieldLabel(input, name));
    }
    const swap = el('button', 'mini'); swap.appendChild(icon('swap')); swap.title = 'swap base and head'; swap.setAttribute('aria-label', 'swap base and head');
    swap.onclick = () => { compareQuery = new URLSearchParams(); const { base, head: h } = gitState.compare; gitState.compare = { base: h, head: base }; pickBase.set(h); pickHead.set(base); run(); };
    const row = el('div', 'gcmp-pick');
    row.appendChild(pickBase.root); row.appendChild(swap); row.appendChild(pickHead.root);
    pad.appendChild(row);
    pad.appendChild(listHost);
    pad.appendChild(el('div', 'hint', 'the files that differ between the two revisions, as git diff base head lists them'));
    pad.appendChild(result);
    openSide();
    refocus();
    return run(linked);
  };
  compareBtn.onclick = () => side.querySelector('.gcmp') ? closeCompare() : showCompare();
  showBtn.onclick = () => { const refocus = keepFocus(); openSide(); refocus(); };

  // Shift+click or Shift+Enter on a row compares it with the anchor, which stays for the next
  // pick. On the anchor itself, or before the opened commit has loaded, the row opens. `row` is
  // the clicked row's own commit: a refresh empties `commits` before the new rows replace the old.
  const pickRange = async (sha, row) => {
    const bySha = new Map(commits.map(c => [c.sha, c]));
    if (row) bySha.set(sha, row);
    const known = (s) => bySha.get(s) || (opened?.sha === s ? { ...opened, date: opened.author.date } : null);
    if (!anchor || anchor === sha || (anchor !== GIT_WORKTREE && !known(anchor))) return sha === GIT_WORKTREE ? showWorktree() : showCommit(sha);
    const pick = (s) => s === GIT_WORKTREE ? GIT_WORKTREE_PICK : { rev: s, label: shortLabel(known(s)) };
    let ends;
    try { ends = await rangeEnds(anchor, sha, bySha, known); } catch (e) { return toast(e.message, true); }
    compareQuery = new URLSearchParams();
    gitState.compare = { base: pick(ends[0]), head: pick(ends[1]) };
    return showCompare();
  };
  // Two ends as [base, head]: the working tree is the head, an ancestor is the base, and of two
  // unrelated commits the older by author date is. The loaded rows tell ancestry between two of
  // them; for an end outside them, git's commit counts tell it.
  const rangeEnds = async (a, b, bySha, known) => {
    if (a === GIT_WORKTREE || b === GIT_WORKTREE) return a === GIT_WORKTREE ? [b, a] : [a, b];
    const range = bySha.has(a) && bySha.has(b) ? null
      : (await getJSON('/api/git/compare?base=' + encodeURIComponent(a) + '&head=' + encodeURIComponent(b))).commit_range;
    if (range ? !range.ahead : reachable(a, bySha).has(b)) return [b, a];
    if (range ? !range.behind : reachable(b, bySha).has(a)) return [a, b];
    return Date.parse(known(a).date) <= Date.parse(known(b).date) ? [a, b] : [b, a];
  };
  // A Shift+click selects no text, and the row takes the focus as a plain click's does.
  graph.addEventListener('mousedown', (e) => {
    const row = e.shiftKey && e.target.closest('.gc-row');
    if (row) { e.preventDefault(); row.focus({ preventScroll: true }); }
  });

  // -- the ref filter: group toggles and one checkbox per ref, a popover under Refs ---
  // The browser closes it on Escape (focus back on Refs) or a click outside.
  const filter = el('div', 'gfilter'); filter.popover = 'auto';
  refsBtn.popoverTargetElement = filter;
  refsBtn.setAttribute('aria-expanded', 'false');
  bar.appendChild(filter);
  filter.addEventListener('beforetoggle', (e) => { if (e.newState === 'open') paintFilter(); });
  filter.addEventListener('toggle', (e) => {
    const open = e.newState === 'open';
    refsBtn.classList.toggle('active', open); refsBtn.setAttribute('aria-expanded', String(open));
  });
  const paintFilter = () => {
    filter.innerHTML = '';
    const groups = el('div', 'row wrap gfilter-groups');
    const kinds = [['branch', 'Branches'], ['remote', 'Remotes'], ['tag', 'Tags'], ['agent6', 'agent6 refs']];
    for (const [kind, label] of kinds) {
      const n = refs.filter(r => r.kind === kind).length;
      const l = el('label', 'gfilter-group');
      const cb = el('input'); cb.type = 'checkbox'; cb.checked = gitState.groupOn[kind];
      cb.onchange = () => { gitState.groupOn[kind] = cb.checked; for (const r of refs) if (r.kind === kind) gitState.refOff.delete(r.full); paintList(); loadGraph(true); };
      l.appendChild(cb); l.appendChild(el('span', null, label + ' (' + n + ')'));
      groups.appendChild(l);
    }
    filter.appendChild(groups);
    const search = el('input', 'filter'); search.type = 'search'; search.placeholder = 'filter refs…';
    search.autofocus = true;
    filter.appendChild(search);
    const list = el('div', 'gfilter-list'); filter.appendChild(list);
    const paintList = () => {
      list.innerHTML = '';
      const q = search.value.toLowerCase();
      for (const r of refs) {
        if (q && !r.name.toLowerCase().includes(q)) continue;
        const l = el('label', 'gfilter-item' + (gitState.groupOn[r.kind] ? '' : ' off'));
        const cb = el('input'); cb.type = 'checkbox';
        cb.checked = gitState.groupOn[r.kind] && !gitState.refOff.has(r.full);
        cb.disabled = !gitState.groupOn[r.kind];
        cb.onchange = () => { if (cb.checked) gitState.refOff.delete(r.full); else gitState.refOff.add(r.full); loadGraph(true); };
        l.appendChild(cb); l.appendChild(refBadge(r)); l.appendChild(el('span', 'muted mono', r.sha.slice(0, 7)));
        list.appendChild(l);
      }
      if (!list.children.length) list.appendChild(el('div', 'more-note', refs.length ? '(no ref matches)' : '(no refs: an empty repository)'));
    };
    search.oninput = paintList;
    paintList();
  };

  if (link[0] === 'compare' && link[1]) {
    const [base, head] = link[1].split('..');
    // A revision reads as the picker writes it: the working tree by its name, and a pick by its label.
    const held = [GIT_WORKTREE_PICK, gitState.compare.base, gitState.compare.head];
    const pick = (rev = '') => held.find(p => p?.rev === rev) || { rev, label: rev };
    gitState.compare = { base: pick(base), head: pick(head) };
    return showCompare(true);
  }
  emptySide();
  await loadGraph(true);
  // Superseded while the graph loaded: the old page may still be shown, and opening the commit would put its address back.
  if (!app.isConnected || (gen !== undefined && gen !== routeGen)) return;
  if (link[0] === 'commit' && link[1]) await showCommit(link[1], query);
  else if (link[0] === 'worktree') await showWorktree(query);
}
