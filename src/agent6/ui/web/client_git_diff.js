// Each reference names the displayed side and line before attribution is attached.
function diffBlameRows(host, mode, file) {
  const row = (node, side, number, segment) => ({node, side, number: Number(number) || 0, segment,
    path: side === 'base' ? file.old_path || file.path : file.path});
  if (mode === 'split') {
    const rows = [...host.querySelectorAll('.ds-row')];
    return rows.map(r => row(r.children[0], 'base', r.dataset.old, r.dataset.segment))
      .concat([row(null, '', 0)], rows.map(r => row(r.children[1], 'head', r.dataset.new, r.dataset.segment)));
  }
  if (mode === 'old' || mode === 'new') return [...host.querySelectorAll('.sl')]
    .map(r => row(r, mode === 'old' ? 'base' : 'head', r.dataset.line));
  return [...host.querySelectorAll('.dl')].map(r => r.dataset.new
    ? row(r, 'head', r.dataset.new) : row(r, 'base', r.dataset.old));
}

// What the files of a view share. `view` is the view itself: its `holder`, as its sentences name it;
// its `address`, without a query; its revisions, `base` and `head`; and a recorded review's `panel`.
// `query` is that of the address that opened the view, and `linked` the file that it names by its own
// path, else by a rename's old one. A cut list can lack that file, and a review's finding can name one
// that did not change: the file then follows the listed ones with its path, all that the page knows,
// and its `change` is that of its patch, `A` or `D`, once that is read. `listed` counts the files without it.
function diffContext(view, {files, truncated}, query) {
  const path = query.get('path');
  const listed = files.length;
  let linked = path ? files.find(f => f.path === path) || files.find(f => f.old_path === path) : undefined;
  if (path && !linked && (view.panel || truncated)) { linked = {path, old_path: '', change: ''}; files = [...files, linked]; }
  return {...view, files, listed, query, linked};
}
// The sentence for a file that has no diff in the view.
function noDiff(ctx, path) { return el('div', 'err', ctx.holder + ' has no diff for ' + path); }
// The address of a file's diff, or of its view without a file. The linked file keeps the rest of
// its link, and a review's panel stays for every file. A path that is not UTF-8 has no address.
function diffHash(ctx, file) {
  const query = new URLSearchParams(file && file === ctx.linked ? ctx.query : ctx.panel ? {panel: ctx.panel} : {});
  if (file?.path.isWellFormed()) query.set('path', file.path);
  return ctx.address + (query.size ? '?' + query : '');
}

// A file diff owns its request lifetime and its exact-comparison finding anchors.
function gitDiffViewer(body) {
  // -- a file's diff: it takes the whole body; the list is one step back --------------
  const diffView = el('div', 'git-diff'); body.appendChild(diffView);
  const diffs = new Map();
  let showing = 0, blameOn = false, repaint = null, narrowLayout = null;
  const isNarrow = () => diffView.getBoundingClientRect().width <= 48.75 * parseFloat(getComputedStyle(document.documentElement).fontSize);
  new ResizeObserver(() => {
    if (repaint && diffView.checkVisibility() && isNarrow() !== narrowLayout) repaint();
  }).observe(diffView);
  const closeDiff = () => { showing++; repaint = null; body.classList.remove('diffing'); diffView.innerHTML = ''; delete diffView.dataset.key; };
  const showDiff = async (ctx, i, whole, fullContext = false, read = null) => {
    const request = ++showing;
    const f = ctx.files[i];
    const again = (all = whole) => showDiff(ctx, i, all, fullContext);
    setViewHash(diffHash(ctx, f));
    const generation = routeGen;
    const current = () => request === showing && generation === routeGen && diffView.isConnected;
    const key = JSON.stringify([ctx.panel || '', ctx.base, ctx.head, f.path, f.old_path, !!whole, fullContext]);
    // A rebuild keeps the focus on the same control of the new head, or puts it on ‹ Files.
    const had = document.activeElement;
    const at = had && body.contains(had) ? [...diffView.querySelectorAll('.git-diff-head button, .git-diff-head a')].indexOf(had) : null;
    diffView.dataset.key = key;
    diffView.innerHTML = '';
    body.classList.add('diffing');
    const head = el('div', 'git-diff-head row');
    const back = el('button', 'mini');
    back.append(icon('back'), ' Files');
    // Back in the list, the file's row reads selected and takes the focus ‹ Files held.
    back.onclick = () => {
      const focused = document.activeElement === back;
      closeDiff();
      setViewHash(diffHash(ctx));
      const row = [...body.querySelectorAll('.gf')].find(r => r.dataset.path === f.path);
      if (!row) return;
      for (const r of body.querySelectorAll('.gf.sel')) r.classList.remove('sel');
      row.classList.add('sel');
      if (focused) row.querySelector('.gf-open').focus();
    };
    head.appendChild(back);
    if (f.status) head.appendChild(statusBadge(f.status));
    head.appendChild(filePath(f, false, true));
    head.appendChild(fileCounts(f));
    // The controls keep to one line beside or under the path, scrolled sideways where it is narrow.
    const tools = el('div', 'git-diff-tools'); head.appendChild(tools);
    const prev = el('button', 'mini'); prev.appendChild(icon('back')); prev.title = 'Previous file'; prev.setAttribute('aria-label', prev.title); prev.disabled = i === 0;
    prev.onclick = () => showDiff(ctx, i - 1);
    const next = el('button', 'mini'); next.appendChild(icon('forward')); next.title = 'Next file'; next.setAttribute('aria-label', next.title); next.disabled = i === ctx.files.length - 1;
    next.onclick = () => showDiff(ctx, i + 1);
    tools.appendChild(prev);
    if (i < ctx.listed) tools.appendChild(el('span', 'muted git-diff-pos', (i + 1) + ' / ' + ctx.listed));
    tools.appendChild(next);
    const fileLink = (side, label, cls) => {
      const rev = side === 'base' ? ctx.base : ctx.head;
      const path = side === 'base' ? f.old_path || f.path : f.path;
      if (!path.isWellFormed()) {
        const none = el('button', 'mini ' + cls, label); none.disabled = true; none.title = 'path is not UTF-8';
        return none;
      }
      const link = el('a', 'mini ' + cls, label);
      link.href = '#/files/' + encodeURIComponent(rev) + '/' + path.split('/').map(encodeURIComponent).join('/');
      if (ctx.panel) {
        const query = new URLSearchParams(ctx.query);
        query.delete('path'); query.delete('line'); query.delete('end_line');
        query.set('panel', ctx.panel); query.set('side', side);
        link.href += '?' + query;
      }
      return link;
    };
    // A binary file has no text to lay out, widen or blame: it shows inline, with none of those controls.
    let mode = f.binary ? 'inline' : recall(DIFF_MODE_KEY, 'inline');
    if (!DIFF_MODES.includes(mode)) mode = 'inline';
    // The pane's width decides whether split fits; the saved choice survives a resize.
    const narrow = isNarrow(); narrowLayout = narrow;
    repaint = again;
    const splitWanted = narrow && mode === 'split';
    if (splitWanted) mode = 'inline';
    // A deleted file has no new side and an added one no old side, handled as split is on a phone.
    const change = f.status || f.change;
    const [absent, gone] = change === 'D' ? ['new', 'the file was deleted, so it has no new side']
      : change === 'A' ? ['old', 'the file was added, so it has no old side'] : ['', ''];
    const sideWanted = mode === absent;
    if (sideWanted) mode = 'inline';
    if (!f.binary) {
      const modes = el('span', 'gview');
      for (const m of DIFF_MODES) {
        const b = el('button', 'mini', m); b.setAttribute('aria-pressed', String(m === mode));
        b.title = { inline: 'the unified patch', split: 'old and new side by side', old: 'the file at the base, deletions marked', new: 'the file at the head, additions marked' }[m];
        if (m === 'split' && narrow) { b.disabled = true; b.title = 'split needs a wider pane'; }
        if (m === absent) { b.disabled = true; b.title = gone; }
        b.onclick = () => { remember(DIFF_MODE_KEY, m); again(); };
        modes.appendChild(b);
      }
      tools.appendChild(modes);
    }
    // Every text mode shows the same tools, so they keep their places as the mode changes.
    if (!f.binary) {
      const context = el('button', 'mini diff-context', 'Show full context');
      context.setAttribute('aria-pressed', String(fullContext));
      const sided = mode === 'old' || mode === 'new';
      context.disabled = !!ctx.panel || sided;
      if (ctx.panel) context.title = 'Full context is unavailable for recorded review comparisons';
      else if (sided) context.title = 'old and new show the whole file';
      context.onclick = () => showDiff(ctx, i, whole, !fullContext);
      tools.appendChild(context);
    }
    // Blame waits for the patch, which tells it the lines and their sides.
    const blame = f.binary ? null : el('button', 'mini diff-blame', 'Blame');
    if (blame) { blame.disabled = true; blame.setAttribute('aria-pressed', String(blameOn)); tools.appendChild(blame); }
    if (change === 'D') {
      const absent = el('button', 'mini diff-open-file', 'Open in Files');
      absent.disabled = true; absent.title = 'Deleted: no file at the head revision';
      tools.appendChild(absent); tools.appendChild(fileLink('base', 'Open base file in Files', 'diff-open-base'));
    } else tools.appendChild(fileLink('head', 'Open in Files', 'diff-open-file'));
    diffView.appendChild(head);
    if (at !== null) { const same = head.querySelectorAll('button, a')[at]; (same && !same.disabled ? same : back).focus({ preventScroll: true }); }
    const box = el('div', 'git-diff-body'); diffView.appendChild(box);
    if (!f.path.isWellFormed() || !(f.old_path || '').isWellFormed()) {
      box.appendChild(el('div', 'err gf-note', 'path is not UTF-8: the page cannot read its diff'));
      return;
    }
    let d = read || diffs.get(key);
    if (!d) {
      box.appendChild(el('div', 'muted', 'loading…'));
      try {
        const q = '?base=' + encodeURIComponent(ctx.base) + '&head=' + encodeURIComponent(ctx.head)
          + '&path=' + encodeURIComponent(f.path) + '&old_path=' + encodeURIComponent(f.old_path || '')
          + (whole ? '&whole=1' : '') + (fullContext ? '&full_context=1' : '');
        d = await getJSON(ctx.panel ? '/api/reviews/' + encodeURIComponent(ctx.panel) + '/diff?path=' + encodeURIComponent(f.path) + (whole ? '&whole=1' : '') : '/api/git/diff' + q);
      } catch (e) {
        if (current()) { box.innerHTML = ''; box.appendChild(failure('err', e, () => again())); }
        return;
      }
      if (ctx.head !== GIT_WORKTREE) diffs.set(key, d); // the working tree changes under the tab
      if (!current()) return; // superseded
      box.innerHTML = '';
    }
    const parsed = parseUnifiedDiff(d.patch || '');
    if (!f.status) {
      // A file that became another type has a patch for each type, and both sides.
      const says = mode => parsed.length === 1 && parsed[0].preamble.some(line => line.startsWith(mode + ' file mode '));
      const told = says('new') ? 'A' : says('deleted') ? 'D' : '';
      if (told !== f.change) { f.change = told; return showDiff(ctx, i, whole, fullContext, d); }
    }
    // The working tree goes on after its list was read, so a listed file can be restored since.
    // The rows of the list find their file in `files` by identity, so the header takes a copy.
    const restored = f.status && !d.patch && ctx.head === GIT_WORKTREE && !f.binary && !isImagePath(f.path);
    if (restored) {
      const bare = {path: f.path, old_path: '', change: ''};
      return showDiff({...ctx, files: ctx.files.with(i, bare), linked: f === ctx.linked ? bare : ctx.linked}, i, whole, fullContext, d);
    }
    // The states come first, above the patch, so a cut patch reads as cut.
    if (isImagePath(f.path)) box.appendChild(imagePair(ctx, {...f, status: change}));
    if (d.binary) box.appendChild(el('div', 'muted gf-note', 'binary file: no text diff'));
    // Only the diff tells whether a file that a link added changed. A review's finding can be on one that did not.
    if (!d.patch && !f.status && !ctx.panel) box.appendChild(noDiff(ctx, f.path));
    if (d.truncated) {
      const note = el('div', 'err gf-note', 'the patch is cut at ' + Math.round(d.max_bytes / 1024) + 'KiB ');
      const all = el('button', 'mini', 'Show the whole patch'); all.onclick = () => again(true);
      note.appendChild(all); box.appendChild(note);
    }
    const patch = el('div', 'gf-patch'); box.appendChild(patch);
    const file = parsed[0] || { preamble: [], hunks: [], binary: d.binary };
    file.oldPath ||= f.old_path || f.path;
    file.newPath ||= f.path;
    if (fullContext && d.context != null && (mode === 'inline' || mode === 'split')) {
      patch.appendChild(el('div', 'muted gf-note', 'This change has no text hunks; showing the file.'));
      file.hunks = [{header: 'Full file', lines: splitLines(d.context).map((text, n) => ({kind: 'ctx', text, old: n + 1, new: n + 1}))}];
      if (!parsed.length) parsed.push(file);
    }
    if (splitWanted) patch.appendChild(el('div', 'muted gf-note', 'split needs a wider pane: showing inline'));
    if (sideWanted) patch.appendChild(el('div', 'muted gf-note', gone + ': showing inline'));
    let sideText = null;
    if (mode === 'inline') patch.appendChild(renderUnified(parsed, true, d.old_spans, d.new_spans));
    else if (mode === 'split') patch.appendChild(renderSplit(file, d.old_spans, d.new_spans));
    else sideText = await showSide(patch, ctx, f, file, mode, current, whole, again);
    if (!current()) return;
    // A line number quotes its line for the new-work composer; several lines queue up there.
    patch.dataset.oldPath = f.old_path || f.path; patch.dataset.newPath = f.path;
    if (mode === 'old' || mode === 'new') patch.dataset.side = mode === 'old' ? 'base' : 'head';
    quoteDiffLines(patch, side => {
      const rev = side === 'base' ? ctx.base : ctx.head;
      if (rev === GIT_WORKTREE) { const digest = d[side + '_digest']; return 'working tree' + (digest ? ', sha256 ' + digest.slice(0, 12) : ''); }
      return /^[0-9a-f]{40}$/.test(rev) ? 'commit ' + rev.slice(0, 12) : rev;
    }, note => {
      handToNewWork({ task: ((window.pendingNewWork || {}).task || '') + note + '\n' });
      const n = (window.pendingNewWork.task.match(/^> /gm) || []).length;
      toast(plural(n, 'line') + ' quoted for the new-work composer on Sessions');
    });
    if (blame) await blameDiff(blame, box, patch, ctx, f, d, mode, current, sideText);
    const line = f === ctx.linked ? linkedLine(ctx.query) : 0;
    if (line) {
      const row = patch.querySelector('[data-new="' + line + '"], [data-line="' + line + '"]');
      const sided = mode === 'old' || mode === 'new';
      if (row) row.scrollIntoView({block: 'center'});
      else if (sideText || !sided) box.insertBefore(missingLine(line, sided ? sideText.truncated : d.truncated, 'diff'), patch);
    }
    try {
      const evidence = await getJSON('/api/git/findings?' + new URLSearchParams({base: d.base, head: d.head}));
      if (!current()) return;
      for (const failure of evidence.read_failures) box.appendChild(el('div', 'err', failure));
      drawDiffFindings(patch, evidence.findings, f, mode);
      focusFinding(patch, ctx.query.get('finding'));
    } catch (e) { if (current()) box.appendChild(el('div', 'err', 'Findings: ' + e.message)); }
  };
  const blameDiff = async (button, box, patch, ctx, f, d, mode, current, sideText) => {
    button.disabled = false;
    let request = 0;
    const load = async () => {
      const n = ++request;
      clearBlame(patch);
      box.querySelectorAll('.blame-note').forEach(e => e.remove());
      button.setAttribute('aria-pressed', String(blameOn));
      if (!blameOn) return;
      const notice = el('div', 'muted blame-note', 'loading blame…'); box.insertBefore(notice, patch);
      const unavailable = reason => { notice.classList.add('err'); notice.textContent = 'Blame unavailable: ' + reason; };
      if (ctx.panel) { unavailable('recorded tree comparisons do not identify blame commits.'); return; }
      if (d.binary) { unavailable('binary file.'); return; }
      const rows = diffBlameRows(patch, mode, f);
      const sides = [...new Set(rows.filter(r => r.number).map(r => r.side))];
      if (!sides.length) { unavailable('no displayed text lines.'); return; }
      for (const side of sides) {
        if (!d[side + '_digest']) { unavailable(side + ' content has no digest (not a regular file or over the read limit).'); return; }
        if (sideText && sideText.digest !== d[side + '_digest']) { unavailable(side + ' file changed since the patch was read; reopen the diff.'); return; }
      }
      try {
        const results = await Promise.all(sides.map(async side => {
          const data = await getJSON('/api/git/blame?' + new URLSearchParams({
            rev: d[side], path: side === 'base' ? f.old_path || f.path : f.path, whole: '1',
          }));
          return [side, data];
        }));
        if (!current() || n !== request) return;
        const maps = new Map();
        for (const [side, data] of results) {
          if (data.digest !== d[side + '_digest']) { unavailable(side + ' file changed since the diff was opened; reopen it.'); return; }
          maps.set(side, new Map(data.lines.map(line => [line.line, line])));
        }
        for (const row of rows) {
          row.line = maps.get(row.side)?.get(row.number);
          if (row.number && !row.line) { unavailable('the requested range was not attributed.'); return; }
        }
        notice.remove();
        renderBlame(rows);
      } catch (e) { if (current() && n === request) unavailable(e.message); }
    };
    button.onclick = () => { blameOn = !blameOn; return load(); };
    await load();
  };
  // The file at one side of a diff, its changed lines marked: the deletions on the old
  // side, the additions on the new. The text comes highlighted from /api/git/text. `again(whole)`
  // opens the diff anew.
  const showSide = async (host, ctx, f, file, side, current, whole, again) => {
    const rev = side === 'old' ? ctx.base : ctx.head, path = side === 'old' ? (f.old_path || f.path) : f.path;
    host.appendChild(el('div', 'muted', 'loading…'));
    let t;
    try { t = await getJSON(ctx.panel ? '/api/reviews/' + encodeURIComponent(ctx.panel) + '/file?' + new URLSearchParams({path, side: side === 'old' ? 'base' : 'head', ...(whole ? {whole: '1'} : {})}) : '/api/git/text?rev=' + encodeURIComponent(rev) + '&path=' + encodeURIComponent(path) + (whole ? '&whole=1' : '')); }
    catch (e) { if (current()) { host.innerHTML = ''; host.appendChild(failure('err', e, () => again())); } return; }
    if (!current() || !host.isConnected) return;
    host.innerHTML = '';
    if (t.binary) { host.appendChild(el('div', 'muted gf-note', 'binary file: no text')); return; }
    if (t.truncated) {
      const note = el('div', 'err gf-note', 'the file is cut at ' + Math.round(t.max_bytes / 1024) + 'KiB ');
      const all = el('button', 'mini', 'Show the whole file'); all.onclick = () => again(true);
      note.appendChild(all); host.appendChild(note);
    }
    const marks = new Set();
    for (const h of file.hunks) for (const l of h.lines) {
      if (side === 'old' && l.kind === 'del') marks.add(l.old);
      if (side === 'new' && l.kind === 'add') marks.add(l.new);
    }
    host.appendChild(renderLines(splitLines(t.text), t.spans, marks));
    return t;
  };

  return {closeDiff, showDiff};
}
