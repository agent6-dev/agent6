function handToNewWork(fields) {
  window.pendingNewWork = Object.assign({}, window.pendingNewWork || {}, fields);
}
function toNewWork(fields) {
  const shown = !location.hash.replace(/^#\/?/, '') && view.querySelector('.dock textarea');
  if (shown) { if (fields.task) fillAsEdit(shown, fields.task); else shown.focus(); return; }
  handToNewWork(fields);
  if (location.hash.replace(/^#\/?/, '')) location.hash = '#/'; else route(); // no hashchange on #/
}

function newWorkDock(presets, presetDefault, sessions) {
  const root = el('div', 'composer dock');
  const row = el('div', 'row');
  const pending = window.pendingNewWork || {}; delete window.pendingNewWork;
  let draft = {};
  try { draft = pending.task || pending.seed_from ? {} : JSON.parse(recall('a6-draft-new', '{}')) || {}; } catch (_) {}
  const task = el('textarea', 'field');
  task.value = pending.task || draft.task || '';
  const mode = el('select', 'field');
  for (const m of ['run', 'plan', 'ask']) { const o = el('option', null, m); o.value = m; mode.appendChild(o); }
  const worktree = el('input'); worktree.type = 'checkbox';
  worktree.title = 'start the run in a new git worktree of this repository (run --worktree)';
  const seed = el('select', 'field');
  seed.title = 'seed the run with a plan: its text becomes the task when you type none (run --from)';
  const noSeed = el('option', null, 'none'); noSeed.value = ''; seed.appendChild(noSeed);
  const live = new Set(LIVE_WORDS);
  for (const r of (sessions || []).filter(r => r.mode === 'plan' && !live.has(r.status))) {
    const o = el('option', null, r.session_id + ' · ' + firstLine(r.task_line, 41));
    o.value = r.session_id; seed.appendChild(o);
  }
  const cap = el('input', 'field'); cap.style.width = 'auto'; // Leave room for the cap's source.
  cap.title = 'the metered spend ceiling in USD for this execution (--max-usd); -1 is unlimited';
  // Chromium can read 5,50 in a number input as 550.
  const capOk = () => /^(-?(\d+\.?\d*|\.\d+))?$/.test(cap.value.trim());
  const more = pickerRow([['from plan', seed], ['max USD', cap]]);
  const advanced = el('button', 'fold', 'advanced');
  const fold = (open) => { advanced.setAttribute('aria-expanded', String(open)); more.hidden = !open; };
  advanced.onclick = () => fold(more.hidden || !capOk()); // an unreadable cap stays in view: it holds Start
  const followMode = () => { worktree.disabled = seed.disabled = mode.value !== 'run'; };
  const preset = el('select', 'field');
  preset.title = 'config preset for this session (a preset cannot change mid-run)';
  const dflt = el('option', null, presetDefault); dflt.value = ''; preset.appendChild(dflt);
  for (const p of (presets || [])) { const o = el('option', null, p); o.value = p; preset.appendChild(o); }
  const model = el('select', 'field');
  model.title = 'the model for this session, over every config layer; re-resolved whenever the mode or preset changes';
  fillRows(model, [{ value: '', label: '…' }]);
  const effort = el('select', 'field');
  fillRows(effort, [{ value: '', label: '…' }]);
  const restore = (select, value) => { if (value && [...select.options].some(o => o.value === value)) select.value = value; };
  const modelRows = () => getJSON('/api/model_routes?mode=' + encodeURIComponent(mode.value) + '&preset=' + encodeURIComponent(preset.value) + '&model=' + encodeURIComponent(model.value || draft.model || ''));
  const followModel = async () => {
    const request = routeRequest, asked = model.value;
    try {
      const d = await modelRows();
      if (request === routeRequest && asked === model.value) fillEfforts(d.effort_rows);
    } catch (e) { toast('could not list the models: ' + e.message, true); }
  };
  const fillEfforts = (rows) => {
    fillRows(effort, rows, draft.effort || effort.value); draft.effort = '';
    effort.dispatchEvent(new Event('input', { bubbles: true }));
  };
  let routeRequest = 0;
  const fillRoutes = async (keep = '') => {
    const request = ++routeRequest;
    if (keep) draft.model = keep;
    cap.placeholder = '…';
    cap.dispatchEvent(new Event('input', { bubbles: true }));
    model.value = '';
    model.disabled = true;
    let d;
    try {
      d = await modelRows();
    } catch (e) {
      if (request === routeRequest) {
        cap.placeholder = 'config unavailable';
        draft.effort = effort.value || draft.effort;
        for (const select of [model, effort]) fillRows(select, [{ value: '', label: 'config default' }]);
        model.disabled = false;
        model.dispatchEvent(new Event('input', { bubbles: true }));
        toast('could not list the models: ' + e.message, true);
      }
      return;
    }
    if (request !== routeRequest) return;
    cap.placeholder = d.cap_label;
    fillRows(model, d.model_rows, draft.model); draft.model = '';
    model.disabled = false;
    model.dispatchEvent(new Event('input', { bubbles: true }));
    if (model.value) followModel(); else fillEfforts(d.effort_rows);
  };
  restore(mode, draft.mode); restore(preset, draft.preset); restore(seed, pending.seed_from || draft.seed);
  worktree.checked = !!draft.worktree; cap.value = draft.cap || '';
  fold(!!(seed.value || cap.value));
  mode.onchange = () => { followMode(); fillRoutes(); }; preset.onchange = () => fillRoutes(); model.onchange = followModel; fillRoutes(); followMode();
  const go = el('button', 'primary', 'Start');
  const attached = attachImages(task, root, () => go.sync());
  let started = false;
  // Running a picked plan as written needs no task text.
  runOnce(go, async () => {
    if (task.value.trim() === '/help') {
      task.value = ''; task.dispatchEvent(new Event('input', { bubbles: true }));
      return openCommandHelp(commandRows());
    }
    if (PICK_LINE.test(task.value)) {
      try {
        const name = await typePick(task.value, { preset, model, effort }, { mode: mode.value });
        if (name === 'preset') fillRoutes(model.value); // a preset picked in its list resets the model
        if (name === 'model') followModel();
        task.value = ''; task.dispatchEvent(new Event('input', { bubbles: true }));
      } catch (e) { toast(e.message, true); }
      return;
    }
    task.readOnly = true;
    go.textContent = 'Starting…';
    try {
      const d = await postJSON('/api/session/new', attached.into({
        mode: mode.value, task: task.value, preset: preset.value, model: model.value, effort: effort.value,
        worktree: mode.value === 'run' && worktree.checked,
        seed_from: mode.value === 'run' ? seed.value : '',
        max_usd: cap.value.trim() ? Number(cap.value) : null,
      }));
      if (d.session_id) {
        started = true; forget('a6-draft-new');
        location.hash = '#/session/' + encodeURIComponent(d.session_id);
        if (d.message) toast(d.message);
        return new Promise(() => {}); // never settles: the box takes no text and no second start until the session's page replaces it
      }
    } catch (e) { toast(e.message, true); }
    task.readOnly = false;
    go.textContent = 'Start';
  }, () => capOk() && (!!task.value.trim() || attached.count() > 0 || (!!seed.value && mode.value === 'run')));
  task.addEventListener('input', go.sync); mode.addEventListener('change', go.sync); seed.onchange = go.sync;
  const checkCap = () => { cap.setAttribute('aria-invalid', String(!capOk())); go.sync(); };
  cap.oninput = checkCap; checkCap();
  const save = () => {
    if (started) return; // Chromium sends `change` for a focused box that leaves the page, and the model list can land after the start
    const d = { task: task.value, mode: mode.value, preset: preset.value, model: model.value || draft.model, effort: effort.value || draft.effort,
      worktree: worktree.checked, seed: seed.value, cap: cap.value };
    if (d.task || d.mode !== 'run' || d.preset || d.model || d.effort || d.worktree || d.seed || d.cap) remember('a6-draft-new', JSON.stringify(d));
    else forget('a6-draft-new');
  };
  root.addEventListener('input', save); root.addEventListener('change', save);
  const commandRows = () => mode.value === 'run' ? composerCommands.start : composerCommands['plan/ask'];
  const commands = attachCommandCompletion(task, root, commandRows);
  const args = attachDirectiveCompletion(task, root, commandRows, undefined, () => preset.value);
  const paths = attachPathCompletion(task, root);
  task.onkeydown = (e) => {
    if (composing(e)) return;
    if (commands.onKeyDown(e)) return;
    if (args.onKeyDown(e)) return;
    if (paths.onKeyDown(e)) return;
    if (enterSends(e)) { e.preventDefault(); go.click(); }
  };
  row.appendChild(task); row.appendChild(go);
  const picks = pickerRow([['mode', mode], ['worktree', worktree], ['preset', preset], ['model', model], ['effort', effort]]);
  picks.appendChild(advanced);
  root.appendChild(pickerSummary([picks, more], () => {
    const run = mode.value === 'run';
    return [mode.value, 'preset: ' + pickedName(preset), pickedModel(model), 'effort: ' + pickedName(effort),
      run && worktree.checked && 'worktree', run && seed.value && 'from plan: ' + seed.value,
      'max USD: ' + (cap.value.trim() || cap.placeholder) + (capOk() ? '' : ' (not a number)')];
  }));
  root.appendChild(picks);
  root.appendChild(more);
  root.appendChild(attached.head(fieldLabel(task, 'Task or question')));
  root.appendChild(attached.tray);
  root.appendChild(row);
  const preview = attachParallelPreview(task, root, () => mode.value === 'run' ? {preset: preset.value} : null);
  mode.addEventListener('change', preview); preset.addEventListener('change', preview);
  const hint = root.appendChild(el('div', 'hint'));
  hint.append(...enterHint('Enter starts the run / plan / ask (a run from a plan needs no task) · Shift+Enter newline',
    'Start begins the run / plan / ask (a run from a plan needs no task) · Enter newline'),
    ' · Ctrl+K switches sessions');
  return root;
}

function createMachineDock() {
  const root = el('div', 'composer dock');
  const row = el('div', 'row');
  const ct = el('textarea', 'field');
  const sent = keepTyped(ct, 'a6-machine-description');
  const cbtn = el('button', 'primary', 'Create machine');
  runOnce(cbtn, async () => {
    ct.readOnly = true;
    try {
      const d = await postJSON('/api/machine/create', { task: ct.value });
      sent(ct.value);
      if (root.isConnected && d.draft) location.hash = '#/draft/' + encodeURIComponent(d.draft);
    } catch (e) { toast(e.message, true); }
    finally { ct.readOnly = false; }
  }, () => !!ct.value.trim());
  ct.oninput = () => cbtn.sync();
  ct.onkeydown = (e) => { if (enterSends(e)) { e.preventDefault(); cbtn.click(); } };
  row.appendChild(ct); row.appendChild(cbtn);
  root.appendChild(fieldLabel(ct, 'Machine description'));
  root.appendChild(row);
  root.appendChild(el('div', 'hint')).append(...enterHint('Enter creates a machine draft from the description · Shift+Enter newline',
    'Create machine drafts a machine from the description · Enter newline'));
  return root;
}

const dockHeight = new ResizeObserver((entries) => {
  for (const e of entries) {
    const h = e.borderBoxSize[0].blockSize;
    const covers = getComputedStyle(e.target).position === 'sticky' ? h : 0;
    document.documentElement.style.setProperty('--dock-h', covers + 'px');
    if (!h) dockHeight.unobserve(e.target); // a dock that left the page reports 0
  }
});
new MutationObserver(() => { const dock = view.querySelector('.composer.dock'); if (dock) dockHeight.observe(dock); }).observe(view, { childList: true });
// At the short-screen breakpoint a dock can stop sticking without changing size.
matchMedia('(height < 36em)').addEventListener('change', () => {
  const dock = view.querySelector(':scope > .composer.dock');
  if (dock) { dockHeight.unobserve(dock); dockHeight.observe(dock); }
});
