// --- run dashboard -----------------------------------------------------------
// Stop the watched session, and say what the stop did: its stream announces only one it answered.
async function postStop(base, body = {}) {
  const d = await postJSON(base + '/stop', body);
  if (d.how !== 'stopped') toast(d.message);
}
// Stop the session at `base`, or one child of it: a queued child has no session of its own to post to.
async function stopRun(base, child, queued) {
  const what = queued ? child + ' is queued. Its parent cancels it before it starts, or stops it if it has started by then.'
    : 'This stops the session and its live descendants. A worker that does not stop within 5 seconds is killed.';
  if (!await confirmDialog('Stop ' + (child || 'this session') + '?', what, 'Stop now', true)) return;
  try {
    if (child) toast((await postJSON(base + '/stop_child', { child })).message);
    else await postStop(base);
  } catch (e) { toast(e.message, true); }
}

// opts: { base, readOnly, title }: a draft (machine-create authoring log) is
// watched read-only against /api/draft/<name>; a run is driveable at /api/session/<id>.
// The snapshot fetch up front is the existence probe (without it a bad id
// leaves a hollow dashboard: the conversation fetch swallows its 404 and a
// stream error is silent) and the first paint, so the view never flashes
// empty while waiting for the first SSE frame.
// The run's state word, from the one field the fold stamps it in.
function runState(s) { return s.status_label || ''; }

function sizeRunMenu(menu) {
  if (phoneLayout.matches) menu.popover = 'auto';
  else menu.removeAttribute('popover');
}
phoneLayout.addEventListener('change', () => {
  const menu = view.querySelector('.run-more-items');
  if (menu) sizeRunMenu(menu);
});

async function renderRun(id, opts, gen) {
  opts = opts || {};
  const base = opts.base || ('/api/session/' + encodeURIComponent(id));
  // The top bar names the session first, so an error view stands under the name it is about.
  const crumbBase = opts.crumb || id;
  const copied = opts.readOnly ? '' : id; // a draft's crumb names the draft, not a session
  setCrumb(crumbBase, null, copied);
  const snap = await getJSON(base); // throws -> route() shows the error
  if (gen !== undefined && gen !== routeGen) return; // superseded: don't paint or open a stream
  const readOnly = !!opts.readOnly;
  view.innerHTML = '';
  // "paged" only acts on phones: one widget shows at a time there, picked by
  // the floating menu; the desktop drawer ignores it.
  const app = el('div', 'run-app paged');
  const cards = { _id: id, _base: base, _readOnly: readOnly, _crumb: crumbBase, _copied: copied };
  const drawer = el('div', 'grid drawer');
  const mk = (key, title, cls, parent) => { const c = el('div', 'card card-' + key + ' ' + (cls||'')); c.dataset.w = key; const h = el('h2', null, title); c.appendChild(h); if (key === 'head') cards._head_title = h; const body = el('div', 'card-body'); c.appendChild(body); cards[key] = body; (parent || drawer).appendChild(c); return body; };

  // Controls at the top keep Stop in reach; Details folds the drawer, open by default on wide screens.
  const actions = el('div', 'row wrap page-pad actions');
  const dBtn = el('button', 'details-btn', 'Details'); // desktop drawer toggle; phones page widgets instead
  const applyDrawer = (open) => {
    drawer.classList.toggle('closed', !open);
    dBtn.classList.toggle('active', open);
    dBtn.setAttribute('aria-expanded', String(open));
    remember('a6-drawer', open ? 'open' : 'closed');
  };
  dBtn.onclick = () => applyDrawer(drawer.classList.contains('closed'));
  actions.appendChild(dBtn);
  if (!readOnly) {
    const post = (verb, okMsg) => async () => {
      try { const d = await postJSON('/api/session/' + encodeURIComponent(id) + '/' + verb, {}); toast(d.message || okMsg); }
      catch (e) { toast(e.message, true); }
    };
    const stopBtn = el('button', 'danger');
    stopBtn.append(icon('stop'), '\u00a0Stop now…'); // the mark keeps to its word
    stopBtn.onclick = () => stopRun('/api/session/' + encodeURIComponent(id));
    const turnBtn = el('button', null, 'Stop after turn…');
    turnBtn.onclick = async () => {
      if (!await confirmDialog(...stopTurnConfirm, true)) return;
      try { await postStop('/api/session/' + encodeURIComponent(id), { after_turn: true }); }
      catch (e) { toast(e.message, true); }
    };
    const backgroundBtn = el('button', null, 'Background command');
    cards._background_btn = backgroundBtn;
    backgroundBtn.hidden = true;
    backgroundBtn.onclick = async () => {
      const body = { text: '/background', foreground_target: backgroundBtn.dataset.target };
      try { toast((await postJSON('/api/session/' + encodeURIComponent(id) + '/steer', body)).message); }
      catch (e) { toast(e.message, true); }
    };
    const compactBtn = el('button', null, 'Compact context');
    cards._compact_btn = compactBtn;
    compactBtn.onclick = post('compact', 'compaction requested');
    const clearBtn = el('button', null, 'Clear context');
    cards._clear_btn = clearBtn;
    clearBtn.onclick = post('clear', 'clear requested');
    const mergeBtn = el('button', null, 'Merge…'); // no glyph: U+2443 was tofu in common fonts
    mergeBtn.onclick = async () => {
      const r = { session_id: id };
      const titles = await confirmMerge(r);
      if (titles) await postMerge(r, titles); // routes again, so the state and branch rows agree with the toast
    };
    cards._merge_btn = mergeBtn; // paintRun gates it on the run actually having a branch
    const rmBtn = el('button', 'danger delete-btn', 'Delete…');
    rmBtn.onclick = async () => {
      // History only, and not undoable, so it asks. The CLI refuses a live run.
      // The branch is named only while it exists (the snapshot's run_branch); a fork's
      // worktree goes with the record, uncommitted edits included.
      const kept = cards._run_branch ? ' The branch and its commits are kept.' : '';
      const wt = cards._worktree ? ' Its worktree ' + cards._worktree + ' goes too when no other session names it and it holds no uncommitted work.' : '';
      if (!await confirmDialog('Delete this session\'s history?', 'This cannot be undone.' + kept + wt, 'Delete', true)) return;
      closeLive(); cc.conv.close(); // no poll or refresh may ask for the session while it goes
      try {
        const d = await postJSON('/api/session/' + encodeURIComponent(id) + '/remove', {});
        toast(d.message || 'removed');
        location.hash = '#/';
      } catch (e) { toast(e.message, true); route(); } // the view polls again
    };
    // Execute a finished plan: opens the new-work composer with this plan
    // chosen as the run's seed (`agent6 run --from <id>`); the plan itself is
    // untouched (the composer keeps revising it). paintRun shows this only on
    // a plan with a plan.md.
    const planBtn = el('button', null, 'Run this plan…');
    planBtn.style.display = 'none';
    planBtn.onclick = () => { handToNewWork({ seed_from: id }); location.hash = '#/'; };
    // A new run from the latest checkpoint, unstarted (the CLI's `fork --no-run`,
    // the TUI's Session > Fork): the new session's composer takes the instruction
    // that starts it, the way /undo hands over its fork.
    const forkBtn = el('button', null, 'Fork');
    cards._fork_btn = forkBtn;
    forkBtn.onclick = async () => {
      try {
        const d = await postJSON(base + '/fork', {});
        toast('forked to ' + d.new_session_id + '; type what it should do');
        location.hash = '#/session/' + encodeURIComponent(d.new_session_id);
      } catch (e) { toast(e.message, true); }
    };
    // A read-only review of a finished run's record (`sessions review`): a
    // model call that can take minutes; the markdown lands in its own card.
    const reviewBtn = el('button', null, 'Review session');
    reviewBtn.onclick = async () => {
      if (reviewBtn.hasAttribute('aria-disabled')) return;
      reviewBtn.setAttribute('aria-disabled', 'true'); // reads disabled, and keeps the keyboard focus
      toast('reviewing the session (a model call; the review opens when it lands)');
      try {
        const d = await postJSON(base + '/review', {});
        cards.review.innerHTML = '';
        const pre = el('pre', 'plan'); pre.textContent = d.review; cards.review.appendChild(pre);
        cards.review.parentElement.style.display = '';
        if (cards._setW) cards._setW('review'); // a phone shows one widget: this one, now
      } catch (e) { toast(e.message, true); }
      finally { reviewBtn.removeAttribute('aria-disabled'); paintRunRefusals(cards); }
    };
    cards._review_btn = reviewBtn; // paintRun gates it: the CLI refuses a live run's review
    actions.appendChild(stopBtn);
    const more = el('button', 'run-more', 'More');
    const menu = el('div', 'run-more-items');
    sizeRunMenu(menu);
    more.popoverTargetElement = menu;
    menu.append(turnBtn, backgroundBtn, compactBtn, clearBtn, planBtn, forkBtn, reviewBtn, mergeBtn, rmBtn);
    menu.addEventListener('click', e => { if (e.target.closest('button') && menu.matches(':popover-open')) menu.hidePopover(); });
    actions.append(more, menu);
    cards._refusals = actions.appendChild(el('div', 'run-refusals muted'));
    cards._stop_btn = stopBtn; cards._turn_btn = turnBtn; // paintRun shows these only while the run is live
    cards._rm_btn = rmBtn; // paintRun gates it the other way: the server refuses a live run
    cards._plan_btn = planBtn;
  }
  app.appendChild(actions);
  // The heading states the mode; paintRun fills it in from the snapshot.
  mk('head', opts.title || 'Session', ''); // status/summary leads the drawer
  cards.children = childrenCard(drawer, readOnly, base);
  // A planning run's deliverable (plan.md), shown only when there is one.
  mk('plan', 'plan.md', 'scroll');
  // The session review, shown once Review session has filled it.
  mk('review', 'Session review', 'scroll');
  cards.review.parentElement.style.display = 'none';
  mk('findings', 'Findings', 'scroll');
  cards._paintTasks = taskTree(mk('tasks', 'Task graph', 'scroll'), base);
  mk('budget', 'Budget', '');
  mk('tools', 'Tool calls', 'scroll');
  // Background commands the run started and how they ended (hidden until one exists).
  mk('shells', 'Background shells', 'scroll');
  mk('diff', 'Latest commit', 'scroll');
  mk('log', 'Event log', 'scroll');

  const cc = convCard(base + '/conversation', 'Conversation', 'card-conv');
  cards._conv = cc.conv;
  cc.card.dataset.w = 'conv';
  const body = el('div', 'run-body');
  body.appendChild(drawer);
  body.appendChild(cc.card);
  app.appendChild(body);
  const saved = recall('a6-drawer', '');
  applyDrawer(saved ? saved === 'open' : matchMedia('(width >= 64em)').matches);

  // The phone widget menu picks the one widget shown; a popover, it closes on Esc or a tap outside.
  const entries = [['conv', 'Conversation'], ['head', 'Overview'], ['children', 'Children'], ['plan', 'plan.md'],
                   ['review', 'Session review'], ['findings', 'Findings'],
                   ['tasks', 'Task graph'], ['budget', 'Budget'], ['tools', 'Tool calls'],
                   ['shells', 'Background shells'], ['diff', 'Latest commit'], ['log', 'Event log']];
  const wbtn = el('button', 'wmenu-btn');
  wbtn.append(railShow.querySelector('svg').cloneNode(true)); // the menu icon the rail's show button draws
  const wmenu = el('div', 'wmenu');
  wmenu.popover = 'auto';
  wbtn.popoverTargetElement = wmenu;
  // A prompt waiting in the conversation while another widget shows dots the button and the Conversation entry; the button's name and title say so.
  const markPrompt = () => {
    const conv = wmenu.querySelector('[data-w="conv"]');
    const away = !!cc.conv.openPrompt() && !conv.hasAttribute('aria-current');
    wbtn.classList.toggle('prompt-waits', away); conv.classList.toggle('prompt-waits', away);
    wbtn.title = away ? 'Widgets: a prompt waits in Conversation' : 'Widgets'; // titled as the theme button beside it
    wbtn.setAttribute('aria-label', wbtn.title);
  };
  const setW = (key) => {
    app.querySelectorAll('[data-w]').forEach(c => c.classList.toggle('w-active', c.dataset.w === key));
    wmenu.querySelectorAll('button').forEach(mb => {
      if (mb.dataset.w === key) mb.setAttribute('aria-current', 'true'); else mb.removeAttribute('aria-current');
    });
    markPrompt();
  };
  // Conversation shows at its tail, where its prompts wait; any other widget from its top.
  for (const [key, label] of entries) {
    const mb = el('button', null, label); mb.dataset.w = key;
    mb.onclick = () => { setW(key); wmenu.hidePopover(); if (key === 'conv') cc.conv.toTail(); else window.scrollTo(0, 0); };
    wmenu.appendChild(mb);
  }
  const promptObserver = new MutationObserver(markPrompt);
  promptObserver.observe(cc.conv.prompts, { childList: true, subtree: true, attributeFilter: ['class'] });
  // The menu offers only the widgets this run has: paintRun hides a card it has nothing for.
  wmenu.addEventListener('beforetoggle', (e) => {
    if (e.newState !== 'open') return;
    for (const mb of wmenu.children) mb.hidden = app.querySelector('.card[data-w="' + mb.dataset.w + '"]').style.display === 'none';
  });
  cards._setW = setW; // the Review run button activates its card on a phone
  setW('conv');
  // The button lives in the header (next to the theme toggle) so the two share
  // one row and skin; route() removes it since clearing #view won't.
  document.querySelector('header').appendChild(wbtn);
  app.appendChild(wmenu);

  if (!readOnly) {
    // The composer replaces the steer dialog: steer while live, resume when
    // done. Docked at the bottom of the view.
    const composer = makeComposer(id);
    composer.classList.add('dock');
    app.appendChild(composer);
    cards._composer = composer;
  }
  view.appendChild(app);
  body.insertBefore(resizeHandle(drawer, {
    label: 'Details width', key: 'a6-drawer-w', property: '--drawer-w',
    min: rem => 13.75 * rem, max: () => window.innerWidth * 0.6,
  }), cc.card);
  paintRun(cards, snap);
  dropWaiting(id); // the page opens at its prompt
  cc.conv.refresh().then(() => cc.conv.toTail());

  // The stream stays open across a finish: a resume from any surface logs into
  // the same file and painting continues (the TUI follows the same way).
  // Only stream_dead (transport: nothing more will come) closes.
  let sawEnd = false;
  let statuses = seedStatuses([snap]);
  const stream = openStream(base + '/events', s => {
    if (s.undone_to) {
      // /undo landed: follow the fork with the undone text back to edit.
      toast('undone: forked to ' + s.undone_to);
      pendingComposerFill = s.undone_text || '';
      location.hash = '#/session/' + encodeURIComponent(s.undone_to);
      return;
    }
    paintRun(cards, s);
    // The hub raises the OS notification. A prompt on screen says itself that the session waits.
    if (s.status !== 'waiting' || !cc.conv.showsPrompt()) announceSessions(statuses, [s], false);
    statuses = seedStatuses([s]);
    hbState.spin++;
    if (s.stream_dead) { closeLive(); setTimeout(() => cc.conv.refresh(), 900); return; }
    if (s.finished && !sawEnd) setTimeout(() => cc.conv.refresh(), 900); // one final fold after last writes flush
    sawEnd = !!s.finished;
  });
  // No frame follows a Send once a dead run's stream has closed: the page reads the session again.
  cc.conv.prompts.addEventListener('prompt-sent', () => {
    if (!live) getJSON(base).then(s => { if (app.isConnected) paintRun(cards, s); }, e => toast(e.message, true));
  });
  live = { close() {
    stream.close();
    promptObserver.disconnect();
    cards._policyWatch?.observer.disconnect();
  } };
  if (!hbTimer) hbTimer = setInterval(() => { hbState.spin++; hbTick(); }, 1000);
}

// A box whose answer is on its way takes no other.
const refuseClick = (e) => { e.preventDefault(); e.stopPropagation(); };
function setPromptBusy(box, busy) {
  if (busy) box.addEventListener('click', refuseClick, true); else box.removeEventListener('click', refuseClick, true);
  for (const control of box.querySelectorAll('button,input')) setBusy(control, busy);
  for (const field of box.querySelectorAll('input')) field.readOnly = busy;
}
async function postPrompt(box, url, body) {
  setPromptBusy(box, true);
  try { await postJSON(url, body); }
  catch (error) { setPromptBusy(box, false); throw error; }
}

function highlightCmd(text) {
  const esc = (s) => s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const re = /("(?:[^"\\]|\\.)*"|'[^']*')|(\s--?[A-Za-z][\w-]*)|(\|\||&&|\||;|>>|2>|>|<)/g;
  let out = '', last = 0, m;
  while ((m = re.exec(text)) !== null) {
    out += esc(text.slice(last, m.index));
    if (m[1]) out += '<span class="tok-str">' + esc(m[1]) + '</span>';
    else if (m[2]) out += '<span class="tok-flag">' + esc(m[2]) + '</span>';
    else out += '<span class="tok-op">' + esc(m[3]) + '</span>';
    last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
}

// An option reads pressed while its question's field holds its label.
function markPicked(inp) {
  for (const button of inp.parentElement.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.textContent === inp.value));
}

// The fields rest this long before a change is saved as the draft.
const DRAFT_PAUSE_MS = 600;
// Fill a question box from its saved draft, and save each change after a pause and when a
// field loses focus. `extra` names a machine's agent state. Returns `settle`, which a Send
// awaits so no save lands after it. A closed box saves nothing and keeps its reason.
function keepDraft(inputs, row, url, id, extra) {
  const note = row.appendChild(el('span', 'sub muted'));
  note.setAttribute('role', 'status');
  let timer = 0, dirty = false, typed = false, inflight = Promise.resolve();
  const closed = () => !!row.closest('.closed');
  const said = (text, failed) => { if (closed()) return; note.textContent = text; note.classList.toggle('err', failed); note.classList.toggle('muted', !failed); };
  const save = () => {
    clearTimeout(timer);
    if (!dirty || closed()) return inflight;
    dirty = false;
    const draft = inputs.map(i => i.value);
    inflight = inflight.then(() => postJSON(url, { id, draft, ...extra })).then(() => said('Draft saved', false), e => said(e.message, true));
    return inflight;
  };
  for (const inp of inputs) {
    inp.addEventListener('input', () => { typed = dirty = true; clearTimeout(timer); timer = setTimeout(save, DRAFT_PAUSE_MS); });
    inp.addEventListener('blur', save);
  }
  getJSON(url + '?' + new URLSearchParams({ id, ...extra })).then(({ draft }) => {
    if (typed || !Array.isArray(draft) || draft.length !== inputs.length) return;
    inputs.forEach((inp, i) => { inp.value = draft[i]; markPicked(inp); });
    said('Draft saved', false);
  }, () => {});
  return { settle: save };
}

let promptLines = 0;
// One question set's box, on the run and machine pages and the Questions page: one or more
// related questions answered together. An option fills its question's field, the answers are
// a draft until Send, in the run's or the agent state's dir (`extra` names the state), and one
// Send posts them all; a bubbling `prompt-sent` event says that the server replied to it. `sent`
// promises whether the last Send landed.
function questionBox(q, base, extra) {
  const box = el('div', 'prompt-box');
  // agent6's own start question (the fold says so): name the asker, since the
  // box otherwise reads as the model's.
  if (q.from_harness) box.appendChild(el('div', 'sub muted', 'agent6 asks'));
  // When the run reads the answer: its end and its resume change that while the box stays.
  const note = box.appendChild(el('div', 'sub muted'));
  box.setNote = (text) => { if (note.textContent !== text) note.textContent = text; };
  const qs = q.questions || [];
  const inputs = [];
  qs.forEach((sub, qi) => {
    const label = (qs.length > 1 ? (qi + 1) + '. ' : '') + (sub.question || 'The agent asked a question');
    const line = box.appendChild(el('div', 'q', label));
    line.id = 'prompt-line-' + ++promptLines;
    // The question names its field, and the group of its options and field.
    const row = el('div', 'form-row');
    row.setAttribute('role', 'group'); row.setAttribute('aria-labelledby', line.id);
    const inp = el('input', 'field');
    inp.setAttribute('aria-labelledby', line.id);
    inp.placeholder = (sub.options || []).length ? 'pick or type an answer…' : 'type an answer…';
    inp.addEventListener('input', () => markPicked(inp));
    for (const opt of (sub.options || [])) {
      const b = el('button', null, opt);
      b.setAttribute('aria-pressed', 'false');
      b.onclick = () => { inp.value = opt; inp.dispatchEvent(new Event('input')); };
      row.appendChild(b);
    }
    row.appendChild(inp); box.appendChild(row);
    inputs.push(inp);
  });
  const send = el('button', 'primary', 'Send');
  const end = el('div', 'form-row'); end.appendChild(send); box.appendChild(end);
  const draft = keepDraft(inputs, end, base + '/draft', q.id, extra);
  send.onclick = async () => {
    const answers = inputs.map(i => i.value.trim());
    // An all-empty Send asks first, as the TUI and the terminal do: the run reads empty answers.
    const many = qs.length > 1;
    if (answers.every(a => a === '') && !await confirmDialog(many ? 'Skip these questions?' : 'Skip this question?',
      many ? 'The agent gets empty answers. agent6 cannot take them back.' : 'The agent gets an empty answer. agent6 cannot take it back.',
      'Skip', true)) return;
    if (send.disabled) return; // the question closed while the dialog asked
    setPromptBusy(box, true); // from the draft's save on, so a second click sends nothing
    box.sent = draft.settle().then(() => postPrompt(box, base + '/answer', { id: q.id, answers, ...extra }))
      .then(() => true, e => { toast(e.message, true); return false; });
    await box.sent;
    box.dispatchEvent(new Event('prompt-sent', { bubbles: true }));
  };
  return box;
}

// Take a prompt that is no longer open off the page, or `keep` its box, closed and saying `why`,
// a text or a promise of one.
// `shell` is the box, or the Questions page's card around it. A frame can close a question before
// the reply to this box's own Send: an answer that landed takes the box with it.
async function closePrompt(shell, why, keep) {
  if (!keep) { dropPrompt(shell); return; }
  shell.classList.add('closed');
  const box = shell.closest('.prompt-box') || shell.querySelector('.prompt-box');
  if (await box.sent) { dropPrompt(shell); return; }
  const said = await why;
  box.setNote('');
  closeBox(box, said);
}

// Why a question's box closed, on every page: `q` is the question in its asker's state, if it is
// there. A stop, and nobody to ask, close one with answers that nobody gave (`unseen`).
function closedBy(q) {
  if (!q?.answered || q.unseen) return noLongerOpen;
  return q.answered_by === 'parent' ? answeredByParent : answeredElsewhere;
}

// The drawer shows launch settings. Only an exact match describes this execution.
function paintApprovalPolicy(cards, text) {
  const line = cards._conv.prompts.querySelector('.approval-policy');
  const head = cards.head?.firstElementChild;
  const watch = cards._policyWatch;
  if (watch && watch.line === line && watch.head === head && line.textContent === text) return;
  watch?.observer.disconnect();
  cards._policyWatch = null;
  if (!line) return;
  if (line.textContent !== text) line.textContent = text;
  const match = text.match(/^(?:(?:runs under |command sandbox: )isolation (\w+)|runs unsandboxed on this machine) · (network \w+)$/);
  if (!head || !match) { line.hidden = !text; return; }
  const settings = [...head.querySelectorAll('.setting')];
  const pair = ['isolation ' + (match[1] || 'none'), match[2]].map(part =>
    settings.find(span => span.textContent.replace(/^·\u00a0/, '') === part));
  if (!pair.every(Boolean)) { line.hidden = false; return; }
  const visible = new Set();
  const observer = new IntersectionObserver(entries => {
    if (cards._policyWatch?.observer !== observer) return;
    for (const entry of entries) {
      if (entry.intersectionRatio === 1) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    line.hidden = visible.size === 2;
  }, { threshold: 1 });
  cards._policyWatch = { line, head, observer };
  for (const span of pair) observer.observe(span);
}

// Reconcile by prompt id so a stream frame cannot replace a half-typed answer.
function paintPrompts(cards, s) {
  const host = cards._conv.prompts;
  // base is the POST prefix: sessions use /api/session/<id>, machines /api/machine/<name>.
  const base = cards._base || ('/api/session/' + encodeURIComponent(cards._id));
  // For a machine, the per-state dir the session (and its prompts) came from.
  // Question ids reset per state (question-1 in every state), so the answer must
  // carry it and the box key must include it: when the machine advances to a new
  // state, the key changes so the stale box is rebuilt rather than reused with a
  // now-wrong prompt still showing.
  const stateDir = cards._state || '';
  const pfx = stateDir ? stateDir + ':' : '';
  const extra = stateDir ? { state_dir: stateDir } : {};
  const build = {}, notes = {};
  let policy = '';
  // One box: the approval the run will take an answer to (the server's
  // open_approval_of; an answer to any other is refused as no longer open).
  for (const ap of (s.approvals || [])) {
    if (ap.answered || ap.id !== s.open_approval) continue;
    policy = ap.policy_line || '';
    build[pfx + 'ap:' + ap.id] = () => {
      // A group named by its question and the command under judgment, so each answer reads within them.
      const box = el('div', 'prompt-box');
      box.setAttribute('role', 'group');
      const head = ap.head || ap.prompt || 'Approve this action?';
      const q = box.appendChild(el('div', 'q'));
      q.append(icon('help'), ' ' + head + (ap.payload ? ':' : ''));
      q.id = 'prompt-line-' + ++promptLines;
      const names = [q.id];
      if (ap.payload) {
        // The command under judgment: fixed width, lexically marked (strings,
        // flags, pipes/redirects); no language detection, just a scanning aid.
        const pre = el('pre', 'cmd');
        pre.innerHTML = highlightCmd(ap.payload);
        pre.id = 'prompt-line-' + ++promptLines;
        names.push(pre.id);
        box.appendChild(pre);
      }
      box.setAttribute('aria-labelledby', names.join(' '));
      const line = box.appendChild(el('div', 'approval-policy muted'));
      line.id = 'prompt-line-' + ++promptLines;
      box.setAttribute('aria-describedby', line.id);
      const row = el('div', 'form-row');
      const send = (answer) => async () => { try { await postPrompt(box, base + '/approve', { id: ap.id, answer, ...extra }); } catch (e) { toast(e.message, true); } };
      // The answers the prompt offers, in the order every surface shows them; a
      // host's ask names the host on its standing answers.
      const host = (ap.scope || '').startsWith(hostScopePrefix);
      for (const a of approvalAnswers) {
        if (!(ap.answers || []).includes(a.answer)) continue;
        const b = el('button', !a.grants ? 'danger' : a.standing ? null : 'primary', host && a.hostLabel ? a.hostLabel : a.label);
        b.onclick = send(a.answer);
        row.appendChild(b);
      }
      box.appendChild(row);
      return box;
    };
  }
  const queued = new Set(); // the questions that pause nothing
  // An answer seen once stands: the run deletes its file a moment before its journal row lands.
  const seen = (cards._answered ||= new Set());
  for (const q of (s.questions || [])) {
    const set = pfx + q.id + '@' + q.asked_at;
    if (q.answered) seen.add(set);
    if (seen.has(set)) continue;
    if (q.blocking === false) queued.add(pfx + 'q:' + q.id);
    // A queued question, or one an earlier execution asked, pauses nothing: the run reads
    // the answer at its next turn, or at its resume once it has ended.
    const kind = q.wait === false ? 'queued' : 'asked by an earlier execution';
    notes[pfx + 'q:' + q.id] = q.blocking === false ? kind + (s.finished ? ' · the resume delivers the answer' : ' · the session reads the answer at its next turn') : '';
    build[pfx + 'q:' + q.id] = () => questionBox(q, base, extra);
  }
  // The prompts the run waits on come last, nearest the composer, where the conversation's tail shows them.
  const keys = Object.keys(build);
  const want = [...keys.filter(key => queued.has(key)), ...keys.filter(key => !queued.has(key))];
  const asked = new Map((s.questions || []).map(q => [pfx + 'q:' + q.id, q]));
  const have = new Map(Array.from(host.querySelectorAll(':scope > :not(.closed)'), box => [box.dataset.key, box]));
  for (const [key, box] of have) {
    if (!build[key]) closePrompt(box, closedBy(asked.get(key)), typedIn(box));
  }
  let prev = null;
  for (const key of want) {
    let box = have.get(key); // a live box keeps its input and focus; a new one lands after the one before it
    if (!box) {
      box = build[key](); box.dataset.key = key;
      let next = prev ? prev.nextSibling : host.firstChild;
      while (next?.classList.contains('closed')) next = next.nextSibling; // and after any closed there
      host.insertBefore(box, next);
    }
    box.setNote?.(notes[key]);
    prev = box;
  }
  paintApprovalPolicy(cards, policy);
}

// Budget and task graph: the live state, or the state as of the commit picked
// in the Latest commit card (the server folds the log up to that commit).
function paintDetails(cards, s, asOf) {
  const stamp = asOf ? `as of turn ${asOf.turn} · ${String(asOf.sha).slice(0, 7)}` : '';
  const liveTree = !asOf && !cards._diffPick?.sha && !cards._readOnly && !notLive(s) && s.session_actions?.resume !== false;
  if (cardChanged(cards, 'tasks', [s.tasks, liveTree, stamp])) cards._paintTasks(s.tasks || [], liveTree, stamp);
  if (!cardChanged(cards, 'budget', [s.budget, s.context_used_percent, stamp])) return;
  // budget
  const b = s.budget || {};
  cards.budget.innerHTML = '';
  const budgetRow = (label, value, cap, text) => {
    const row = el('div'), name = `${label}: ${text}`;
    if (cap > 0) {
      const meter = el('meter', 'budget-meter');
      meter.min = 0; meter.max = cap; meter.value = value;
      meter.high = cap * 0.85; meter.optimum = 0;
      row.append(fieldLabel(meter, name), meter);
    } else row.appendChild(el('div', 'muted', name));
    return row;
  };
  // `b.session` is the run's usage across executions; `b.tracker` is the budget tracker's
  // beside its caps (null = unknown, -1 = unlimited, 0 = refused); `b.account` is the
  // subscription account's latest reading. The usage text is the server's `usd_text`, the
  // plan reading the server's `plan_text` (percent, reset, when it was read).
  const run = b.tracker || {};
  cards.budget.appendChild(budgetRow('usage', run.usd || 0, run.usd_cap, b.usd_text || ''));
  if (run.unmetered_tokens) {
    const fbCap = run.tokens_fallback_cap || 0;
    const fbText = `${run.unmetered_tokens}${fbCap > 0 ? ' / ' + fbCap : (fbCap === -1 ? ' (unlimited)' : '')} tokens`;
    cards.budget.appendChild(budgetRow('unmetered', run.unmetered_tokens, fbCap, fbText));
  }
  const account = b.account;
  if ((account && account.used_percent > 0) || run.plan_cap > 0) {
    // The meter compares this execution's observed points with its cap.
    const usedPct = account ? account.used_percent : 0;
    const planCap = run.plan_cap || 0;
    const executionPt = run.plan_observed_points || 0;
    const planText = (b.plan_text || `${usedPct}%`)
      + (planCap > 0 ? ` · moved ${executionPt.toFixed(1)}/${planCap}pt this run` : '');
    cards.budget.appendChild(budgetRow('plan', executionPt, planCap, planText));
  }
  // The context-window fill at the last model call (the TUI's `ctx: N%`, the
  // pause menu's readout): the fold's one rule, served as context_used_percent.
  const ctxPct = typeof s.context_used_percent === 'number' ? ` · context ${s.context_used_percent}%` : '';
  // The cached side of the input is the bulk of a long run's tokens (the run
  // summary's cache_r/cache_w columns); absent from journals written before it
  // was recorded, so it shows only when nonzero.
  const cached = (run.cache_read_tokens || run.cache_write_tokens)
    ? ` · cached read ${run.cache_read_tokens||0} · cached written ${run.cache_write_tokens||0}` : '';
  cards.budget.appendChild(el('div', 'muted', `tokens: in ${run.input_tokens||0} · out ${run.output_tokens||0}${cached}${ctxPct}`));

  if (stamp) cards.budget.prepend(el('div', 'sub muted', stamp));
}

// A closed More menu still offers its controls. Only hidden buttons are absent.
function paintRunRefusals(cards) {
  const buttons = [cards._fork_btn, cards._review_btn, cards._merge_btn, cards._rm_btn];
  const reasons = buttons.map(b => b.disabled && !b.hidden && !b.hasAttribute('aria-disabled') ? b.title : '');
  if (!cardChanged(cards, 'refusals', reasons)) return;
  const groups = new Map();
  buttons.forEach((button, i) => {
    button.removeAttribute('aria-describedby');
    const reason = reasons[i];
    if (!reason) return;
    if (!groups.has(reason)) groups.set(reason, []);
    groups.get(reason).push(button);
  });
  cards._refusals.replaceChildren();
  for (const [reason, group] of groups) {
    const names = group.map(b => b.textContent.replace(/…$/, ''));
    const line = cards._refusals.appendChild(el('div', null, names.join(', ') + ': ' + reason));
    line.id = 'run-refusal-' + cards._refusals.childElementCount;
    for (const button of group) button.setAttribute('aria-describedby', line.id);
  }
}

function paintRun(cards, s) {
  const children = s.children || [];
  if (cardChanged(cards, 'children', children)) cards.children(children);
  paintFindings(cards, s);
  const isDead = notLive(s);
  // An ended run hides its live controls; a reviewer's record offers no compact, fork, merge or review.
  const offered = (action) => s.session_actions?.[action] !== false;
  if (cards._background_btn) cards._background_btn.dataset.target = s.foreground_target || '';
  const shown = { stop: !isDead, turn: !isDead, compact: !isDead && s.session_actions?.compact === true,
                  background: !isDead && s.session_actions?.background === true,
                  clear: !isDead && s.session_actions?.clear === true,
                  fork: offered('fork'), merge: offered('merge') && (!s.merged_into_parent || s.unmerged),
                  review: offered('review') };
  for (const name in shown) {
    const button = cards['_' + name + '_btn'];
    if (button) button.hidden = !shown[name];
  }
  // Fork and Merge read the manifest first and need agent6's commit chain.
  const chainRefusal = s.unreadable || (s.git_control === 'model' ? 'the model owns git in this session: no agent6 commit chain' : '');
  if (cards._fork_btn) {
    cards._fork_btn.disabled = !!chainRefusal;
    cards._fork_btn.title = chainRefusal;
  }
  if (cards._rm_btn) {
    cards._rm_btn.disabled = !isDead;
    cards._rm_btn.title = isDead ? "delete this session's history" : 'the session is still live; stop or let it finish first';
  }
  // Merge needs a finished run with unmerged commits: a live run (the server
  // refuses one), a run that recorded none (an ask, or no commit was made), or
  // already-merged work can't be merged. commits_ref is the run branch while
  // it exists, else the chain ref a branch_per_run=false run commits to.
  cards._run_branch = s.run_branch || '';
  cards._worktree = s.worktree || '';
  if (cards._review_btn) {
    cards._review_btn.disabled = !isDead;
    cards._review_btn.title = isDead ? 'review this session\'s record (a model call)' : 'the session is still live; its record is not complete';
  }
  if (cards._merge_btn) {
    const reviewRefusal = reviewMergeReason(s.review);
    cards._merge_btn.disabled = !!chainRefusal || !notLive(s) || !s.commits_ref || !!s.merged_into_checkout || !!reviewRefusal;
    cards._merge_btn.title = chainRefusal || reviewRefusal || (!notLive(s) ? 'the session is still live; stop or let it finish first'
      : s.merged_into_checkout ? 'already merged into ' + s.merged_into_checkout
      : s.commits_ref ? 'merge ' + s.commits_ref + (s.base_branch ? ' into ' + s.base_branch : '')
      : 'this session recorded no commits to merge');
  }
  if (cards._refusals) paintRunRefusals(cards);
  if (cards._composer) {
    cards._composer.setState(s);
    // A reviewer's record takes no steer and no resume.
    cards._composer.style.display = s.session_actions?.resume === false ? 'none' : '';
  }
  // header
  // The panel's own heading states the mode, the fact that tells an operator
  // what they are looking at.
  if (cards._head_title && s.mode) cards._head_title.textContent = s.mode[0].toUpperCase() + s.mode.slice(1);
  // A phone shows one widget at a time, so the state rides in the fixed header's crumb.
  if (cards._crumb && cardChanged(cards, 'crumb', [s.status_level, runState(s)])) {
    setCrumb(cards._crumb, pill(s.status_level, runState(s)), cards._copied);
  }
  const kv = el('div', 'kv');
  const add = (k, v) => { kv.appendChild(el('div', 'k', k)); kv.appendChild(el('div', 'v')).append(v); };
  add('task', s.task_line || '(none)');
  const id = s.session_id || cards._id || ''; // older logs carry no session_id in session.start
  add('id', cards._copied ? copyText('session id', id) : id);
  add('status', runState(s));
  // The harness's end sentence (a stop, a failure, a guard); an end the model wrote
  // itself is the conversation's last line, beside this panel.
  const modelEnds = ['answered', 'finish_planning', 'finish_session', 'silent_finish'];
  if (s.finished && s.end_summary && !modelEnds.includes(s.stop_reason)) add('ended', s.end_summary);
  // Where the run's work lives and where Merge puts it: consecutive spawns chain
  // branches, which is invisible without this line.
  if (s.forked_from) add('forked from', s.forked_from);
  if (s.branch_line) add('branch', s.branch_line);
  if (s.branch_line && s.run_branch) copyButton(kv.lastElementChild, 'branch name', s.run_branch);
  if (s.pins && s.pins.length) add('pins', s.pins.join(' | '));
  // What the run is serving: a dev server the agent started is reachable only
  // through `agent6 forward` (the run's network has no way in from outside).
  if (s.ports && s.ports.length) {
    add('serving', s.ports.join(', ') + ' · agent6 forward ' + (s.session_id || cards._id || '') + ' ' + s.ports[0]);
  }
  // Compare outcome (stamped into a child's manifest by --parallel's
  // auto-compare): where this child placed and why. Absent for a non-child run.
  if (s.placement && s.placement.line) add('compare', s.placement.line); // format_compare, server-side
  // The judge's reason sits under its compare row (as sessions show prints it).
  if (s.comparison && s.comparison.rationale) add('judge', s.comparison.rationale);
  // The CLI banner's fold, an inline block per setting, so a narrow card wraps between settings.
  if (s.policy) {
    add('settings', '');
    const parts = s.policy.split(' · ');
    parts.forEach((part, i) => {
      if (i) kv.lastElementChild.append(' ');
      kv.lastElementChild.appendChild(el('span', 'setting', (i ? '·\u00a0' : '') + part));
    });
  }
  if (s.last_model_call) {
    // A killed worker can leave a model.call without a model.result.
    const r = s.last_model_call;
    const inFlight = r.in_flight && s.live;
    add('actor', `${esc(r.actor)} / ${esc(r.model)}${inFlight ? ' …' : ''}`);
  }
  if (cardChanged(cards, 'head', kv.innerHTML)) cards.head.replaceChildren(kv);
  // A dead run's approvals are gone with its execution; its questions stay answerable.
  if (!cards._readOnly) paintPrompts(cards, isDead ? { questions: s.questions, finished: true } : s);

  const commitState = (cards._diffPick && cards._diffPick.sha && cards._commitState) ? cards._commitState : null;
  paintDetails(cards, commitState || s, commitState ? commitState.as_of : null);

  // conversation: the live in-progress turn paints from this frame at once (a
  // heartbeat ticks via hbTick() on a live-but-silent run so it reads as alive,
  // not hung); completed turns re-fold on a debounce.
  cards._conv.setLive(s);
  cards._conv.poke();
  hbState = {
    // The conversation shows its own line while the run waits on the operator.
    active: !notLive(s) && !!s.last_model_call && s.status !== 'waiting',
    actor: (s.last_model_call && s.last_model_call.actor) || 'worker',
    // Server-computed age: replayed history must not read as fresh activity
    // (an arrival anchor would show a 40-minute-wedged run as "working… 3s").
    last: Date.now() - 1000 * (s.last_event_age_s || 0),
    // Seconds from the last event to the next attempt: this clock need not agree with the server's.
    wait: (s.last_model_call?.retry_at || 0) - s.last_event_at,
    spin: 0,
  };
  hbTick();

  // Tool rows open to the recorded arguments and result without flooding the drawer.
  const shownCalls = (s.tool_calls || []).slice(-30);
  if (cardChanged(cards, 'tools', shownCalls)) {
    cards.tools.innerHTML = '';
    const calls = el('div', 'calls');
    for (const tc of shownCalls) {
      const call = el('details', 'call');
      const summary = el('summary', 'chevron');
      const head = el('div', 'call-head');
      if (tc.ok === false) head.appendChild(el('span', 'dot'));
      head.appendChild(el('span', 'name', tc.name));
      // The row opens the call, so its path copies from a button of its own.
      if (tc.path) copyButton(head, 'path', tc.path);
      if (tc.command_line) copyButton(head, 'command line', tc.command_line);
      const extra = String(tc.args_preview || '').split('\n').length - 1 + String(tc.result_summary || '').split('\n').length - 1;
      if (extra > 0) head.appendChild(el('span', 'more-note', `+${plural(extra, 'more line')}`));
      summary.appendChild(head);
      const a = el('div', 'args');
      a.textContent = firstLine(tc.args_preview, 90) + (tc.result_summary ? '  → ' + firstLine(tc.result_summary, 90) : '');
      summary.appendChild(a);
      const outcome = [tc.exit_code == null ? '' : `exit ${tc.exit_code}`,
        tc.duration_s == null ? '' : `${Number(tc.duration_s.toFixed(2))}s`].filter(Boolean).join(' in ');
      const detail = [tc.args_detail, tc.result_summary && `→ ${tc.result_summary}`, outcome];
      call.append(summary);
      // The opened call shows the command line its row's button copies.
      if (tc.command_line) call.appendChild(el('div', 'call-line mono')).appendChild(copyText('command line', tc.command_line));
      call.appendChild(el('pre', 'call-full', detail.filter(Boolean).join('\n')));
      calls.appendChild(call);
    }
    if (!shownCalls.length) cards.tools.appendChild(el('div', 'muted', 'no tool calls yet'));
    else cards.tools.appendChild(calls);
  }

  // shells: the roster every surface reads off disk, one line per command
  const shells = s.shells || [];
  if (cardChanged(cards, 'shells', shells)) {
    cards.shells.innerHTML = '';
    for (const line of shells) cards.shells.appendChild(el('div', 'shell', line));
    cards.shells.parentElement.style.display = shells.length ? '' : 'none';
  }

  paintLog(cards, s);

  if (cards._plan_btn) {
    cards._plan_btn.style.display = s.mode === 'plan' && s.plan_md ? '' : 'none';
  }
  // plan.md: the planning run's deliverable (the CLI prints it at the end).
  if (cardChanged(cards, 'plan', s.plan_md || '')) {
    cards.plan.innerHTML = '';
    const planCard = cards.plan.parentElement;
    if (s.plan_md) {
      const block = cards.plan.appendChild(el('div', 'copy-block'));
      copyButton(block, 'plan', s.plan_md, {stop: true});
      block.appendChild(el('pre', 'plan', s.plan_md));
      planCard.style.display = '';
    } else {
      planCard.style.display = 'none';
    }
  }

  paintCommits(cards, s);
}

// A frame rebuilds a card only when its content changed: a rebuild drops selection, focus and scroll.
function cardChanged(cards, name, shown) {
  const key = JSON.stringify(shown);
  if (cards['_shown_' + name] === key) return false;
  cards['_shown_' + name] = key;
  return true;
}

// The event log appends the lines log_count says are new and follows its end while the reader is there.
function paintLog(cards, s) {
  const box = cards.log, count = s.log_count || 0, tail = s.log_tail || [];
  const fresh = cards._logCount === undefined ? -1 : count - cards._logCount;
  const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 40;
  let log = box.querySelector('.log');
  if (!log || fresh < 0 || fresh > tail.length) {
    log = el('div', 'log');
    box.replaceChildren(log);
    for (const line of tail.slice(-200)) log.appendChild(el('div', null, line));
  } else {
    for (const line of tail.slice(tail.length - fresh)) log.appendChild(el('div', null, line));
    while (log.childElementCount > 200) log.firstElementChild.remove();
  }
  cards._logCount = count;
  if (atEnd) box.scrollTop = box.scrollHeight;
}

// The latest commit's diff and a commit picker, which hides when the model owns git or none exist.
function paintCommits(cards, s) {
  cards._frame = s; // "latest commit" paints the newest frame's details
  const preview = s.recent_diffs?.at(-1);
  if (!cardChanged(cards, 'diff', [s.mode, s.git_control, s.commits_ref, s.commits, preview])) return;
  cards.diff.innerHTML = '';
  cards._diffGeneration = (cards._diffGeneration || 0) + 1;
  cards._diffCache ||= new Map();
  // An ask or a plan never commits: no card, as the shells card goes without a shell.
  cards.diff.parentElement.style.display = s.mode === 'ask' || s.mode === 'plan' ? 'none' : '';
  const commits = (s.commits || []).slice().reverse();
  if (s.git_control === 'model') {
    cards.diff.appendChild(el('div', 'muted', 'the model owns git in this session: no commit chain'));
  } else if (!commits.length) {
    cards.diff.appendChild(el('div', 'muted', 'no commit yet'));
  } else {
    const nav = el('div', 'row pickers'); // the composers' picker-row style
    const sel = el('select', 'field');
    sel.setAttribute('aria-label', 'Commit');
    sel.appendChild(new Option('latest commit', ''));
    for (const st of commits) sel.appendChild(new Option(st.label, st.sha)); // the server's RunCommit.label
    const cum = document.createElement('input'); cum.type = 'checkbox';
    const cumLabel = el('label', 'pick');
    cumLabel.appendChild(cum); cumLabel.appendChild(el('span', 'muted', 'cumulative'));
    const pick = cards._diffPick || { sha: '', cumulative: false };
    sel.value = pick.sha; cum.checked = pick.cumulative;
    // Cumulative applies to a chosen commit: with "latest commit" picked the box
    // is off and disabled, as the TUI's is.
    const syncCum = () => { if (!sel.value) { cum.checked = false; } cum.disabled = !sel.value; };
    syncCum();
    nav.appendChild(sel); copyButton(nav, 'commit hash', () => sel.value || commits[0].sha, {stop: true});
    nav.appendChild(cumLabel);
    cards.diff.appendChild(nav);
    const body = el('div');
    cards.diff.appendChild(body);
    // A line number quotes its line into this session's composer; the picked commit names it.
    quoteDiffLines(body, side => {
      const pick = cards._diffPick || { sha: '', cumulative: false };
      const sha = (pick.sha || commits[0].sha).slice(0, 12);
      if (side === 'head') return 'commit ' + sha;
      return pick.cumulative ? "the session's base" : 'the parent of commit ' + sha;
    }, note => { if (cards._composer) cards._composer.quote(note); });
    const show = async () => {
      cards._diffPick = { sha: sel.value, cumulative: cum.checked };
      body.innerHTML = '';
      syncCum();
      cards._diffPick.cumulative = cum.checked;
      const request = ++cards._diffGeneration;
      const current = () => request === cards._diffGeneration && body.isConnected;
      const selected = sel.value, sha = selected || commits[0].sha;
      // The task and budget snapshot belongs to the commit, not to the diff mode.
      if (cards._commitState?.as_of?.sha !== selected) {
        cards._commitState = null; paintDetails(cards, cards._frame, null);
      }
      // The log holds the latest commit's diff; a picked commit's is a fetch away.
      const recorded = !selected && preview?.sha === sha;
      // The server reads git before a recorded failure, so the failure only holds the place.
      const loading = el('div', 'muted', (recorded && preview.error) || 'loading the diff…');
      const latest = recorded && preview.patch;
      // The journal caps its preview; the full diff replaces the preview and this note.
      const cut = latest && preview.truncated ? el('div', 'muted', 'Recorded patch truncated') : null;
      if (latest) body.append(renderDiff({patch: latest}), ...(cut ? [cut] : []));
      else body.appendChild(loading);
      const url = cards._base + '/diff?sha=' + encodeURIComponent(sha) + '&cumulative=' + (cum.checked ? '1' : '0');
      try {
        if (!cards._diffCache.has(url)) cards._diffCache.set(url, getJSON(url).catch(e => { cards._diffCache.delete(url); throw e; }));
        const d = await cards._diffCache.get(url);
        // The parent's import replaces a journal preview with the commit's own diff.
        if (d.recorded) cards._diffCache.delete(url);
        if (!current()) return;
        body.innerHTML = ''; body.appendChild(renderDiff(d));
        if (d.note) body.appendChild(el('div', 'muted', d.note));
        if (!selected || cards._commitState) return;
        const st = await getJSON(cards._base + '?commit=' + encodeURIComponent(selected));
        if (!current()) return;
        cards._commitState = st; paintDetails(cards, st, st.as_of);
      } catch (e) {
        loading.remove();
        // Only a whole preview stands in for the full diff.
        if (current() && (!latest || cut)) body.appendChild(el('div', 'muted', e.message));
      }
    };
    sel.onchange = show; cum.onchange = show;
    show();
  }
}

function renderDiff(diff) {
  return renderUnified(parseUnifiedDiff(diff.patch), true, diff.old_spans, diff.new_spans);
}
