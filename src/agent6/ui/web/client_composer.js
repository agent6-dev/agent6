// A fork created by /undo restores the text in its own composer.
let pendingComposerFill = '';

function openCommandHelp(rows) {
  const dialog = openDialog('/help', 'wide');
  if (!dialog) return;
  for (const [name, description] of rows) {
    const line = dialog.appendChild(el('p'));
    line.append(el('strong', null, name), '  ', description);
  }
}

function openRestate(text) {
  const dialog = openDialog('Since your last message', 'wide');
  if (!dialog) return;
  dialog.appendChild(el('pre', null, text));
}

// Journal history includes instructions sent before resume and from other surfaces.
function openHistorySearch(id, onPick) {
  const entries = () => getJSON('/api/session/' + encodeURIComponent(id) + '/conversation').then(d => {
    const seen = new Set(), lines = [];
    for (const t of (d.operator_inputs || []).slice().reverse()) {
      const line = t.split(/\s+/).join(' ').trim();
      if (line && !seen.has(line)) { seen.add(line); lines.push(line); }
    }
    return lines;
  });
  openPicker({
    title: 'Search past messages',
    placeholder: 'type to narrow…',
    rows: entries,
    empty: '(no past messages yet)',
    limit: 8,
    typed: true,
    haystack: (t) => t.toLowerCase(),
    paint: (t, o) => { o.textContent = t; },
    pick: onPick,
  });
}

// The message of a resume and the picks it took along, by session, until an execution has started.
const sentMessages = new Map();

const SEND_ICON = '<svg class="ic" viewBox="0 0 24 24" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke="currentColor" aria-hidden="true"><path d="M4 4 21.5 12 4 20l3-8z"/><path d="M7 12h7"/></svg>';
function makeComposer(id) {
  const root = el('div', 'composer');
  const row = el('div', 'row');
  const ta = el('textarea', 'field');
  const sendBtn = el('button', 'primary send');
  sendBtn.innerHTML = SEND_ICON;
  const verb = sendBtn.appendChild(el('span'));
  sendBtn.onmousedown = (e) => e.preventDefault(); // a click or a tap leaves the focus, and a phone's keyboard, in the entry
  keepTyped(ta, 'a6-draft-' + id);
  ta.oninput = () => sendBtn.sync();
  const clearDraft = () => { ta.value = ''; ta.dispatchEvent(new Event('input')); };
  const hint = el('div', 'hint');
  const refusal = el('div', 'refusal');
  // The rows follow the session's record and the selected preset.
  const preset = el('select', 'field');
  const model = el('select', 'field');
  const effort = el('select', 'field');
  const picks = { preset, model, effort };
  for (const select of [preset, model, effort]) fillRows(select, [{ value: '', label: '…' }]);
  const presetRow = pickerRow([['continue under preset', preset], ['model', model], ['effort', effort]]);
  const summary = pickerSummary([presetRow], () => ['preset: ' + pickedName(preset), pickedModel(model), 'effort: ' + pickedName(effort)]);
  presetRow.style.display = summary.style.display = 'none';
  let rowRequest = 0;
  const readRows = () => {
    const request = ++rowRequest, asked = model.value;
    getJSON('/api/session/' + encodeURIComponent(id) + '/resume_defaults?preset=' + encodeURIComponent(preset.value) + '&model=' + encodeURIComponent(asked))
      .then(d => {
        if (request !== rowRequest) return;
        preset.options[0].textContent = d.preset_label;
        fillRows(model, d.model_rows);
        fillRows(effort, d.effort_rows);
        if (model.value !== asked) readRows(); // the preset does not offer the model that the effort followed
        model.dispatchEvent(new Event('input', { bubbles: true }));
      }).catch(() => {});
  };
  preset.onchange = model.onchange = readRows;
  let rowShown = false;
  let presetsFilled = false;
  const fillPresets = () => {
    if (presetsFilled) return;
    presetsFilled = true;
    getJSON('/api/config/completion/agent6.preset').then(d => {
      const first = { value: '', label: preset.options[0].text };
      fillRows(preset, [first, ...(d.values || []).map(p => ({ value: p, label: p }))]);
    }).catch(() => {});
  };
  let execution = ''; // the last one the page saw start
  // A started execution took the message and recorded its picks. Refused before that, both come back.
  const settleSent = () => {
    const sent = sentMessages.get(id);
    if (!sentMessages.delete(id)) return;
    if (sent.execution === execution && !ta.value && !attached.count()) {
      ta.value = sent.text; ta.dispatchEvent(new Event('input'));
      attached.put(sent.images);
    }
    for (const [name, select] of Object.entries(picks)) {
      const pick = sent.execution === execution ? sent[name] : '';
      if (![...select.options].some(o => o.value === pick)) select.append(new Option(pick, pick));
      select.value = pick;
    }
  };
  let finished = null; // unknown until the first SSE frame
  let needsWork = false;
  let refused = '';
  let closed = false; // an ended session that cannot resume
  let busy = false;
  let modelGit = false;
  let actions;
  const commandRows = () => {
    const rows = finished === false ? composerCommands.steer : composerCommands.resume;
    return rows.filter(([command]) => !(modelGit && command === '/undo') &&
      (command !== '/clear' || actions?.clear === true) &&
      (command !== '/compact' || actions?.compact === true));
  };
  const picked = () => ({ preset: preset.value, model: model.value, effort: effort.value });
  const pickedPreset = () => finished ? preset.value : ''; // a live session has its own preset
  const commands = attachCommandCompletion(ta, root, commandRows);
  const args = attachDirectiveCompletion(ta, root, commandRows, () => id, pickedPreset);
  const paths = attachPathCompletion(ta, root, () => id);
  const attached = attachImages(ta, root, () => sendBtn.sync());
  const apply = () => {
    closed = !!finished && !!refused;
    closeField(ta, closed);
    ta.readOnly ||= busy;
    for (const select of Object.values(picks)) select.disabled = busy; // their picks go out with the message
    refusal.textContent = closed ? 'cannot resume: ' + refused : '';
    ta.title = refusal.textContent;
    hint.hidden = closed;
    const word = finished && !needsWork ? 'Resume' : 'Send';
    verb.textContent = sendBtn.title = word;
    sendBtn.setAttribute('aria-label', word);
    sendBtn.sync();
    if (closed) {
      presetRow.style.display = summary.style.display = 'none';
      ta.placeholder = '';
      rowShown = false;
      return;
    }
    presetRow.style.display = summary.style.display = finished ? '' : 'none';
    if (finished) fillPresets();
    if (finished && !rowShown) { settleSent(); readRows(); }
    rowShown = !!finished;
    if (busy) { hint.textContent = 'resuming…'; return; }
    const keys = ' · Ctrl+R past messages · Ctrl+K switch session · ? keys';
    if (finished && needsWork) {
      ta.placeholder = 'what should it do next…';
      hint.replaceChildren(...enterHint('Enter sends · Shift+Enter newline',
        'Send continues it with your instruction · Enter newline'), keys);
    } else if (finished) {
      ta.placeholder = 'continue this session…';
      hint.replaceChildren(...enterHint('Enter resumes this session with the instruction · Resume with none just resumes · Shift+Enter newline',
        'Resume continues this session with the instruction (empty = just resume) · Enter newline'), keys);
    } else {
      ta.placeholder = 'message the session';
      hint.replaceChildren(...enterHint('Enter sends the instruction at the session\'s next safe boundary · ' + sendNowKey + ' sends it now · Shift+Enter newline',
        'Send injects the instruction at the session\'s next safe boundary · Enter newline'), keys);
    }
  };
  const resume = async (text) => {
    // A typed follow-up reads as a message: only a bare resume says it is resuming.
    const bare = !text && !attached.count();
    busy = true; apply();
    try {
      await postJSON('/api/session/' + encodeURIComponent(id) + '/resume', attached.into({ text, ...picked() }));
      sentMessages.set(id, { execution, ...picked(), text, images: attached.items() });
      const under = Object.entries(picked()).filter(([, value]) => value).map(pick => pick.join(' ')).join(', ');
      if (bare) toast(under ? 'resuming the session under ' + under + '…' : 'resuming the session…');
      // A parked run is already unfinished; only a live worker or a new execution confirms a resume.
      for (let i = 0; i < 25; i++) {
        await new Promise(r => setTimeout(r, 1000));
        if (!root.isConnected) return;
        let s; try { s = await getJSON('/api/session/' + encodeURIComponent(id)); } catch (_) { continue; }
        if (s && (s.live === true || s.execution_id !== execution)) { clearDraft(); attached.clear(); route(); return; }
      }
      toast('the resume has not started yet; check `agent6 sessions`', true);
    } catch (e) { toast(e.message, true); }
    busy = false; apply();
  };
  if (pendingComposerFill) {
    const fill = pendingComposerFill;
    pendingComposerFill = '';
    setTimeout(() => fillAsEdit(ta, fill), 0); // after the view attaches
  }
  ta.onkeydown = (e) => {
    if (composing(e)) return;
    if (commands.onKeyDown(e) || args.onKeyDown(e) || paths.onKeyDown(e)) return;
    if (e.key === 'r' && e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey) {
      e.preventDefault();
      if (!ta.readOnly) openHistorySearch(id, (text) => fillAsEdit(ta, text));
      return;
    }
    if (!enterSends(e)) return;
    e.preventDefault();
    // Enter sends only what is typed or attached; the button resumes an ended run bare.
    if (!ta.value.trim() && !attached.count()) return;
    send(e.ctrlKey);
  };
  const send = runOnce(sendBtn, (now) => {
    const typed = ta.value.trim();
    const text = now && !finished && typed && !typed.startsWith('/') ? '/now ' + typed : typed;
    if (text === '/help') {
      clearDraft();
      return openCommandHelp(commandRows());
    }
    if (text === '/stop') {
      // The typed stop is already deliberate; the Stop button asks for confirmation.
      if (finished) { toast('nothing to stop: the session is not live', true); return; }
      return postStop('/api/session/' + encodeURIComponent(id))
        .then(() => clearDraft())
        .catch(err => toast(err.message, true));
    }
    if (text === '/restate') {
      return getJSON('/api/session/' + encodeURIComponent(id) + '/restate')
        .then(d => { openRestate(d.text || ''); clearDraft(); })
        .catch(err => toast(err.message, true));
    }
    if (text === '/shells') {
      clearDraft();
      const card = document.querySelector('[data-w="shells"]');
      if (!card || card.style.display === 'none') { toast('no background commands this run'); return; }
      if (document.querySelector('.drawer.closed')) document.querySelector('.details-btn').click();
      const pick = document.querySelector('.wmenu button[data-w="shells"]');
      if (pick) pick.click();
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });
      return;
    }
    if (text === '/undo') {
      if (modelGit) { toast('the model owns git in this session: no agent6 commit chain', true); return; }
      // A live undo forks at the next boundary; its stream identifies the new session.
      if (!finished) {
        return postJSON('/api/session/' + encodeURIComponent(id) + '/steer', { text })
          .then(() => { toast('undo requested; applies at the next step'); clearDraft(); })
          .catch(err => toast(err.message, true));
      }
      return postJSON('/api/session/' + encodeURIComponent(id) + '/undo', {})
        .then(d => {
          toast('undone: forked to ' + d.new_session_id + (d.notice ? '\n' + d.notice : ''));
          pendingComposerFill = d.undone_text || '';
          location.hash = '#/session/' + encodeURIComponent(d.new_session_id);
        })
        .catch(err => toast(err.message, true));
    }
    if (finished && PICK_LINE.test(text)) {
      return typePick(text, picks, { session_id: id })
        .then(name => { if (name && name !== 'effort') readRows(); clearDraft(); })
        .catch(err => toast(err.message, true));
    }
    if (!finished || /^\/stop\s/i.test(text)) {
      return postJSON('/api/session/' + encodeURIComponent(id) + '/steer', attached.into({ text }))
        .then(r => { toast((r && r.message) || 'steer sent'); clearDraft(); attached.clear(); })
        .catch(err => toast(err.message, true));
    }
    return resume(text);
  }, () => finished !== null && !busy && !closed && (!!ta.value.trim() || attached.count() > 0 || (finished && !needsWork)), ta);
  row.appendChild(ta); row.appendChild(sendBtn);
  root.appendChild(summary); root.appendChild(presetRow); root.appendChild(attached.head(fieldLabel(ta, 'Message to the session'))); root.appendChild(attached.tray); root.appendChild(row); root.appendChild(refusal); root.appendChild(hint);
  const preview = attachParallelPreview(ta, root, () => closed ? null : {preset: pickedPreset(), session_id: id});
  preset.addEventListener('change', preview);
  root.quote = (note) => {
    const typed = ta.value.replace(/\s+$/, '');
    ta.value = (typed ? typed + '\n\n' : '') + note;
    ta.dispatchEvent(new Event('input'));
    ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
  };
  root.setState = (s) => {
    if (busy) return;
    if (s.execution_id !== execution) rowShown = false; // a new execution can have changed the record
    execution = s.execution_id;
    modelGit = s.git_control === 'model';
    actions = s.session_actions;
    needsWork = s.needs_new_work === true;
    refused = s.unreadable || s.manifest_resume_blocker || '';
    if (typeof s.live === 'boolean') { finished = !s.live; apply(); }
    else { finished = notLive(s); apply(); }
  };
  apply();
  return root;
}
