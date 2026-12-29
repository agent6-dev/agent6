// Children in the session's Details column. Only a disclosed row reads its conversation.
const CHILD_REFRESH_MS = 1000;

function childFacts(c) {
  const model = [c.model, c.route !== c.model && c.route, c.effort && `effort ${c.effort}`].filter(Boolean).join(' · ');
  // The figure `budget_usage.format_usd` prints: cents from one cent up, four decimals below it.
  const usd = c.spend_usd, mark = c.usd_partial ? '~' : '';
  const usage = !(c.launched || c.settled) ? ''
    : usd ? `${mark}$${usd.toFixed(usd >= 0.01 ? 2 : 4)}` : c.usd_partial ? '$?' : '$0';
  return [
    [c.holds_task && `holds task ${c.holds_task}`, model, c.current_tool, c.turn != null && `turn ${c.turn}`, c.tokens != null && `${c.tokens.toLocaleString()} tokens`,
     usage, c.elapsed_s != null && `${c.elapsed_s}s elapsed`],
    [c.commits != null && `${plural(c.commits, 'commit')} beyond start`, c.end?.ref, c.error],
    [c.verdict_order.length && `verdict: ${c.verdict_order.join(', ')}`, c.verdict_summary],
  ].map(line => line.filter(Boolean).join(' · ')).filter(Boolean).join('\n');
}

function childRow(sid, card, readOnly, parent) {
  const base = '/api/session/' + encodeURIComponent(sid);
  const row = el('details', 'child-row');
  const summary = row.appendChild(el('summary', 'chevron'));
  const headline = summary.appendChild(el('strong'));
  // The row's click toggles it, so each value it names copies from a button of its own.
  const copies = summary.appendChild(el('span', 'child-copies'));
  const facts = summary.appendChild(el('span', 'child-facts muted sub'));
  const body = row.appendChild(el('div', 'child-body'));
  const link = el('a', null, sid);
  link.href = '#/session/' + encodeURIComponent(sid);
  const recent = el('pre', 'plan');
  const conversation = el('div');
  conversation.append(el('strong', 'sub', 'Recent conversation'), recent);
  const identity = copyText('session id', sid); identity.classList.add('sub');
  // The merge commit the summary's button copies, whole, for a reader without that button.
  const merged = el('div', 'sub');
  const task = el('div', 'copy-block');
  body.append(link, identity, merged, task, conversation);

  const controls = el('div');
  const entry = el('textarea', 'field');
  entry.rows = 2;
  const sent = keepTyped(entry, 'a6-draft-' + sid); // the key of the child's own message box
  const send = el('button', 'primary', 'Send');
  const stop = el('button', 'danger', 'Stop…');
  stop.onclick = () => stopRun(parent, sid, child.status === 'queued');
  const buttons = el('div', 'row wrap');
  buttons.append(send, stop);
  // A queued child reads no message, so its Stop… stands alone until the child leaves the queue.
  const waiting = el('div', 'row wrap');
  const offerStop = queued => {
    if (queued === (waiting.parentElement === body)) return;
    if (queued) { waiting.append(stop); body.append(waiting); } else { waiting.remove(); buttons.append(stop); }
    stop.disabled = !queued && entry.readOnly;
  };
  // Over the entry: lines that land above the box can push its foot out of sight.
  const note = el('span', 'sub muted');
  note.setAttribute('role', 'status');
  const head = el('div', 'row wrap');
  head.append(fieldLabel(entry, 'Message'), note);
  controls.append(head, entry, buttons);
  // The box shows while the child takes a message. Typed text or the focus keeps it, closed, past
  // the child's end: the same box takes messages again once the child continues.
  const offer = takes => {
    if (takes) {
      if (entry.readOnly) closeBox(controls, '');
      if (!controls.isConnected) body.appendChild(controls);
    } else if (!typedIn(controls)) controls.remove();
    else if (!entry.readOnly) {
      closeBox(controls, 'not sent: this session has ended');
      // The ended conversation's last lines push the box down.
      if (entry === document.activeElement) controls.scrollIntoView({ block: 'nearest' });
    }
  };
  runOnce(send, async () => {
    const draft = entry.value;
    if (!draft.trim()) return;
    try {
      const d = await postJSON(base + '/steer', { text: draft });
      sent(draft);
      toast(d.message || 'message sent');
    } catch (err) { toast(err.message, true); }
    if (entry.readOnly) offer(false); // the child ended meanwhile
  }, () => !entry.readOnly);
  entry.onkeydown = e => { if (enterSends(e)) { e.preventDefault(); send.click(); } };

  let child, busy = false, live = false, seenStatus = null;
  row.paint = c => {
    if (child?.task !== c.task) {
      const preview = c.task.slice(0, 120).split('\n', 3).join('\n');
      task.replaceChildren(el('strong', 'sub', 'Prompt'));
      copyButton(task, 'prompt', c.task, {stop: true});
      if (preview === c.task) task.append(el('pre', 'child-prompt', c.task));
      else {
        const full = el('details');
        full.append(el('summary', 'chevron', 'Full prompt'), el('pre', 'child-prompt', c.task));
        task.append(el('pre', 'child-prompt', preview.trimEnd() + '…'), full);
      }
    }
    child = c;
    const kind = c.source === 'panel' ? 'reviewer' : 'attempt';
    const place = c.number > 0 ? `${kind} ${c.number}` : kind;
    const title = `${place} · ${c.status_label} · ${firstLine(c.task, 60) || sid}`;
    if (headline.textContent !== title) headline.textContent = title;
    const values = [['session id', sid], ['merge commit hash', c.merge?.sha], ['ref name', c.end?.ref]]
      .filter(([, value]) => value);
    if (JSON.stringify(values) !== copies.dataset.values) {
      copies.dataset.values = JSON.stringify(values);
      copies.replaceChildren();
      for (const [what, value] of values) copyButton(copies, what, value);
    }
    if (merged.dataset.sha !== (c.merge?.sha || '')) {
      merged.dataset.sha = c.merge?.sha || '';
      merged.replaceChildren(...c.merge?.sha ? ['merge commit ', copyText('merge commit hash', c.merge.sha)] : []);
      merged.hidden = !c.merge?.sha;
    }
    const meta = childFacts(c);
    if (facts.textContent !== meta) facts.textContent = meta;
    if (!c.launched) { live = false; seenStatus = null; offer(false); }
    offerStop(c.status === 'queued' && !readOnly);
    link.hidden = conversation.hidden = !c.launched;
    identity.hidden = c.launched;
  };
  row.refresh = async () => {
    if (busy || !child?.launched || !row.open || !card.open || !row.checkVisibility()) return;
    // A stop and a continuation can fall between two parent frames that both say running.
    if (!live && child.end && seenStatus === child.status) return;
    busy = true;
    const status = child.status;
    try {
      const d = await getJSON(base + '/conversation?recent=1');
      if (!row.isConnected || !child.launched) return;
      seenStatus = status;
      live = d.live;
      const text = d.text || (live ? 'No conversation yet.' : 'No conversation recorded.');
      if (recent.textContent !== text) recent.textContent = text;
      offer(live && !readOnly);
    } catch (err) {
      recent.textContent = err.message;
      seenStatus = null;
      if (!typedIn(controls)) controls.remove(); // the read failed: whether the child ended is unknown
    } finally { busy = false; }
  };
  row.ontoggle = async () => {
    if (!row.open) return;
    seenStatus = null;
    await row.refresh();
    // Reveal the controls on opening, never on a poll or after focus has moved.
    if (row.open && document.activeElement === summary) row.scrollIntoView({ block: 'nearest' });
  };
  return row;
}

function childrenCard(drawer, readOnly, parent) {
  const card = drawer.appendChild(el('details', 'card card-children'));
  card.dataset.w = 'children';
  const summary = card.appendChild(el('summary', 'chevron'));
  const countsText = summary.appendChild(el('span'));
  const rows = card.appendChild(el('div'));
  let timer;
  const poll = () => {
    clearTimeout(timer);
    if (!card.open || !card.isConnected) return;
    for (const row of rows.children) row.refresh();
    timer = setTimeout(poll, CHILD_REFRESH_MS);
  };
  card.ontoggle = poll;
  return children => {
    card.style.display = children.length ? '' : 'none';
    const counts = new Map();
    for (const c of children) {
      // A finished child counts by what became of its work, any other by its own status.
      // Its label alone says a branch holds the work its parent retained.
      const merged = c.status_label.includes(' · merged into ') && 'merged';
      const word = (c.end?.status === 'finished' && c.merge ? merged || c.merge.status : c.status).replaceAll('_', ' ');
      counts.set(word, (counts.get(word) || 0) + 1);
    }
    const label = 'children: ' + [...counts].map(([word, count]) => `${count} ${word}`).join(', ');
    if (countsText.textContent !== label) countsText.textContent = summary.title = label;
    // Keep each disclosure and its input. patchRows moves existing rows without taking focus.
    patchRows(rows, children.map(c => ({ key: c.session_id, data: c.session_id,
      paint: () => childRow(c.session_id, card, readOnly, parent) })));
    children.forEach((c, i) => rows.children[i].paint(c));
  };
}
