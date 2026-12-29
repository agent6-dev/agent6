// Keep both the row and the tooltip in a repeated button's accessible description.
let titleIds = 0;
function describedBy(title, control) {
  title.id ||= 'title-' + ++titleIds;
  const ids = [title.id];
  if (control.title) {
    const own = el('span', null, control.title);
    own.id = 'title-' + ++titleIds; own.hidden = true;
    control.after(own); ids.push(own.id);
  }
  control.setAttribute('aria-describedby', ids.join(' '));
}
const FOCUSABLE = 'a[href], button, input, select, textarea, summary, [tabindex]';
function rowOf(e) { while (e && e.rowKey === undefined) e = e.parentElement; return e; }
function controlKey(e) {
  const name = e.getAttribute('aria-label') || e.getAttribute('href') || e.labels?.[0]?.textContent
    || (e.matches('button, summary') ? e.textContent.trim() : '');
  return JSON.stringify([rowOf(e)?.rowKey ?? null, e.tagName, name]);
}
// Restore focus only if the repaint dropped it and the user has not moved it since.
function refocus(held, scope, fallback) {
  const now = document.activeElement;
  if (!held || held === document.body || (now && now !== document.body)) return;
  if (held.isConnected && held.checkVisibility()) { held.focus({ preventScroll: true }); return; }
  const key = controlKey(held), row = rowOf(held);
  const controls = scope ? [...scope.querySelectorAll(FOCUSABLE)].filter(c => c.checkVisibility()) : [];
  const same = controls.find(c => controlKey(c) === key);
  const sameRow = row ? controls.find(c => rowOf(c)?.rowKey === row.rowKey) : null;
  for (const c of [same, sameRow]) { c?.focus(); if (c && document.activeElement === c) return; }
  fallback?.focus();
}

// Whether a field of the box holds text or the focus, which removing the box would take away.
// Keep a box's unsent text under a key, across a reload and in every box with that key. The function
// it returns empties the box once a text is sent, unless the box holds other text by then.
function keepTyped(field, key) {
  field.value = recall(key, '');
  field.addEventListener('input', () => { if (field.value) remember(key, field.value); else forget(key); });
  return sent => {
    if (recall(key, '') === sent) forget(key);
    if (field.value === sent) field.value = '';
  };
}
function typedIn(box) { return [...box.querySelectorAll('input,textarea')].some(f => f.value || f === document.activeElement); }
// A closed field is read-only, not disabled: it keeps the focus, and its text to select and copy.
function closeField(field, closed) { field.readOnly = closed; setBusy(field, closed); }
// Disabling the focused button would drop the focus to the page: the field it acts on takes it.
function disableButton(button, disabled, field) {
  if (disabled && button === document.activeElement) field?.focus({ preventScroll: true });
  button.disabled = disabled;
}
// Say each reason once, after the names of the buttons it closes: `refused` picks those, and their title is the reason.
let refusalLines = 0;
function paintRefusals(host, buttons, refused) {
  const groups = new Map();
  for (const button of buttons) {
    button.removeAttribute('aria-describedby');
    if (!refused(button)) continue;
    if (!groups.has(button.title)) groups.set(button.title, []);
    groups.get(button.title).push(button);
  }
  host.replaceChildren();
  for (const [reason, group] of groups) {
    const names = new Set(group.map(b => b.textContent.replace(/…$/, '')));
    const line = host.appendChild(el('div', null, [...names].join(', ') + ': ' + reason));
    line.id = 'refusal-' + ++refusalLines;
    for (const button of group) button.setAttribute('aria-describedby', line.id);
  }
}
// Close a box that stays, with the reason in its status line; an empty reason opens it again.
function closeBox(box, why) {
  const fields = [...box.querySelectorAll('input,textarea')];
  for (const field of fields) closeField(field, !!why);
  for (const button of box.querySelectorAll('button')) disableButton(button, !!why, fields[0]);
  const note = box.querySelector('[role=status]');
  note.textContent = why;
  note.classList.toggle('err', !!why); note.classList.toggle('muted', !why);
}

// Take a prompt off the page. An empty mark holds the focus it had until that moves on: the next Tab
// goes on from its place, and the prompt that lands there next takes nothing.
function dropPrompt(shell) {
  if (!shell.contains(document.activeElement)) { shell.remove(); return; }
  const mark = el('span', 'closed place');
  mark.tabIndex = -1;
  mark.onblur = () => { if (document.activeElement !== mark) mark.remove(); }; // it stays when the window loses the focus
  shell.replaceWith(mark);
  mark.focus({ preventScroll: true });
}

// A busy control reads disabled and keeps the focus, which disabling it would drop to the page.
function setBusy(control, busy) { if (busy) control.setAttribute('aria-disabled', 'true'); else control.removeAttribute('aria-disabled'); }

// Run a button's action one at a time.
function runOnce(button, action, ready = () => true, field = null) {
  let busy = false;
  button.sync = () => {
    disableButton(button, !ready(), field);
    setBusy(button, busy);
  };
  const run = async (...args) => {
    if (busy || !ready()) return;
    busy = true; button.sync();
    try { await action(...args); } finally { busy = false; button.sync(); }
  };
  button.onclick = () => run();
  button.sync();
  return run;
}

function pickerRow(pairs) {
  const row = el('div', 'row pickers');
  for (const [text, control] of pairs) {
    const pick = el('label', 'pick');
    const label = el('span', 'muted', text);
    if (control.type === 'checkbox') pick.append(control, label); else pick.append(label, control);
    row.appendChild(pick);
  }
  return row;
}
// A programmatic pick must dispatch input to refresh the phone summary.
function pickerSummary(rows, words) {
  const fold = el('button', 'fold picker-summary');
  const line = fold.appendChild(el('span'));
  const paint = () => { line.textContent = words().filter(Boolean).join(' · '); };
  fold.setAttribute('aria-expanded', 'false');
  fold.onclick = () => fold.setAttribute('aria-expanded', String(fold.getAttribute('aria-expanded') !== 'true'));
  for (const row of rows) row.addEventListener('input', paint);
  paint();
  return fold;
}
// Replace a picker's options with its rows; the pick stays while a row offers it.
function fillRows(select, rows, pick = select.value) {
  select.replaceChildren(...rows.map(r => new Option(r.label, r.value)));
  select.value = rows.some(r => r.value === pick) ? pick : '';
}
// The pattern matches directive.parse_pick.
const PICK_LINE = /^\s*(?:\/now\s+)?\/(?:effort|model|preset)(?!\S)/i;
// Set the picker that a line names, for the next message to take, and return its name, or '' for a value only shown.
async function typePick(text, picks, place) {
  const { preset, model, effort } = picks;
  const d = await postJSON('/api/pick', { text, preset: preset.value, model: model.value, effort: effort.value, ...place });
  toast(d.text);
  const select = picks[d.picker];
  if (select.value === d.value) return '';
  if (![...select.options].some(o => o.value === d.value)) select.append(new Option(d.label, d.value));
  select.value = d.value;
  select.dispatchEvent(new Event('input', { bubbles: true }));
  return d.picker;
}
const pickedName = (select) => (select.selectedOptions[0]?.text || '').replace(/ \((config default|as recorded)\)$/, '');
// A role's row holds its model in brackets: the role is the pick.
const pickedModel = (select) => {
  const m = pickedName(select).replace(/ \([^)]*\/[^)]*\)$/, '').split('/').pop();
  return m === 'none' ? 'no model' : m;
};
