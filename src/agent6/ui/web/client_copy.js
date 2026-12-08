// --- copy on a click -------------------------------------------------------------
// A copy control writes the whole value with navigator.clipboard, which exists only in a secure
// context (HTTPS or localhost): elsewhere no control shows. A click that ends a text selection
// copies nothing, so selecting by hand still works.
// A control character but tab, LF or CR acts as typed input in a terminal: refused, never stripped.
const COPY_REFUSED = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]/;
async function writeCopy(text) {
  if (COPY_REFUSED.test(text)) { toast('Could not copy: the text holds a control character', true); return; }
  try { await navigator.clipboard.writeText(text); toast('Copied'); }
  catch (e) { toast('Could not copy: ' + e.message, true); }
}
// Text that copies `value` on a click; a getter reads a value that changes without a repaint.
// Its name is the text it shows and its title says what a click copies. It stays out of the tab
// order unless `stop`: a keyboard user selects and copies the text. `write` stands in for the
// clipboard in a document that has none: the Markdown preview, which also has no `el`.
function copyText(what, value, shown = value, {stop = false, write = globalThis.navigator?.clipboard && writeCopy} = {}) {
  if (!write) return el('span', null, shown);
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'copy-text'; b.textContent = shown; b.title = 'Copy ' + what;
  if (!stop) b.tabIndex = -1;
  b.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') e.stopPropagation(); };
  b.onclick = e => {
    e.preventDefault(); e.stopPropagation();
    if (getSelection().isCollapsed) write(typeof value === 'function' ? value() : value);
  };
  return b;
}
// A small button beside a control whose own click opens, selects or toggles something.
function copyButton(host, what, value, {stop = false, write = globalThis.navigator?.clipboard && writeCopy} = {}) {
  if (!write) return null;
  const b = copyText(what, value, '', {stop, write});
  b.className = 'copy-button'; b.setAttribute('aria-label', b.title); b.appendChild(icon('copy'));
  host.appendChild(b);
  return b;
}
