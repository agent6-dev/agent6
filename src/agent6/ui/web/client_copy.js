// --- copy on a click -------------------------------------------------------------
// A copy control writes the whole value with navigator.clipboard, which exists only in a secure
// context (HTTPS or localhost): elsewhere no control shows. A click that ends a text selection
// copies nothing, so selecting by hand still works.
async function writeCopy(text) {
  try { await navigator.clipboard.writeText(text); toast('Copied'); }
  catch (e) { toast('Could not copy: ' + e.message, true); }
}
// Text that copies `value` on a click; a getter reads a value that changes without a repaint.
// Its name is the text it shows and its title says what a click copies. It stays out of the tab
// order unless `stop`: a keyboard user selects and copies the text.
function copyText(what, value, shown = value, {stop = false} = {}) {
  if (!globalThis.navigator?.clipboard) return el('span', null, shown);
  const b = el('button', 'copy-text', shown);
  b.type = 'button'; b.title = 'Copy ' + what;
  if (!stop) b.tabIndex = -1;
  b.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') e.stopPropagation(); };
  b.onclick = e => {
    e.preventDefault(); e.stopPropagation();
    if (getSelection().isCollapsed) writeCopy(typeof value === 'function' ? value() : value);
  };
  return b;
}
// A small button beside a control whose own click opens, selects or toggles something.
function copyButton(host, what, value, {stop = false} = {}) {
  if (!globalThis.navigator?.clipboard) return null;
  const b = copyText(what, value, '', {stop});
  b.className = 'copy-button'; b.setAttribute('aria-label', b.title); b.appendChild(icon('copy'));
  host.appendChild(b);
  return b;
}
