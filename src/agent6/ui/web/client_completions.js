// execCommand preserves native undo history for a programmatic fill.
function fillAsEdit(ta, text) {
  ta.focus();
  ta.setSelectionRange(0, ta.value.length);
  let ok = false;
  try { ok = document.execCommand('insertText', false, text); } catch (_) { ok = false; }
  if (!ok) {
    ta.value = text;
    ta.dispatchEvent(new Event('input', { bubbles: true }));
  }
  ta.setSelectionRange(ta.value.length, ta.value.length);
}

// POST keeps the operator's task out of URLs.
function attachParallelPreview(field, root, options) {
  const box = el('div', 'parallel-preview');
  box.setAttribute('role', 'status');
  root.appendChild(box);
  let timer, generation = 0;
  const refresh = () => {
    clearTimeout(timer);
    const current = ++generation;
    const text = field.value;
    const extra = options();
    // The last preview keeps its place until the next one is ready, so the button holds still.
    if (!extra || !/^\s*\/parallel(?:\s|$)/i.test(text)) { box.hidden = true; return; }
    timer = setTimeout(async () => {
      try {
        const reply = await postJSON('/api/parallel_preview', {text, ...extra});
        if (current !== generation) return;
        box.textContent = reply.preview;
      } catch (error) {
        if (current !== generation) return;
        box.textContent = 'Preview unavailable: ' + error.message;
      }
      box.hidden = !box.textContent;
    }, 100);
  };
  field.addEventListener('input', refresh);
  refresh();
  return refresh;
}

// The command and argument popups share one entry and must not clear each other's selection.
let completionLists = 0;
function unpointPopup(entry, box) {
  if (entry.getAttribute('aria-controls') !== box.id) return;
  entry.removeAttribute('aria-controls'); entry.removeAttribute('aria-activedescendant');
}
const COMPLETION_NAMES = { efforts: 'Efforts', models: 'Roles and model ids', presets: 'Presets', running: 'Running ids', selectors: 'Roles and model ids' };
// The fragment matches directive_completion.argument_fragment.
function attachDirectiveCompletion(task, root, offered, session = () => '', preset = () => '') {
  let request = null, box = null, items = [], active = -1, timer;
  task.setAttribute('aria-autocomplete', 'list');
  const frag = () => {
    const v = task.value, caret = task.selectionStart;
    const first = /^\s*(\/\S+)\s/.exec(v);
    if (task.readOnly || !first || caret < first[0].length) return null;
    const word = first[1].toLowerCase();
    const kind = offered().find(([name]) => name === word)?.[2];
    if (!kind) return null;
    if (kind !== 'models') { // one word
      const fragStart = /^\s*\S+\s+/.exec(v)[0].length;
      const arg = v.slice(fragStart).trimEnd();
      if (caret < fragStart || /\s/.test(arg)) return null;
      return {kind, fragStart, fragEnd: fragStart + arg.length, text: arg.slice(0, caret - fragStart)};
    }
    const markers = [...v.matchAll(/(?<!\S)\/\S+/g)].filter(m => m[0].toLowerCase() === word)
      .map(m => ({start: m.index, end: m.index + m[0].length}));
    const marker = markers.filter(m => m.end < caret).pop();
    if (!marker || !/\s/.test(v[marker.end])) return null;
    const segmentEnd = markers.find(m => m.start > marker.start)?.start ?? v.length;
    const separator = /(^|\s)--(?=\s|$)/.exec(v.slice(marker.end, segmentEnd));
    const end = separator ? marker.end + separator.index + separator[1].length : segmentEnd;
    let start = marker.end;
    while (start < end && /\s/.test(v[start])) start++;
    if (caret < start || caret > end) return null;
    // A selector is one word: words a space separates are task text.
    if (v.slice(start, end).split(',').some(item => /\S\s+\S/.test(item))) return null;
    let fragStart = start + v.slice(start, caret).lastIndexOf(',') + 1;
    let fragEnd = caret;
    while (fragEnd < end && v[fragEnd] !== ',') fragEnd++;
    while (fragStart < fragEnd && /\s/.test(v[fragStart])) fragStart++;
    while (fragEnd > fragStart && /\s/.test(v[fragEnd - 1])) fragEnd--;
    if (/^\p{Decimal_Number}+$/u.test(v.slice(fragStart, fragEnd))) return null;  // a child count
    const effort = /^[^/:]*:/.exec(v.slice(fragStart, fragEnd));
    if (effort) {
      fragStart += effort[0].length;
      if (caret < fragStart) return null;
    }
    return { kind, fragStart, fragEnd, text: v.slice(fragStart, Math.min(caret, fragEnd)) };
  };
  const hide = () => {
    if (box) { unpointPopup(task, box); box.remove(); box = null; }
    items = []; active = -1;
  };
  const close = () => { clearTimeout(timer); hide(); request = null; };
  const insert = (value) => {
    const f = frag(); if (!f) { close(); return; }
    const v = task.value;
    task.value = v.slice(0, f.fragStart) + value + v.slice(f.fragEnd);
    const pos = f.fragStart + value.length;
    task.setSelectionRange(pos, pos); task.focus();
    task.dispatchEvent(new Event('input', {bubbles: true}));
    close();
  };
  // The last answer stays painted until the next one arrives.
  const load = (url) => {
    const current = request = {url, values: request?.values || []};
    getJSON(url).then(d => {
      if (current !== request) return;
      current.values = d.values || [];
      paint();
    }).catch(() => { if (current === request) close(); });
  };
  const render = () => {
    clearTimeout(timer);
    const f = frag();
    if (!f) { close(); return; }
    const query = new URLSearchParams();
    if (session()) query.set('session', session());
    if ((f.kind === 'models' || f.kind === 'selectors') && preset()) query.set('preset', preset());
    const url = '/api/directive/completion/' + f.kind + (query.size ? '?' + query : '');
    if (request?.url !== url) { close(); load(url); return; }
    // The running ids change while the entry holds the fragment; the roles and model ids do not.
    if (f.kind === 'running') timer = setTimeout(load, 100, url);
    paint();
  };
  const paint = () => {
    const f = frag();
    if (!f) { close(); return; }
    const values = request.values;
    const q = f.text.toLowerCase();
    const hit = m => m.toLowerCase();
    items = values.filter(m => hit(m).startsWith(q)).concat(values.filter(m => hit(m).includes(q) && !hit(m).startsWith(q))).slice(0, 8);
    if (!items.length) { hide(); return; }
    if (active >= items.length) active = -1;
    if (!box) {
      box = el('div', 'ac-pop'); box.id = 'completion-' + ++completionLists; box.setAttribute('role', 'listbox');
      box.setAttribute('aria-label', COMPLETION_NAMES[f.kind]);
      root.appendChild(box); task.setAttribute('aria-controls', box.id);
    }
    box.textContent = '';
    items.forEach((m, i) => {
      const o = el('div', 'ac-item' + (i === active ? ' on' : ''), m);
      o.id = box.id + '-' + i; o.setAttribute('role', 'option'); o.setAttribute('aria-selected', String(i === active));
      o.onmousedown = (e) => { e.preventDefault(); insert(m); };
      box.appendChild(o);
    });
    if (active >= 0) task.setAttribute('aria-activedescendant', box.id + '-' + active);
    else task.removeAttribute('aria-activedescendant');
  };
  task.addEventListener('input', () => { active = -1; render(); });
  task.addEventListener('click', render);
  task.addEventListener('blur', () => setTimeout(close, 120));
  return { onKeyDown(e) {
    if (!box || !items.length || composing(e)) return false;
    if (e.key === 'ArrowDown') { e.preventDefault(); active = (active + 1) % items.length; paint(); return true; }
    if (e.key === 'ArrowUp') { e.preventDefault(); active = (active - 1 + items.length) % items.length; paint(); return true; }
    if (e.key === 'Tab') { e.preventDefault(); insert(items[active >= 0 ? active : 0]); return true; }
    if (e.key === 'Enter' && active >= 0) { e.preventDefault(); insert(items[active]); return true; }
    if (e.key === 'Escape') { e.preventDefault(); close(); return true; }
    return false;
  } };
}

// A message's images, pasted, dropped or picked. The limits mirror agent6.media; the server checks each image again.
const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'];
const IMAGE_MAX_BYTES = 2 * 1024 * 1024, IMAGE_MAX_COUNT = 4;
function attachImages(ta, root, onChange = () => {}) {
  const tray = el('div', 'attachments'); tray.hidden = true;
  const input = el('input'); input.type = 'file'; input.accept = IMAGE_TYPES.join(','); input.multiple = true; input.hidden = true;
  const button = el('button', 'quiet attach', 'Image…'); button.type = 'button';
  button.title = 'Attach an image; a paste or a drop attaches one too';
  let items = [];
  const paint = () => {
    tray.replaceChildren(...items.map((item, i) => {
      const chip = el('span', 'attachment');
      const thumb = el('img'); thumb.src = 'data:' + item.media_type + ';base64,' + item.data; thumb.alt = '';
      const remove = closeButton('Remove ' + item.name, () => { items.splice(i, 1); paint(); });
      remove.type = 'button';
      chip.append(thumb, el('span', null, item.name + ' · ' + Math.ceil(item.size / 1024) + 'KiB'), remove);
      return chip;
    }));
    tray.hidden = !items.length;
    onChange();
  };
  const base64 = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  const add = async (files) => {
    for (const file of files) {
      const name = file.name || 'image';
      if (!IMAGE_TYPES.includes(file.type)) { toast(name + ' is not a PNG, JPEG, GIF or WebP image', true); continue; }
      if (file.size > IMAGE_MAX_BYTES) { toast(name + ' is over the 2MiB limit', true); continue; }
      if (items.length >= IMAGE_MAX_COUNT) { toast('a message carries at most four images', true); break; }
      try { items.push({ media_type: file.type, data: await base64(file), name, size: file.size }); }
      catch (e) { toast(name + ' could not be read: ' + e.message, true); }
    }
    paint();
  };
  button.onclick = () => input.click();
  input.onchange = () => { add([...input.files]); input.value = ''; };
  ta.addEventListener('paste', (e) => {
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) { e.preventDefault(); add(files); }
  });
  root.addEventListener('dragover', (e) => { if (e.dataTransfer?.types.includes('Files')) e.preventDefault(); });
  root.addEventListener('drop', (e) => {
    const files = [...(e.dataTransfer?.files || [])];
    if (files.length) { e.preventDefault(); add(files); }
  });
  return {
    tray,
    // The entry's label line, with the button at its end: the entry's row keeps its width.
    head: (label) => { const line = el('div', 'entry-head'); line.append(label, button, input); return line; },
    count: () => items.length,
    items: () => items,
    put: (kept) => { items = kept; paint(); },
    // A body without images stays the body a text message always sent.
    into: (body) => items.length ? { ...body, images: items.map(({ media_type, data }) => ({ media_type, data })) } : body,
    clear: () => { items = []; paint(); },
  };
}

// The fragment matches agent6.ui.path_completion.path_fragment.
function attachPathCompletion(ta, root, session = () => '') {
  let box = null, items = [], more = 0, active = -1, timer, generation = 0;
  ta.setAttribute('aria-autocomplete', 'list');
  const frag = () => {
    const caret = ta.selectionStart;
    const m = /(?<![\p{L}\p{N}_@/])@([A-Za-z0-9_./-]*)$/u.exec(ta.value.slice(0, caret));
    return m && !ta.readOnly ? { start: m.index, end: caret, text: m[1] } : null;
  };
  const close = () => {
    clearTimeout(timer); generation++;
    if (box) { unpointPopup(ta, box); box.remove(); box = null; }
    items = []; more = 0; active = -1;
  };
  const insert = (path) => {
    const f = frag(); if (!f) { close(); return; }
    ta.focus(); ta.setSelectionRange(f.start, f.end);
    let ok = false;
    try { ok = document.execCommand('insertText', false, path + ' '); } catch (_) { ok = false; }
    if (!ok) {
      ta.setRangeText(path + ' ', f.start, f.end, 'end');
      ta.dispatchEvent(new Event('input', { bubbles: true }));
    }
    close();
  };
  const paint = () => {
    if (!items.length) { close(); return; }
    if (active >= items.length) active = -1;
    if (!box) {
      box = el('div', 'ac-pop'); box.id = 'completion-' + ++completionLists; box.setAttribute('role', 'listbox');
      box.setAttribute('aria-label', 'Workspace files');
      root.appendChild(box); ta.setAttribute('aria-controls', box.id);
    }
    box.textContent = '';
    items.forEach((path, i) => {
      const o = el('div', 'ac-item' + (i === active ? ' on' : ''), path);
      o.id = box.id + '-' + i; o.setAttribute('role', 'option'); o.setAttribute('aria-selected', String(i === active));
      o.onmousedown = (e) => { e.preventDefault(); insert(path); };
      box.appendChild(o);
    });
    if (more) box.appendChild(el('div', 'ac-more muted', '+' + more + ' more, keep typing'));
    if (active >= 0) ta.setAttribute('aria-activedescendant', box.id + '-' + active);
    else ta.removeAttribute('aria-activedescendant');
  };
  const render = () => {
    clearTimeout(timer);
    const current = ++generation;
    const f = frag();
    if (!f) { close(); return; }
    timer = setTimeout(async () => {
      let d;
      try { d = await getJSON('/api/path/completion?q=' + encodeURIComponent(f.text) + '&session=' + encodeURIComponent(session())); }
      catch (_) { if (current === generation) close(); return; }
      if (current !== generation) return;
      items = d.paths || []; more = d.more || 0; active = -1;
      paint();
    }, 100);
  };
  ta.addEventListener('input', render);
  ta.addEventListener('click', render);
  ta.addEventListener('blur', () => setTimeout(close, 120));
  return { onKeyDown(e) {
    if (!box || !items.length || composing(e)) return false;
    if (e.key === 'ArrowDown') { e.preventDefault(); active = (active + 1) % items.length; paint(); return true; }
    if (e.key === 'ArrowUp') { e.preventDefault(); active = (active - 1 + items.length) % items.length; paint(); return true; }
    if (e.key === 'Tab') { e.preventDefault(); insert(items[active >= 0 ? active : 0]); return true; }
    if (e.key === 'Enter' && active >= 0) { e.preventDefault(); insert(items[active]); return true; }
    if (e.key === 'Escape') { e.preventDefault(); close(); return true; }
    return false;
  } };
}

function attachCommandCompletion(ta, root, offered) {
  let box = null, items = [], active = -1;
  ta.setAttribute('aria-autocomplete', 'list');
  const word = () => {
    const v = ta.value;
    return !ta.readOnly && v.startsWith('/') && !/\s/.test(v) ? v : null;
  };
  const close = () => {
    if (box) { unpointPopup(ta, box); box.remove(); box = null; }
    items = []; active = -1;
  };
  const insert = (cmd) => {
    fillAsEdit(ta, cmd + ' ');
    close();
  };
  const render = () => {
    const w = word();
    if (w === null) { close(); return; }
    items = offered().filter(([command]) => command.startsWith(w));
    if (!items.length) { close(); return; }
    if (active >= items.length) active = -1;
    if (!box) {
      box = el('div', 'ac-pop'); box.id = 'completion-' + ++completionLists; box.setAttribute('role', 'listbox');
      box.setAttribute('aria-label', 'Directives');
      root.appendChild(box); ta.setAttribute('aria-controls', box.id);
    }
    box.textContent = '';
    items.forEach(([c, help], i) => {
      const o = el('div', 'ac-item' + (i === active ? ' on' : ''));
      o.id = box.id + '-' + i; o.setAttribute('role', 'option'); o.setAttribute('aria-selected', String(i === active));
      o.appendChild(el('span', null, c));
      o.appendChild(el('span', 'muted', ' · ' + help));
      o.onmousedown = (e) => { e.preventDefault(); insert(c); };
      box.appendChild(o);
    });
    if (active >= 0) {
      const option = box.children[active];
      ta.setAttribute('aria-activedescendant', option.id);
      option.scrollIntoView({block: 'nearest', container: 'nearest'});
    } else ta.removeAttribute('aria-activedescendant');
  };
  ta.addEventListener('input', () => { active = -1; render(); });
  ta.addEventListener('click', render);
  ta.addEventListener('blur', () => setTimeout(close, 120));
  return { onKeyDown(e) {
    if (!box || !items.length || composing(e)) return false;
    if (e.key === 'ArrowDown') { e.preventDefault(); active = (active + 1) % items.length; render(); return true; }
    if (e.key === 'ArrowUp') { e.preventDefault(); active = (active - 1 + items.length) % items.length; render(); return true; }
    if (e.key === 'Tab') { e.preventDefault(); insert(items[active >= 0 ? active : 0][0]); return true; }
    if (e.key === 'Enter' && active >= 0) { e.preventDefault(); insert(items[active][0]); return true; }
    if (e.key === 'Escape') { e.preventDefault(); close(); return true; }
    return false;
  } };
}
