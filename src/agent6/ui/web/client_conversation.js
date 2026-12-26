const DETAIL_CYCLE = { collapsed: 'expanded', expanded: 'hidden', hidden: 'collapsed' };

// A transcript keeps the literal delimiters when styling inline and fenced code.
function proseLines() {
  let fence = '';
  return text => {
    const frag = document.createDocumentFragment();
    text.split('\n').forEach((line, i) => {
      if (i) frag.append('\n');
      const mark = /^\s*(`{3,}|~{3,})/.exec(line)?.[1];
      frag.append(fence || mark ? el('code', null, line) : withCode(line, true));
      if (!fence && mark) fence = mark;
      else if (mark?.startsWith(fence) && line.trim() === mark) fence = '';
    });
    return frag;
  };
}

// On phones the page scrolls the conversation instead of its box.
const phoneLayout = matchMedia('(width <= 48.75em)');
function makeConv(url, box, body, empty = {}) {
  const conv = {
    items: [], open: new Map(),
    detail: recall('a6-detail', '') || 'collapsed',
    timer: null,
    finished: false,
  };
  const itemsHost = el('div', 'conv');
  const liveHost = el('div', 'conv conv-live');
  const button = el('button', 'mini');
  conv.detailButton = button;
  let recordedDetail = false, liveThinking = false, liveState = null;
  const showControl = () => { button.hidden = !recordedDetail && !liveThinking; };
  showControl();
  liveHost.style.display = 'none';
  conv.prompts = el('div', 'prompts'); // paintPrompts' boxes, after the last line, so new lines land above them
  conv.prompts.setAttribute('aria-live', 'polite'); // a prompt on screen raises no message to read out
  body.append(itemsHost, liveHost, conv.prompts);
  const scroller = () => phoneLayout.matches ? document.scrollingElement : box;
  if (!phoneLayout.matches) box.classList.add('tail');
  let from = scroller(), top = 0;
  const mark = () => {
    const s = scroller();
    // The page and box offsets are unrelated after a layout switch.
    if (s !== from) { from = s; top = s.scrollTop; if (s === box) conv.toTail(); }
    if (s === box || s.scrollHeight > s.clientHeight) {
      // Scroll events arrive a frame late; appended lines can move the tail in the meantime.
      if (s.scrollTop + s.clientHeight >= s.scrollHeight - 40) box.classList.add('tail');
      else if (s.scrollTop < top) box.classList.remove('tail');
    }
    top = s.scrollTop;
    box.classList.toggle('scrolled', box.scrollTop > 0);
  };
  box.addEventListener('scroll', mark);
  const pageScroll = () => box.isConnected ? mark() : removeEventListener('scroll', pageScroll);
  addEventListener('scroll', pageScroll);
  const toEnd = () => { const s = scroller(); s.scrollTop = s.scrollHeight; };
  const follows = () => box.classList.contains('tail') && box.checkVisibility();
  const follow = new ResizeObserver(() => { if (follows()) toEnd(); mark(); });
  follow.observe(box); follow.observe(body);
  // Removing lines during a paint can clamp the offset without a user scroll.
  new MutationObserver(() => { top = Math.min(top, scroller().scrollTop); }).observe(body, { childList: true, subtree: true });
  conv.toTail = () => { box.classList.add('tail'); toEnd(); };
  conv.openPrompt = () => conv.prompts.querySelector(':scope > :not(.closed)');
  // Whether an open prompt is on screen: the reader is at the tail, with no dialog over it.
  conv.showsPrompt = () => follows() && !!conv.openPrompt() && !document.querySelector('dialog[open]');
  const emptyNote = () => conv.finished
    ? empty.done || 'this session made no conversation'
    : empty.live || 'no conversation yet; it appears as the session streams';

  const paintItems = () => {
    const refocus = itemsHost.contains(document.activeElement);
    itemsHost.innerHTML = '';
    let shown = 0;
    conv.items.forEach((it, i) => {
      if ((it.kind === 'thinking' || it.kind === 'tool') && conv.detail === 'hidden') return;
      const div = el('div', 'ci' + (it.full ? ' exp' : ''));
      const technical = ['tool', 'verify', 'commit'].includes(it.kind);
      if (technical) div.classList.add('mono');
      div.dataset.i = i;
      let prose = proseLines();
      const render = line => {
        const ln = el('div');
        for (const [text, style] of line) {
          // A commit's line copies its full hash, which the line shows cut.
          let span;
          if (it.sha && style === 'commit') span = copyText('commit hash', it.sha, text);
          // A finding ID shows 7 characters, as the Git page shows a commit, and copies in full.
          else if (style === 'finding-id') span = copyText('finding ID', text, text.slice(0, 7));
          else {
            span = el('span');
            span.append(technical ? text : prose(text));
          }
          span.classList.add('s-' + style);
          ln.appendChild(span);
        }
        const hang = /^\s*(?:[\p{P}\p{S}]\s+)?/u.exec(ln.textContent)[0].length;
        if (hang) ln.style.setProperty('--hang', hang + 'ch');
        return ln;
      };
      const preview = it.lines.map(render);
      div.append(...preview);
      if (it.full) {
        // Share the tool or verification heading so it has only one search match.
        const sameHead = JSON.stringify(it.lines[0]) === JSON.stringify(it.full[0]);
        const full = el('section');
        if (!sameHead) prose = proseLines();
        for (const line of it.full.slice(sameHead ? 1 : 0)) full.append(render(line));
        div.append(full);
        let head = preview[0];
        const showDetail = open => {
          conv.open.set(i, open);
          const focused = document.activeElement === head;
          const stop = head.tabIndex;
          head.removeAttribute('role');
          head.removeAttribute('aria-expanded');
          head.removeAttribute('tabindex');
          for (const line of preview) line.hidden = open && !(sameHead && line === preview[0]);
          full.hidden = open ? false : 'until-found';
          div.title = open ? 'click to collapse' : 'click to expand';
          head = open && !sameHead ? full.firstElementChild : preview[0];
          head.setAttribute('role', 'button');
          head.setAttribute('aria-expanded', String(open));
          head.tabIndex = stop;
          if (focused) head.focus({ preventScroll: true });
        };
        full.addEventListener('beforematch', () => {
          box.classList.remove('tail');
          showDetail(true);
        });
        showDetail(conv.open.get(i) ?? (conv.detail === 'expanded'));
        const toggle = () => showDetail(!conv.open.get(i));
        div.onfocusin = () => {
          conv.stop = i;
          for (const other of itemsHost.querySelectorAll('[role=button]')) other.tabIndex = other === head ? 0 : -1;
        };
        div.onkeydown = (e) => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); return; }
          const heads = [...itemsHost.querySelectorAll('[role=button]')], at = heads.indexOf(head);
          const next = { ArrowUp: heads[at - 1], ArrowDown: heads[at + 1], Home: heads[0], End: heads.at(-1) }[e.key];
          if (next) { e.preventDefault(); next.focus(); }
        };
        div.onclick = () => {
          // A drag to copy must not toggle the item.
          const picked = getSelection();
          if (!picked.isCollapsed && div.contains(picked.anchorNode)) return;
          toggle();
        };
      }
      itemsHost.appendChild(div); shown++;
    });
    if (!shown && liveHost.style.display === 'none') {
      itemsHost.appendChild(el('div', 'muted conv-empty', emptyNote()));
    }
    const heads = itemsHost.querySelectorAll('[role=button]');
    const stop = itemsHost.querySelector('.ci[data-i="' + conv.stop + '"] [role=button]') || heads[heads.length - 1];
    if (stop) { stop.tabIndex = 0; if (refocus) stop.focus({ preventScroll: true }); }
  };

  // The live block shows the words of the call in flight that the items do not hold. A log line can
  // move words to the items, so once one lands the block waits for a read and repaints with the items.
  let spoken = null, since = 0; // the call whose words show, and how many items stood before them
  let waits = false, reading = false, again = false;
  const speaking = (s) => {
    const call = !s || notLive(s) || s.operator_blocked ? null : s.last_model_call;
    return call?.streamed_thinking || call?.streamed_text ? call : null;
  };
  // A line that lands mid-call, such as a child's end, takes the words before it along; and a read
  // can be ahead of the frame that ends the call.
  const unsaid = (kind, words) => {
    const item = conv.items.slice(since).findLast(it => it.kind === kind);
    if (!item) return words;
    // A thinking line leads with a mark or an indent, two characters wide.
    const said = (item.full || item.lines).map(line => line.map(([text]) => text).join('').slice(kind === 'thinking' ? 2 : 0)).join('\n');
    if (said.includes(words.trim())) return '';
    const last = said.slice(-200), at = words.lastIndexOf(last); // the frame cuts a long text's start
    return at < 0 ? words : words.slice(at + last.length).trimStart();
  };
  conv.refresh = async () => {
    if (conv.closed || !box.isConnected) return;
    if (reading) { again = true; return; } // one at a time: each folds the whole log
    reading = true; again = false;
    const settles = waits;
    let data; try { data = await getJSON(url); } catch (_) { data = null; } // the live block goes on without it
    reading = false;
    if (!box.isConnected) return;
    // Repainting unchanged text would discard a selection on every frame.
    const key = data && JSON.stringify(data.items || []);
    if (data && key !== conv.itemsKey) {
      conv.itemsKey = key;
      conv.items = data.items || [];
      recordedDetail = conv.items.some(it => it.full || it.kind === 'thinking' || it.kind === 'tool');
      showControl();
      paintItems();
    }
    if (settles) waits = false;
    if (!waits) spoken = speaking(liveState);
    if (liveState) paintLive();
    if (again) conv.refresh();
  };
  conv.poke = () => {
    if (conv.timer) return;
    conv.timer = setTimeout(() => { conv.timer = null; conv.refresh(); }, 900);
  };
  conv.close = () => { conv.closed = true; if (conv.timer) { clearTimeout(conv.timer); conv.timer = null; } };
  let revealedThinking = false;
  // The live lines: the words, else the state's own; sets whether the live block and the empty note show.
  const liveLines = (s, think, text) => {
    const mute = !think && !text;
    const note = itemsHost.querySelector('.conv-empty');
    if (mute && notLive(s)) {
      const dead = s.dead_state || '';
      liveHost.style.display = dead ? '' : 'none';
      if (note) { note.textContent = emptyNote(); note.style.display = dead ? 'none' : ''; }
      return dead ? [el('div', 'muted', dead)] : [];
    }
    // An unanswered prompt means neither thinking nor working.
    if (mute && s.operator_blocked) {
      const waiting = s.status === 'waiting';
      liveHost.style.display = waiting ? '' : 'none';
      if (note) note.style.display = 'none';
      return waiting ? [el('div', 'muted', '· ' + runState(s))] : [];
    }
    if (mute && !s.last_model_call) {
      liveHost.style.display = 'none';
      if (note) { note.textContent = emptyNote(); note.style.display = ''; }
      return [];
    }
    liveHost.style.display = '';
    if (note) note.style.display = 'none';
    if (mute) {
      const hb = el('div', 'muted'); hb.id = 'hb-line';
      return [hb];
    }
    const lines = [];
    if (think) {
      // The thinking label shows at every detail level; at hidden the words stay out of the page.
      const line = el('div');
      line.appendChild(el('span', 'lt', '· thinking… '));
      if (conv.detail !== 'hidden') {
        const words = line.appendChild(el('div', 's-thinking'));
        words.append(proseLines()(think));
        if (conv.detail !== 'expanded' && !revealedThinking) words.hidden = 'until-found';
        words.addEventListener('beforematch', () => {
          box.classList.remove('tail');
          revealedThinking = true;
        });
      }
      lines.push(line);
    }
    if (text) {
      const line = el('div');
      line.append(proseLines()(text));
      lines.push(line);
    }
    return lines;
  };
  conv.setLive = (s) => {
    const grew = s.log_count !== liveState?.log_count, call = speaking(s);
    liveState = s;
    conv.finished = notLive(s);
    if (spoken && grew) { waits = true; conv.refresh(); }
    if (waits) return;
    if (!spoken) since = conv.items.length;
    spoken = call;
    paintLive();
  };
  const paintLive = () => {
    const think = unsaid('thinking', spoken?.streamed_thinking || ''), text = unsaid('text', spoken?.streamed_text || '');
    liveThinking = !!think;
    if (!liveThinking) revealedThinking = false;
    showControl();
    const lines = liveLines(liveState, think, text), shown = liveHost.childNodes;
    // Replacing unchanged lines would cancel a find's pending reveal in them and drop a selection.
    if (lines.length === shown.length && lines.every((line, i) => line.isEqualNode(shown[i]))) return;
    liveHost.replaceChildren(...lines);
    hbTick();
  };
  // Reserve room for all three labels so the detail control stays still.
  const cycle = button.appendChild(el('span', 'cycle'));
  const labels = {};
  for (const level in DETAIL_CYCLE) labels[level] = cycle.appendChild(el('span', null, 'detail: ' + level));
  const show = () => { for (const level in labels) labels[level].classList.toggle('on', level === conv.detail); };
  show();
  button.onclick = () => {
    conv.detail = DETAIL_CYCLE[conv.detail];
    remember('a6-detail', conv.detail);
    show();
    conv.open.clear();
    revealedThinking = false;
    paintItems();
    if (liveThinking) paintLive();
  };
  return conv;
}

function convCard(url, title, cls, empty) {
  const card = el('div', 'card conv-card ' + (cls || ''));
  const hrow = el('div', 'card-head-row');
  hrow.appendChild(el('h2', null, title));
  const box = el('div', 'conv-box');
  const body = el('div');
  box.appendChild(body);
  const conv = makeConv(url, box, body, empty);
  hrow.appendChild(conv.detailButton);
  card.appendChild(hrow); card.appendChild(box);
  return { card, conv, box };
}
