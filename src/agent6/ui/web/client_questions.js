// --- questions ---------------------------------------------------------------
// The repository's open question sets: the Questions link's count on every page, and the
// Questions page, which answers each set in place in the run page's question box.
let questionsList = null; // the page's list while it shows

// Name the open sets on the Questions links; none shows no count.
function showQuestionCount(n) {
  for (const a of document.querySelectorAll('a[data-tab=questions]')) {
    let count = a.querySelector('.nav-count');
    if (!n) { count?.remove(); a.setAttribute('aria-label', a.title); continue; }
    if (!count) { count = a.appendChild(el('small', 'nav-count')); count.setAttribute('aria-hidden', 'true'); }
    count.textContent = String(n);
    a.setAttribute('aria-label', `${a.title}, ${n} open`);
  }
}

// A hidden page and the sign-in form poll nothing.
async function refreshQuestions() {
  if (document.hidden || document.getElementById('login')) return;
  let data;
  try { data = await getJSON('/api/questions'); } catch (_) { return; }
  showQuestionCount(data.sets.length);
  if (questionsList?.isConnected) paintQuestions(questionsList, data);
}

function watchQuestions() {
  refreshQuestions();
  setInterval(refreshQuestions, HUB_POLL_MS);
  document.addEventListener('visibilitychange', refreshQuestions);
}

function questionKey(set) { return (set.machine ? 'machine:' + set.machine + ':' + set.state_dir : set.session) + '|' + set.id; }

// The set's asker, its run's task, and its status and age, over its question box.
function questionCard(set) {
  const card = el('article', 'card qset');
  const head = card.appendChild(el('div', 'qset-head'));
  const who = head.appendChild(el('a', 'mono', set.asker));
  who.href = set.machine ? '#/machine/' + encodeURIComponent(set.machine) : '#/session/' + encodeURIComponent(set.session);
  if (set.title) head.appendChild(el('span', 'qset-title', set.title));
  head.appendChild(el('span', 'qset-status'));
  const base = set.machine ? '/api/machine/' + encodeURIComponent(set.machine) : '/api/session/' + encodeURIComponent(set.session);
  card.appendChild(questionBox(set, base, set.machine ? { state_dir: set.state_dir } : {}));
  card.howClosed = () => howClosed(set, base);
  paintQuestionHead(card, set);
  // Capture, since an option's fill dispatches an input event that does not bubble.
  card.addEventListener('input', () => { card.dataset.typed = ''; }, { capture: true, once: true });
  return card;
}

// The page lists open sets only, so the asker's own state says how one closed. A machine's is its
// newest agent state's, and an earlier one's question is no longer open.
async function howClosed(set, base) {
  try {
    const s = await getJSON(set.machine ? base + '/session' : base);
    return closedBy((s.state_dir || '') === set.state_dir ? s.questions.find(q => q.id === set.id) : null);
  } catch (_) { return noLongerOpen; }
}

function paintQuestionHead(card, set) {
  const status = card.querySelector('.qset-status');
  status.textContent = set.status + (set.age ? ' · asked ' + set.age + ' ago' : '');
  card.classList.toggle('waits', set.waits);
  card.querySelector('.prompt-box').setNote(set.note);
}

// Reconcile by set so a poll cannot replace a half-typed answer; a new card lands after the one before it.
function paintQuestions(host, data) {
  const want = new Map(data.sets.map(set => [questionKey(set), set]));
  const have = new Map(Array.from(host.querySelectorAll(':scope > .qset:not(.closed)'), card => [card.dataset.key, card]));
  for (const [key, card] of have) {
    // A form the operator is in, or typed into here, stays when its set closes elsewhere.
    if (want.has(key)) continue;
    const keep = card.contains(document.activeElement) || card.dataset.typed !== undefined;
    closePrompt(card, keep && card.howClosed(), keep);
  }
  let prev = null;
  for (const [key, set] of want) {
    if (set.waits) dropWaiting(set.session);
    let card = have.get(key);
    if (card) paintQuestionHead(card, set);
    else { card = questionCard(set); card.dataset.key = key; host.insertBefore(card, prev ? prev.nextSibling : host.firstChild); }
    prev = card;
  }
  const empty = host.querySelector(':scope > .empty');
  if (want.size) empty?.remove();
  else if (!empty) host.appendChild(el('div', 'empty', data.none_open));
}

async function renderQuestions(gen) {
  const data = await getJSON('/api/questions');
  if (gen !== routeGen) return;
  view.innerHTML = '';
  questionsList = view.appendChild(el('section', 'grid qsets'));
  questionsList.setAttribute('aria-label', 'Open question sets');
  questionsList.addEventListener('prompt-sent', refreshQuestions);
  paintQuestions(questionsList, data);
  showQuestionCount(data.sets.length);
}
