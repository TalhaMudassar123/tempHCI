// Arrow, live: ask anything; the answer is written one look at a time and changes when the camera reads confusion.
// Server: hci/agent/arrow.py (+ the agent API in hci/agent/server.py).
// Recording: clicks, keys (type only), mouse, scrolls and the on-screen answer blocks are logged with the study's
// logger (/shell/js/hci.js -> events.csv, mouse.csv, aoi.csv). With `--participant` the participant screens in
// participant.js run before and after the chat, and every answer is rated (hci/agent/record.py).
import { GLYPH, WORDMARK } from '/core/brand.js';
import { HCI } from '/shell/js/hci.js';
import { icon } from '/core/icons.js';
import { neuralField } from '/core/neural.js';
import { renderLook } from '/genui/render.js';

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const h = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };

async function api(path, body) {
  try {
    const r = await fetch(path, body === undefined ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    return r.ok ? j : { ...j, ok: false, error: j.error || `error ${r.status}` };
  } catch (e) {
    return { ok: false, error: 'Arrow is not reachable. Is `python run.py arrow` running?' };
  }
}

const SUGGEST = [
  'How does public-key encryption work?',
  'Explain recursion with an example',
  'What is the difference between RAM and storage?',
  'How do I write a good thesis statement?',
];

const cfg = await api('/arrow/config');
const session = await api('/agent/session');
const P = session.participant ? await import('./participant.js') : null;
await HCI.syncClock().catch(() => {});
const clientInfo = () => ({
  screenWidth: screen.width, screenHeight: screen.height, innerWidth, innerHeight,
  devicePixelRatio, userAgent: navigator.userAgent, language: navigator.language,
  fullscreen: innerWidth === screen.width && innerHeight === screen.height,
});
HCI.post('/api/client-info', clientInfo());
addEventListener('resize', () => HCI.post('/api/client-info', clientInfo()));
if (P && !(await P.intake(session))) await new Promise(() => {});      // declined: stay on the thank-you screen
const app = cfg.app || { name: 'Arrow', model: 'Arrow 2', user_name: 'Student', plan: '' };
const LOOKS = Object.fromEntries((cfg.looks || []).map((l) => [l.id, l]));
let busy = false;
let active = null;          // the turn the camera adapts (always the newest)
const log = (ev) => HCI.log({ query_id: active?.qid || '', ...ev });
const meta = (id) => LOOKS[id] || { id, label: id, hint: '', icon: 'file' };
const POLL = cfg.poll_ms || 500;
const PROMPT_S = cfg.prompt || 8;
const camera = cfg.sensors && cfg.sensors !== 'off';
const first = (app.user_name || 'there').split(' ')[0];
const initials = (app.user_name || 'S').split(' ').map((s) => s[0]).join('').slice(0, 2);

// ------------------------------------------------------------------------------------------- layout
const root = document.getElementById('root');
root.innerHTML = `
<div class="ar" id="ar">
  <aside class="ar-side">
    <div class="ar-brand">${WORDMARK}<button class="ar-side-i" id="close-side" aria-label="Close menu">${icon('sidebar')}</button></div>
    <button class="ar-new" id="new-chat" ${P ? 'hidden' : ''}>${icon('compose')}New chat</button>
    <div class="ar-group ar-label">This session</div>
    <ul class="ar-chats" id="chats"><li class="on">New chat</li></ul>
    <div class="ar-me">
      <span class="ar-avatar">${esc(initials)}</span>
      <span><b>${esc(app.user_name || 'Student')}</b><small>${esc(app.plan || '')}</small></span>
    </div>
    <div class="ar-ctrl">
      <button id="theme">${icon('moon')}<span>Graphite</span></button>
      <button id="recal" title="Camera check: learn your calm face again" ${camera ? '' : 'hidden'}>${icon('camera')}<span>Calibrate</span></button>
    </div>
    <div class="ar-privacy">${camera ? 'Your camera turns your expression into numbers on this computer. No video or pictures are kept.' : 'Camera off: answers change only when you ask.'}</div>
  </aside>
  <div class="ar-shade" id="shade"></div>
  <section class="ar-main" id="main-col">
    <canvas class="ar-neural" id="neural" aria-hidden="true"></canvas>
    <header class="ar-top">
      <button class="ar-burger" id="burger" aria-label="Menu">${icon('sidebar')}</button>
      <span class="ar-model">${esc(app.model || 'Arrow')}${icon('chevron')}</span>
      ${P ? `<button class="btn ghost ar-finish" id="finish" data-log="finish" data-aoi="ui:finish">${icon('check')}Finish session</button>` : ''}
      <span class="ar-sense" id="sense" title="What Arrow reads from your camera">
        <span class="ar-dot ${camera ? '' : 'off'}" id="dot"></span><span class="txt">${camera ? 'Camera <b id="mood">starting</b>' : 'Camera <b>off</b>'}</span>
      </span>
    </header>
    <main class="ar-scroll" id="scroll">
      <div class="ar-thread" id="thread">
        <div class="ar-hello" id="hello">
          ${WORDMARK}
          <h1>Good to see you, <em>${esc(first)}</em></h1>
          <p>What would you like to learn today?</p>
          <div id="calib-slot"></div>
          <div class="ar-suggest" id="suggest">${SUGGEST.map((s) => `<button>${esc(s)}</button>`).join('')}</div>
        </div>
      </div>
    </main>
    <footer class="ar-dock">
      <form class="ar-composer" id="composer" data-aoi="ui:ask">
        <textarea class="ar-input" id="input" rows="1" placeholder="Message ${esc(app.name || 'Arrow')}" maxlength="600"></textarea>
        <div class="ar-composer-row">
          <span class="ar-topic">${icon('sparkles')}Adapts to you</span>
          <span class="ar-spacer"></span>
          <button class="ar-send" id="send" type="submit" aria-label="Send" disabled>${icon('arrowUp')}</button>
        </div>
      </form>
      <div class="ar-note">${esc(app.name || 'Arrow')} writes answers with AI and can make mistakes.</div>
    </footer>
  </section>
</div>`;

const $ = (s) => root.querySelector(s);
const ar = $('#ar');
const scroll = $('#scroll');
const thread = $('#thread');
const input = $('#input');
const send = $('#send');
const net = neuralField($('#neural'));
net.play();
setTimeout(() => document.getElementById('veil').classList.add('hidden'), 900);

// ------------------------------------------------------------------------------------------- chrome
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('arrow-theme', t); } catch (e) { /* private mode */ }
  const other = t === 'silver' ? 'graphite' : 'silver';
  $('#theme').innerHTML = `${icon(other === 'graphite' ? 'moon' : 'sun')}<span>${other === 'graphite' ? 'Graphite' : 'Silver'}</span>`;
}
setTheme(document.documentElement.dataset.theme || 'silver');
$('#theme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'silver' ? 'graphite' : 'silver'));
const toggleSide = (open) => ar.classList.toggle('side-open', open);
$('#burger').addEventListener('click', () => toggleSide(true));
$('#close-side').addEventListener('click', () => toggleSide(false));
$('#shade').addEventListener('click', () => toggleSide(false));
$('#new-chat').addEventListener('click', () => location.reload());

function autosize() {
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, innerHeight * 0.32)}px`;
  send.disabled = busy || !input.value.trim();
}
input.addEventListener('input', autosize);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!send.disabled) $('#composer').requestSubmit(); }
});
$('#suggest').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (b) { input.value = b.textContent; autosize(); input.focus(); }
});

// mood: what the camera reads, shown to the student and used to tint the network
async function moodLoop() {
  if (!camera) return;
  for (;;) {
    const s = await api('/agent/status');
    const w = s.window || {};
    const neg = Number(w.negative_fraction || 0);
    const face = Number(w.face_fraction || 0);
    const dot = $('#dot');
    const label = !face ? 'no face' : neg >= 0.75 ? 'unsure' : neg >= 0.4 ? 'focused' : 'calm';
    dot.className = `ar-dot ${!face ? 'off' : neg >= 0.75 ? 'unsure' : 'calm'}`;
    const m = $('#mood');
    if (m) m.textContent = s.baseline ? label : `${label} · not calibrated`;
    net.setMood(face ? neg : 0);
    await sleep(1200);
  }
}
moodLoop();

addEventListener('keydown', (e) => {                // simulated frown (only with --sensors mock)
  if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'f') { log({ event: 'pilot_frown' }); api('/agent/frown', {}); }
  if (P && e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'q') {     // researcher stop, as in the study app
    e.preventDefault();
    log({ event: 'researcher_stop' });
    if (active) active.close();
    HCI.flush().then(() => HCI.post('/api/abort', { reason: 'Ctrl+Shift+Q' })).then(() => P.stopped());
  }
});

// ------------------------------------------------------------------------------------------- camera check
async function calibrate() {
  const slot = $('#calib-slot');
  if (!slot || !camera) return;
  const secs = cfg.calibrate_s || 10;
  const C = 2 * Math.PI * 20;
  slot.innerHTML = `<div class="ar-calib">
    <svg class="ar-ring" viewBox="0 0 46 46"><circle class="bg" cx="23" cy="23" r="20"/><circle class="fg" id="ring" cx="23" cy="23" r="20" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg>
    <p><b>Quick camera check</b>Look at the screen as you normally would for ${secs} seconds, so Arrow learns your calm face.</p>
    <div class="row"><button class="btn ghost" id="cal-skip">Skip</button><button class="btn primary" id="cal-go">Start</button></div></div>`;
  const choice = await new Promise((res) => {
    slot.querySelector('#cal-go').addEventListener('click', () => res('go'), { once: true });
    slot.querySelector('#cal-skip').addEventListener('click', () => res('skip'), { once: true });
  });
  log({ event: choice === 'skip' ? 'camera_check_skip' : 'camera_check_start' });
  if (choice === 'skip') { slot.innerHTML = ''; await api('/agent/calibrate', { phase: 'skip' }); return; }
  slot.querySelector('.row').innerHTML = '';
  await api('/agent/calibrate', { phase: 'start' });
  const ring = slot.querySelector('#ring');
  const t0 = performance.now();
  while (performance.now() - t0 < secs * 1000) {
    ring.style.strokeDashoffset = `${C * (1 - (performance.now() - t0) / (secs * 1000))}`;
    await sleep(100);
  }
  const r = await api('/agent/calibrate', { phase: 'end' });
  log({ event: 'camera_check_end', detail: { ok: r.ok !== false, samples: r.samples } });
  slot.querySelector('p').innerHTML = r.ok ? '<b>Done</b>Arrow now compares your expression with your own calm face.'
    : `<b>Camera check failed</b>${esc(r.error || 'No face was seen.')} You can still use Arrow.`;
  await sleep(1800);
  slot.innerHTML = '';
}
$('#recal').addEventListener('click', async () => {
  toggleSide(false);
  if (!$('#calib-slot')) {
    thread.prepend(h('<div id="calib-slot"></div>'));
  }
  await calibrate();
});
if (P) P.step('chat', 'start');
calibrate();

// ------------------------------------------------------------------------------------------- answers

class Turn {
  constructor(question) {
    this.question = question;
    this.qid = '';
    this.blocks = {};       // look -> blocks (client cache, so "Go back" is instant)
    this.current = null;
    this.seen = [];
    this.counts = { scrolls: 0, clicks: 0, mouse_px: 0 };
    this.prompt = false;
    this.picker = false;
    this.closed = false;
    thread.appendChild(h(`<div class="ar-user"><div class="ar-bubble">${esc(question)}</div></div>`));
    this.el = h(`<div class="ar-turn">
      <div class="ar-toolbar pending">
        <span class="ar-who"><span class="ar-bot">${GLYPH}</span>${esc(app.name || 'Arrow')}</span>
        <span class="ar-look"></span>
        <span class="ar-tools"><button class="btn ghost" data-act="diff">${icon('refresh')}Show this differently</button></span>
      </div>
      <div class="ar-prompt-slot"></div>
      <div class="ar-answer-wrap"><div class="ar-answer">${THINKING}</div></div>
      <div class="ar-meta"></div>
    </div>`);
    thread.appendChild(this.el);
    this.q = (s) => this.el.querySelector(s);
    this.q('[data-act="diff"]').addEventListener('click', () => this.pick());
    requestAnimationFrame(() => scroll.scrollTo({ top: this.el.offsetTop - 80, behavior: 'smooth' }));
  }

  show(look, blocks, info, reason = 'initial', id = '') {
    this.current = look;
    HCI.ctx.look = look;
    this.blocks[look] = blocks;
    if (!this.seen.includes(look)) this.seen.push(look);
    this.counts = { scrolls: 0, clicks: 0, mouse_px: 0 };
    const m = meta(look);
    const chip = this.q('.ar-look');
    chip.dataset.look = look;
    chip.innerHTML = `${icon(m.icon)}Shown as: ${esc(m.label)}`;
    chip.classList.remove('flash'); void chip.offsetWidth; chip.classList.add('flash');
    this.q('.ar-toolbar').classList.remove('pending');
    const ans = this.q('.ar-answer');
    ans.innerHTML = '';
    ans.appendChild(renderLook(blocks, look));
    if (info) this.q('.ar-meta').textContent = `Written by ${info.model || info.provider} in ${Number(info.seconds || 0).toFixed(1)} s${info.fallbacks && info.fallbacks.length ? ' (fallback)' : ''}`;
    log({ event: reason === 'initial' ? 'answer_shown' : `look_${reason}`, item: look, detail: id ? { id } : undefined });
    requestAnimationFrame(snapAoi);
  }

  rewriting(look, on) {
    const wrap = this.q('.ar-answer-wrap');
    wrap.querySelector('.ar-rewrite')?.remove();
    if (on) wrap.appendChild(h(`<div class="ar-rewrite"><span><span class="ar-pulse" style="background:var(--on-ink)"></span>Rewriting as ${esc(meta(look).label)}…</span></div>`));
  }

  async fetchLook(look, why, emotion) {
    if (this.blocks[look]) return { blocks: this.blocks[look] };
    this.rewriting(look, true);
    const r = await api('/arrow/look', { cid: this.cid, look, why, emotion });
    this.rewriting(look, false);
    return r;
  }

  async autoSwitch(d) {
    this.prompt = true;
    const from = this.current;
    const r = await this.fetchLook(d.to, 'auto', d.emotion);
    if (!r.blocks) {                          // could not write it: undo the switch on the server
      await api('/agent/resolve', { cid: this.cid, id: d.id, response: 'back' });
      this.prompt = false;
      return;
    }
    this.show(d.to, r.blocks, r, 'auto', d.id);
    scroll.scrollTo({ top: this.el.offsetTop - 70, behavior: 'smooth' });
    const slot = this.q('.ar-prompt-slot');
    slot.innerHTML = `<div class="pt-prompt" data-aoi="ui:prompt">${icon('sparkles')}
      <p>You looked unsure, so I rewrote this as <b>${esc(meta(d.to).label)}</b>.<small>Keep this view, or go back to ${esc(meta(from).label)}?</small></p>
      <button class="btn primary" data-r="keep">Keep this view</button>
      <button class="btn ghost" data-r="back">Go back</button>
      <div class="pt-prompt-bar"></div></div>`;
    log({ event: 'prompt_shown', item: d.to, detail: { id: d.id, from } });
    requestAnimationFrame(snapAoi);
    slot.querySelector('.pt-prompt-bar').animate([{ transform: 'scaleX(1)' }, { transform: 'scaleX(0)' }],
      { duration: PROMPT_S * 1000, easing: 'linear', fill: 'forwards' });
    const response = await Promise.race([
      new Promise((res) => slot.querySelectorAll('[data-r]').forEach((b) => b.addEventListener('click', () => res(b.dataset.r), { once: true }))),
      sleep(PROMPT_S * 1000).then(() => 'none'),
    ]);
    slot.innerHTML = '';
    log({ event: `prompt_${response}`, detail: { id: d.id } });
    await api('/agent/resolve', { cid: this.cid, id: d.id, response });
    if (response === 'back') {
      this.show(from, this.blocks[from], null, 'back', d.id);
      api('/arrow/back', { cid: this.cid, look: from });
    }
    this.prompt = false;
  }

  async pick() {
    if (this.prompt || this.picker || this.closed || !this.current) return;
    this.picker = true;
    log({ event: 'picker_open' });
    const rank = await api('/agent/rank', { cid: this.cid, behaviour: this.counts });
    const scores = rank.scores || {};
    const order = Object.keys(LOOKS).filter((l) => l !== this.current);
    const ranked = Object.values(scores).some((v) => v != null)
      ? order.sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0)) : order;
    const ov = h(`<div class="pt-overlay"><div class="pt-dialog">
      <h2>Show this differently</h2><p class="sub">Pick how you would like to see this answer.</p>
      <div class="pt-looks">${ranked.map((id, i) => {
        const l = meta(id);
        return `<button class="pt-look-opt" data-look="${id}">${icon(l.icon)}<span><b>${esc(l.label)}${i === 0 && scores[id] != null ? '<span class="badge">Suggested</span>' : ''}</b><small>${esc(l.hint)}</small></span></button>`;
      }).join('')}</div>
      <div class="actions"><button class="btn ghost" id="cancel">Cancel</button></div></div></div>`);
    document.body.appendChild(ov);
    const choice = await new Promise((res) => {
      ov.querySelectorAll('.pt-look-opt').forEach((b) => b.addEventListener('click', () => res(b.dataset.look)));
      ov.querySelector('#cancel').addEventListener('click', () => res(null));
      ov.addEventListener('click', (e) => { if (e.target === ov) res(null); });
      addEventListener('keydown', function esc(e) { if (e.key === 'Escape') { removeEventListener('keydown', esc); res(null); } });
    });
    ov.remove();
    log({ event: 'picker_close', item: choice || '' });
    if (choice) {
      const m = await api('/agent/manual', { cid: this.cid, to: choice });
      if (m.ok !== false) {
        const r = await this.fetchLook(choice, 'manual');
        if (r.blocks) this.show(choice, r.blocks, r, 'manual', m.id || '');
        else this.error(r.error);
      }
    }
    this.picker = false;
  }

  error(msg) {
    this.q('.ar-answer').innerHTML = `<div class="ar-error">${esc(msg || 'Something went wrong.')}</div>`;
    this.q('.ar-toolbar').classList.remove('pending');
  }

  /** Participant sessions: rate the answer first (the rating is part of its interactions.csv row). */
  async finish() {
    if (this.closed) return;
    while (this.prompt || this.picker) await sleep(100);
    const tDone = HCI.now();
    log({ event: 'done' });
    const rating = P && this.cid ? await P.rateAnswer(this, LOOKS) : {};
    this.close({ ...rating, t_done: tDone });
  }

  close(outcome = {}) {
    if (this.closed) return;
    this.closed = true;
    this.el.classList.add('old');
    HCI.ctx.look = '';
    if (this.cid) navigator.sendBeacon('/agent/end', JSON.stringify({ cid: this.cid, ...outcome }));
  }

  async poll() {
    while (!this.closed) {
      await sleep(POLL);
      if (this.closed || this.prompt || this.picker || document.hidden || !this.cid) continue;
      const d = await api('/agent/decide', { cid: this.cid, behaviour: this.counts });
      if (d && d.switch && d.to && !this.closed) await this.autoSwitch(d);
    }
  }
}

const THINKING = `<div class="ar-thinking"><div class="ar-thinking-t"><span class="ar-pulse"></span>Thinking…</div>
  <div class="ar-skel w1"></div><div class="ar-skel w2"></div><div class="ar-skel w3"></div><div class="ar-skel w4"></div></div>`;

// On-screen rectangles of the answer blocks (data-aoi="block:<look>:<n>:<type>", from render.js) and the controls of
// the newest answer, re-logged on render, scroll and resize: merged.csv maps the gaze point onto them (gaze_block).
function snapAoi() {
  const scope = [active?.el, $('#composer'), $('#finish'), document.querySelector('.pt-overlay')].filter(Boolean);
  const els = scope.flatMap((el) => [el, ...el.querySelectorAll('[data-aoi]')]).filter((x) => x.dataset.aoi && x.offsetParent);
  HCI.aoi('block', els.map((x) => {
    const r = x.getBoundingClientRect();
    return { id: x.dataset.aoi, x0: r.left / innerWidth, y0: r.top / innerHeight, x1: r.right / innerWidth, y1: r.bottom / innerHeight };
  }).filter((r) => r.y1 > 0 && r.y0 < 1));
}
let scrollTimer;
scroll.addEventListener('scroll', () => {
  if (active) active.counts.scrolls += 1;
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(() => { log({ event: 'scroll', detail: { y: Math.round(scroll.scrollTop) } }); snapAoi(); }, 200);
}, { passive: true });
addEventListener('resize', () => requestAnimationFrame(snapAoi));
addEventListener('click', () => { if (active) active.counts.clicks += 1; });
let last = null;
addEventListener('mousemove', (e) => {
  if (active && last) active.counts.mouse_px += Math.hypot(e.clientX - last[0], e.clientY - last[1]) / Math.hypot(innerWidth, innerHeight);
  last = [e.clientX, e.clientY];
}, { passive: true });

$('#composer').addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question || busy) return;
  busy = true;
  input.value = '';
  autosize();
  if (active && P) await active.finish();
  log({ event: 'ask', detail: { chars: question.length } });
  $('#hello')?.remove();
  $('#main-col').classList.add('reading');
  net.pause();
  const chats = $('#chats');
  if (!active) chats.innerHTML = '';
  chats.querySelectorAll('li').forEach((li) => li.classList.remove('on'));
  chats.prepend(h(`<li class="on">${esc(question)}</li>`));
  if (active) active.close();
  const turn = new Turn(question);
  active = turn;
  const r = await api('/arrow/ask', { question });
  busy = false;
  autosize();
  if (!r.blocks) { turn.error(r.error); turn.closed = true; active = null; return; }
  turn.cid = r.cid;
  turn.qid = r.query_id || '';
  turn.show(r.look, r.blocks, r);
  turn.poll();
});

$('#finish')?.addEventListener('click', async () => {
  if (busy || !(await P.confirmFinish())) return;
  busy = true;
  if (active) await active.finish();
  active = null;
  net.pause();
  await P.outro(LOOKS);
});

addEventListener('pagehide', () => active && active.close());
