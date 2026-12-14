// Recorded inference sessions (python run.py arrow --participant P201): the participant screens around Live Arrow.
// The same instruments as the study and the data-collection platform, in the same files (hci/agent/record.py):
//   before: consent -> demographics -> webcam gaze calibration (if an eye tracker runs) -> SAM (how do you feel)
//   during: after every answer, satisfaction 1-7 + which look helped most (if more than one was seen)
//   after:  SAM again -> favourite look + comment -> debrief (keep or delete my data) -> thank you
// Every screen is a step in markers.csv (POST /agent/step); answers go to questionnaires.csv.
import { HCI } from '/shell/js/hci.js';
import { SAM_DIMENSIONS, samRow } from '/shell/js/sam.js';
import { calibration } from '/shell/js/steps/calibration.js';
import { demographics, end } from '/shell/js/steps/info.js';
import { clicked, esc, h, icon, show } from '/shell/js/ui.js';

const root = () => document.getElementById('root');

function stageOn() {
  if (!document.getElementById('stage')) document.body.appendChild(h('<main id="stage" class="stage"></main>'));
  root().hidden = true;
  document.getElementById('veil')?.classList.add('hidden');
}

function stageOff() {
  document.getElementById('stage')?.remove();
  delete document.body.dataset.mode;
  root().hidden = false;
}

export const step = (type, event = 'start', extra = {}) => HCI.post('/agent/step', { type, event, t: HCI.now(), ...extra });

async function run(type, screen, done) {
  if (done.includes(type)) return null;                 // page reloaded: this screen was already answered
  await step(type, 'start');
  const data = (await screen()) || {};
  await HCI.flush();
  await step(type, 'end', { data });
  return data;
}

// --------------------------------------------------------------------------------------------- screens
async function consent(title) {
  const text = await (await fetch('/arrow/content/consent.html')).text();
  const el = await show(`
    <div class="eyebrow">${esc(title)}</div>
    <h1>Welcome, and thank you for taking part</h1>
    <ul class="facts">
      <li>${icon('clock')}<span><b>About 15–20 minutes.</b> You will ask an AI study assistant questions and read its answers.</span></li>
      <li>${icon('shield')}<span><b>Anonymous.</b> You are identified only by a participant code. No video is saved.</span></li>
    </ul>
    <div class="doc">${text}</div>
    <div class="checks">
      <label class="check"><input type="checkbox" data-c> I have read the information above and agree to take part.</label>
      <label class="check"><input type="checkbox" data-c> I understand that taking part is voluntary and that I can stop at any time.</label>
    </div>
    <div class="actions split">
      <button class="btn ghost" id="no">I do not want to take part</button>
      <button class="btn primary" id="yes" disabled>I agree</button>
    </div>`);
  const boxes = [...el.querySelectorAll('[data-c]')];
  const yes = el.querySelector('#yes');
  boxes.forEach((b) => b.addEventListener('change', () => { yes.disabled = !boxes.every((x) => x.checked); }));
  return new Promise((resolve) => {
    yes.addEventListener('click', () => resolve({ agreed: true }));
    el.querySelector('#no').addEventListener('click', () => resolve({ agreed: false }));
  });
}

async function sam(when) {
  const el = await show(`
    <div class="eyebrow">How you feel</div>
    <h1>${when === 'pre' ? 'How are you feeling right now?' : 'And how are you feeling now?'}</h1>
    <p class="lead">Choose the point on each scale that best matches how you feel at this moment. You can pick a figure or a point between two figures.</p>
    ${SAM_DIMENSIONS.map(samRow).join('')}
    <div class="actions"><button class="btn primary" id="go" disabled>Continue</button></div>`);
  const rows = [...el.querySelectorAll('.sam')];
  const answers = {};
  const go = el.querySelector('#go');
  rows.forEach((row) => row.querySelectorAll('.sam-dot').forEach((btn) => btn.addEventListener('click', () => {
    row.querySelectorAll('.sam-dot').forEach((b) => b.classList.toggle('on', b === btn));
    answers[row.dataset.key] = Number(btn.dataset.v);
    HCI.log({ event: 'rating_click', item: row.dataset.key, detail: { value: answers[row.dataset.key], instrument: 'sam' } });
    go.disabled = Object.keys(answers).length < rows.length;
  })));
  await clicked(el, '#go');
  return answers;
}

async function favourite(looks) {
  const el = await show(`
    <div class="eyebrow">Last question</div>
    <h1>Which way of showing answers helped you most?</h1>
    <p class="lead">Think about all the answers Arrow gave you today.</p>
    <div class="pt-looks">${looks.map((l) => `<button type="button" class="pt-look-opt" data-v="${l.id}">${icon(l.icon)}<span><b>${esc(l.label)}</b><small>${esc(l.hint)}</small></span></button>`).join('')}</div>
    <fieldset class="field" style="margin-top:18px"><legend>Anything else you would like to tell us? (optional)</legend>
      <textarea class="input" id="comment" rows="3" style="width:100%;height:auto;padding:10px 14px"></textarea></fieldset>
    <div class="actions"><button class="btn primary" id="go" disabled>Continue</button></div>`);
  let fav = null;
  el.querySelectorAll('[data-v]').forEach((b) => b.addEventListener('click', () => {
    fav = b.dataset.v;
    el.querySelectorAll('[data-v]').forEach((x) => x.classList.toggle('on', x === b));
    el.querySelector('#go').disabled = false;
  }));
  await clicked(el, '#go');
  return { favourite_look: fav, comment: el.querySelector('#comment').value.trim() };
}

async function debrief() {
  const text = await (await fetch('/arrow/content/debrief.html')).text();
  const el = await show(`
    <div class="eyebrow">Debrief</div>
    <h1>What this study was about</h1>
    <div class="doc">${text}</div>
    <fieldset class="field">
      <legend>Now that you know the full purpose, may we keep and use your data?</legend>
      <div class="pills">
        <label class="pill"><input type="radio" name="retain" value="yes"><span>Yes, you may use my data</span></label>
        <label class="pill"><input type="radio" name="retain" value="withdraw"><span>No, please delete my data</span></label>
      </div>
    </fieldset>
    <div class="actions"><button class="btn primary" id="go" disabled>Finish</button></div>`);
  let value = null;
  el.querySelectorAll('[name=retain]').forEach((r) => r.addEventListener('change', () => {
    value = r.value;
    el.querySelector('#go').disabled = false;
  }));
  await clicked(el, '#go');
  return { retain_data: value };
}

// --------------------------------------------------------------------------------------------- flow
/** Before the chat. Resolves true to continue to Arrow, false if the participant declined. */
export async function intake(session) {
  const done = session.done || [];
  if (['chat', 'query', 'rating', 'baseline'].some((k) => done.includes(k) || session.current === k)) return true;
  stageOn();
  const c = await run('consent', () => consent(session.title || 'Arrow study'), done);
  if (c && !c.agreed) {
    await show(`<h1 class="center">Thank you for your time</h1>
      <p class="lead center">You have chosen not to take part. Nothing has been kept. Please let the researcher know.</p>`);
    return false;
  }
  await run('demographics', demographics, done);
  if (session.gaze) await run('calibration', () => calibration({ params: session.calibration }), done);
  await run('sam_pre', () => sam('pre'), done);
  stageOff();
  return true;
}

/** After every answer: satisfaction and, if it changed look, which look helped most. */
export async function rateAnswer(turn, looks) {
  const seen = turn.seen.map((id) => looks[id] || { id, label: id, hint: '', icon: 'file' });
  await step('rating', 'start', { query_id: turn.qid || '' });
  const ov = h(`<div class="pt-overlay" data-aoi="ui:rating"><div class="pt-dialog">
    <h2>Quick question</h2><p class="sub">About the answer you just read: ${esc(turn.question.slice(0, 90))}${turn.question.length > 90 ? '…' : ''}</p>
    <div class="pt-q">How satisfied are you with this answer?</div>
    <div class="pt-scale" data-k="satisfaction">${[1, 2, 3, 4, 5, 6, 7].map((n) => `<button class="seg" data-v="${n}">${n}</button>`).join('')}</div>
    <div class="pt-scale-ends"><span>Not at all</span><span>Completely</span></div>
    ${seen.length > 1 ? `<div class="pt-q">You saw this answer in ${seen.length} ways. Which helped you most?</div>
      <div class="pt-looks" data-k="preferred">${seen.map((l) => `<button class="pt-look-opt" data-v="${l.id}">${icon(l.icon)}<span><b>${esc(l.label)}</b><small>${esc(l.hint)}</small></span></button>`).join('')}</div>` : ''}
    <div class="actions"><button class="btn primary" id="submit" disabled>Continue</button></div></div></div>`);
  document.body.appendChild(ov);
  const answers = {};
  const need = ['satisfaction', ...(seen.length > 1 ? ['preferred'] : [])];
  ov.querySelectorAll('[data-k]').forEach((group) => {
    group.querySelectorAll('[data-v]').forEach((b) => b.addEventListener('click', () => {
      group.querySelectorAll('[data-v]').forEach((x) => x.classList.toggle('on', x === b));
      answers[group.dataset.k] = b.dataset.v;
      HCI.log({ event: 'rating_click', query_id: turn.qid || '', item: group.dataset.k, detail: { value: b.dataset.v } });
      ov.querySelector('#submit').disabled = !need.every((k) => answers[k] != null);
    }));
  });
  await new Promise((res) => ov.querySelector('#submit').addEventListener('click', res, { once: true }));
  ov.remove();
  return { satisfaction: Number(answers.satisfaction), preferred: answers.preferred || (seen.length === 1 ? seen[0].id : '') };
}

export async function confirmFinish() {
  const ov = h(`<div class="pt-overlay"><div class="pt-dialog">
    <h2>Finish the session?</h2><p class="sub">You will answer a few last questions. You cannot come back to the chat afterwards.</p>
    <div class="actions"><button class="btn ghost" id="no">Keep asking</button><button class="btn primary" id="yes">Finish</button></div></div></div>`);
  document.body.appendChild(ov);
  const yes = await new Promise((res) => {
    ov.querySelector('#yes').addEventListener('click', () => res(true));
    ov.querySelector('#no').addEventListener('click', () => res(false));
  });
  ov.remove();
  HCI.log({ event: yes ? 'finish_confirmed' : 'finish_cancelled' });
  return yes;
}

/** After the chat: SAM again, favourite look, debrief, thank you. */
export async function outro(looks) {
  stageOn();
  const done = [];
  await run('sam_post', () => sam('post'), done);
  await run('final', () => favourite(Object.values(looks)), done);
  await run('debrief', debrief, done);
  await step('end', 'start');
  await HCI.flush();
  await end();
}

export async function stopped() {
  stageOn();
  await show(`<h1>Session stopped</h1><p class="lead">The data recorded so far has been saved.</p>`);
}
