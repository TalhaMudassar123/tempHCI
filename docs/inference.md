# The Generative-UI agent: training and inference

The study (`python run.py session`) collects data. This document covers the next step: what the agent learns from that data,
and how the trained agent runs live on any web page (`python run.py agent`). Code: [hci/agent/](../hci/agent/),
[web/agent/](../web/agent/).

## 1. What the model learns

**One question:** *the student's face looks like this while they read this look of this kind of answer: which look would help
them more, and is it worth switching at all?*

The agent does not write UI from scratch. It picks among the six looks (`text`, `visual`, `steps`, `example`, `summary`,
`simple`) that the renderer already knows how to draw. That keeps every switch safe and comparable, and it is exactly the
decision the study data has labels for.

### Training data

Built by [hci/agent/dataset.py](../hci/agent/dataset.py) from the files every session writes (no extra logging needed):

| Source | One example per | State (input) | Candidate | Reward (label) |
|---|---|---|---|---|
| `adaptations.csv` | look change | emotion in the 4 s before the change (`before_valence`, `before_arousal`, `before_negative_fraction`, 8 `before_p_*`), look on screen, query type, switches so far | the look switched to | auto + **Keep** 1.0 · auto + no answer 0.7 · manual pick 0.9 · auto + **Go back** 0.0 (× 0.6 if they left the new look within 4 s) |
| `adaptations.csv` (Go back only) | Go back | same | the old look ("stay") | 1.0 |
| `interactions.csv` | query with 2+ looks | emotion before the first change, starting look, query type | every look seen | 1 for the look the student said **helped most**, else 0; weighted by satisfaction |

With 9 participants × 5 queries that is roughly 200–300 examples; with ~125 students, a few thousand.

### Model

[hci/agent/model.py](../hci/agent/model.py): logistic regression on ~100 features (the emotion numbers, one-hot look / query
type, and candidate × emotion and candidate × query-type interaction terms; [features.py](../hci/agent/features.py)). It
outputs **P(helped | state, candidate)**. Deliberately small: 45 interactions cannot support a deep model, and its weights can
be read and reported. The regularisation (`C = 0.05`) was chosen by cross-validation on synthetic data.

`python run.py train` evaluates with **leave-participants-out** cross-validation (the model never sees the person it is tested
on) against two baselines, then saves `models/genui_policy.joblib` + `models/genui_policy.json` (metrics, strongest weights).

```powershell
python run.py export                  # optional, as before
python run.py train                   # real data in data/P*/
python run.py train --synthetic 9     # no data yet: 9 fake participants with a known hidden rule (pipeline test only)
python run.py train --include-live    # also learn from what the live agent logged (section 3)
```

On 9 synthetic participants it picks the look the student named as most helpful in 58 % of queries (most-popular-look baseline
36 %, random 31 %); with 25 it reaches ~62 % with clearly lower log loss than a constant guess. Real numbers will differ: the
synthetic rule is invented.

## 2. Inference

```
 webcam ──► YOLO11n emotion model (hci/sensors/webcam.py, 10 Hz)
               │  emotion.csv rows: face, 8 class probabilities, valence, arousal
               ▼
        AgentRuntime (hci/agent/runtime.py)  ◄── page polls every 500 ms: POST /agent/decide {cid}
               │  4 s window → snapshot (hci/adapt.snapshot)
               ▼
   WHEN: same trigger as the study (≥75 % negative for 4 s, 15 s cooldown, ≤2 auto switches)
               │ fires
               ▼
   WHICH: model scores all 6 looks incl. the current one ("stay")
          best unseen look beats staying by ≥ margin? → switch   else → hold
          (10 % of switches explore a random unseen look, to keep the data unbiased)
               │
               ▼
   {"switch": true, "to": "steps", "from": "text", "scores": {...}, "emotion": {...}, "id": "L0003"}
               │
               ▼
   web/agent/genui-agent.js renders the "steps" look with web/genui/render.js,
   asks "Keep this view or go back?" → POST /agent/resolve {cid, id, response}
```

**Output of the model** is a score per look; the **output of the agent** is the decision above: switch or not, to which look,
with the scores and the emotion snapshot that caused it. "Show this differently" uses the same scores (`POST /agent/rank`) to
mark one look as *Suggested*.

The trigger (*when*) stays the hand-set rule on purpose: the training data only contains moments where that rule fired or the
student asked, so the model can only judge *which* look. Learning *when* needs the non-switch moments from `merged.csv` as
negatives; that is the next step once the 125-student data exists.

Without a trained model, `--policy auto` (the default) falls back to the study's rule: random unseen look.

### Running it

```powershell
python run.py agent                    # webcam + trained model (or the rule), opens the demo portal
python run.py agent --sensors mock     # simulated face: Ctrl+Shift+F on the page makes it frown
python run.py agent --policy rule      # the study baseline, for comparison
python run.py agent --no-log           # keep no record of emotion or decisions
```

The demo at `http://127.0.0.1:8770/demo/` is a university study-guide page (Campus Hub) with the five study answers, plus an
"Ask something new" box.

## 3. Integrating with any website

Load one script and mark the sections that may change look:

```html
<script type="module" src="http://127.0.0.1:8770/agent/genui-agent.js"></script>

<!-- 1. one of the five study answers -->
<section data-genui data-genui-content="q2"></section>

<!-- 2. any question: an LLM writes the looks once, the agent picks between them -->
<section data-genui data-genui-question="What is overfitting?" data-genui-type="concept"
         data-genui-subject="Machine learning"></section>

<!-- 3. looks you wrote yourself, in the block format of content/queries/*.yaml -->
<section data-genui data-genui-type="plan">
  <script type="application/json">{"looks": {"text": [{"type": "heading", "text": "…"}], "steps": [ … ]}}</script>
</section>
```

Optional: `data-genui-start="visual"` (first look), `data-genui-id="lecture-6"` (name in the logs). Only the section most in
view polls the agent. A badge in the corner shows that the camera is in use and what it currently reads.

**Which sites may connect.** Emotion is personal data, so only pages served from this machine (`localhost` / `127.0.0.1`, any
port) can call the agent. Add other sites to `config/genui.yaml → agent.allow_origins`.

**Generated looks** (option 2) are written by **Gemini 4 Hydrogen** (`gemini-4-hydrogen`, Google Gemini REST API,
[hci/agent/generate.py](../hci/agent/generate.py)) from the block schema. Every block is validated with the same checks as the
study content before it reaches the page; failed looks are asked for again once. Busy responses (429 / 503) are retried with
backoff. The key is read from `GEMINI_API_KEY` in the environment or from `.env` in the project folder (gitignored, never
committed):

```
GEMINI_API_KEY=your-key-here
```

To use Claude instead: `agent.generator.provider: anthropic`, `model: claude-opus-5-5`, `pip install anthropic`, and
`ANTHROPIC_API_KEY`. Without any key the other two options still work.

### API

| Endpoint | Body → answer |
|---|---|
| `GET /agent/status` | policy, sensor state, live emotion, current 4 s window |
| `POST /agent/register` | `{content_id, query_type, looks, start_look, page}` → `{cid, start_look}` |
| `POST /agent/decide` | `{cid}` → the decision above |
| `POST /agent/rank` | `{cid}` → `{scores}` for the picker |
| `POST /agent/manual` | `{cid, to}` the student chose a look |
| `POST /agent/resolve` | `{cid, id, response: keep\|back\|none}` |
| `POST /agent/end` | `{cid, satisfaction?, preferred?}` (sent automatically when the page closes) |
| `GET /agent/content/{q1..q5}` | a study answer in all six looks (no quiz answer) |
| `POST /agent/generate` | `{question, subject?, query_type?, looks?}` → looks written by the LLM |

### What the live agent logs

`data/_live/<run>/`: `emotion.csv`, `looks.csv`, `run.json`, and `decisions.csv`, one row per look change with **the same
columns as `adaptations.csv`** plus `policy`, `reason`, `scores`, `page`. So live use is more training data:
`python run.py train --include-live`.

## 4. Recording participants during inference

`python run.py arrow --participant P201` runs Live Arrow as a recorded session, with the same instruments and files as
the study (`python run.py session`) and the earlier data-collection platform (hci-llm-emotion-adaptive-menus), so
inference data can be analysed, merged, exported and trained on with the same code. Code:
[hci/agent/record.py](../hci/agent/record.py), [web/arrow/participant.js](../web/arrow/participant.js).

```powershell
python run.py arrow --participant P201                     # webcam emotion + gaze, kiosk window
python run.py arrow --participant P201 --sensors mock --pilot --windowed   # dry run -> data/_pilot/inference/
python run.py arrow --participant P201 --no-gaze           # emotion only (no gaze calibration)
python run.py export --inference                           # data/inference/* -> data/exports/inference/
```

**Flow.** consent → demographics → webcam gaze calibration (if an eye tracker runs) → SAM (valence, arousal, dominance,
1–9) → chat: camera check (calm face), then any number of questions; after each answer (when the next question is sent
or *Finish session* is pressed) satisfaction 1–7 and, if the look changed, which look helped most → SAM again →
favourite look + comment → debrief (keep or delete my data) → thank you. The session ends by itself after the
debrief; Ctrl+C in the terminal or Ctrl+Shift+Q on the page stops it early (status `aborted`, data kept). Declining
consent or choosing *delete my data* removes the folder, as in the study. Gaze, GSR and heart rate follow
[config/devices.yaml](../config/devices.yaml) (GSR / HR adapters from the data-collection platform: Shimmer, LSL, serial,
Polar H10). The researcher can watch the annotated webcam at `/monitor`.

**What was kept from the training platform, and what was not.** Kept: participant code and `session.json`, consent,
demographics, SAM self-report (the ground truth for the webcam emotion), gaze calibration with validation error,
markers of every phase on one master clock, all sensor streams, click / key-type / mouse / scroll logging, on-screen
rectangles for gaze mapping, debrief with withdrawal, and the 10 Hz `merged.csv` (now with `gsr_us` / `hr_bpm` when
recorded). Not kept: emotion induction (films, MIST, copying), the website tasks and their sabotage, and NASA-TLX:
those manipulated or measured the training tasks, while inference observes the student's own questions.

**Files** (`data/inference/<participant>/`, all `t` on the master clock):

| File | Contents |
|---|---|
| `session.json` | participant, status, clock, sensors, client screen, gaze calibration, calm-face baseline, policy + model hash, LLM providers and spend, adaptation rule, steps |
| `markers.csv` | `t, step, step_type, phase, query_id, event`: `consent`, `demographics`, `calibration`, `sam_pre`, `chat`, `baseline` (camera check), `query` (one per question, `Q001`…), `rating`, `sam_post`, `final`, `debrief`, `end` |
| `questionnaires.csv` | consent, demographics, `sam` (tags `pre_session` / `post_session`), `query` satisfaction + preferred look, final, debrief |
| `emotion.csv`, `gaze.csv`, `gsr.csv`, `hr.csv` | sensor streams |
| `events.csv`, `mouse.csv`, `aoi.csv` | behaviour (study format; key events store the key type only, never text) |
| `looks.csv`, `decisions.csv` | every look shown; every look change (adaptations.csv columns + policy, reason, scores) |
| `interactions.csv` | one row per question: the study's columns + `question`, `generation_s`, `cost_usd` |
| `generations.csv` | every look the LLM wrote: provider, model, seconds, cost, fallbacks, the reason in the prompt |
| `merged.csv` | 10 Hz timeline (built at the end; `python run.py export --inference --rebuild` rebuilds it) |

Inference sessions are kept out of the study dataset (`python run.py dataset`) and out of `python run.py train` by
default; `train --include-live` adds their decisions and answer ratings as training examples. Without `--participant`,
Live Arrow still writes the behaviour streams, markers and `merged.csv` to `data/_live/<time>/`, anonymously.
The on-screen consent and debrief texts are in [web/arrow/content/](../web/arrow/content/): fill in the bracketed
details before the first participant.

## 5. Tests

`tests/test_inference_recording.py`: a participant walks the whole recorded session over HTTP (simulated webcam,
gaze, GSR and heart rate; offline answers) and every file is checked, including `merged.csv`, the export and the
training exclusion; declining or withdrawing deletes the folder; stopping early marks the session aborted.
`tests/test_agent.py`: the dataset builder reads the study's files; the model recovers the synthetic hidden rule and beats
both baselines; the policy switches to the best look or holds; the full HTTP flow with a simulated face (register → frown →
switch → keep → manual → end) and that its log can be trained on; other origins are refused; generation failures are clean;
the Gemini client parses answers, retries 503s, reports refusals and keeps the key out of the URL (offline, no real calls).
