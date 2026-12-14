# Arrow: Runtime Emotion-Adaptive Generative UI

An AI study assistant whose answers **change form when a student looks stuck**. Every answer can be shown in six
*looks* (paragraphs, visual, step by step, worked example, summary, simple). A laptop webcam estimates facial emotion
and gaze. When the student's face stays negative for 4 s (compared with their own calm face), Arrow rewrites the
answer in a better look and asks **Keep this view / Go back**.

This repository holds the whole project:

| Part | What | Start here |
|---|---|---|
| **Study app** | The data-collection app used with 56 students (5 fixed questions, counterbalanced) | `python run.py session` |
| **Arrow-56 dataset** | Cleaned, anonymised data: 56 people, 280 answers, 822 look changes, 10 Hz emotion/gaze timeline. **On request** (see below) | [data card](dataset/DATACARD.md) |
| **Model comparison** | 7 models × 3 tasks, nested participant-grouped CV, ablation, fusion, LLM-as-judge | `python run.py compare` → [results/](results/) |
| **Live Arrow** | Ask *any* question; an LLM (OpenAI, Gemini fallback) writes one look at a time; the webcam decides when to change | `python run.py arrow` |
| **System evaluation** | Replays all 280 recorded answers through the live decision code; real generation, fallback and rendering tests on 30 new questions | `python run.py system-eval` |
| **User study (ready, not yet run)** | Adaptive vs. static Arrow, within subject, on 4 new questions | `python run.py session --livetest` |

![Arrow](docs/keep_prompt.png)

---

## Getting the dataset

The data are anonymised (codes only, no names, no images), but participants agreed to public release only in
group-level form, so the per-person files are **not in this repository**. To get them, e-mail
**a.irfan.29266@khi.iba.edu.pk** with your name, affiliation and intended use; you will receive a Google Drive link.
Terms: research and teaching only, no attempt to identify anyone, no redistribution, cite the dataset paper.
Unzip into `dataset/` (and `results/`) to rerun every analysis. Without it, Live Arrow, the system evaluation's
generation part and all tests that do not need the data still work.

## Setup (once)

```powershell
git clone https://github.com/Rockybhaie/arrow-genui.git
cd arrow-genui
pip install -r requirements.txt
pip install --no-deps eyetrax          # webcam gaze (installed without its numpy<2 pin)
copy .env.example .env                 # then paste OPENAI_API_KEY and/or GEMINI_API_KEY (optional, see below)
python run.py check                    # must end with "Ready."
```

Without API keys, Live Arrow still runs in **offline mode** (it serves the 5 study answers), and every test works.

## Live Arrow

```powershell
python run.py arrow                    # webcam + trained policy + OpenAI -> Gemini -> offline
python run.py arrow --sensors mock     # simulated face: press Ctrl+Shift+F on the page to frown
python run.py arrow --provider gemini  # only Gemini (then offline)
```

1. A 10 s **camera check** learns your calm face (you can skip it).
2. Ask anything. The first look is the one students preferred most; the next likely look is written in the background.
3. While you read, Arrow polls the webcam. If your face stays clearly more negative than your calm face for 4 s, the
   trained policy picks the next look and the LLM rewrites the answer **with the reason in the prompt**
   ("the student looked unsettled while reading the paragraphs: explain it again as numbered steps").
4. **Keep this view** or **Go back**. *Show this differently* always works, with the policy's pick marked *Suggested*.

Spending is capped (`llm.budget_usd` in [config/genui.yaml](config/genui.yaml), default $2) and logged in
`data/_live/llm_usage.json`. Only the question and the reason text are sent to the LLM, never camera data.
Silver (default) and Graphite themes; the layout is checked for overflow at 4 screen sizes (`python tools/ui_check.py`).

## Commands

| Command | What it does |
|---|---|
| `python run.py check` | Packages, config, every answer, models, port, browser and webcam |
| `python run.py session --participant P01` | Run one study participant (`--sensors mock`, `--fast --pilot --windowed` for dry runs) |
| `python run.py session --participant P101 --livetest` | Live test: 4 new questions, 2 adaptive + 2 static (saved in `data/livetest/`) |
| `python run.py preview` | Every study answer in every look (nothing recorded) |
| `python run.py dataset` | Build the clean dataset in `dataset/` from the raw sessions in `data/raw/` |
| `python run.py compare` | Compare models (5 seeds; `--quick` for a dry run) → `results/` + LaTeX tables |
| `python run.py tune-trigger` | Replay absolute vs. relative triggers on the timeline → `results/trigger.*` |
| `python run.py judge` | LLM-as-judge baseline on T3 (needs a key, about $0.30; cached) |
| `python run.py system-eval` | Automated system evaluation → `results/system_eval*` (about $0.10; `--no-llm` = replay only, free) |
| `python run.py train-live` | Train the look scorer Live Arrow uses (best T1 model) → `models/genui_policy.joblib` |
| `python run.py arrow` | Live Arrow (above) |
| `python run.py arrow --participant P201` | **Recorded inference session**: Live Arrow with the study's recording (consent, demographics, gaze calibration, SAM, per-answer ratings, debrief; emotion, gaze, GSR/HR, behaviour, 10 Hz timeline) → `data/inference/P201/` ([docs/inference.md §4](docs/inference.md#4-recording-participants-during-inference)) |
| `python run.py export --inference` | Stack all recorded inference sessions → `data/exports/inference/` |
| `python run.py livetest-prepare` | Write the 4 live-test questions with the LLM, once (then review them) |
| `python run.py livetest-report` | Adaptive vs. static, paired, with CIs and Wilcoxon tests → `results/livetest.*` |
| `python run.py agent` | Make *any* web page emotion-adaptive with one script tag ([docs/inference.md](docs/inference.md)) |
| `python -m pytest` | All tests (LLM calls are faked; no credit used) |

## Results in one paragraph

On T1 (*which look will help, decided before the student has read it*) no model beats simply showing the most
popular look, and adding emotion features does not help. On T3 (*which look did help, inferred from how the student
behaved on each look*) learned models beat the most popular look by about 16 points, significantly. Keep vs. go back
(T2) is barely predictable (AUC ≈ 0.6). The webcam emotion model reads calm faces as negative; measuring against each
student's own calm face cuts false triggers from 42 % to 5 %. Full numbers: [results/](results/).

## Layout

```
run.py              single entry point (hci/cli.py)
config/             genui.yaml: study, looks, trigger, LLM, live test · devices.yaml: webcam sensors
content/queries/    study answers (q1-q5) and live-test answers (l1-l4), 6 looks each, + quiz
dataset/            Arrow-56 (committed, anonymised) + DATACARD.md
results/            model comparison, trigger tuning, LLM judge, system evaluation (CSV, JSON, LaTeX tables)
hci/                session, adaptation rule, server, sensors, dataset builder, live test
hci/analysis/       features, models, comparison, trigger tuning, LLM judge, system evaluation, LaTeX report
hci/agent/          live runtime + API, policies, look scorer, LLM writer (llm.py), Arrow service (arrow.py)
web/arrow/          Live Arrow page · web/app/ chat layout · web/genui/ block renderer · web/shell/ study screens
web/core/           fonts (Inter, Instrument Serif; OFL), icons, brand, neural-network background
tools/              ui_check.py (overflow + screenshots), paper_shots.py
tests/              pytest suite
models/             emotion model (ONNX), MediaPipe face model, trained look scorer
data/               raw sessions and live logs (never committed)
```

## Reproduce everything

```powershell
python run.py dataset                       # data/raw/ -> dataset/   (needs the raw sessions)
python run.py compare                       # about an hour on 8 cores
python run.py tune-trigger
python run.py judge                         # optional, needs a key
python run.py system-eval                   # optional, needs a key (--no-llm: replay only)
python run.py train-live
```

## Credits

Webcam emotion model, gaze adapter and monitor: Talha. Agent runtime, look scorer and drop-in script: Talha and Arham.
Data collection: the whole group on five laptops. Study answers generated with Claude and reviewed by the team; live
answers are written by OpenAI / Gemini models. Fonts: Inter and Instrument Serif (SIL Open Font License).
