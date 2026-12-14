"""The clean, anonymised study dataset (dataset/), built from the raw session folders.

    python run.py dataset                      # raw sessions under data/raw/ (one sub-folder per laptop)
    python run.py dataset --raw D:/somewhere   # or any folders that contain participant folders

What it does
  * finds every complete, non-pilot session (a folder with session.json, status == complete)
  * gives every participant ONE id: the folder name. Two sessions were collected under ids that another laptop also
    used (folders P58 / P59 hold files that say P33 / P34); their files are rewritten to the folder id and the id
    written at collection time is kept in participants.csv -> original_id
  * removes absolute clock values: every time column becomes seconds since that participant's session start
  * replaces collector names with laptop codes (L1..L5, the sub-folder under data/raw/)
  * drops only what is not needed for analysis: the gaze calibration model and the setup phases of the 10 Hz timeline
  * records known issues per participant (missing files, weak gaze calibration, rest length) instead of hiding them

Output (all committed to the repository; no video, images or names anywhere)
  participants.csv     one row per person: demographics, plan, laptop, screen, calibration, data quality, issues
  interactions.csv     one row per person x query (5 each)
  adaptations.csv      one row per look change (automatic or manual) with the emotion snapshot before it
  questionnaires.csv   every answer given (consent, demographics, ratings, quiz, favourite look, comment)
  looks.csv            every look put on screen, with the reason
  markers.csv          start / end of every step
  aoi.csv.gz           on-screen rectangle of every answer block
  timeline.csv.gz      10 Hz: phase, query, look, emotion (8 probabilities, valence, arousal), gaze + block, mouse
  DATACARD.md          what is in the dataset, counts, known issues
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .export import merge_session

RAW = paths.DATA / "raw"
OUT = paths.ROOT / "dataset"
TIMELINE_PHASES = {"baseline", "query"}
REST_30S = {"P01", "P02", "P03", "P04"}      # first laptop, before the rest was shortened from 30 s to 15 s

TIME_COLS = {
    "interactions": ["t_answer", "t_done"],
    "adaptations": ["t", "response_t"],
    "questionnaires": ["t"],
    "looks": ["t"],
    "markers": ["t"],
    "aoi": ["t"],
}


def _read(folder, name):
    p = Path(folder) / f"{name}.csv"
    if not p.exists() or p.stat().st_size == 0:
        return None
    df = pd.read_csv(p, keep_default_na=False, dtype=str)
    return df if len(df) else None


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _relative(df, cols, t0):
    for c in cols:
        if c in df:
            v = _num(df[c]) - t0
            df[c] = v.round(3).astype(object).where(v.notna(), "")
    return df


def find_sessions(roots):
    """[(folder, laptop_code)] for every complete, non-pilot session under the given roots."""
    out = []
    for root in roots:
        root = Path(root)
        for s in sorted(root.rglob("session.json")):
            f = s.parent
            if any(part.startswith("_") for part in f.relative_to(root).parts):     # _pilot, _live
                continue
            info = json.loads(s.read_text(encoding="utf-8"))
            if info.get("status") != "complete" or (info.get("flags") or {}).get("pilot"):
                continue
            if info.get("mode") == "inference":          # Live Arrow sessions are not part of the study dataset
                continue
            rel = f.relative_to(root).parts
            laptop = rel[0] if len(rel) > 1 else root.name
            out.append((f, laptop))
    return out


def _phase_seconds(markers, phase):
    if markers is None:
        return None
    m = markers[markers["phase"] == phase]
    s, e = _num(m[m["event"] == "start"]["t"]), _num(m[m["event"] == "end"]["t"])
    if s.empty or e.empty:
        return None
    return round(float(e.max() - s.min()), 1)


def _reading_quality(folder, markers):
    """Share of emotion samples with a face, and of gaze samples that are valid, while answers were on screen."""
    if markers is None:
        return 0.0, 0.0
    q = markers[markers["phase"] == "query"]
    spans = [(_num(g[g["event"] == "start"]["t"]).min(), _num(g[g["event"] == "end"]["t"]).max())
             for _, g in q.groupby("query_id")]
    out = []
    for name, col in (("emotion", "face"), ("gaze", "valid")):
        df = _read(folder, name)
        if df is None:
            out.append(0.0)
            continue
        t, v = _num(df["t"]), _num(df[col]).fillna(0)
        inside = np.zeros(len(df), dtype=bool)
        for a, b in spans:
            inside |= (t >= a).to_numpy() & (t <= b).to_numpy()
        out.append(float(v[inside].mean()) if inside.any() else 0.0)
    return out[0], out[1]


def build(roots=None, out=OUT, timeline=True):
    roots = [Path(r) for r in (roots or [RAW])]
    sessions = find_sessions(roots)
    if not sessions:
        raise FileNotFoundError(f"no complete sessions under {', '.join(str(r) for r in roots)}")
    ids = [f.name for f, _ in sessions]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"participant folder names must be unique; duplicated: {', '.join(dupes)}")

    tables = {k: [] for k in ("interactions", "adaptations", "questionnaires", "looks", "markers", "aoi")}
    people, frames = [], []
    for folder, laptop in sessions:
        info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        pid, original = folder.name, info["participant"]
        t0 = float(info["clock"]["t_zero"])
        issues = []
        if original != pid:
            issues.append(f"collected as {original} (id also used on another laptop); renamed to folder id {pid}")
        for name in tables:
            df = _read(folder, name)
            if df is None:
                if name == "adaptations":
                    issues.append("no look changes at all (no negative-face trigger and no manual switch), so no adaptation rows")
                continue
            if "participant" in df:
                df["participant"] = pid
            else:
                df.insert(0, "participant", pid)
            tables[name].append(_relative(df, TIME_COLS[name], t0))

        markers = _read(folder, "markers")
        q = _read(folder, "questionnaires")
        ans = {} if q is None else {(r["instrument"], r["item"]): r["value"] for r in q.to_dict("records")}
        cal = info.get("calibration") or {}
        client = info.get("client") or {}
        if cal.get("status") != "success":
            issues.append(f"gaze calibration {cal.get('status', 'missing')} (error {round(float(cal.get('error', 0)), 3)})")
        if not client.get("innerWidth"):
            issues.append("screen size not recorded")
        rest = _phase_seconds(markers, "baseline")

        merged = folder / "merged.csv"
        if not merged.exists():
            merge_session(folder)
        tl = pd.read_csv(merged)
        face, gaze = _reading_quality(folder, markers)
        if face < 0.8:
            issues.append(f"face visible in only {face:.0%} of reading time")
        if timeline:
            tl = tl[tl["phase"].isin(TIMELINE_PHASES)].drop(columns=["t"])
            tl.insert(0, "participant", pid)
            frames.append(tl)

        plan = info.get("plan") or {}
        people.append({
            "participant": pid, "original_id": original, "laptop": laptop,
            "date": info.get("started", "")[:10],
            "age": ans.get(("demographics", "age"), ""),
            "programme": ans.get(("demographics", "programme"), ""),
            "study_confidence": ans.get(("demographics", "study_confidence"), ""),
            "favourite_look": ans.get(("final", "favourite_look"), ""),
            "retain_data": ans.get(("debrief", "retain_data"), ""),
            "query_order": ">".join(plan.get("order", [])),
            "start_looks": ";".join(f"{k}:{v}" for k, v in (plan.get("start_looks") or {}).items()),
            "screen_w": client.get("innerWidth", ""), "screen_h": client.get("innerHeight", ""),
            "device_pixel_ratio": client.get("devicePixelRatio", ""),
            "calibration": cal.get("status", ""), "calibration_error": round(float(cal["error"]), 4) if "error" in cal else "",
            "rest_planned_s": 30 if pid in REST_30S else 15,
            "rest_step_s": rest if rest is not None else "",
            "duration_min": round(float(info.get("duration_s", 0)) / 60, 2),
            "n_adaptations": info.get("adaptations", ""),
            "face_fraction_reading": round(face, 3), "gaze_valid_reading": round(gaze, 3),
            "issues": " | ".join(issues),
        })

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    participants = pd.DataFrame(people)
    withdrawn = participants[participants["retain_data"].str.lower().eq("no")]["participant"].tolist()

    def keep(df):
        return df[~df["participant"].isin(withdrawn)] if withdrawn else df

    participants = keep(participants)
    participants.to_csv(out / "participants.csv", index=False)
    written.append(out / "participants.csv")
    for name, dfs in tables.items():
        if not dfs:
            continue
        df = keep(pd.concat(dfs, ignore_index=True))
        path = out / (f"{name}.csv.gz" if name == "aoi" else f"{name}.csv")
        df.to_csv(path, index=False)
        written.append(path)
    if timeline and frames:
        tl = keep(pd.concat(frames, ignore_index=True))
        tl.to_csv(out / "timeline.csv.gz", index=False, float_format="%.4f")
        written.append(out / "timeline.csv.gz")

    summary = summarise(out)
    (out / "DATACARD.md").write_text(datacard(summary, participants), encoding="utf-8")
    written.append(out / "DATACARD.md")
    return summary, written, withdrawn


def load(name, root=OUT):
    p = Path(root) / name
    if not p.exists() and (Path(root) / f"{name}.gz").exists():
        p = Path(root) / f"{name}.gz"
    return pd.read_csv(p, keep_default_na=False)


def summarise(root=OUT):
    p = load("participants.csv", root)
    i = load("interactions.csv", root)
    a = load("adaptations.csv", root)
    resp = a["response"].replace("", "none").value_counts().to_dict()
    sat = _num(i["satisfaction"])
    quiz = _num(i["quiz_correct"])
    age = _num(p["age"])
    return {
        "participants": int(len(p)), "interactions": int(len(i)), "adaptations": int(len(a)),
        "auto": int((a["trigger"] == "auto").sum()), "manual": int((a["trigger"] == "manual").sum()),
        "responses": {k: int(v) for k, v in resp.items()},
        "satisfaction_mean": round(float(sat.mean()), 2), "satisfaction_sd": round(float(sat.std()), 2),
        "quiz_correct": int(quiz.sum()), "quiz_answered": int(quiz.notna().sum()),
        "age_mean": round(float(age.mean()), 1), "age_sd": round(float(age.std()), 1),
        "age_min": int(age.min()), "age_max": int(age.max()),
        "programme": p["programme"].value_counts().to_dict(),
        "laptops": p["laptop"].value_counts().sort_index().to_dict(),
        "minutes_mean": round(float(_num(p["duration_min"]).mean()), 1),
        "with_issues": int((p["issues"] != "").sum()),
        "rest_planned": p["rest_planned_s"].astype(str).value_counts().to_dict(),
        "built": dt.date.today().isoformat(),
    }


def datacard(s, participants):
    issues = participants[participants["issues"] != ""][["participant", "issues"]]
    issue_lines = "\n".join(f"| {r.participant} | {r.issues} |" for r in issues.itertuples()) or "| – | none |"
    prog = ", ".join(f"{k} {v}" for k, v in s["programme"].items())
    resp = ", ".join(f"{k} {v}" for k, v in s["responses"].items())
    return f"""# Dataset card: Emotion-adaptive Generative UI study (Arrow)

Built {s['built']} by `python run.py dataset`. Every file here is generated: do not edit by hand.

## What it is
University students asked an AI chat assistant (**Arrow**) five fixed questions. Each answer existed in six "looks"
(paragraphs, visual, step by step, worked example, summary, simple). A laptop webcam estimated facial emotion
(YOLO11n, 8 classes + valence/arousal, ~10 Hz) and gaze (EyeTrax). When the face looked negative for 4 s the answer
switched to an unseen look and asked *Keep this view / Go back*; students could also switch themselves.
After each answer: satisfaction (1–7), which look helped most, one quiz question.

## Access
The data are anonymised (participant codes P01–P59 only, collectors as laptop codes, no images, audio or names), but
participants consented to public release only in group-level form. The per-person files listed below are therefore
**not in the public repository**; they are shared with researchers on request via Google Drive.

**Request:** e-mail a.irfan.29266@khi.iba.edu.pk with your name, affiliation and intended use. By using the data you
agree to: research and teaching use only; no attempt to identify any participant; no redistribution (refer others to
this card); cite the dataset paper. Place the files in `dataset/` to run every script in this repository.

Public in the repository: this card, the code that built the dataset, and aggregate results (`results/`).

## Counts
| | |
|---|---|
| Participants | {s['participants']} (age {s['age_mean']} ± {s['age_sd']}, {s['age_min']}–{s['age_max']}) |
| Programmes | {prog} |
| Laptops (collection sites) | {', '.join(f'{k}: {v}' for k, v in s['laptops'].items())} |
| Query interactions | {s['interactions']} (5 per person) |
| Look changes | {s['adaptations']} ({s['auto']} automatic, {s['manual']} manual) |
| Responses to changes | {resp} |
| Satisfaction | {s['satisfaction_mean']} ± {s['satisfaction_sd']} (1–7) |
| Quiz | {s['quiz_correct']} / {s['quiz_answered']} correct |
| Session length | {s['minutes_mean']} min on average |

## Files
| File | One row per | Notes |
|---|---|---|
| `participants.csv` | person | demographics, query order, starting looks, laptop, screen, calibration, data quality, issues |
| `interactions.csv` | person × query | looks seen, switches, kept/back, reading time, time per look, satisfaction, preferred look, quiz, emotion summary |
| `adaptations.csv` | look change | trigger (auto/manual), from → to, response (keep/back/none/chosen), emotion snapshot in the 4 s before (`before_*`) |
| `questionnaires.csv` | answer | consent, demographics, ratings, quiz answers, favourite look, free comment |
| `looks.csv` | look shown | reason: initial / auto / manual / back |
| `markers.csv` | step start/end | consent, demographics, calibration, rest, q1–q5, final, debrief |
| `aoi.csv.gz` | block × snapshot | screen rectangle (0–1) of every answer block, e.g. `block:visual:3:chart-bar` |
| `timeline.csv.gz` | 100 ms | rest + reading only: query, look, face, 8 emotion probabilities, valence, arousal, gaze, gaze block, mouse, clicks, scrolls |

All time columns are **seconds since the participant's session start** (`t_rel` in the timeline).
Emotion classes: anger, contempt, disgust, fear, happy, neutral, sad, surprise.

## Privacy
No video, images, names or contact details were ever stored: the webcam frames were turned into numbers on the
laptop and discarded. Collector names are replaced by laptop codes. Free-text comments were checked and contain no
names. Every participant agreed to data retention at debrief (participants who decline are dropped automatically).

## Known issues (kept, not hidden)
| Participant | Issue |
|---|---|
{issue_lines}

Rest (face baseline) length: P01–P04 had 30 s, everyone after 15 s (the protocol was shortened between sites).
"""
