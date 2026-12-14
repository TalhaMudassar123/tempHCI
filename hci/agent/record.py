"""Participant recording during inference (Live Arrow / the agent with --participant).

The study app (python run.py session) and the original data-collection platform record a participant on one shared
clock: markers (phases), questionnaires (consent, demographics, SAM), sensor streams (webcam emotion + gaze, GSR,
heart rate), behaviour (events, mouse, on-screen rectangles), one row per answer and a 10 Hz merged timeline.
This module gives the live agent the same recording, in the same file formats, so inference sessions can be
analysed (and merged, exported, trained on) with the study's own code:

  data/inference/<participant>/          (dry runs: data/_pilot/inference/<participant>/)
    session.json        participant, status, clock, sensors, client screen, gaze calibration, calm-face baseline,
                        policy + model hash, LLM providers, adaptation rule, steps done
    markers.csv         t, step, step_type, phase, query_id, event       (consent ... query ... debrief, end)
    questionnaires.csv  t, tag, query_id, instrument, item, value        (consent, demographics, sam, query, final,
                                                                          debrief)
    emotion.csv  gaze.csv  gsr.csv  hr.csv      sensor streams (config/devices.yaml)
    events.csv  mouse.csv  aoi.csv              behaviour, logged by the page (web/shell/js/hci.js)
    looks.csv  decisions.csv                    every look shown; every look change (adaptations.csv columns)
    interactions.csv    one row per question (the study's columns + question, generation time, LLM cost)
    generations.csv     every look the LLM wrote: provider, model, seconds, cost, fallbacks, the reason in the prompt
    merged.csv          10 Hz timeline built at the end (hci/export.merge_session)

Without --participant the agent keeps its old anonymous run log (data/_live/<time>/), now with the behaviour
streams, markers and merged.csv as well.
"""

import collections
import csv
import datetime as dt
import hashlib
import json
import platform
import shutil
import threading

from .. import __version__, adapt, paths
from ..clock import SOURCE as CLOCK_SOURCE
from ..clock import now
from ..storage import SCHEMAS

INFERENCE = "inference"

# Step types the page may start (POST /agent/step) -> the phase written to markers.csv
PHASES = {"consent": "consent", "demographics": "demographics", "calibration": "calibration",
          "baseline": "baseline", "sam_pre": "rating", "chat": "chat", "query": "query", "rating": "rating",
          "sam_post": "rating", "final": "final", "debrief": "debrief", "end": "end"}

INTERRUPTS = {"baseline"}       # steps that pause the one in progress and then continue it (new step number)
INTERACTIONS = [*SCHEMAS["interactions"], "question", "generation_s", "cost_usd"]
GENERATIONS = ["t", "query_id", "look", "why", "provider", "model", "seconds", "cost_usd", "fallbacks", "ok",
               "error", "reason"]
SAM_ITEMS = ("valence", "arousal", "dominance")


class SessionExists(Exception):
    pass


def folder_for(participant, pilot=False, data_root=None):
    root = data_root or ((paths.PILOT if pilot else paths.DATA) / INFERENCE)
    return root / participant


def _r(v, nd=5):
    return round(v, nd) if isinstance(v, float) else ("" if v is None else v)


class Recorder:
    """Owns the behavioural and questionnaire files of one live run; the runtime owns the sensors and decisions."""

    def __init__(self, store, participant=None, pilot=False):
        self.store = store
        self.participant = participant
        self.pilot = pilot
        self.status = "created"
        self.client_info = {}
        self.calibration = {}           # gaze calibration result (participant mode)
        self.step_no = 0
        self.open = None                # (step_no, type, query_id) of the step in progress
        self.resume = None              # (type, query_id) to continue after an interrupting step
        self.done_steps = []
        self.withdrawn = False
        self.finished = threading.Event()
        self._lock = threading.RLock()
        for name in ("markers", "events", "mouse", "aoi", "questionnaires"):
            store.stream(name)
        store.stream("interactions", INTERACTIONS)
        store.stream("generations", GENERATIONS)

    # ------------------------------------------------------------------ markers
    def _marker(self, step_no, kind, query_id, event, t):
        self.store.write("markers", [f"{t:.4f}", step_no, kind, PHASES.get(kind, kind), query_id, event])

    def step(self, kind, event="start", query_id="", t=None, data=None):
        """Start or end a step. Starting a step ends the one in progress, so phases never overlap."""
        if kind not in PHASES:
            return {"ok": False, "error": f"unknown step {kind}"}
        t = float(t) if isinstance(t, (int, float)) else now()
        with self._lock:
            if self.status == "created":
                self.status = "running"
            if event == "start":
                if kind in INTERRUPTS and self.open is not None and self.open[1] not in INTERRUPTS:
                    self.resume = self.open[1:]          # e.g. a camera check in the middle of a question
                self._start(kind, query_id, t)
            elif event == "end":
                if self.open and self.open[1] == kind and (not query_id or self.open[2] == query_id):
                    self._end_open(t)
                    if kind in INTERRUPTS and self.resume is not None:
                        self._start(*self.resume, t)
                        self.resume = None
                if data:
                    self.answers(kind, data, query_id, t)
            else:
                return {"ok": False, "error": f"unknown event {event}"}
        return {"ok": True, "step": self.step_no}

    def _start(self, kind, query_id, t):
        self._end_open(t)
        self.step_no += 1
        self.open = (self.step_no, kind, query_id)
        self._marker(self.step_no, kind, query_id, "start", t)

    def _end_open(self, t):
        if self.open is not None:
            no, kind, qid = self.open
            self._marker(no, kind, qid, "end", t)
            self.done_steps.append(kind)
            self.open = None

    # ------------------------------------------------------------------ questionnaires
    def q(self, t, tag, query_id, instrument, item, value):
        self.store.write("questionnaires", [f"{t:.4f}", tag, query_id, instrument, item, value])

    def answers(self, kind, data, query_id="", t=None):
        """Questionnaire answers sent with the end of a step (same instruments and items as the study)."""
        t = t if t is not None else now()
        if kind == "consent":
            self.q(t, "consent", "", "consent", "agreed", int(bool(data.get("agreed"))))
        elif kind == "demographics":
            for k, v in data.items():
                self.q(t, "demographics", "", "demographics", k, str(v)[:200])
        elif kind in ("sam_pre", "sam_post"):
            tag = "pre_session" if kind == "sam_pre" else "post_session"
            for k in SAM_ITEMS:
                if data.get(k) not in (None, ""):
                    self.q(t, tag, "", "sam", k, int(data[k]))
        elif kind == "calibration":
            self.calibration = dict(data)
        elif kind == "final":
            for k in ("favourite_look", "comment"):
                if data.get(k) not in (None, ""):
                    self.q(t, "final", "", "final", k, str(data[k])[:500])
        elif kind == "debrief":
            retain = data.get("retain_data") or ""
            self.q(t, "debrief", "", "debrief", "retain_data", retain)
            if retain == "withdraw":
                self.withdrawn = True

    # ------------------------------------------------------------------ behaviour (web/shell/js/hci.js batches)
    def log(self, batch, look_of=lambda: "", query_of=lambda: ""):
        with self._lock:
            step = self.open[0] if self.open else 0
            qid = query_of()
            for ev in batch.get("events", []):
                detail = ev.get("detail")
                t = ev.get("t") if isinstance(ev.get("t"), (int, float)) else now()
                self.store.write("events", [
                    f"{t:.4f}", step, ev.get("query_id", qid), ev.get("look", look_of()),
                    ev.get("source", "shell"), ev.get("event", ""), ev.get("item", ""),
                    _r(ev.get("x")), _r(ev.get("y")),
                    json.dumps(detail, ensure_ascii=False) if detail not in (None, "") else ""])
            mouse = batch.get("mouse", [])
            for t, x, y in mouse:
                self.store.write("mouse", [f"{t:.4f}", _r(x), _r(y)])
            for snap in batch.get("aoi", []):
                t = snap.get("t") if isinstance(snap.get("t"), (int, float)) else now()
                rows = snap.get("rects") or [{"id": "", "x0": "", "y0": "", "x1": "", "y1": ""}]
                for r in rows:
                    self.store.write("aoi", [f"{t:.4f}", snap.get("snapshot", ""), snap.get("kind", ""), r["id"],
                                             _r(r["x0"]), _r(r["y0"]), _r(r["x1"]), _r(r["y1"])])
        return mouse

    def set_client_info(self, info):
        self.client_info = {k: info.get(k) for k in ("screenWidth", "screenHeight", "innerWidth", "innerHeight",
                                                     "devicePixelRatio", "userAgent", "language", "fullscreen")}

    def viewport(self):
        return (self.client_info.get("innerWidth") or 1920, self.client_info.get("innerHeight") or 1080)

    # ------------------------------------------------------------------ LLM generations (Live Arrow)
    def generation(self, query_id, look, why, res=None, error="", reason=""):
        t = now()
        row = {"t": f"{t:.4f}", "query_id": query_id, "look": look, "why": why, "reason": reason,
               "ok": int(res is not None), "error": str(error)[:300]}
        if res is not None:
            row.update(provider=res.provider, model=res.model, seconds=res.seconds, cost_usd=res.cost_usd,
                       fallbacks=json.dumps(res.attempts) if res.attempts else "")
        self.store.write("generations", row)

    # ------------------------------------------------------------------ one row per answer
    def interaction(self, page, outcome, emotion_rows, adapt_cfg, extra=None):
        """The study's interactions.csv row for one answer (page = runtime.Page)."""
        t_end = float(outcome.get("t_done") or now())
        looks = page.looks
        intervals = []
        for i, (look, t0, reason, aid) in enumerate(looks):
            t1 = looks[i + 1][1] if i + 1 < len(looks) else t_end
            intervals.append((look, t0, max(t0, t1), reason, aid))
        per_look = collections.OrderedDict()
        for look, t0, t1, *_ in intervals:
            per_look[look] = per_look.get(look, 0.0) + (t1 - t0)
        t_answer = looks[0][1] if looks else None
        rows = [r for r in emotion_rows if t_answer is not None and t_answer <= float(r["t"]) <= t_end]
        snap = adapt.snapshot(rows, adapt_cfg)
        val_look, dom_look = [], []
        for look in per_look:
            look_rows = [r for (lk, t0, t1, *_) in intervals if lk == look for r in rows if t0 <= float(r["t"]) <= t1]
            s = adapt.snapshot(look_rows, adapt_cfg)
            val_look.append(f"{look}:{s['valence']}")
            dom_look.append(f"{look}:{s['dominant']}")
        ads = page.adaptations
        row = {
            "participant": self.participant or "live", "position": getattr(page, "position", ""),
            "query_id": page.content_id, "query_type": page.query_type, "attempt": 1,
            "start_look": looks[0][0] if looks else "", "looks_seen": ">".join(lk for lk, *_ in intervals),
            "final_look": intervals[-1][0] if intervals else "", "n_looks": len(per_look),
            "n_auto": sum(r["trigger"] == "auto" for r in ads), "n_manual": sum(r["trigger"] == "manual" for r in ads),
            "n_kept": sum(r["response"] in ("keep", "none", "") for r in ads if r["trigger"] == "auto"),
            "n_back": sum(r["response"] == "back" for r in ads),
            "t_answer": "" if t_answer is None else f"{t_answer:.4f}", "t_done": f"{t_end:.4f}",
            "reading_s": "" if t_answer is None else round(t_end - t_answer, 2),
            "time_per_look": ";".join(f"{k}:{v:.1f}" for k, v in per_look.items()),
            "satisfaction": outcome.get("satisfaction", ""), "preferred_look": outcome.get("preferred", ""),
            "quiz_answer": "", "quiz_correct": "",
            "emotion_samples": snap["samples"], "face_fraction": snap["face_fraction"], "valence": snap["valence"],
            "arousal": snap["arousal"], "dominant_emotion": snap["dominant"],
            "negative_fraction": snap["negative_fraction"],
            "valence_per_look": ";".join(val_look), "dominant_per_look": ";".join(dom_look), **(extra or {})}
        self.store.write("interactions", row)
        tag = f"query_{row['position']}"
        for item in ("satisfaction", "preferred"):
            if outcome.get(item) not in (None, ""):
                self.q(t_end, tag, page.content_id, "query", "preferred_look" if item == "preferred" else item,
                       outcome[item])
        return row

    # ------------------------------------------------------------------ session.json
    def info(self, t_zero, wall_zero, t_end=None):
        return {"mode": INFERENCE, "platform_version": __version__, "participant": self.participant or "live",
                "flags": {"pilot": self.pilot, "participant": bool(self.participant)}, "status": self.status,
                "started": wall_zero,
                "clock": {"source": CLOCK_SOURCE, "t_zero": t_zero,
                          "note": "All 't' columns use this clock (seconds). t_zero = session start."},
                "client": self.client_info, "calibration": self.calibration,
                "progress": {"steps": self.step_no, "completed": list(self.done_steps),
                             "current": self.open[1] if self.open else ""},
                "duration_s": round((t_end or now()) - t_zero, 1),
                "host": {"os": platform.platform(), "python": platform.python_version()}}

    def finish(self, status, t=None):
        with self._lock:
            if self.status in ("complete", "aborted", "declined", "withdrawn"):
                return False
            t = t if t is not None else now()
            if self.open is not None:
                if status != "complete":
                    no, kind, qid = self.open
                    self._marker(no, kind, qid, f"abort: {status}", t)
                self._end_open(t)
            self.status = status
            return True


def emotion_rows(folder, sensing):
    """Every row of emotion.csv so far (flushed first), like Session._emotion_between."""
    path = folder / "emotion.csv"
    s = sensing.emotion if sensing is not None else None
    if s is not None and getattr(s, "stream", None) is not None:
        with s.stream._lock:
            if not s.stream._file.closed:
                s.stream._file.flush()
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("t")]


def model_info(policy):
    """Which trained model made the decisions (file + hash), for session.json."""
    scorer = getattr(policy, "scorer", None) or getattr(policy, "model", None)
    path = getattr(scorer, "path", None)
    if path is None or not hasattr(path, "exists") or not path.exists():
        return None
    return {"file": paths.rel(path), "sha1": hashlib.sha1(path.read_bytes()).hexdigest()[:12]}


def merge(folder, warn=print):
    try:
        from ..export import merge_session
        merge_session(folder)
    except Exception as exc:          # the raw files are what matters; merged.csv can be rebuilt by `export`
        warn(f"merged.csv could not be built: {exc}")


def delete(folder):
    shutil.rmtree(folder, ignore_errors=True)


def stamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")
