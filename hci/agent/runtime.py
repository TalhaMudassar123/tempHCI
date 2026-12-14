"""The live agent: one webcam emotion stream shared by every adaptive page that registers with it.

Each page section that can change look ("a page") registers once and then polls `decide()`. Everything the
agent does is logged in data/_live/<run>/ in the study's own formats:
  emotion.csv     the webcam emotion stream (as in a study session)
  decisions.csv   one row per look change, same columns as adaptations.csv + policy / reason / scores,
                  so live use can be added to the training data later (`python run.py train --include-live`)
  looks.csv       every look put on screen
plus, as in a study session (hci/agent/record.py): markers.csv, events.csv, mouse.csv, aoi.csv, questionnaires.csv,
interactions.csv, generations.csv, session.json and, at the end, merged.csv.
With `participant="P201"` the run is a recorded inference session in data/inference/P201/ (consent, demographics,
SAM, gaze calibration, per-answer ratings, debrief; gaze, GSR and heart rate as in config/devices.yaml).
With `log=False` the run folder is a temporary directory that is deleted on stop.
"""

import collections
import datetime as dt
import json
import random
import tempfile
import threading
from pathlib import Path

from .. import adapt, content, paths
from ..clock import now
from ..sensing import Sensing
from ..storage import EMOTION_CLASSES, SCHEMAS, SNAPSHOT, SessionStore
from . import policy as policies
from . import record
from .record import SessionExists  # noqa: F401  (re-exported for the CLI)

LIVE = paths.DATA / "_live"


def adapt_classes():
    return EMOTION_CLASSES
DECISIONS = [*SCHEMAS["adaptations"], "policy", "reason", "scores", "page"]
HOLD_S = 5.0          # after the model decides to stay, don't ask it again for this long


class Page:
    def __init__(self, cid, adapter, content_id, query_type, url):
        self.cid, self.adapter = cid, adapter
        self.content_id, self.query_type, self.url = content_id, query_type, url
        self.looks = []                  # [look, t, reason, adaptation_id]
        self.adaptations = []
        self.pending = None
        self.hold_until = 0.0
        self.closed = False


class AgentRuntime:
    def __init__(self, cfg, sensors="config", policy="auto", log=True, seed=None, participant=None, pilot=False,
                 gaze=None, data_root=None):
        """participant: record an inference session for this participant code (data/inference/<code>/).
        gaze: start the eye tracker of config/devices.yaml (default: only when recording a participant)."""
        self.cfg = cfg
        self.agent_cfg = cfg.study.get("agent") or {}
        self.adapt_cfg = cfg.adaptation
        self.rng = random.Random(seed)
        self.policy, self.policy_note = policies.load(self.adapt_cfg, self.agent_cfg, policy, self.rng)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.participant = participant or None
        self.pilot = pilot
        self.log = log or bool(participant)
        self.gaze = bool(participant) if gaze is None else bool(gaze)
        if participant:
            self.folder = record.folder_for(participant, pilot, data_root)
            if (self.folder / "session.json").exists():
                raise SessionExists(f"{paths.rel(self.folder)} already exists: use another participant code.")
        else:
            self.folder = ((data_root or LIVE) / stamp) if log else Path(tempfile.mkdtemp(prefix="genui-agent-"))
        self.store = SessionStore(self.folder)
        self.store.stream("decisions", DECISIONS)
        self.store.stream("looks")
        self.rec = record.Recorder(self.store, self.participant, pilot)
        self.started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        self.sensors_mode = sensors
        self.sensing = None
        self.pages = {}
        self.seq = 0
        self._lock = threading.RLock()
        self.t_zero = now()
        self.notes = collections.deque(maxlen=20)
        self.baseline = None          # the student's calm-face means (set by calibrate), used by the trigger + model
        self._calib_t = None

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self.sensors_mode != "off":
            devices = dict(self.cfg.devices)
            if not self.gaze:
                devices["eye_tracker"] = {"adapter": "none"}      # anonymous demo: emotion (+ GSR / HR) only
            self.sensing = Sensing(self.store, mode=self.sensors_mode, devices=devices)
            self.sensing.start()
        self._save()
        return self

    def stop(self, status=None):
        """Stop sensors, write the last rows and session.json, build merged.csv. status: complete | aborted | ...
        (default: complete for an anonymous run, aborted for a participant who did not reach the end)."""
        with self._lock:
            for page in list(self.pages.values()):
                self._close(page, {})
            if status is None:
                status = "aborted" if self.participant and self.rec.status != "complete" else "complete"
            self.rec.finish(status)
            if self.sensing is not None:
                self.sensing.stop()
            self.t_end = now()
            self._save()
            self.store.close()
        withdrawn = self.rec.withdrawn or self.rec.status == "declined"
        if not self.log or withdrawn:
            record.delete(self.folder)
        elif self.rec.step_no:
            record.merge(self.folder, self.note)
        self.rec.finished.set()

    def discard(self):
        """Startup failed (sensor, port): stop and delete everything, so the participant code can be used again."""
        try:
            if self.sensing is not None:
                self.sensing.stop()
        finally:
            self.store.close()
            if self.participant or not self.log:
                record.delete(self.folder)

    def finish(self, status="complete"):
        """The participant reached the end screen (or declined consent): mark it; the CLI then stops everything."""
        with self._lock:
            for page in list(self.pages.values()):
                self._close(page, {})
            self.rec.finish(status)
            self._save()
        self.rec.finished.set()
        return {"ok": True, "status": status}

    @property
    def done(self):
        return self.rec.finished

    def _save(self):
        llm = getattr(self, "llm_status", None)
        info = {
            "started": self.started,
            "policy": self.policy.info(), "policy_note": self.policy_note, "model": record.model_info(self.policy),
            "sensors": self.sensors_mode, "gaze": self.gaze,
            "sensor_info": self.sensing.info() if self.sensing is not None else {},
            "adaptation_rule": self.adapt_cfg, "baseline": self.baseline,
            "baseline_samples": getattr(self, "baseline_samples", None), "pages": len(self.pages), "decisions": self.seq,
            "llm": llm() if callable(llm) else None,
            "clock": {"t_zero": self.t_zero}}
        self.store.write_json("run", info)
        self.store.write_json("session", {**self.rec.info(self.t_zero, self.started, getattr(self, "t_end", None)),
                                          **{k: v for k, v in info.items() if k not in ("started", "clock")}})

    def note(self, msg):
        self.notes.append((dt.datetime.now().strftime("%H:%M:%S"), msg))

    # ------------------------------------------------------------------ emotion
    def samples(self, since):
        s = self.sensing.emotion if self.sensing is not None else None
        if s is None or not s.columns:
            return []
        return adapt.rows_as_dicts(s.columns, s.recent(since))

    def snapshot(self):
        t = now()
        return adapt.snapshot(self.samples(t - self.adapt_cfg["window"]), self._adapt_cfg())

    # ------------------------------------------------------------------ calm-face baseline
    def calibrate(self, phase):
        """'start' then 'end' around ~10 s of calm reading: stores the student's own emotion means. From then on the
        trigger fires on a change from that baseline, not on absolute values (see adapt.is_negative)."""
        t = now()
        if phase == "start":
            self._calib_t = t
            self.rec.step("baseline", "start", t=t)
            return {"ok": True}
        if phase == "skip":
            self.rec.q(t, "baseline", "", "camera_check", "skipped", 1)
            return {"ok": True, "baseline": None}
        self.rec.step("baseline", "end", t=t)
        if self._calib_t is None:
            return {"ok": False, "error": "calibrate start first"}
        faces = [s for s in self.samples(self._calib_t) if str(s.get("face")) in ("1", "True", "true")]
        if len(faces) < 10:
            return {"ok": False, "error": "no face seen: check the camera", "samples": len(faces)}

        def mean(key):
            vals = [adapt._f(s.get(key)) for s in faces]
            vals = [v for v in vals if v is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        base = {k: mean(k) for k in ("valence", "arousal", *[f"p_{c}" for c in adapt_classes()])}
        base["neg"] = round(sum(base.get(f"p_{c}") or 0.0 for c in self.adapt_cfg["negative_classes"]), 4)
        with self._lock:
            self.baseline = base
            self.baseline_samples = len(faces)
            for page in self.pages.values():
                page.adapter.cfg = self._adapt_cfg()
        self._save()
        return {"ok": True, "baseline": base, "samples": len(faces)}

    def _adapt_cfg(self):
        if not self.baseline or not self.adapt_cfg.get("relative", True):
            return self.adapt_cfg
        return {**self.adapt_cfg, "baseline": self.baseline}

    def frown(self, seconds=6.0):
        """Demo only (--sensors mock): the simulated face looks unhappy for a few seconds."""
        if self.sensing is None or self.sensors_mode != "mock":
            return {"ok": False, "error": "only with --sensors mock"}
        self.sensing.context.force_negative_until = now() + seconds
        return {"ok": True}

    def status(self):
        live = (self.sensing.live().get("emotion") if self.sensing is not None else None) or {}
        return {"ok": True, "policy": self.policy.info(), "policy_note": self.policy_note,
                "sensors": self.sensors_mode, "sensor_status": self.sensing.status() if self.sensing else [],
                "emotion": live, "window": self.snapshot(), "pages": sum(not p.closed for p in self.pages.values()),
                "decisions": self.seq, "log": paths.rel(self.folder) if self.log else None,
                "participant": self.participant, "recording": self.rec.status, "gaze": self.gaze,
                "baseline": self.baseline is not None,
                "poll_ms": self.adapt_cfg["poll_ms"], "prompt": self.adapt_cfg["prompt"],
                "looks": [{"id": k, **v} for k, v in self.cfg.study["looks"].items()]}

    # ------------------------------------------------------------------ pages
    def register(self, content_id, query_type, looks, start_look=None, url=""):
        known = [lk for lk in looks if lk in self.cfg.looks]
        if len(known) < 2:
            return {"ok": False, "error": f"need at least 2 known looks, got {looks}"}
        start = start_look if start_look in known else known[0]
        with self._lock:
            cid = f"C{len(self.pages) + 1:03d}"
            adapter = policies.new_adapter(self._adapt_cfg(), known, start, random.Random(self.rng.random()))
            adapter.shown_at = now()
            page = Page(cid, adapter, content_id or cid, query_type or "other", url)
            page.position = sum(1 for p in self.pages.values()) + 1
            self.pages[cid] = page
            self._look(page, start, "initial", "")
            return {"ok": True, "cid": cid, "start_look": start}

    def _page(self, cid):
        p = self.pages.get(cid)
        return p if p is not None and not p.closed else None

    def _look(self, page, look, reason, aid):
        t = now()
        page.looks.append([look, t, reason, aid])
        self.store.write("looks", [f"{t:.4f}", page.content_id, look, reason, aid])

    def _record(self, page, decision, trigger, t):
        self.seq += 1
        snap = decision.emotion
        rec = {"adaptation_id": f"L{self.seq:04d}", "t": t, "trigger": trigger, "from_look": page.adapter.current,
               "to_look": decision.to, "n_auto_before": page.adapter.n_auto,
               "response": "chosen" if trigger == "manual" else "", "response_t": "", "response_s": "",
               "policy": self.policy.name, "reason": decision.reason,
               "scores": json.dumps(decision.scores) if decision.scores else "",
               **{f"before_{k}": snap.get(k, "") for k in SNAPSHOT}}
        page.adaptations.append(rec)
        page.adapter.switched(decision.to, t, auto=trigger == "auto")
        self._look(page, decision.to, trigger, rec["adaptation_id"])
        return rec

    def _extras(self, page, behaviour=None):
        """Position, baseline and reading behaviour on the current look, for the scorer (policy.state_of)."""
        t = now()
        shown = next((lk[1] for lk in reversed(page.looks) if lk[0] == page.adapter.current), t)
        dwell = max(0.1, t - shown)
        b = behaviour or {}
        page.adapter.extra = {"position": getattr(page, "position", 1), "baseline": self.baseline or {},
                              "behaviour": {"dwell_s": round(dwell, 2),
                                            "scroll_rate": float(b.get("scrolls", 0)) / dwell,
                                            "click_rate": float(b.get("clicks", 0)) / dwell,
                                            "mouse_rate": float(b.get("mouse_px", 0)) / max(1, self._screen_px) / dwell}}

    _screen_px = 1.0      # mouse distance arrives in screen fractions from the Arrow app (same unit as the study)

    def decide(self, cid, behaviour=None):
        with self._lock:
            page = self._page(cid)
            if page is None:
                return {"switch": False, "reason": "unknown page"}
            self._extras(page, behaviour)
            t = now()
            if page.pending is not None or t < page.hold_until:
                return {"switch": False, "reason": "waiting"}
            samples = self.samples(t - self.adapt_cfg["window"] - 1)
            d = self.policy.decide(samples, t, page.adapter, page.query_type)
            if not d.switch:
                if d.reason.startswith("model"):
                    page.hold_until = t + HOLD_S
                return d.as_json()
            rec = self._record(page, d, "auto", t)
            page.pending = rec["adaptation_id"]
            out = d.as_json()
            out["id"] = rec["adaptation_id"]
            return out

    def rank(self, cid, behaviour=None):
        with self._lock:
            page = self._page(cid)
            if page is None:
                return {"ok": False}
            self._extras(page, behaviour)
            return {"ok": True, "scores": self.policy.rank(self.snapshot(), page.adapter, page.query_type)}

    def manual(self, cid, to):
        with self._lock:
            page = self._page(cid)
            if page is None or to not in page.adapter.looks or to == page.adapter.current:
                return {"ok": False}
            d = policies.Decision(True, to, page.adapter.current, "student asked", emotion=self.snapshot())
            rec = self._record(page, d, "manual", now())
            return {"ok": True, "id": rec["adaptation_id"]}

    def resolve(self, cid, aid, response):
        with self._lock:
            page = self._page(cid)
            rec = next((r for r in page.adaptations if r["adaptation_id"] == aid), None) if page else None
            if rec is None or response not in ("keep", "back", "none"):
                return {"ok": False}
            t = now()
            rec.update(response=response, response_t=f"{t:.4f}", response_s=round(t - rec["t"], 3))
            if response == "back":
                page.adapter.switched(rec["from_look"], t, auto=False)
                self._look(page, rec["from_look"], "back", aid)
            if page.pending == aid:
                page.pending = None
            return {"ok": True}

    def end(self, cid, outcome=None):
        with self._lock:
            page = self._page(cid)
            if page is None:
                return {"ok": False}
            self._close(page, outcome or {})
            return {"ok": True}

    # ------------------------------------------------------------------ recording (hci/agent/record.py)
    def step(self, kind, event="start", query_id="", t=None, data=None):
        out = self.rec.step(kind, event, query_id, t, data)
        if out.get("ok"):
            if kind == "consent" and event == "end" and data is not None and not data.get("agreed"):
                self.finish("declined")
            elif kind == "end" and event == "start":
                self.finish("withdrawn" if self.rec.withdrawn else "complete")
            else:
                self._save()
        return out

    def _active_page(self):
        open_pages = [p for p in self.pages.values() if not p.closed]
        return open_pages[-1] if open_pages else None

    def log_behaviour(self, batch):
        with self._lock:
            page = self._active_page()
            mouse = self.rec.log(batch, look_of=lambda: page.adapter.current if page else "",
                                 query_of=lambda: page.content_id if page else "")
            if mouse and self.sensing is not None:
                self.sensing.context.mouse = (mouse[-1][1], mouse[-1][2])
        return {"ok": True}

    def set_client_info(self, info):
        self.rec.set_client_info(info or {})
        self._save()
        return {"ok": True}

    def session_info(self):
        """What the page needs to run the participant screens (web/arrow/participant.js)."""
        return {"participant": self.participant, "pilot": self.pilot, "recording": self.rec.status,
                "done": list(self.rec.done_steps), "current": self.rec.open[1] if self.rec.open else "",
                "gaze": bool(self.sensing is not None and self.sensing.gaze is not None),
                "calibration": self.cfg.study.get("calibration") or {},
                "title": self.cfg.study.get("study_title", "")}

    def _close(self, page, outcome):
        if page.closed:
            return
        page.closed = True
        t_end = now()
        final = page.adapter.current
        for rec in page.adaptations:
            i = next((k for k, lk in enumerate(page.looks) if lk[3] == rec["adaptation_id"]), None)
            on_new = ""
            if i is not None:
                t1 = page.looks[i + 1][1] if i + 1 < len(page.looks) else t_end
                on_new = round(t1 - page.looks[i][1], 2)
            self.store.write("decisions", self._row(page, rec, on_new, final, outcome))
        extra = getattr(page, "extra", None)
        self.rec.interaction(page, outcome, record.emotion_rows(self.folder, self.sensing), self._adapt_cfg(),
                             extra() if callable(extra) else extra)
        self._save()

    def _row(self, page, rec, on_new, final, outcome):
        row = {"participant": self.participant or "live", "query_id": page.content_id, "query_type": page.query_type, "attempt": 1,
               **rec, "t": f"{rec['t']:.4f}", "response": rec["response"] or "none",
               "time_on_new_look_s": on_new, "final_look": final,
               "satisfaction": outcome.get("satisfaction", ""), "preferred_look": outcome.get("preferred", ""),
               "quiz_correct": "", "page": page.url}
        return row

    # ------------------------------------------------------------------ content
    def study_content(self, query_id):
        if query_id not in self.cfg.queries:
            return None
        return content.client_view(query_id, self.cfg.looks)
