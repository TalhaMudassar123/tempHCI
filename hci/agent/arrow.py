"""Arrow, live: ask any question; the answer is written by an LLM (OpenAI, Gemini fallback) one look at a time, and
the webcam + trained policy decide when and how it changes.

    python run.py arrow                      # webcam emotion, trained policy, OpenAI -> Gemini
    python run.py arrow --sensors mock       # simulated face (Ctrl+Shift+F on the page = frown)

Flow for one question
  1. /arrow/ask         first look = the policy's best look before any reading (prior), written by the LLM;
                        the next most likely look is prefetched in the background
  2. /agent/decide      polled by the page; the runtime's trigger (negative face for 4 s, relative to the student's
                        calm baseline) + the policy pick the look; the page then asks /arrow/look for it
  3. /arrow/look        writes that look with the reason injected into the prompt, e.g. "the student looked unsettled
                        for 4 s while reading the paragraphs: re-explain as numbered steps", and the previous look
                        as reference so the facts stay the same
  4. Keep / Go back     /agent/resolve (the student's answer is the feedback logged for retraining)

Recording (hci/agent/record.py): each question is a `query` step in markers.csv (from the moment it is sent), every
look the LLM writes is a row of generations.csv, and the question text, generation time and cost go into that
answer's interactions.csv row.
"""

import threading

from ..clock import now

from fastapi import Body
from fastapi.responses import JSONResponse

from .llm import LLMUnavailable, LookWriter

FALLBACK_FIRST = "steps"        # the look students named most often as most helpful in the study (78 / 273)


class ArrowService:
    def __init__(self, runtime, writer: LookWriter):
        self.rt, self.writer = runtime, writer
        self.cfg = runtime.cfg
        self.looks = list(self.cfg.looks)
        self.meta = self.cfg.study["looks"]
        self.turns = {}
        self.asked = 0
        self._lock = threading.Lock()
        runtime.llm_status = writer.status

    # ------------------------------------------------------------------ helpers
    def _label(self, look):
        return self.meta.get(look, {}).get("label", look)

    def first_look(self):
        scorer = getattr(self.rt.policy, "scorer", None)
        if scorer is not None and hasattr(scorer, "prior"):
            prior = scorer.prior(self.looks)
            return max(prior, key=prior.get), prior
        return FALLBACK_FIRST, {}

    def _ranking(self, cid):
        r = self.rt.rank(cid)
        scores = r.get("scores") or {}
        return [k for k, _ in sorted(scores.items(), key=lambda kv: -(kv[1] or 0))] if any(scores.values()) else list(scores)

    def reason(self, frm, to, why, emotion=None):
        if why == "manual":
            return f"The student asked to see the answer as '{self._label(to)}' instead of '{self._label(frm)}'."
        e = emotion or {}
        mood = {"anger": "frustrated", "contempt": "unconvinced", "disgust": "put off", "fear": "anxious",
                "sad": "discouraged", "surprise": "surprised"}.get(e.get("dominant", ""), "unsettled or confused")
        return (f"While reading the '{self._label(frm)}' version the student looked {mood} for several seconds, so "
                f"explain it again as '{self._label(to)}' ({self.meta.get(to, {}).get('hint', '')}). Make it clearer "
                f"and easier than before, not longer.")

    def _prefetch_next(self, cid):
        turn = self.turns.get(cid)
        if not turn:
            return
        for look in self._ranking(cid):
            if look not in turn["seen"]:
                self.writer.prefetch(turn["question"], look,
                                     self.reason(turn["current"], look, "auto"), turn["reference"])
                return

    @staticmethod
    def _payload(res):
        return {"provider": res.provider, "model": res.model, "seconds": res.seconds,
                "cost_usd": res.cost_usd, "fallbacks": res.attempts}

    # ------------------------------------------------------------------ API
    def ask(self, question):
        question = " ".join(str(question).split())[:600]
        if not question:
            return JSONResponse({"error": "Type a question first."}, status_code=400)
        with self._lock:
            self.asked += 1
            qid = f"Q{self.asked:03d}"
        t_ask = now()
        self.rt.step("query", "start", qid, t_ask)
        start, prior = self.first_look()
        try:
            res = self.writer.write(question, start)
        except LLMUnavailable as e:
            self.rt.rec.generation(qid, start, "initial", error=e)
            self.rt.step("chat", "start")
            return JSONResponse({"error": str(e)}, status_code=503)
        self.rt.rec.generation(qid, start, "initial", res)
        reg = self.rt.register(qid, "other", self.looks, start, "arrow")
        if not reg.get("ok"):
            return JSONResponse({"error": reg.get("error", "could not start")}, status_code=500)
        cid = reg["cid"]
        turn = {"question": question, "seen": [start], "current": start, "reference": res.blocks, "qid": qid,
                "gen_s": float(res.seconds or 0), "cost": float(res.cost_usd or 0), "t_ask": t_ask}
        page = self.rt.pages.get(cid)
        if page is not None:
            page.extra = lambda: {"question": turn["question"], "generation_s": round(turn["gen_s"], 2),
                                  "cost_usd": round(turn["cost"], 5)}
        with self._lock:
            self.turns[cid] = turn
        self._prefetch_next(cid)
        return {"cid": cid, "query_id": qid, "look": start, "blocks": res.blocks, "prior": prior, **self._payload(res)}

    def look(self, cid, look, why="auto", emotion=None):
        turn = self.turns.get(cid)
        if turn is None or look not in self.looks:
            return JSONResponse({"error": "unknown answer or look"}, status_code=404)
        reason = self.reason(turn["current"], look, why, emotion)
        try:
            res = self.writer.write(turn["question"], look, reason, turn["reference"])
        except LLMUnavailable as e:
            self.rt.rec.generation(turn["qid"], look, why, error=e, reason=reason)
            return JSONResponse({"error": str(e)}, status_code=503)
        self.rt.rec.generation(turn["qid"], look, why, res, reason=reason)
        with self._lock:
            turn["gen_s"] += float(res.seconds or 0)
            turn["cost"] += float(res.cost_usd or 0)
            turn["current"] = look
            if look not in turn["seen"]:
                turn["seen"].append(look)
        self._prefetch_next(cid)
        return {"cid": cid, "look": look, "blocks": res.blocks, "reason": reason, **self._payload(res)}

    def back(self, cid, look):
        turn = self.turns.get(cid)
        if turn is not None:
            turn["current"] = look
        return {"ok": True}

    def config(self):
        app = self.cfg.study.get("app", {})
        return {"app": app, "looks": [{"id": k, **v} for k, v in self.meta.items()], "llm": self.writer.status(),
                "policy": self.rt.policy.info(), "sensors": self.rt.sensors_mode,
                "poll_ms": self.rt.adapt_cfg["poll_ms"], "prompt": self.rt.adapt_cfg["prompt"],
                "calibrate_s": int(self.cfg.study.get("arrow", {}).get("calibrate_s", 10))}

    def mount(self, app):
        @app.get("/arrow/config")
        def config():
            return self.config()

        @app.post("/arrow/ask")
        def ask(p: dict = Body(...)):
            return self.ask(p.get("question", ""))

        @app.post("/arrow/look")
        def look(p: dict = Body(...)):
            return self.look(p.get("cid", ""), p.get("look", ""), p.get("why", "auto"), p.get("emotion"))

        @app.post("/arrow/back")
        def back(p: dict = Body(...)):
            return self.back(p.get("cid", ""), p.get("look", ""))
