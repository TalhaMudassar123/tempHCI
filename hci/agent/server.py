"""HTTP API of the live agent, plus the files a page needs (drop-in script, renderer, demo site).

A page adapts itself by loading one script from this server:
    <script type="module" src="http://127.0.0.1:8770/agent/genui-agent.js"></script>
and marking the sections that may change look (see docs/inference.md). Pages on other origins must be listed
in config/genui.yaml -> agent.allow_origins: the emotion state is personal data, so by default only pages served
from this machine (localhost / 127.0.0.1, any port) may read it.
"""

import json

from fastapi import Body, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .. import paths
from ..clock import now
from ..server import add_sensor_routes
from .generate import Generator, GeneratorUnavailable

LOCAL_ORIGINS = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_agent_app(runtime, arrow=None):
    cfg = runtime.cfg
    agent_cfg = runtime.agent_cfg
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=list(agent_cfg.get("allow_origins") or []),
                       allow_origin_regex=LOCAL_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
    gen_cfg = agent_cfg.get("generator") or {}
    generator = Generator(cfg.study["looks"], gen_cfg.get("provider", "gemini"), gen_cfg.get("model", "gemini-4-hydrogen"),
                          gen_cfg.get("effort", "medium"))

    @app.get("/")
    def root():
        return RedirectResponse("/demo/")

    @app.get("/agent/status")
    def status():
        return runtime.status()

    @app.post("/agent/register")
    def register(p: dict = Body(...)):
        return runtime.register(p.get("content_id", ""), p.get("query_type", ""), p.get("looks") or [],
                                p.get("start_look"), str(p.get("page", ""))[:300])

    @app.post("/agent/decide")
    def decide(p: dict = Body(...)):
        return runtime.decide(p["cid"], p.get("behaviour"))

    @app.post("/agent/rank")
    def rank(p: dict = Body(...)):
        return runtime.rank(p["cid"], p.get("behaviour"))

    @app.post("/agent/calibrate")
    def calibrate(p: dict = Body(...)):
        return runtime.calibrate(str(p.get("phase", "")))

    @app.post("/agent/manual")
    def manual(p: dict = Body(...)):
        return runtime.manual(p["cid"], p["to"])

    @app.post("/agent/resolve")
    def resolve(p: dict = Body(...)):
        return runtime.resolve(p["cid"], p["id"], p["response"])

    @app.post("/agent/end")
    async def end(request: Request):          # also reached by navigator.sendBeacon (text/plain) on page close
        try:
            p = json.loads(await request.body() or b"{}")
        except ValueError:
            return JSONResponse({"ok": False}, status_code=400)
        return runtime.end(p.get("cid", ""), {k: p.get(k, "") for k in ("satisfaction", "preferred", "t_done")})

    # -- recording: the study's logging protocol (web/shell/js/hci.js) and participant steps (hci/agent/record.py)
    @app.get("/api/clock")
    def clock():
        return {"t": now()}

    @app.post("/api/log")
    async def log(request: Request):              # also reached by navigator.sendBeacon (text/plain)
        try:
            batch = json.loads(await request.body() or b"{}")
        except ValueError:
            return JSONResponse({"ok": False}, status_code=400)
        return runtime.log_behaviour(batch)

    @app.post("/api/client-info")
    def client_info(p: dict = Body(...)):
        return runtime.set_client_info(p)

    @app.get("/agent/session")
    def session():
        return runtime.session_info()

    @app.post("/agent/step")
    def step(p: dict = Body(...)):
        return runtime.step(str(p.get("type", "")), str(p.get("event", "start")), str(p.get("query_id", "")),
                            p.get("t"), p.get("data"))

    @app.post("/api/abort")
    def abort(p: dict = Body(default={})):
        runtime.rec.q(now(), "abort", "", "session", "reason", str(p.get("reason", "hotkey"))[:100])
        return runtime.finish("aborted")

    add_sensor_routes(app, lambda: runtime.sensing, runtime.rec.viewport)

    @app.post("/agent/frown")
    def frown():
        return runtime.frown()

    @app.get("/agent/content/{query_id}")
    def study_content(query_id: str):
        q = runtime.study_content(query_id)
        return q if q is not None else JSONResponse({"error": f"unknown query {query_id}"}, status_code=404)

    @app.post("/agent/generate")
    def generate(p: dict = Body(...)):
        question = str(p.get("question", "")).strip()
        if not question:
            return JSONResponse({"error": "question is empty"}, status_code=400)
        looks = [lk for lk in (p.get("looks") or cfg.looks) if lk in cfg.looks]
        try:
            out = generator.generate(question, looks, str(p.get("subject", "")), str(p.get("source_text", "")))
        except GeneratorUnavailable as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        return {"id": p.get("content_id") or "", "type": p.get("query_type") or "other", "query": question,
                "subject": p.get("subject", ""), "looks": out}

    if arrow is not None:
        arrow.mount(app)

    app.mount("/", StaticFiles(directory=paths.WEB, html=True), name="web")
    return app
