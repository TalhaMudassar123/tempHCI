"""Recorded inference sessions (python run.py arrow --participant ...): a participant walks the whole flow over HTTP
with simulated sensors and offline answers, and every file the study records is written in the study's format."""

import json
import time
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hci import config, export
from hci import dataset as study_dataset
from hci.agent import dataset as agent_dataset
from hci.agent.arrow import ArrowService
from hci.agent.llm import Budget, LookWriter
from hci.agent.runtime import AgentRuntime, SessionExists
from hci.agent.server import create_agent_app


@pytest.fixture()
def cfg():
    c = config.load()
    devices = {**c.devices, "startup_timeout": 10,
               "gsr": {**(c.devices.get("gsr") or {}), "adapter": "shimmer"},       # mock mode -> simulated GSR
               "hr": {**(c.devices.get("hr") or {}), "adapter": "polar_h10"}}       # and heart rate
    return replace(c, devices=devices)


def _app(rt, tmp_path):
    w = LookWriter(rt.cfg.study["looks"], providers=["offline"], budget=Budget(1, tmp_path / "usage.json"))
    return TestClient(create_agent_app(rt, ArrowService(rt, w)))


def _step(c, kind, event="start", **kw):
    r = c.post("/agent/step", json={"type": kind, "event": event, **kw}).json()
    assert r["ok"], r
    return r


def _intake(c):
    _step(c, "consent")
    _step(c, "consent", "end", data={"agreed": True})
    _step(c, "demographics")
    _step(c, "demographics", "end", data={"age": "21", "programme": "Engineering", "study_confidence": "Quite"})
    _step(c, "calibration")
    assert c.post("/api/calibration/start").json()["ok"]
    assert c.post("/api/calibration/point", json={"x": 0.5, "y": 0.5}).json()["ok"]
    assert c.post("/api/calibration/compute").json()["status"] == "success"
    c.post("/api/calibration/stop")
    v = c.post("/api/calibration/validate", json={"x": 0.5, "y": 0.5, "t0": 0, "t1": 1e12}).json()
    _step(c, "calibration", "end", data={"status": "success", "error": v["error"], "attempts": 1})
    _step(c, "sam_pre")
    _step(c, "sam_pre", "end", data={"valence": 6, "arousal": 4, "dominance": 5})


def test_a_participant_session_records_everything(cfg, tmp_path):
    root = tmp_path / "inference"           # as data/inference/
    rt = AgentRuntime(cfg, sensors="mock", policy="rule", participant="P201", data_root=root, seed=1).start()
    folder = rt.folder
    try:
        c = _app(rt, tmp_path)
        s = c.get("/agent/session").json()
        assert s["participant"] == "P201" and s["gaze"] and s["calibration"]["points"] and s["done"] == []
        clock = c.get("/api/clock").json()["t"]
        c.post("/api/client-info", json={"screenWidth": 1920, "screenHeight": 1080, "innerWidth": 1920,
                                         "innerHeight": 1080, "devicePixelRatio": 1, "fullscreen": True})
        _intake(c)
        _step(c, "chat")
        assert c.post("/agent/calibrate", json={"phase": "start"}).json()["ok"]
        time.sleep(1.5)
        c.post("/agent/calibrate", json={"phase": "end"})

        a = c.post("/arrow/ask", json={"question": "How does binary search work?"}).json()
        assert a["blocks"] and a["query_id"] == "Q001"
        other = "summary" if a["look"] != "summary" else "text"
        assert c.post("/agent/manual", json={"cid": a["cid"], "to": other}).json()["ok"]
        assert c.post("/arrow/look", json={"cid": a["cid"], "look": other, "why": "manual"}).json()["blocks"]
        time.sleep(0.8)                      # reading
        t = c.get("/api/clock").json()["t"]
        batch = {"events": [{"t": clock + 1, "event": "answer_shown", "item": a["look"], "query_id": "Q001"},
                            {"t": clock + 2, "event": "click", "x": 0.4, "y": 0.5, "detail": {"target": "x"}}],
                 "mouse": [[clock + 1.0, 0.1, 0.2], [clock + 1.1, 0.15, 0.25]],
                 "aoi": [{"t": clock + 1, "snapshot": 1, "kind": "block",
                          "rects": [{"id": f"block:{a['look']}:1:heading", "x0": 0, "y0": 0, "x1": 1, "y1": 0.5}]}]}
        assert c.post("/api/log", content=json.dumps(batch), headers={"Content-Type": "text/plain"}).json()["ok"]
        _step(c, "rating", query_id="Q001")
        assert c.post("/agent/end", content=json.dumps({"cid": a["cid"], "satisfaction": 6, "preferred": other,
                                                       "t_done": t}),
                      headers={"Content-Type": "text/plain"}).json()["ok"]
        _step(c, "sam_post")
        _step(c, "sam_post", "end", data={"valence": 7, "arousal": 3, "dominance": 6})
        _step(c, "final")
        _step(c, "final", "end", data={"favourite_look": other, "comment": "nice"})
        _step(c, "debrief")
        _step(c, "debrief", "end", data={"retain_data": "yes"})
        _step(c, "end")
        assert rt.done.is_set() and rt.rec.status == "complete"
    finally:
        rt.stop()

    info = json.loads((folder / "session.json").read_text())
    assert info["participant"] == "P201" and info["status"] == "complete" and info["mode"] == "inference"
    assert info["client"]["innerWidth"] == 1920 and info["calibration"]["status"] == "success"
    assert set(info["sensor_info"]) >= {"eye_tracker", "emotion", "gsr", "hr"} and info["gaze"]
    for name in ("emotion", "gaze", "gsr", "hr", "events", "mouse", "aoi", "markers", "questionnaires", "looks",
                 "decisions", "interactions", "generations", "merged"):
        assert (folder / f"{name}.csv").exists(), name

    markers = pd.read_csv(folder / "markers.csv")
    starts = markers[markers.event == "start"]
    assert list(starts.step_type) == ["consent", "demographics", "calibration", "sam_pre", "chat", "baseline", "chat",
                                      "query", "rating", "sam_post", "final", "debrief", "end"]
    assert (markers.groupby("step").event.apply(set) == {"start", "end"}).all()      # every step closed

    q = pd.read_csv(folder / "questionnaires.csv", dtype=str)
    got = set(zip(q.instrument, q.item))
    assert {("consent", "agreed"), ("demographics", "age"), ("sam", "valence"), ("sam", "dominance"),
            ("query", "satisfaction"), ("query", "preferred_look"), ("final", "favourite_look"),
            ("debrief", "retain_data")} <= got
    assert set(q[q.instrument == "sam"].tag) == {"pre_session", "post_session"}

    inter = pd.read_csv(folder / "interactions.csv")
    row = inter.iloc[0]
    assert len(inter) == 1 and row.participant == "P201" and row.query_id == "Q001" and row.satisfaction == 6
    assert row.preferred_look == other and row.n_manual == 1 and row.question == "How does binary search work?"
    assert row.looks_seen == f"{a['look']}>{other}" and row.emotion_samples > 0
    gens = pd.read_csv(folder / "generations.csv")
    assert list(gens.why) == ["initial", "manual"] and (gens.ok == 1).all() and set(gens.provider) == {"offline"}
    assert pd.read_csv(folder / "decisions.csv").iloc[0].participant == "P201"
    ev = pd.read_csv(folder / "events.csv")
    assert {"answer_shown", "click"} <= set(ev.event) and (ev.query_id == "Q001").all()

    merged = pd.read_csv(folder / "merged.csv")
    assert {"gsr_us", "hr_bpm", "gaze_x", "gaze_block", "valence"} <= set(merged.columns)
    assert set(merged.phase) >= {"consent", "query", "rating", "baseline"}
    assert set(merged[merged.phase == "query"].look.dropna()) >= {a["look"]}

    # export, and the participant's ratings become training examples only with --include-live
    sessions, written = export.export_all(root=root, out=tmp_path / "exports", inference=True)
    assert sessions[0]["participant"] == "P201" and (tmp_path / "exports" / "generations_all.csv").exists()
    assert agent_dataset.build([tmp_path]).empty
    live = agent_dataset.build([tmp_path], include_live=True)
    assert set(live.kind) == {"change", "preferred"}
    assert study_dataset.find_sessions([tmp_path]) == []


def test_a_code_cannot_be_recorded_twice(cfg, tmp_path):
    rt = AgentRuntime(cfg, sensors="off", policy="rule", participant="P202", data_root=tmp_path).start()
    rt.stop()
    with pytest.raises(SessionExists):
        AgentRuntime(cfg, sensors="off", policy="rule", participant="P202", data_root=tmp_path)


@pytest.mark.parametrize("how", ["declined", "withdrawn"])
def test_declining_or_withdrawing_deletes_the_data(cfg, tmp_path, how):
    rt = AgentRuntime(cfg, sensors="off", policy="rule", participant="P203", data_root=tmp_path).start()
    c = _app(rt, tmp_path)
    _step(c, "consent")
    if how == "declined":
        _step(c, "consent", "end", data={"agreed": False})
    else:
        _step(c, "consent", "end", data={"agreed": True})
        _step(c, "debrief")
        _step(c, "debrief", "end", data={"retain_data": "withdraw"})
        _step(c, "end")
    assert rt.done.is_set()
    rt.stop()
    assert not rt.folder.exists()


def test_stopping_early_marks_the_session_aborted(cfg, tmp_path):
    rt = AgentRuntime(cfg, sensors="off", policy="rule", participant="P204", data_root=tmp_path).start()
    c = _app(rt, tmp_path)
    _step(c, "consent")
    _step(c, "consent", "end", data={"agreed": True})
    a = c.post("/arrow/ask", json={"question": "What is a hash table?"}).json()
    rt.stop()
    info = json.loads((rt.folder / "session.json").read_text())
    markers = pd.read_csv(rt.folder / "markers.csv")
    assert info["status"] == "aborted" and markers.event.iloc[-1] == "end"
    assert markers.event.str.startswith("abort").any()
    assert pd.read_csv(rt.folder / "interactions.csv").iloc[0].query_id == a["query_id"]


def test_anonymous_runs_still_log_behaviour_and_markers(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr("hci.agent.runtime.LIVE", tmp_path)
    rt = AgentRuntime(cfg, sensors="off", policy="rule").start()
    c = _app(rt, tmp_path)
    assert c.get("/agent/session").json()["participant"] is None
    c.post("/arrow/ask", json={"question": "What is recursion?"})
    c.post("/api/log", json={"events": [{"event": "click"}], "mouse": [], "aoi": []})
    rt.stop()
    assert rt.folder.parent == tmp_path
    assert len(pd.read_csv(rt.folder / "events.csv")) == 1
    assert list(pd.read_csv(rt.folder / "markers.csv").step_type) == ["query", "query"]
    assert (rt.folder / "merged.csv").exists()
    assert json.loads((rt.folder / "session.json").read_text())["participant"] == "live"
