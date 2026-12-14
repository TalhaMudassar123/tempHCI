"""Training examples for the look-scoring model, built from what a study session writes.

Every example is (state, candidate look, reward in [0, 1], weight). Two sources:

1. adaptations.csv, one example per look change ("did the change help right then?")
     state      = the emotion snapshot just before the change (before_*), the look on screen, query type
     candidate  = the look switched to
     reward     = auto + Keep 1.0 · auto + no answer 0.7 · manual pick 0.9 · auto + Go back 0.0
                  (x 0.6 when the student left the new look again within 4 s)
   A "Go back" also adds a "stay" example: candidate = the old look, reward 1.0.

2. interactions.csv, per query that showed more than one look ("which look helped most in the end?")
     state      = the snapshot before the first change (the student reading the starting look)
     candidates = every look seen in that query; reward 1 for the one named as helping most, else 0
     weight     = 0.5 + 0.5 x satisfaction / 7

Live use of the agent writes decisions.csv in the same columns as adaptations.csv, so deployment data can be
added to training later (`--include-live`).
"""

import json
from pathlib import Path

import pandas as pd

from .. import paths
from ..storage import SNAPSHOT

QUICK_LEAVE_S = 4.0
IMMEDIATE = {("auto", "keep"): 1.0, ("auto", "none"): 0.7, ("auto", "back"): 0.0, ("manual", "chosen"): 0.9}


def _read(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, keep_default_na=False)
    return df if len(df) else None


def _is_inference(folder):
    info = folder / "session.json"
    try:
        return info.exists() and json.loads(info.read_text(encoding="utf-8")).get("mode") == "inference"
    except ValueError:
        return False


def folders(roots=None, include_pilot=False, include_live=False):
    """Every folder (one participant, or one live run) that holds adaptation logs."""
    roots = [Path(r) for r in (roots or [paths.DATA])]
    out = []
    for root in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_dir() or "exports" in p.parts:
                continue
            if "_pilot" in p.parts and not include_pilot:
                continue
            rel = p.relative_to(root).parts
            if not include_live and ("_live" in p.parts or "inference" in rel or _is_inference(p)):
                continue          # live runs and recorded inference sessions: decided by a trained policy
            if (p / "adaptations.csv").exists() or (p / "decisions.csv").exists():
                out.append(p)
    return out


def _state(row, current, switches, query_type):
    s = {k: row.get(f"before_{k}", "") for k in SNAPSHOT}
    s.update(current=current, switches=switches, query_type=query_type)
    return s


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def from_folder(folder):
    folder = Path(folder)
    ad = _read(folder / "adaptations.csv")
    if ad is None:
        ad = _read(folder / "decisions.csv")
    inter = _read(folder / "interactions.csv")
    rows = []
    if ad is None:
        return rows
    ad = ad.sort_values("t", key=lambda s: pd.to_numeric(s, errors="coerce"))

    for (pid, qid, attempt), q in ad.groupby(["participant", "query_id", "attempt"], sort=False):
        group = str(pid)
        for i, r in enumerate(q.to_dict("records")):
            state = _state(r, r["from_look"], i, r.get("query_type", ""))
            base = IMMEDIATE.get((r["trigger"], r["response"] or "none"))
            if base is None:
                continue
            on_new = _float(r.get("time_on_new_look_s"))
            if base > 0 and on_new is not None and on_new < QUICK_LEAVE_S:
                base *= 0.6
            rows.append(dict(group=group, query_id=qid, kind="change", state=state, candidate=r["to_look"],
                             reward=base, weight=1.0))
            if r["response"] == "back":
                rows.append(dict(group=group, query_id=qid, kind="back-stay", state=state,
                                 candidate=r["from_look"], reward=1.0, weight=1.0))

    if inter is None:
        return rows
    for r in inter.to_dict("records"):
        preferred = r.get("preferred_look") or ""
        seen = list(dict.fromkeys(x for x in str(r.get("looks_seen", "")).split(">") if x))
        if len(seen) < 2 or not preferred:
            continue
        q = ad[(ad["participant"].astype(str) == str(r["participant"])) & (ad["query_id"] == r["query_id"])
               & (ad["attempt"].astype(str) == str(r["attempt"]))]
        if q.empty:
            continue
        first = q.iloc[0].to_dict()
        state = _state(first, r["start_look"], 0, r.get("query_type", ""))
        sat = _float(r.get("satisfaction"))
        weight = 0.5 + 0.5 * (sat / 7.0 if sat is not None else 0.5)
        for look in seen:
            rows.append(dict(group=str(r["participant"]), query_id=r["query_id"], kind="preferred", state=state,
                             candidate=look, reward=1.0 if look == preferred else 0.0, weight=weight,
                             choice_set=f"{r['participant']}:{r['query_id']}:{r['attempt']}"))
    return rows


def build(roots=None, include_pilot=False, include_live=False):
    """All examples as a DataFrame (columns: group, query_id, kind, state, candidate, reward, weight, choice_set)."""
    rows = []
    for f in folders(roots, include_pilot, include_live):
        rows += [{"choice_set": "", **r} for r in from_folder(f)]
    return pd.DataFrame(rows, columns=["group", "query_id", "kind", "state", "candidate", "reward", "weight",
                                       "choice_set"])
