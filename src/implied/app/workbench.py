"""Read-only reconstruction and recorded evaluation views for the local calculator."""
import json
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..data.models import to_ts
from .evaluate import ARMS, COHORTS, build_tasks, near_duplicates


class ReconstructionRequest(BaseModel):
    seed: int = Field(default=0, ge=0)
    market_id: Optional[str] = None
    as_of: Optional[date] = None


def _evidence_row(meta, summary, *, suffix="", label=None, arm=None):
    metrics = summary["systems"].get("app", {})
    return {**meta, "id": f"{meta['split']}:{meta['version']}:{meta['llm']}:{suffix}",
            "label": label, "arm": arm, "coverage": metrics.get("coverage"), "n": summary["n"],
            "events": summary["events"], "range_calibration": metrics.get("range_calibration"),
            "vs": {base: row["all"] for base, row in metrics.get("vs", {}).items()}}


def recorded_evidence(directory):
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]
    results = {(r["meta"]["split"], r["meta"]["version"]): r for r in reports}
    dev = results.get(("dev", "v1.1-none"))
    fresh = results.get(("fresh", "v1.1-none"))
    if dev or fresh:
        rows = []
        if dev:
            for arm, summary in dev["arms"].items():
                rows.append(_evidence_row(dev["meta"], summary, suffix=arm,
                                          label="v1.1 dev (tuning data, in-sample)", arm=ARMS[arm]))
        if old := results.get(("test", "planner-v2-audited-app-v1.0-none")):
            rows.append(_evidence_row(old["meta"], old["summary"],
                                      label="v1.0 held-out test (reused as dev2 in v1.1)", arm="Calculator-only"))
        if fresh:
            for cohort, arms in fresh["cohorts"].items():
                for arm, summary in arms.items():
                    rows.append(_evidence_row(fresh["meta"], summary, suffix=f"{cohort}:{arm}",
                                              label=f"v1.1 fresh-window test · {COHORTS[cohort]}", arm=ARMS[arm]))
        return rows

    audited = {r["meta"]["split"] for r in reports if r["meta"]["version"].startswith("planner-v2-audited-")}
    latest = {}
    for report in reports:
        meta = report["meta"]
        if meta["split"] in audited and not meta["version"].startswith("planner-v2-audited-"):
            continue
        key = (meta["split"], meta["llm"])
        if key not in latest or latest[key]["created"] < meta["created"]:
            latest[key] = _evidence_row(meta, report["summary"])
    return list(latest.values())


def workbench_router(state):
    router = APIRouter(prefix="/api")

    @router.get("/examples")
    def examples():
        if not state.bundle:
            return []
        return [{"type": q.type, "question": q.question,
                 "date": q.as_of.date().isoformat() if q.mode == "as_of" else ""} for q in state.bundle.questions]

    @router.get("/evidence")
    def evidence():
        directory = state.bundle.eval_dir if state.bundle else Path(__file__).resolve().parents[3] / "eval/results"
        return recorded_evidence(directory)

    @router.post("/reconstruct")
    def reconstruct(req: ReconstructionRequest):
        pl = state.pipeline("as_of")
        if req.market_id:
            if not req.as_of:
                raise HTTPException(422, "Select an as-of date")
            ts, mid = to_ts(req.as_of), req.market_id
        else:
            tasks = build_tasks(pl.data, "dev", 1, seed=req.seed, hide_event_frac=0)
            if not tasks:
                raise HTTPException(404, "No eligible reconstruction market in this store")
            ts, mid = tasks[0].as_of, tasks[0].market_id
        view = pl.data.view(ts)
        if not view.visible(mid):
            raise HTTPException(422, "Market unavailable at this date")
        hidden = frozenset({mid} | near_duplicates(view, mid))
        answer = pl.ask(view.market(mid).title, ts, hidden=hidden)
        return {"market_id": mid, "price": view.price(mid), "answer": state.remember(answer)}

    return router
