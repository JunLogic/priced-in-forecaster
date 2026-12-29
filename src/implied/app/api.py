"""Local API for asking questions and editing self-contained scenarios."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from ..data.models import to_ts
from . import PROMPT_VERSION
from .config import AppConfig, load_config
from .data import MarketData
from .demo import DemoBundle, DemoBundleError, file_digest, load_demo_bundle
from .llm import CachedLLM, LLMError, OllamaLLM, make_llm
from .offline import maybe_install_from_env, offline_enabled
from .pipeline import PatchError, Pipeline, StructuralEdit, recompute
from .provenance import code_commit
from .retrieve import retrieve
from .schemas import (Answer, AskRequest, EditPatch, MarketHit, MarketSearchResponse, NLEditRequest,
                      NLEditResponse, RecomputeRequest, RefitRequest, Scenario, ScenarioList,
                      ScenarioSaveRequest, Status, SyncResponse)
from .sync import sync_live


def store_info(path):
    if not path or not Path(path).is_file():
        return {"present": False}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        count = conn.execute("SELECT count(*) FROM markets").fetchone()[0]
        has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
        sync = conn.execute("SELECT value FROM meta WHERE key='last_synced'").fetchone() if has_meta else None
    return {"present": True, "path": str(path), "markets": count, "last_synced": int(sync[0]) if sync else None}


class AppState:
    def __init__(self, cfg: AppConfig, bundle: Optional[DemoBundle] = None):
        self.cfg = cfg
        self.bundle = bundle
        self.pipelines: dict[str, Pipeline] = {}
        self.answers: dict[str, Answer] = {}
        self.lock = Lock()

    def pipeline(self, mode: str) -> Pipeline:
        with self.lock:
            if mode not in self.pipelines:
                path = self.cfg.pm_db if mode == "as_of" else self.cfg.live_db
                if not path or not Path(path).is_file():
                    hint = "set IMPLIED_PM_DB" if mode == "as_of" else "run implied sync"
                    raise HTTPException(503, f"Missing {mode} store: {hint}")
                if self.bundle:
                    model = OllamaLLM(self.cfg.llm_model, self.cfg.ollama_url, seed=self.cfg.seed)
                    llm = CachedLLM(model, self.cfg.cache_dir / "llm", cache_only=not model.available(),
                                    read_cache=self.bundle.llm_cache,
                                    namespace="as_of" if mode == "as_of" else None)
                else:
                    llm = make_llm(self.cfg)
                data = MarketData(path, mode)
                if self.bundle:
                    # The bundle SHA-256 check is portable. Keep the packed provenance fingerprint
                    # for refits after ZIP extraction has changed the database modification time.
                    source = next(q for q in self.bundle.questions if q.mode == mode)
                    data.hash = source.answer.provenance.store_hash
                self.pipelines[mode] = Pipeline(data, llm, self.cfg.seed, self.cfg.top_k)
            return self.pipelines[mode]

    def remember(self, answer):
        self.answers[answer.id] = answer
        return answer

    def answer(self, answer_id):
        if answer_id not in self.answers:
            raise HTTPException(404, "Unknown answer id")
        return self.answers[answer_id]


def create_app(cfg: Optional[AppConfig] = None, demo: bool = False, bundle_dir: Path = Path("demo")) -> FastAPI:
    if demo:
        import os
        os.environ["IMPLIED_OFFLINE"] = "1"
    maybe_install_from_env()
    cfg = cfg or load_config()
    bundle = load_demo_bundle(bundle_dir) if demo else None
    if bundle:
        if file_digest(bundle.live_db) != bundle.manifest.live_db_hash:
            raise DemoBundleError("Frozen live.db differs from the bundle manifest")
        if not cfg.pm_db or not cfg.pm_db.is_file() or file_digest(cfg.pm_db) != bundle.manifest.pm_db_hash:
            raise DemoBundleError("Set IMPLIED_PM_DB to the historical store matching the demo manifest")
        cfg = replace(cfg, live_db=bundle.live_db)
    app = FastAPI(title="implied market calculator", version="1.0")
    state = app.state.implied = AppState(cfg, bundle)
    from .workbench import workbench_router
    app.include_router(workbench_router(state))

    @app.exception_handler(PatchError)
    async def patch_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409 if isinstance(exc, StructuralEdit) else 422)

    @app.post("/api/ask", response_model=Answer)
    def ask(req: AskRequest):
        if re.search(r"\?\s+(?:and\s+)?(?:will|is|are|does|do|did|can|could|would|has|have|"
                     r"who|what|when|where|which|how)\b", req.question, re.I):
            raise HTTPException(422, "Ask one question at a time, or join two events with 'both' or 'either'.")
        ts = to_ts(req.as_of)
        if bundle:
            cached = bundle.question(req.question)
            if (cached and not req.no_llm and (not req.venues or set(req.venues) == {"polymarket", "kalshi"})
                    and ((cached.mode == "live" and not req.as_of) or
                         (cached.mode == "as_of" and cached.as_of.date() == req.as_of))):
                return state.remember(cached.answer)
            if not req.as_of:
                ts = to_ts(bundle.manifest.snapshot_at)
        pl = state.pipeline("as_of" if req.as_of else "live")
        return state.remember(pl.ask(req.question, ts, req.venues, no_llm=req.no_llm))

    @app.post("/api/recompute", response_model=Answer)
    def edit(req: RecomputeRequest):
        return state.remember(recompute(state.answer(req.answer_id), req.patch))

    @app.post("/api/nl-edit", response_model=NLEditResponse)
    def nl_edit(req: NLEditRequest):
        state.answer(req.answer_id)
        return NLEditResponse(error="plain-English edits are not enabled yet")

    @app.post("/api/refit", response_model=Answer)
    def refit(req: RefitRequest):
        old = state.answer(req.answer_id)
        pv = old.provenance
        pl = state.pipeline(pv.mode)
        if pl.data.hash != pv.store_hash:
            raise HTTPException(409, "The store has changed. Ask the question again before refitting.")
        forced = list(dict.fromkeys(pv.forced + [op.market_id for op in req.patch.ops if op.op == "refit_add_market"]))
        view = pl.data.view(to_ts(pv.as_of), pv.hidden)
        for mid in forced:
            if not view.visible(mid) or (pv.venues and view.market(mid).venue not in pv.venues):
                raise PatchError(f"market {mid!r} is unavailable in this view")
        new = pl.ask(old.question.raw, view.as_of, pv.venues, view.hidden, force_ids=tuple(forced),
                     no_llm=pv.llm_model == "none (rules)")
        ops = []
        for row in old.inputs:
            if row.overridden:
                ops.append({"op": "set_price", "market_id": row.market_id, "value": row.price})
            if row.user_excluded:
                ops.append({"op": "exclude", "market_id": row.market_id})
        for knob in old.assumptions:
            if any(k.name == knob.name for k in new.assumptions):
                ops.append({"op": "set_assumption", "name": knob.name, "value": knob.value})
        if any(c.id == old.selected for c in new.candidates):
            ops.append({"op": "select_candidate", "id": old.selected})
        for op in ops:
            new = recompute(new, EditPatch(ops=[op]))
        edits = [op for op in req.patch.ops if op.op != "refit_add_market"]
        if edits:
            new = recompute(new, EditPatch(ops=edits))
        new.scenario = True
        return state.remember(new)

    @app.get("/api/markets/search", response_model=MarketSearchResponse)
    def search(q: str = Query(min_length=2, max_length=200), as_of: Optional[datetime] = None,
               k: int = Query(20, ge=1, le=100)):
        view = state.pipeline("as_of" if as_of else "live").data.view(to_ts(as_of or (bundle.manifest.snapshot_at if bundle else None)))
        hits = []
        for hit in retrieve(view, q, k=k)[:k]:
            m = view.market(hit.market_id)
            hits.append(MarketHit(market_id=m.id, venue=m.venue, title=m.title, url=m.url or "",
                                  price=view.price(m.id), score=hit.score, event=m.series or ""))
        return MarketSearchResponse(query=q, as_of=view.as_of_dt(), hits=hits)

    @app.get("/api/answers/{answer_id}/curve")
    def ladder_curve(answer_id: str):
        from .execute import evaluate

        answer = state.answer(answer_id)
        candidate = next((c.model_copy(deep=True) for c in answer.candidates
                          if c.id == answer.selected and c.family == "ladder" and c.valid), None)
        if not candidate:
            return []
        prices = {r.market_id: r.price for r in answer.inputs}
        excluded = frozenset(r.market_id for r in answer.inputs if r.user_excluded)
        knobs = {a.name: a.value for a in answer.assumptions}
        coords = {v: prices[k] for k, v in candidate.meta["rungs"].items() if k not in excluded}
        target = candidate.meta["target"]
        lo, hi = min(*coords, target), max(*coords, target)
        xs = sorted({*coords, target, *(lo + (hi-lo)*i/48 for i in range(49))})
        points = []
        for x in xs:
            candidate.meta["target"] = x
            points.append({"x": x, "quote": coords.get(x), "fit": evaluate(candidate, prices, knobs, excluded),
                           "target": answer.p if x == target else None})
        return points

    @app.get("/api/status", response_model=Status)
    def status():
        client = OllamaLLM(cfg.llm_model, cfg.ollama_url)
        try:
            models = client.models()
            up = True
        except LLMError:
            models, up = [], False
        return Status(ollama_up=up, model_present=any(n in models for n in (cfg.llm_model, cfg.llm_model+":latest")),
                      llm_model=cfg.llm_model, offline=offline_enabled(), prompt_version=PROMPT_VERSION,
                      commit=code_commit(), stores={"pm": store_info(cfg.pm_db), "live": store_info(cfg.live_db)},
                      demo_snapshot=bundle.manifest.snapshot_at.isoformat() if bundle else None,
                      mode="demo" if bundle else ("live" if cfg.live_db and cfg.live_db.exists() else "as_of"))

    @app.post("/api/sync", response_model=SyncResponse)
    def sync():
        if demo or offline_enabled():
            return SyncResponse(ok=False, error="Sync requires an online session")
        with state.lock:
            try:
                from .sync import backup_history
                backup_history(cfg.pm_db)
                result = sync_live(cfg.live_db)
            except (OSError, sqlite3.Error, RuntimeError) as exc:
                return SyncResponse(ok=False, error=str(exc))
            state.pipelines.pop("live", None)
        return SyncResponse(ok=True, **{k: result[k] for k in ("markets", "new", "updated", "seconds")})

    @app.get("/api/scenarios", response_model=ScenarioList)
    def list_scenarios():
        items = []
        for path in sorted(cfg.scenarios_dir.glob("*.json")):
            sc = Scenario.model_validate_json(path.read_bytes())
            items.append(dict(id=sc.id, saved_at=sc.saved_at, question=sc.answer.question.raw, note=sc.note))
        return ScenarioList(scenarios=sorted(items, key=lambda x: x["saved_at"], reverse=True))

    @app.get("/api/scenarios/{sid}", response_model=Scenario)
    def load_scenario(sid: UUID):
        path = cfg.scenarios_dir / f"{sid.hex}.json"
        if not path.exists():
            raise HTTPException(404, "Unknown scenario")
        sc = Scenario.model_validate_json(path.read_bytes())
        state.remember(sc.answer)
        state.remember(sc.current)
        return sc

    @app.post("/api/scenarios", response_model=Scenario)
    def save_scenario(req: ScenarioSaveRequest):
        sc = req.scenario
        # Resolve both snapshots from the server. User-supplied specs never enter the executor.
        sc = Scenario(id=uuid4().hex, answer=state.answer(sc.answer.id), current=state.answer(sc.current.id),
                      patches=sc.patches, note=sc.note, saved_at=datetime.now(timezone.utc))
        cfg.scenarios_dir.mkdir(parents=True, exist_ok=True)
        path = cfg.scenarios_dir / f"{sc.id}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(sc.model_dump_json(), encoding="utf-8")
        tmp.replace(path)
        return sc

    return app
