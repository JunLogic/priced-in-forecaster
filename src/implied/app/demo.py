"""Demo bundle (M6b): everything ``implied serve --demo`` needs to run offline on the MacBook Air.

Format ``implied-demo/1`` (a directory, shipped as ``demo-pack.zip`` release asset; **never
committed**: it contains a ``.db``)::

    demo/
      manifest.json      DemoManifest (below)
      live.db            frozen copy of ~/.implied/live.db taken at pack time (MarketStore schema + meta)
      questions.json     [DemoQuestion]: 10-12 curated questions, >= 1 per type T1-T7, with cached answers
      llm_cache/         CachedLLM files (<task>-<hash>.json) for those questions: parse/label need no Ollama
      web/               the built frontend (copy of web/dist): Node is not needed at run time
      eval/              copies of eval/results/*.json + *.md for the Evidence panel

``pm.db`` is **not** bundled (99 MB, and the Mac already has it for as-of mode); the manifest
records its hash so a mismatch is reported. Reconstruct view and as-of questions use pm.db.

Run-time rules (M6b acceptance): ``serve --demo`` sets ``IMPLIED_OFFLINE=1`` (any network call
raises), wraps the LLM in ``CachedLLM(cache_only=not ollama_up)``, answers cached questions from
``questions.json`` (< 2 s), shows a "Demo snapshot · <snapshot_at>" badge, and never writes into
``demo/``. Free-text questions use qwen3:4b if Ollama is up, otherwise no-LLM mode.

Packing requires validated local model outputs. A failed pack leaves no published bundle.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .schemas import Answer

__all__ = ["DEMO_FORMAT", "DemoManifest", "DemoQuestion", "DemoBundle", "DemoBundleError", "load_demo_bundle",
           "build_demo_bundle"]

DEMO_FORMAT = "implied-demo/1"


class DemoBundleError(ValueError):
    pass


class DemoManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["implied-demo/1"] = DEMO_FORMAT
    created_at: datetime
    snapshot_at: datetime  # time of the frozen live.db (shown in the badge)
    commit: str
    prompt_version: str
    llm_model: str  # model whose outputs are cached ("none (rules)" if packed without Ollama)
    live_db: str = "live.db"
    live_db_hash: str
    pm_db_hash: Optional[str] = None  # hash of the pm.db the as-of questions were answered on
    questions: str = "questions.json"
    llm_cache: str = "llm_cache"
    web: str = "web"
    eval: str = "eval"


class DemoQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    question: str
    mode: Literal["live", "as_of"]
    as_of: Optional[datetime] = None  # required when mode == "as_of"
    answer: Answer
    note: str = ""  # one line for the presenter (what to point at)


@dataclass
class DemoBundle:
    root: Path
    manifest: DemoManifest
    questions: list[DemoQuestion]

    @property
    def live_db(self) -> Path:
        return self.root / self.manifest.live_db

    @property
    def llm_cache(self) -> Path:
        return self.root / self.manifest.llm_cache

    @property
    def web(self) -> Path:
        return self.root / self.manifest.web

    @property
    def eval_dir(self) -> Path:
        return self.root / self.manifest.eval

    def question(self, text: str) -> Optional[DemoQuestion]:
        t = " ".join(text.lower().split())
        return next((q for q in self.questions if " ".join(q.question.lower().split()) == t), None)


def load_demo_bundle(root, require_web: bool = True) -> DemoBundle:
    """Validate and load a bundle. Raises :class:`DemoBundleError` with a readable message."""
    root = Path(root)
    mf = root / "manifest.json"
    if not mf.exists():
        raise DemoBundleError(f"{root}: no manifest.json (run `implied demo-pack`)")
    try:
        manifest = DemoManifest.model_validate_json(mf.read_text(encoding="utf-8"))
    except Exception as e:
        raise DemoBundleError(f"{mf}: invalid manifest: {e}") from e
    if not (root / manifest.live_db).exists():
        raise DemoBundleError(f"{root}: missing {manifest.live_db}")
    if require_web and not (root / manifest.web / "index.html").exists():
        raise DemoBundleError(f"{root}: missing {manifest.web}/index.html (built frontend)")
    qp = root / manifest.questions
    if not qp.exists():
        raise DemoBundleError(f"{root}: missing {manifest.questions}")
    try:
        qs = [DemoQuestion.model_validate(q) for q in json.loads(qp.read_text(encoding="utf-8"))]
    except Exception as e:
        raise DemoBundleError(f"{qp}: invalid questions: {e}") from e
    for q in qs:
        if q.mode == "as_of" and q.as_of is None:
            raise DemoBundleError(f"question {q.id}: as_of mode needs as_of")
    types = {q.type for q in qs}
    missing = {"T1", "T2", "T3", "T4", "T5", "T6", "T7"} - types
    if missing:
        raise DemoBundleError(f"{qp}: no question of type {sorted(missing)} (need >= 1 per type)")
    return DemoBundle(root, manifest, qs)


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def demo_archive_path(root: Path) -> Path:
    return root.with_name(f"{root.name}-pack.zip")


def build_demo_bundle(out_dir, cfg, web, *, llm=None):
    """Build in staging; publish only after every curated call and validation succeeds."""
    from ..data.models import to_ts
    from . import PROMPT_VERSION
    from .data import MarketData
    from .llm import CachedLLM, OllamaLLM
    from .pipeline import Pipeline
    from .provenance import code_commit

    root = Path(out_dir).resolve()
    archive = demo_archive_path(root)
    if root.exists() or archive.exists():
        raise DemoBundleError(f"Choose a new output directory and parent: {root} or {archive} already exists")
    if not all(p and Path(p).is_file() for p in (cfg.pm_db, cfg.live_db)):
        raise DemoBundleError("Set IMPLIED_PM_DB and provide a synced live.db before packing")
    llm = llm or OllamaLLM(cfg.llm_model, cfg.ollama_url, seed=cfg.seed)
    if not llm.available():
        raise DemoBundleError(f"{cfg.llm_model} unavailable at {cfg.ollama_url}. Start Ollama and run implied demo-pack")
    repo = Path(__file__).resolve().parents[3]
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "demo"
        stage.mkdir()
        shutil.copytree(web, stage / "web")
        with closing(sqlite3.connect(cfg.live_db.resolve().as_uri()+"?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(stage / "live.db")) as dst:
                src.backup(dst)
        cache = CachedLLM(llm, stage / "llm_cache", namespace="as_of")
        history = Pipeline(MarketData(cfg.pm_db), cache, cfg.seed, cfg.top_k, store_label="pm.db")
        live = Pipeline(MarketData(stage / "live.db", "live"), cache, cfg.seed, cfg.top_k, store_label="live.db")
        if "last_synced" not in live.data.meta:
            raise DemoBundleError("Frozen store is missing meta.last_synced")
        snapshot = int(live.data.meta["last_synced"])
        g = json.loads((repo / "tests/fixtures/golden_questions.json").read_text(encoding="utf-8"))
        questions = []
        def checked_ask(pipeline, text, ts):
            answer = pipeline.ask(text, ts)
            if answer.question.parser != "llm" or any("labels were invalid" in w for w in answer.warnings):
                raise DemoBundleError(f"Missing validated model output for {text!r}. Check Ollama and retry.")
            return answer

        for q in g["questions"]:
            if q["id"] in {"g03", "g06"}:  # reserve two of the twelve slots for live markets
                continue
            a = checked_ask(history, q["question"], to_ts(g["as_of"]))
            family = next((c.family for c in a.candidates if c.id == a.selected), None)
            if (a.case, family) != (q["expected_case"], q["expected_family"]):
                raise DemoBundleError(f"Curated answer {q['id']} missed its expected model family or case")
            questions.append(DemoQuestion(id=q["id"], type=q["type"], question=q["question"],
                                         mode="as_of", as_of=a.provenance.as_of, answer=a))
        view = live.data.view(snapshot)
        chosen = set()
        for mid in view.open_ids():
            market = view.market(mid)
            if market.series in chosen or not market.series:
                continue
            with tempfile.TemporaryDirectory(dir=tmp) as attempt:
                live.llm = CachedLLM(llm, Path(attempt))
                answer = checked_ask(live, market.title, snapshot)
                if answer.case != "direct" or not any(r.market_id == mid and r.role == "used" for r in answer.inputs):
                    continue
                shutil.copytree(attempt, cache.dir, dirs_exist_ok=True)
            chosen.add(market.series)
            questions.append(DemoQuestion(id=f"live{len(chosen)}", type="T3", question=market.title,
                                          mode="live", as_of=view.as_of_dt(), answer=answer))
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            raise DemoBundleError("Need two directly matched live markets from distinct events")
        (stage / "questions.json").write_text(json.dumps([q.model_dump(mode="json") for q in questions]), encoding="utf-8")
        (stage / "eval").mkdir()
        for extension in ("*.json", "*.md"):
            for path in (repo / "eval/results").glob(extension):
                shutil.copy2(path, stage / "eval" / path.name)
        manifest = DemoManifest(created_at=datetime.now(timezone.utc), snapshot_at=view.as_of_dt(),
                                commit=code_commit(), prompt_version=PROMPT_VERSION, llm_model=llm.name,
                                live_db_hash=file_digest(stage / "live.db"), pm_db_hash=file_digest(cfg.pm_db))
        (stage / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        load_demo_bundle(stage)
        zipped = Path(tmp) / "asset.zip"
        with zipfile.ZipFile(zipped, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    z.write(path, Path(root.name) / path.relative_to(stage))
        # Windows cannot rename a directory while a file inside it (live.db) is still open.
        live.data.store.close()
        # Exclusive creation prevents a concurrent pack from replacing either output.
        import os
        os.link(zipped, archive)
        try:
            stage.rename(root)
        except OSError:
            archive.unlink()
            raise
    return load_demo_bundle(root)
