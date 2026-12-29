import json
import shutil
from datetime import datetime, timezone

import pytest

from implied.app.data import MarketData
from implied.app.demo import DemoBundleError, load_demo_bundle
from implied.app.pipeline import Pipeline
from implied.data.models import to_ts

from .helpers import fixture_store, golden


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    g = golden()
    d = MarketData(fixture_store(tmp_path_factory.mktemp("fx") / "fx.db"))
    pl = Pipeline(d)
    out = []
    for q in g["questions"]:
        a = pl.ask(q["question"], as_of=to_ts(g["as_of"]))
        out.append({"id": q["id"], "type": q["type"], "question": q["question"], "mode": "as_of",
                    "as_of": g["as_of"] + "T00:00:00Z", "answer": json.loads(a.model_dump_json())})
    return out, d.path


def _bundle(tmp_path, answers, db):
    root = tmp_path / "demo"
    (root / "web").mkdir(parents=True)
    (root / "web" / "index.html").write_text("<html></html>", encoding="utf-8")
    (root / "llm_cache").mkdir()
    shutil.copy(db, root / "live.db")
    (root / "questions.json").write_text(json.dumps(answers), encoding="utf-8")
    now = datetime(2026, 11, 28, tzinfo=timezone.utc).isoformat()
    (root / "manifest.json").write_text(json.dumps({
        "created_at": now, "snapshot_at": now, "commit": "abc", "prompt_version": "app-v1.0", "llm_model": "none",
        "live_db_hash": "h"}), encoding="utf-8")
    return root


def test_load_valid_bundle(tmp_path, answers):
    qs, db = answers
    b = load_demo_bundle(_bundle(tmp_path, qs, db))
    assert len(b.questions) == 12 and b.live_db.exists() and b.web.name == "web"
    assert b.question("  will a HUMAN land on mars by 2030? ").type == "T7"
    assert b.questions[0].answer.p is not None


def test_bundle_errors_are_readable(tmp_path, answers):
    qs, db = answers
    with pytest.raises(DemoBundleError, match="manifest"):
        load_demo_bundle(tmp_path / "nothing")
    root = _bundle(tmp_path, [q for q in qs if q["type"] != "T6"], db)
    with pytest.raises(DemoBundleError, match="T6"):
        load_demo_bundle(root)
    (root / "web" / "index.html").unlink()
    with pytest.raises(DemoBundleError, match="index.html"):
        load_demo_bundle(root)
