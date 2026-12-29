"""Record the market and LLM fixtures the app tests use (run once with pm.db and Ollama available).

    python scripts/build_app_fixtures.py --db pm.db            # markets only
    python scripts/build_app_fixtures.py --db pm.db --llm      # also record qwen3:4b parse/label outputs

Writes tests/fixtures/app_markets.json (every candidate the pipeline retrieves for each golden
question, with daily prices for the 10 days up to as-of: nothing after as-of is recorded) and,
with --llm, tests/fixtures/llm_golden.json (the model's raw structured outputs per question).
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "pm.db"))
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    from implied.app.data import MarketData
    from implied.app.llm import FakeLLM, OllamaLLM
    from implied.app.pipeline import Pipeline
    from implied.app.retrieve import retrieve
    from implied.app.parse import parse_rules
    from implied.data.models import to_ts

    gold = json.loads((ROOT / "tests/fixtures/golden_questions.json").read_text(encoding="utf-8"))
    t = to_ts(gold["as_of"])
    d = MarketData(a.db)
    v = d.view(t)
    ids = set()
    for g in gold["questions"]:
        q = parse_rules(g["question"], v.as_of_dt().date())
        query = f"{g['question']} {q.event_text} " + " ".join(q.entities) + " " + " ".join(p.event_text for p in q.parts)
        ids |= {h.market_id for h in retrieve(v, query)}
    markets, prices = [], []
    for mid in sorted(ids):
        m = d.markets[mid]
        markets.append({"id": m.id, "venue": m.venue, "title": m.title, "rules": m.rules[:200], "category": m.category,
                        "open_time": m.open_time, "close_time": m.close_time, "url": m.url, "series": m.series,
                        "raw": {k: (m.raw or {}).get(k) for k in ("event_title", "negRisk", "groupItemTitle")}})
        ts, vs = d.cache.series[mid]
        for x, y in zip(ts, vs):
            if t - 10 * 86400 <= x <= t:
                prices.append([mid, int(x), round(float(y), 5)])
    out = {"as_of": gold["as_of"], "source": "pm.db data-2026-11-13", "markets": markets, "prices": prices}
    (ROOT / "tests/fixtures/app_markets.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"app_markets.json: {len(markets)} markets, {len(prices)} prices")
    if a.llm:
        llm = OllamaLLM("qwen3:4b")

        class Recorder:
            name = llm.name

            def __init__(self):
                self.rec = {}

            def available(self):
                return True

            def chat_json(self, task, system, user, schema):
                out = llm.chat_json(task, system, user, schema)
                self.rec[task] = out.model_dump(mode="json")
                return out

        import sys
        import tempfile

        sys.path.insert(0, str(ROOT))
        from tests.app.helpers import fixture_store

        fx = MarketData(fixture_store(Path(tempfile.mkdtemp()) / "fx.db"))  # record on the store the tests use
        rec_all = {}
        for g in gold["questions"]:
            r = Recorder()
            Pipeline(fx, llm=r).ask(g["question"], as_of=t)
            rec_all[g["question"]] = r.rec
        (ROOT / "tests/fixtures/llm_golden.json").write_text(json.dumps({"model": "qwen3:4b", "outputs": rec_all}, indent=1), encoding="utf-8")
        print(f"llm_golden.json: {len(rec_all)} questions")


if __name__ == "__main__":
    main()
