"""Small in-test market stores (no network, no pm.db)."""

from implied.data.models import Market, PricePoint
from implied.data.store import MarketStore

DAY = 86400
T0 = 1_780_000_000 - (1_780_000_000 % DAY)  # 2026-05-28


def make_store(path, markets, prices):
    s = MarketStore(path)
    s.upsert_markets(markets)
    s.insert_prices(prices)
    s.close()
    return path


def series(mid, start, days, p0, step=0.0, every=1):
    return [PricePoint(mid, start + d * DAY, min(max(p0 + step * d, 0.001), 0.999)) for d in range(0, days, every)]


def basic_store(path):
    ms = [
        Market("pm:a", "polymarket", "Will X happen by June 30, 2026?", series="ev-x", open_time=T0 - 30 * DAY,
               close_time=T0 + 60 * DAY, outcome=1),
        Market("pm:b", "polymarket", "Will X happen by September 30, 2026?", series="ev-x", open_time=T0 - 30 * DAY,
               close_time=T0 + 150 * DAY),
        Market("pm:late", "polymarket", "Will X happen by December 31, 2026?", series="ev-x",
               open_time=T0 + 10 * DAY, close_time=T0 + 240 * DAY),
        Market("pm:stale", "polymarket", "Will Y win?", series="ev-y", open_time=T0 - 30 * DAY, close_time=T0 + 99 * DAY),
    ]
    ps = (series("pm:a", T0 - 20 * DAY, 40, 0.2, 0.001) + series("pm:b", T0 - 20 * DAY, 40, 0.35, 0.001)
          + series("pm:late", T0 + 10 * DAY, 10, 0.5) + series("pm:stale", T0 - 20 * DAY, 18, 0.4))
    return make_store(path, ms, ps)


import json
from pathlib import Path

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def golden():
    return json.loads((FIX / "golden_questions.json").read_text(encoding="utf-8"))


def fixture_store(path):
    """The recorded golden-question markets (prices up to as-of only) as a MarketStore file."""
    d = json.loads((FIX / "app_markets.json").read_text(encoding="utf-8"))
    ms = [Market(**m) for m in d["markets"]]
    ps = [PricePoint(mid, ts, p) for mid, ts, p in d["prices"]]
    return make_store(path, ms, ps)


def replay_llm():
    """FakeLLM that replays the recorded qwen3:4b outputs for each golden question."""
    from implied.app.llm import FakeLLM

    rec = json.loads((FIX / "llm_golden.json").read_text(encoding="utf-8"))["outputs"]

    def lookup(task):
        def f(system, user):
            for q, outs in rec.items():
                if q in user and task in outs:
                    return outs[task]
            raise KeyError(f"no recorded {task} output for this prompt")
        return f

    return FakeLLM({"parse": lookup("parse"), "label": lookup("label")}, name="replay:qwen3:4b")
