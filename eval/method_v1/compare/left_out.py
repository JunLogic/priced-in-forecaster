"""Writes the made-up bank ``left-out-compare``: what the draw of the big comparison must not touch, besides what ``harness-bench draw --topics`` leaves out by itself.

    python eval/method_v1/compare/left_out.py

1. every market in the forecast log (each /forecast run ever logged);
2. markets that ask much the same as a question written by hand: the Asia brief and the example forecasts (free text, so by wording);
3. ``left_out.json``: series left out by hand, each with its reason. No price was looked at for it.
"""
import hashlib
import json
import sys
from pathlib import Path

from implied.method.harness import bench as B, snapshot as S
from implied.method.harness.market import keyword_matches

HERE, PC, SIM = Path(__file__).resolve().parent, Path(r"E:\priced-in-pc"), 0.45


def main(snapshot: str) -> int:
    snap, tasks = S.load(snapshot), []

    def out(event, series, ticker, why):
        tasks.append({"ticker": ticker, "event_ticker": event, "series_ticker": series or event.split("-")[0], "cluster": why, "why": why})
    for line in (PC / "skill_data" / "forecast_log.jsonl").read_text(encoding="utf-8").splitlines():
        t = json.loads(line).get("ticker")
        if t:
            r = snap.by_ticker.get(t) or {}
            out(r.get("event_ticker") or t.rsplit("-", 1)[0], r.get("series_ticker"), t, "in the forecast log")
    texts = [q["spec"]["text"] for q in json.loads((PC / "priced-in-asia/eval/asia_brief/questions.json").read_text(encoding="utf-8"))["questions"]]
    texts += [json.loads(p.read_text(encoding="utf-8"))["question"]["text"] for d in ("forecasts", "forecasts_v04") for p in sorted((PC / "DEMO" / d).glob("*/record.json"))]
    for text in texts:
        for s, r in keyword_matches(snap.view(), text, k=8):
            if s >= SIM:
                out(r["event_ticker"], r.get("series_ticker"), r["ticker"], f"near a question written by hand: {text[:90]}")
    for series, why in json.loads((HERE / "left_out.json").read_text(encoding="utf-8"))["series"].items():
        out(series, series, series, why)
    d = B.BENCH_ROOT / "left-out-compare"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tasks.json").write_text(json.dumps({"tasks": tasks}, indent=1), encoding="utf-8")
    (d / "frozen.json").write_text(json.dumps({"tasks_sha256": hashlib.sha256((d / "tasks.json").read_bytes()).hexdigest(), "snapshot_path": str(snapshot)}), encoding="utf-8")
    print(len(tasks), "entries;", len(texts), "questions written by hand;", sorted({t["series_ticker"] for t in tasks if t["why"].startswith("near")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else str(S.latest(B.ROOT / "runs/skill/snapshots"))))
