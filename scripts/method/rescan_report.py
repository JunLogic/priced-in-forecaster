"""Finished /forecast folders from before harness-v0.4.5: read their stored web searches for betting odds on the question, correct the record's check, and write the page again.

    python scripts/method/rescan_report.py --backup DIR FOLDER [FOLDER ...]

No model call, and no number of a forecast changes. ``result.json`` gets the check ``answer_hidden`` as it should have been and ``price_seen`` (which run saw what); ``report.html``
is written by today's page code, with the sentences of ``story.json`` where that file exists. The two old files go to DIR/<folder name>/ first and are never overwritten there.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from implied.method.harness import HARNESS_VERSION_PARTS, odds_seen as O  # noqa: E402
from implied.method.harness.reason import hidden_check  # noqa: E402
from implied.method.harness.report import report_html  # noqa: E402


def read(p: Path, empty=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else empty


def rescan(d: Path, pack: dict, result: dict) -> tuple:
    """(what the shown run saw, ``price_seen`` for the page)."""
    look = lambda step: O.scan(str(next((p for p in (d / "steps" / f"{step}-again" / "transcript.jsonl", d / "steps" / step / "transcript.jsonl") if p.is_file()), "")) or None, pack["question"])  # noqa: E731
    votes = (result.get("meta") or {}).get("votes") or [{"shown": True}]
    seen = [look("judge" + (str(k + 1) if k else "")) for k in range(len(votes))]
    shown = next(k for k, v in enumerate(votes) if v.get("shown"))
    count = next((s["hits"][0] for s in map(look, ("count", "count2")) if s["hits"]), None)
    hit = [k for k, s in enumerate(seen) if s["hits"]]
    if count:
        return {**seen[shown], "hits": seen[shown]["hits"] or [count]}, {"where": "count", "kind": count["kind"], "quote": count["quote"], "votes": len(votes), "of": len(votes)}
    if not hit:
        return seen[shown], None
    h = seen[shown if shown in hit else hit[0]]["hits"][0]
    return seen[shown], {"where": "shown" if shown in hit else "other", "kind": h["kind"], "quote": h["quote"], "votes": len(hit), "of": len(votes)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--backup", required=True, type=Path)
    a = ap.parse_args()
    for d in a.folders:
        rec, res, pack, j = (read(d / f"{n}.json") for n in ("record", "result", "pack", "judgement"))
        keep = a.backup / d.name
        keep.mkdir(parents=True, exist_ok=True)
        for n in ("result.json", "report.html"):
            if not (keep / n).exists():
                shutil.copy2(d / n, keep / n)
        seen, priced = rescan(d, pack, res)
        res["price_seen"] = priced
        res["harness"]["answer_hidden"] = {**hidden_check(pack, [], seen), "rescanned_with": HARNESS_VERSION_PARTS}
        res["harness"].update(O.others_saw(priced, res["harness"]["answer_hidden"]))
        t = res.get("target")
        if t and "siblings" not in t:  # did the judge see prices of the same event's other outcomes?
            ev = t["ticker"].rsplit("-", 1)[0]
            t["siblings"] = "all" if any(x["kind"] == "market_implied" for x in pack["market"]["items"]) else \
                "some" if any((x["detail"].get("event_ticker") or "") == ev for x in pack["market"]["items"]) else None
        (d / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / "report.html").write_text(report_html(rec, res, pack, j, story=read(d / "story.json")), encoding="utf-8")
        print(d.name, f"q {rec['q']:.4f}", "saw odds:", priced)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
