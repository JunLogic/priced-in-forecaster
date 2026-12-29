"""Builds the dataset without headlines.

    python -m implied.outcomes.build --out E:/priced-in-pc/model_data/outcome-v1

Same inputs, same bytes: nothing is random, and every file is sorted by ``row_id``. The labels and prices of the test questions go to
``test_LOCKED`` and nothing about them is counted or printed. Headlines are added afterwards by ``implied.outcomes.news``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import rules as R
from .election_dates import ElectionDates, TABLE
from .facts import Builder
from .links import exclude_twins
from .related import Related
from .select import choose, primary
from .source import ROOT, Banned, World, load_outcomes, load_wording

KALSHI, PM = "E:/priced-in-pc/kalshi.db", "E:/priced-in-pc/pm.db"
LOCKED = "test_LOCKED"


def write_jsonl(path: Path, rows: list) -> str:
    """Writes sorted JSON lines with \\n ends and returns the SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def token_counter():
    """Qwen3's tokenizer from the local cache (Qwen3-1.7B; the 4B uses the same vocabulary)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    return lru_cache(maxsize=50_000)(lambda s: len(tok(s, add_special_tokens=False)["input_ids"]))


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def prepare(kalshi_db, pm_db, banned: Optional[Banned] = None, dates: Optional[ElectionDates] = None, log=print) -> tuple:
    """(world, picks by event, clusters, funnel, the twin index)."""
    w = load_wording(kalshi_db, pm_db, banned or Banned.load(), dates or ElectionDates(), log)
    links = exclude_twins(w, log)
    load_outcomes(w, log)
    picks, cluster, funnel = choose(w, log)
    return w, picks, cluster, funnel, links


def make_rows(w: World, picks: dict, cluster: dict, builder: Builder) -> list[dict]:
    rows = []
    for k in sorted(picks, key=lambda k: w.events[k].id):
        mine = [builder.row(p) for p in picks[k]]
        best = primary(w, mine, lambda r: r["row_id"])["row_id"]
        for r in mine:
            r["primary"], r["weight"] = int(r["row_id"] == best), round(1 / len(mine), 6)
        rows += mine
    return sorted(rows, key=lambda r: r["row_id"])


def answers(w: World, rows: list) -> tuple[list, list]:
    """(labels, yardstick) for finished rows. The only place that puts an outcome next to a row."""
    labels, yard = [], []
    for r in rows:
        i, t = w.at[r["market_id"]], R.ts(r["as_of"])
        if w.outcome[i] not in (0, 1) or not t < w.settled[i] < R.SPLIT[r["split"]].settled_before:
            raise R.LeakError(f"{r['row_id']}: settled outside its split, or before as_of")
        y = {"row_id": r["row_id"], "outcome": int(w.outcome[i]), "settled_ts": int(w.settled[i])}
        if r["split"] == "train":
            later = t + 7 * R.DAY
            p = w.last_price(i, later, 3 * R.DAY) if w.open_at(i, later) else None
            y["p7"] = None if p is None else round(p[0], 4)
        labels.append(y)
        p = w.last_price(i, t)
        yard.append({"row_id": r["row_id"], "own_price": None if p is None else round(p[0], 4), "price_ts": p and p[1],
                     "source": None if p is None else "kalshi rule_price" if r["venue"] == "kalshi" else "polymarket daily price"})
    return labels, yard


def sizes(rows: list) -> dict:
    """Events, clusters and rows by split, topic and deadline month. No outcome goes in."""
    out: dict = {}
    for s in R.SPLIT:
        mine = [r for r in rows if r["split"] == s]
        ev = {r["event_id"]: r for r in mine}
        out[s] = {"events": len(ev), "clusters": len({r["cluster_id"] for r in mine}), "rows": len(mine), "markets": len({r["market_id"] for r in mine}),
                  "events_by_topic": dict(sorted(Counter(r["topic"] for r in ev.values()).items())),
                  "clusters_by_topic": dict(sorted(Counter(t for t, _ in {(r["topic"], r["cluster_id"]) for r in mine}).items())),
                  "events_by_month": dict(sorted(Counter(r["deadline"][:7] for r in ev.values()).items())),
                  "events_by_venue": dict(sorted(Counter(r["venue"] for r in ev.values()).items())),
                  "events_about_world_affairs": sum(r["about_world"] for r in ev.values()),
                  "rows_by_horizon": dict(sorted(Counter(r["horizon_bucket"] for r in mine).items()))}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalshi-db", default=KALSHI)
    ap.add_argument("--pm-db", default=PM)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-tokens", action="store_true", help="skip the 1,600 token limit (tests)")
    ap.add_argument("--skip-db-hash", action="store_true")
    ap.add_argument("--keep-world", help="also pickle the loaded world here, for the checks")
    a = ap.parse_args(argv)
    t0, out = time.time(), Path(a.out)
    log = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    w, picks, cluster, funnel, links = prepare(a.kalshi_db, a.pm_db, log=log)
    related = Related(w, links.index)
    log("related-market index ready")
    builder = Builder(w, related, cluster, count_tokens=None if a.no_tokens else token_counter())
    log("earlier results ready")
    rows = make_rows(w, picks, cluster, builder)
    log(f"{len(rows)} rows built")
    labels, yard = answers(w, rows)
    split = {r["row_id"]: r["split"] for r in rows}
    of = lambda xs, s: [x for x in xs if split[x["row_id"]] == s]
    files = {}
    for s in R.SPLIT:
        folder = LOCKED + "/" if s == "test" else ""
        for name, xs in ((f"rows_{s}.jsonl", rows), (f"{folder}labels_{s}.jsonl", labels), (f"{folder}yardstick_{s}.jsonl", yard)):
            files[name] = write_jsonl(out / name, of(xs, s))
    drops = {why: {"events": len(v), "by_split": {str(s): n for s, n in sorted(Counter(x[0] for x in v).items(), key=str)},
                   "by_topic": dict(sorted(Counter(x[1] for x in v).items()))} for why, v in funnel.items()}
    late = Counter((s, t) for s, t, _ in funnel.get("not settled yes or no by the split's limit", ()))
    seen = {s: [y["outcome"] for y in of(labels, s)] for s in ("train", "tune")}
    first = {r["row_id"] for r in rows if r["primary"]}
    manifest = {
        "version": R.VERSION, "headlines": False, "code_commit": commit(), "files_sha256": files,
        "inputs": {"kalshi.db": None if a.skip_db_hash else sha_file(a.kalshi_db), "pm.db": None if a.skip_db_hash else sha_file(a.pm_db),
                   "election_dates.csv": sha_file(TABLE), "vocabulary": hashlib.sha256(json.dumps(sorted(related.vectorizer.vocabulary_)).encode()).hexdigest()},
        "sizes": sizes(rows), "steps": w.funnel, "dropped": drops,
        "dropped_because_not_settled_in_time": [{"split": s, "topic": t, "events": n} for (s, t), n in sorted(late.items(), key=str)],
        "yes_rate_rows": {s: round(float(np.mean(v)), 4) for s, v in seen.items()},
        "yes_rate_primary": {s: round(float(np.mean([y["outcome"] for y in of(labels, s) if y["row_id"] in first])), 4) for s in seen},
        "with": {s: {"earlier results": sum(r["features"]["has_history"] for r in of(rows, s)), "series rate": sum(r["features"]["has_series_rate"] for r in of(rows, s)),
                     "related markets": sum(r["features"]["has_related"] for r in of(rows, s)),
                     "own market price": sum(y["own_price"] is not None for y in of(yard, s)) if s != "test" else None} for s in R.SPLIT},
        "trimmed": dict(builder.trims)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps({k: manifest[k] for k in ("sizes", "yes_rate_rows", "with", "trimmed")}))
    if a.keep_world:
        import pickle
        w._con = {}
        with open(a.keep_world, "wb") as f:
            pickle.dump((w, picks, cluster, related.vectorizer), f, protocol=5)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
