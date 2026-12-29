"""Audit the raw cache: no market that is open or settles after 2026-11-30 may carry prices,
volumes, results or other non-allowlisted fields; no candlesticks for such markets."""

from __future__ import annotations

import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kclient import CACHE_DIR, SEALED_KEEP, market_is_sealed  # noqa: E402


def main():
    files = glob.glob(os.path.join(CACHE_DIR, "**", "*.json.gz"), recursive=True)
    n_mk = n_sealed = bad = cand = 0
    unsealed = set()
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            d = json.load(f)
        body = d["body"]
        ms = list(body.get("markets") or []) if isinstance(body, dict) else []
        for e in (body.get("events") or []) if isinstance(body, dict) else []:
            ms += e.get("markets") or []
        for m in ms:
            n_mk += 1
            if m.get("_sealed"):
                n_sealed += 1
                extra = set(m) - SEALED_KEEP - {"_sealed"}
                if extra:
                    bad += 1
                    print("LEAK", m.get("ticker"), sorted(extra))
            elif market_is_sealed(m):
                bad += 1
                print("UNREDACTED", m.get("ticker"))
            else:
                unsealed.add(m.get("ticker"))
        if "candlesticks" in d["label"]:
            cand += 1
            t = d["label"].split("/markets/")[1].split("/")[0]
            if t not in unsealed and not d["label"].startswith("historical/"):
                print("CHECK candles ticker (live endpoint)", t)
    print(f"files {len(files)}; markets {n_mk}; sealed (redacted) {n_sealed}; violations {bad}; candle files {cand}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
