"""K5 cost estimate for a full non-sports Kalshi ingest, extrapolated from the sampled pull (no network)."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402
from kclient import iso_ts  # noqa: E402
from pull_meta import HIGH, group_of  # noqa: E402

RPS = 2.5


def main():
    plan, pulled, series, pm = A.load()
    w = plan["weights"]
    sw = {}
    for r in pulled:
        s = series.get(r["series"], {})
        if group_of(s) != "nonsports" or r["mode"] != "full":
            continue
        N, n = w.get(f"nonsports|low|{s.get('category') or ''}", (1, 1))
        sw[r["series"]] = N / max(n, 1)
    # request counts per full-mode series, from the cache log
    req = Counter()
    for line in open(os.path.join(A.CACHE_DIR, "_requests.log"), encoding="utf-8"):
        parts = line.rstrip("\n").split("\t", 4)
        if parts[1] != "200":
            continue
        lab = parts[4]
        if "series_ticker=" in lab and "candlesticks" not in lab:
            req[lab.split("series_ticker=")[1].split("&")[0]] += 1
    tot_req = sum(sw[s] * req[s] for s in sw)
    active = 0.0
    core_mk = Counter()
    for r in pulled:
        if r["series"] not in sw:
            continue
        s = series.get(r["series"], {})
        core = (s.get("category") or "") in A.CORE
        in_rng = False
        for m in r["markets"]:
            o, c = iso_ts(m.get("open_time")), iso_ts(m.get("close_time"))
            if o is None or c is None or not A.split_set(o, c):
                continue
            in_rng = True
            if not core:
                continue
            core_mk["in_range"] += sw[r["series"]]
            if m.get("_sealed"):
                core_mk["sealed"] += sw[r["series"]]
                continue
            core_mk["settled"] += sw[r["series"]]
            if float(m.get("volume_fp") or 0) > 0:
                core_mk["settled_traded"] += sw[r["series"]]
            if float(m.get("volume_fp") or 0) >= A.LIQUID_CONTRACTS:
                core_mk["settled_liquid"] += sw[r["series"]]
            core_mk["days_open"] += sw[r["series"]] * (c - o) / 86400
        active += sw[r["series"]] * in_rng
    lowfreq_ns = sum(v[0] for k, v in w.items() if k.startswith("nonsports|low|"))
    high_ns = sum(v[0] for k, v in w.items() if k.startswith("nonsports|high|"))
    cand = json.load(open(os.path.join(A.OUTDIR, "k4_candles_summary.json")))
    out = {
        "nonsports_series": {"low_freq": lowfreq_ns, "high_freq": high_ns},
        "metadata_requests_low_freq_est": round(tot_req),
        "metadata_requests_per_low_freq_series": round(tot_req / max(lowfreq_ns, 1), 2),
        "low_freq_series_with_a_market_in_range_est": round(active),
        "core_markets_in_range_est": {k: round(v) for k, v in core_mk.items() if k != "days_open"},
        "core_settled_mean_days_open": round(core_mk["days_open"] / max(core_mk["settled"], 1), 1),
        "candles_daily_bytes_mean": cand["cost"]["daily_bytes"],
        "candles_hourly_bytes_mean": cand["cost"]["hourly_bytes"],
        "candles_hourly_req_mean": cand["cost"]["hourly_req"],
        "rps": RPS,
    }
    n_daily = core_mk["settled_traded"]
    out["plan"] = {
        "metadata_requests": round(tot_req + high_ns * 8 + 1),
        "metadata_hours": round((tot_req + high_ns * 8) / RPS / 3600, 2),
        "daily_candle_requests(core settled traded)": round(n_daily),
        "daily_candle_hours": round(n_daily / RPS / 3600, 2),
        "daily_candle_GB_raw": round(n_daily * cand["cost"]["daily_bytes"] / 1e9, 2),
        "hourly_candle_requests(core settled liquid)": round(core_mk["settled_liquid"] * cand["cost"]["hourly_req"]),
        "hourly_candle_hours": round(core_mk["settled_liquid"] * cand["cost"]["hourly_req"] / RPS / 3600, 2),
        "hourly_candle_GB_raw": round(core_mk["settled_liquid"] * cand["cost"]["hourly_bytes"] / 1e9, 2),
        "metadata_GB_raw": round(tot_req * 85.7e6 / 3052 / 1e9, 2),  # mean bytes per metadata request in the sample
    }
    with open(os.path.join(A.OUTDIR, "k5_estimate.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
