"""F1 step 5: check 20 stored values (seed 202) against their sources, one date at a time.

    python -I scripts/feeds/check_values.py            # network; writes eval/feeds/value_handcheck_seed202.csv

The sample is stratified by adapter (so that the many BIS rows do not fill it). Each source is asked again for the
single date (and, for ALFRED, the single vintage); the parsing here does not use ``implied.feeds``. Every request is
bounded to dates before the sealed window, except that Yahoo attaches a current quote to every answer: that part of
the response is neither read nor printed.
"""

import csv
import io
import json
import random
import sqlite3
import sys
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
PLAN = [("yahoo", 2), ("binance", 2), ("fred", 3), ("treasury", 2), ("nyfed", 2), ("ecb", 1), ("bis", 2),
        ("alfred", 4), ("alfred derived", 2)]
UA = "feeds-research/0.1"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def table(data):
    return list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))


def fetch(p):
    s, d = p["series_id"], date.fromisoformat(p["obs_date"])
    assert d < date(2026, 11, 28)
    a = p["source"]
    nxt = d + timedelta(days=1)
    if a == "yahoo":
        code = s.split(":")[1]
        t = lambda x: int(datetime(x.year, x.month, x.day, tzinfo=timezone.utc).timestamp())
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}?period1={t(d)}&period2={t(nxt + timedelta(days=1))}&interval=1d"
        res = json.loads(get(url))["chart"]["result"][0]  # meta is never printed
        for stamp, close in zip(res["timestamp"], res["indicators"]["quote"][0]["close"]):
            if datetime.fromtimestamp(stamp, ZoneInfo("America/New_York")).date() == d:
                return {"close": close}
    if a == "binance":
        sym = s.split(":")[1]
        url = f"https://data.binance.vision/data/spot/daily/klines/{sym}/1d/{sym}-1d-{d}.zip"
        z = zipfile.ZipFile(io.BytesIO(get(url)))
        line = z.read(z.namelist()[0]).decode().strip().splitlines()[-1].split(",")
        unit = 1_000_000 if len(line[0]) > 13 else 1000
        return {"open_time": str(datetime.fromtimestamp(int(line[0]) // unit, timezone.utc)), "close": line[4]}
    if a == "fred":
        code = s.split(":")[1]
        return table(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd={d}&coed={d}"))
    if a == "treasury":
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
               f"{d.year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={d.year}&page&_format=csv")
        if d.year == 2026:  # by month, so that no response reaches December
            assert d.month <= 11
            url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                   f"all/{d:%Y%m}?field_tdr_date_value_month={d:%Y%m}&type=daily_treasury_yield_curve&page&_format=csv")
        t = table(get(url))
        col = t[0].index({"ust:10y": "10 Yr", "ust:30y": "30 Yr"}[s])
        return {t[0][col]: [r[col] for r in t[1:] if r[0] == d.strftime("%m/%d/%Y")]}
    if a == "nyfed":
        kind = {"nyfed:SOFR": "secured/sofr", "nyfed:EFFR": "unsecured/effr"}[s]
        url = f"https://markets.newyorkfed.org/api/rates/{kind}/search.json?startDate={d}&endDate={min(d + timedelta(days=7), date(2026, 11, 30))}"
        return [(r["effectiveDate"], r["percentRate"]) for r in json.loads(get(url))["refRates"]][::-1][:3]
    if a == "ecb":
        out = {}
        for cur in ("USD", "BRL"):
            t = table(get(f"https://data-api.ecb.europa.eu/service/data/EXR/D.{cur}.EUR.SP00.A?startPeriod={d}&endPeriod={d}&format=csvdata"))
            out[cur] = t[1][t[0].index("OBS_VALUE")]
        out["BRL/USD"] = float(out["BRL"]) / float(out["USD"])
        return out
    if a == "bis":
        area = s.split(":")[2]
        t = table(get(f"https://stats.bis.org/api/v1/data/WS_CBPOL/D.{area}/all?startPeriod={d}&endPeriod={d}&format=csv"))
        return [{k: r[t[0].index(k)] for k in ("REF_AREA", "TIME_PERIOD", "OBS_VALUE")} for r in t[1:]]
    if a == "alfred":
        parts = s.split(":")
        code, kind = parts[1], parts[2] if len(parts) > 2 else None
        back = {None: 0, "yoy12": 12, "mom": 1}[kind]
        first = date(d.year + (d.month - 1 - back) // 12, (d.month - 1 - back) % 12 + 1, 1) if kind else d
        v = p["vintage"]
        t = table(get(f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={code}&cosd={first}&coed={d}&vintage_date={v}"))
        out = {"header": t[0], "first": t[1], "last": t[-1]}
        if kind:
            out[kind] = 100 * (float(t[-1][1]) / float(t[1][1]) - 1)
        return out


def sample(db):
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM feed_values ORDER BY series_id, obs_date, available_at_utc")]
    con.close()
    rng, out = random.Random(202), []
    for group, n in PLAN:
        adapter = group.split()[0]
        sel = [r for r in rows if r["source"] == adapter]
        if adapter == "alfred":
            sel = [r for r in sel if (r["series_id"].count(":") == 2) == group.endswith("derived")]
        out += rng.sample(sel, n)
    return out


def source_value(p, found):
    """The one number in a source's answer that corresponds to the stored value."""
    a = p["source"]
    if a == "yahoo":
        return found["close"]
    if a == "binance":
        assert found["open_time"].startswith(p["obs_date"])
        return float(found["close"])
    if a == "fred":
        return float(found[1][1])
    if a == "treasury":
        return float(next(iter(found.values()))[0])
    if a == "nyfed":
        return float(dict(found)[p["obs_date"]])
    if a == "ecb":
        return found["BRL/USD"]
    if a == "bis":
        return float(found[0]["OBS_VALUE"])
    kind = p["series_id"].split(":")[2:]
    return found[kind[0]] if kind else float(found["last"][1])


def main():
    db = sys.argv[1] if len(sys.argv) > 1 else str(Path("E:/priced-in-pc/feeds.db"))
    results = []
    for i, p in enumerate(sample(db), 1):
        try:
            value = source_value(p, fetch(p))
            ok = abs(value - p["value"]) <= 1e-9 * max(1.0, abs(value))
        except Exception as e:  # a failed request is reported, not counted as a match
            value, ok = f"FETCH FAILED {type(e).__name__}", False
        print(f"{i:2d} {p['series_id']} {p['obs_date']} stored {p['value']!r} vintage {p['vintage']}")
        print(f"   source value {value!r}  {'match' if ok else 'MISMATCH'}", flush=True)
        results.append({"n": i, **{k: p[k] for k in ("series_id", "obs_date", "vintage", "available_at_utc")},
                        "stored": p["value"], "source": value, "match": int(ok)})
    out = ROOT / "eval/feeds/value_handcheck_seed202.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['match'] for r in results)} / {len(results)} match")


if __name__ == "__main__":
    main()
