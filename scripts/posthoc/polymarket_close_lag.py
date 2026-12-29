"""Read-only check for G3 (handoff of 7 Dec 2026, G3 item 1): how long after its endDate is a Polymarket event
marked closed?

    python scripts/posthoc/polymarket_close_lag.py 2026-11-04 2026-10-04 2026-09-04 > out.json

For each date T it runs the frozen pull's closed-events query (``closed=true``, endDate in [T - 27 d, T), highest
volume first, 700 events) as the API answers it TODAY, and counts the events whose ``closedTime`` is at or after T:
those would not have been marked closed at a pull made at T. It also counts events in the window that are still open.

Analogue windows BEFORE 2026-12-01 only (D-49, D-62: December Polymarket data is read only by the frozen pull); a
later T is refused. It keeps only id, endDate, closed, closedTime and volume of each event: no price, no outcome.
Writes nothing but its JSON on stdout. Needs ``curl``. Results: docs/build/G3_CLOSE_LAG_CHECK_2026-12-07.md.
This is the script as run on 7 Dec, plus the refusal of T after November, which was added afterwards.
"""
import gzip, json, sys, time, urllib.request, urllib.parse
from datetime import datetime, timedelta, timezone

URL = "https://gamma-api.polymarket.com/events"
def ts(s):
    if not s: return None
    s = s.replace(" ", "T").replace("+00", "+00:00") if "+00" in s and "+00:00" not in s else s.replace(" ", "T")
    s = s.replace("Z", "+00:00")
    try: return datetime.fromisoformat(s)
    except ValueError: return None

def fetch(closed, lo, hi, limit):
    import subprocess
    out, off = [], 0
    while len(out) < limit:
        q = urllib.parse.urlencode({"limit": 50, "order": "volume", "ascending": "false", "closed": closed,
                                    "end_date_min": lo, "end_date_max": hi, "offset": off})
        for attempt in range(4):
            p = subprocess.run(["curl", "-s", "--compressed", "-m", "120", "-A", "python-client", f"{URL}?{q}"],
                               capture_output=True)
            try:
                items = json.loads(p.stdout); assert isinstance(items, list); break
            except Exception as ex:
                print("retry", off, repr(ex)[:80], p.stdout[:120], file=sys.stderr, flush=True); time.sleep(5)
        else:
            raise SystemExit("failed")
        if not items: break
        for e in items:
            out.append({"id": e.get("id"), "end": ts(e.get("endDate")), "closed": e.get("closed"),
                        "ct": ts(e.get("closedTime")), "vol": e.get("volume") or 0})
        print("page", closed, lo[:10], off, len(items), file=sys.stderr, flush=True)
        off += len(items); time.sleep(0.5)
    return out[:limit]

res = {}
for T in sys.argv[1:]:
    Td = datetime.fromisoformat(T).replace(tzinfo=timezone.utc)
    if Td > datetime(2026, 12, 1, tzinfo=timezone.utc):
        raise SystemExit(f"{T}: windows must end by 2026-12-01 (D-49, D-62)")
    lo, hi = (Td - timedelta(days=27)).strftime("%Y-%m-%dT00:00:00Z"), Td.strftime("%Y-%m-%dT00:00:00Z")
    ev = fetch("true", lo, hi, 700)
    op = fetch("false", lo, hi, 300)
    r = {"window": [lo, hi], "closed_now": len(ev), "still_open_now": len(op),
         "still_open_vol_ge_20k": sum(1 for e in op if e["vol"] >= 20000), "no_closedTime": sum(1 for e in ev if not e["ct"])}
    have = [e for e in ev if e["ct"] and e["end"]]
    lag = sorted((e["ct"] - e["end"]).total_seconds() / 86400 for e in have)
    q = lambda p: round(lag[min(len(lag) - 1, int(p * len(lag)))], 2)
    r["lag_days_ct_minus_end"] = {"n": len(lag), "min": round(lag[0], 2), "p10": q(.1), "p50": q(.5), "p90": q(.9), "p95": q(.95), "p99": q(.99), "max": round(lag[-1], 2)}
    late = [e for e in have if e["ct"] >= Td]
    r["closed_after_T"] = len(late)
    r["closed_after_T_vol_ge_20k"] = sum(1 for e in late if e["vol"] >= 20000)
    r["late_days_after_T"] = sorted(round((e["ct"] - Td).total_seconds() / 86400, 1) for e in late)[:40]
    r["late_end_days_before_T"] = sorted(round((Td - e["end"]).total_seconds() / 86400, 1) for e in late)[:40]
    for d in (1, 3, 7):
        last = [e for e in have if (Td - e["end"]).total_seconds() <= d * 86400]
        r[f"end_in_last_{d}d"] = {"n": len(last), "closed_after_T": sum(1 for e in last if e["ct"] >= Td)}
    r["min_vol_in_top700"] = round(min(e["vol"] for e in ev)) if ev else None
    res[T] = r
    print(json.dumps({T: r}, indent=1), flush=True)
