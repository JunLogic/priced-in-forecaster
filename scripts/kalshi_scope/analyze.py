"""K2-K4 counts from the sampled metadata pull (no network). Run with the project venv python.

Inputs (outside the repo): CACHE_DIR/_parsed/{plan.json, pulled.jsonl, pm_events.json}, cached /series.
Outputs (inside the repo, small): eval/kalshi_scope/*.csv and summary.json.
Sealed markets (open or settling after 2026-11-30) carry only ids/titles/dates; they are counted
by dates only and never contribute prices, volumes or results.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from implied.forecaster.ladder import ladder_dimension, parse_key  # noqa: E402
from kclient import CACHE_DIR, Client, iso_ts  # noqa: E402
from pull_meta import HIGH, group_of  # noqa: E402

SEED = 49
PARSED = os.path.join(CACHE_DIR, "_parsed")
OUTDIR = os.path.join(REPO, "eval", "kalshi_scope")
DAY = 86400
SPLITS = [("train", "2025-07-01", "2026-08-31"), ("val", "2026-09-08", "2026-09-30"),
          ("dev", "2026-10-08", "2026-10-31")]
SPLITS = [(n, iso_ts(a + "T00:00:00Z"), iso_ts(b + "T00:00:00Z") + DAY) for n, a, b in SPLITS]
RANGE = (SPLITS[0][1], SPLITS[-1][2])
SEAL = iso_ts("2026-12-01T00:00:00Z")
FINAL = {"settled", "finalized", "determined"}
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
STOP = set("the a an of in on at to for by will be is are what who which how many much than more less with "
           "and or from before after end this that does do 2025 2026 2027 2028 above below between over under "
           "yes no market price".split())
TWIN_SIM, NEAR_LO = 0.50, 0.30
# D-48 names politics, geopolitics, economics, policy, tech, science, weather/climate.
CORE = {"Politics", "Elections", "World", "Economics", "Financials", "Companies", "Commodities", "Business",
        "Science and Technology", "Climate and Weather", "Health", "Transportation"}
LIQUID_CONTRACTS = 5000  # pm.db ingest floor is $5k volume per market; Kalshi volume is in contracts (<= $1 each)
TWIN_CLOSE_DAYS = 45


def split_set(a, b):
    """Splits whose window overlaps [a, b] by at least one day."""
    if a is None or b is None:
        return []
    return [n for n, s, e in SPLITS if min(b, e) - max(a, s) >= DAY]


def primary_split(close):
    if close is None:
        return "unknown"
    if close >= SEAL:
        return "sealed(Dec+)"
    for n, s, e in SPLITS:
        if s <= close < e:
            return n
    if close < RANGE[0]:
        return "pre-train"
    if close >= RANGE[1]:
        return "nov(post-dev)"
    return "gap"


def ticker_date(ev_ticker):
    """Parse the date code in an event ticker (e.g. KXHIGHNY-26DEC03, KXCPIYOY-26AUG)."""
    for part in ev_ticker.split("-")[1:]:
        m = re.match(r"^(\d{2})([A-Z]{3})(\d{2})?", part)
        if m and m.group(2) in MON:
            y, mo, d = 2000 + int(m.group(1)), MON[m.group(2)], int(m.group(3) or 28)
            try:
                return int(datetime(y, mo, min(d, 28) if not m.group(3) else d, tzinfo=timezone.utc).timestamp())
            except ValueError:
                return None
    return None


def toks(s):
    s = re.sub(r"[^a-z0-9%$. ]", " ", (s or "").lower())
    return [t.strip(".") for t in s.split() if t.strip(".") and t.strip(".") not in STOP and len(t.strip(".")) > 1]


def week_key(ts):
    d = datetime.fromtimestamp(ts, timezone.utc).isocalendar()
    return f"{d[0]}-W{d[1]:02d}"


def month_key(ts):
    d = datetime.fromtimestamp(ts, timezone.utc)
    return f"{d.year}-{d.month:02d}"


def load():
    plan = json.load(open(os.path.join(PARSED, "plan.json")))
    pulled = []
    for l in open(os.path.join(PARSED, "pulled.jsonl"), encoding="utf-8"):
        try:
            pulled.append(json.loads(l))
        except json.JSONDecodeError:
            print("skipping a partial line (pull still running?)")
    series = {s["ticker"]: s for s in Client().get("series")["series"]}
    pm = json.load(open(os.path.join(PARSED, "pm_events.json"), encoding="utf-8"))
    return plan, pulled, series, pm


def build_events(pulled, series):
    events = []
    for r in pulled:
        s = series.get(r["series"], {})
        grp = group_of(s)
        freq = s.get("frequency") or ""
        bym = defaultdict(list)
        for m in r.get("markets") or []:
            bym[m.get("event_ticker")].append(m)
        for e in r.get("events") or []:
            ms = bym.get(e["event_ticker"], [])
            opens = [iso_ts(m.get("open_time")) for m in ms if m.get("open_time")]
            closes = [iso_ts(m.get("close_time")) for m in ms if m.get("close_time")]
            strike = iso_ts(e.get("strike_date")) or ticker_date(e["event_ticker"])
            if opens and closes:
                a, b = min(opens), max(closes)
            elif strike:
                a, b = strike - DAY, strike  # events-only modes: a one-day point at the strike/ticker date
            else:
                a = b = None
            vols = [float(m.get("volume_fp") or m.get("volume") or 0) for m in ms if not m.get("_sealed")]
            events.append({
                "scope": ("core" if (s.get("category") or "") in CORE else "soft") if grp == "nonsports" else grp,
                "maxvol": max(vols) if vols else None,
                "event": e["event_ticker"], "series": r["series"], "mode": r["mode"], "group": grp,
                "category": s.get("category") or "", "freq": freq, "title": e.get("title") or "",
                "sub_title": e.get("sub_title") or "", "me": bool(e.get("mutually_exclusive")),
                "open": a, "close": b, "markets": ms, "n_markets": len(ms), "truncated": r.get("truncated", False),
            })
    return events


def structure(ev):
    ms = [m for m in ev["markets"]]
    if len(ms) < 2:
        return "isolated" if ms else "unknown"
    keys = []
    for m in ms:
        t = m.get("title") or ""
        sub = m.get("yes_sub_title") or ""
        keys.append(parse_key(f"{t} {sub}".strip(), iso_ts(m.get("close_time")), iso_ts(m.get("open_time"))))
    tmpl = Counter(k.template for k in keys).most_common(1)[0][0]
    same = [k for k in keys if k.template == tmpl]
    if len(same) >= 2 and ladder_dimension(same):
        return "ladder"
    strikes = {m.get("strike_type") for m in ms}
    if strikes & {"greater", "less", "between", "greater_or_equal", "less_or_equal"} and len(ms) >= 3:
        return "ladder"  # Kalshi structured strikes (threshold/bucket ladders) the title parser misses
    return "partition" if ev["me"] else "siblings"


def tfidf(docs):
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    vecs = []
    for d in docs:
        tf = Counter(d)
        v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return vecs


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rng = random.Random(SEED)
    plan, pulled, series, pm = load()
    weights = plan["weights"]
    events = build_events(pulled, series)
    in_range = [e for e in events if split_set(e["open"], e["close"])]

    # ---- series-level census (all 17k series, no sampling) ----
    cen = Counter((group_of(s), s.get("category") or "", "high" if s.get("frequency") in HIGH else "low")
                  for s in series.values())
    with open(os.path.join(OUTDIR, "series_census.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "category", "freq_class", "series"])
        for k, v in sorted(cen.items()):
            w.writerow([*k, v])

    # sampling weight per series: N_stratum / n_sampled_in_stratum
    sw = {}
    for r in pulled:
        s = series.get(r["series"], {})
        g = group_of(s)
        fc = "high" if s.get("frequency") in HIGH else "low"
        key = f"{g}|{fc}|{s.get('category') or ''}" if g == "nonsports" else f"{g}|{fc}|*"
        if g == "nonsports" and fc == "high":
            tot = sum(v[0] for k, v in weights.items() if k.startswith("nonsports|high|"))
            got = sum(v[1] for k, v in weights.items() if k.startswith("nonsports|high|"))
            sw[r["series"]] = tot / max(got, 1)
        else:
            N, n = weights.get(key, (1, 1))
            sw[r["series"]] = N / max(n, 1)

    # ---- recurring flag: frequency high, or >= 20 events in the date range ----
    n_in_range = Counter(e["series"] for e in in_range)
    recurring = {r["series"] for r in pulled
                 if (series.get(r["series"], {}).get("frequency") in HIGH) or n_in_range[r["series"]] >= 20}

    # ---- K2 per split x category ----
    rows = []
    for sp, s0, s1 in SPLITS:
        agg = defaultdict(lambda: Counter())
        sers = defaultdict(set)
        capw = defaultdict(set)
        capm = defaultdict(set)
        for e in in_range:
            if sp not in split_set(e["open"], e["close"]):
                continue
            key = (e["group"], e["category"])
            wgt = sw[e["series"]]
            a = agg[key]
            a["events_s"] += 1
            a["events_w"] += wgt
            sers[key].add(e["series"])
            rec = e["series"] in recurring
            a["recurring_events_s"] += rec
            a["recurring_events_w"] += wgt * rec
            anchor = min(max(e["close"], s0), s1 - 1)
            if rec:
                capw[key].add(("R", e["series"], week_key(anchor)))
                capm[key].add(("R", e["series"], month_key(anchor)))
            else:
                capw[key].add(("E", e["series"], e["event"]))
                capm[key].add(("E", e["series"], e["event"]))
            if e["n_markets"] >= 2:
                a["multi_s"] += 1
                a["multi_me_s"] += e["me"]
                a["multi_w"] += wgt
                a["multi_me_w"] += wgt * e["me"]
            for m in e["markets"]:
                if sp not in split_set(iso_ts(m.get("open_time")), iso_ts(m.get("close_time"))):
                    continue
                a["markets_s"] += 1
                a["markets_w"] += wgt
                if m.get("_sealed"):
                    a["mk_sealed_s"] += 1
                    a["mk_sealed_w"] += wgt
                else:
                    a["mk_settled_s"] += 1
                    a["mk_settled_w"] += wgt
                    vol = float(m.get("volume_fp") or m.get("volume") or 0)
                    a["mk_vol_s"] += vol > 0
                    a["mk_vol_w"] += wgt * (vol > 0)
        for key in sorted(agg):
            a = agg[key]
            wser = sum(sw[s] for s in sers[key])
            capw_w = sum(sw[x[1]] for x in capw[key])
            capm_w = sum(sw[x[1]] for x in capm[key])
            rows.append({"split": sp, "group": key[0], "category": key[1],
                         "series_sampled": len(sers[key]), "series_est": round(wser),
                         "events_sampled": a["events_s"], "events_est": round(a["events_w"]),
                         "recurring_events_est": round(a["recurring_events_w"]),
                         "multi_mkt_events_est": round(a["multi_w"]), "multi_me_events_est": round(a["multi_me_w"]),
                         "markets_est": round(a["markets_w"]), "markets_settled_le_nov30_est": round(a["mk_settled_w"]),
                         "markets_open_or_sealed_est": round(a["mk_sealed_w"]),
                         "markets_with_volume_est": round(a["mk_vol_w"]),
                         "indep_cap_week_sampled": len(capw[key]), "indep_cap_week_est": round(capw_w),
                         "indep_cap_month_sampled": len(capm[key]), "indep_cap_month_est": round(capm_w)})
    with open(os.path.join(OUTDIR, "k2_by_split_category.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- bootstrap CI (series-clustered, within strata) on non-sports independent-situation totals ----
    def indep_total(sel_series_w, sp, cap):
        tot = 0.0
        seen = set()
        for e in in_range:
            if e["group"] != "nonsports" or e["series"] not in sel_series_w or sp not in split_set(e["open"], e["close"]):
                continue
            s0, s1 = next((a, b) for n, a, b in SPLITS if n == sp)
            anchor = min(max(e["close"], s0), s1 - 1)
            if e["series"] in recurring:
                k = (e["series"], (week_key if cap == "week" else month_key)(anchor))
            else:
                k = (e["event"],)
            if k in seen:
                continue
            seen.add(k)
            tot += sel_series_w[e["series"]]
        return tot

    ns_series = [r["series"] for r in pulled if group_of(series.get(r["series"], {})) == "nonsports"]
    strata = defaultdict(list)
    for s in ns_series:
        se = series.get(s, {})
        strata[("high" if se.get("frequency") in HIGH else "low", se.get("category") if se.get("frequency") not in HIGH else "*")].append(s)
    boot = {}
    for sp, _, _ in SPLITS:
        for cap in ("week", "month"):
            point = indep_total({s: sw[s] for s in ns_series}, sp, cap)
            reps = []
            for b in range(300):
                sel = {}
                for k, lst in strata.items():
                    for s in (rng.choice(lst) for _ in lst):
                        sel[s] = sel.get(s, 0.0) + sw[s]
                reps.append(indep_total(sel, sp, cap))
            reps.sort()
            boot[f"{sp}|{cap}"] = [round(point), round(reps[7]), round(reps[292])]

    # ---- K3 twins vs pm.db (non-sports, both sides) ----
    pm_ns = [p for p in pm if not p["sports"] and p.get("open") is not None]
    k_ns = [e for e in in_range if e["group"] == "nonsports"]
    k_docs = [toks(f"{e['title']} {e['sub_title']}") for e in k_ns]
    p_docs = [toks(p.get("event_title") or " ".join(p["titles"][:2])) for p in pm_ns]
    vecs = tfidf(k_docs + p_docs)
    kv, pv = vecs[:len(k_ns)], vecs[len(k_ns):]
    pairs = []
    for i, e in enumerate(k_ns):
        best, bj = 0.0, None
        for j, p in enumerate(pm_ns):
            pa, pb = p["open"], p["close"] or p.get("p_last")
            if pa is None or pb is None:
                continue
            if min(e["close"], pb) - max(e["open"], pa) < DAY:
                continue
            if abs(e["close"] - pb) > TWIN_CLOSE_DAYS * DAY:
                continue
            s = cos(kv[i], pv[j])
            if s > best:
                best, bj = s, j
        pairs.append((i, bj, best))
    twins = [(i, j, s) for i, j, s in pairs if s >= TWIN_SIM]
    near = [(i, j, s) for i, j, s in pairs if NEAR_LO <= s < TWIN_SIM]
    rs = random.Random(SEED)
    chk = rs.sample(twins, min(30, len(twins))) + rs.sample(near, min(30, len(near)))
    with open(os.path.join(OUTDIR, "k3_handcheck_sample.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "sim", "kalshi_event", "kalshi_title", "kalshi_close", "pm_slug", "pm_title", "pm_close",
                    "verdict"])
        for n, (i, j, s) in enumerate(chk):
            e, p = k_ns[i], pm_ns[j]
            w.writerow(["match" if s >= TWIN_SIM else "near", f"{s:.3f}", e["event"], f"{e['title']} | {e['sub_title']}",
                        datetime.fromtimestamp(e["close"], timezone.utc).date(), p["slug"],
                        p.get("event_title") or p["titles"][0],
                        datetime.fromtimestamp(p["close"] or p["p_last"], timezone.utc).date(), ""])
    twin_idx = {i for i, _, _ in twins}
    diff_set = diff_primary = 0
    for i, j, s in twins:
        e, p = k_ns[i], pm_ns[j]
        ks = set(split_set(e["open"], e["close"]))
        ps = set(split_set(p["open"], p["close"] or p["p_last"]))
        diff_set += ks != ps
        diff_primary += primary_split(e["close"]) != primary_split(p["close"] or p["p_last"])
    twin_w = sum(sw[k_ns[i]["series"]] for i in twin_idx)
    ns_w = sum(sw[e["series"]] for e in k_ns)
    k3 = {"pm_nonsports_events": len(pm_ns), "kalshi_ns_events_in_range_sampled": len(k_ns),
          "kalshi_ns_events_in_range_est": round(ns_w), "twins_sampled": len(twins),
          "twins_est": round(twin_w), "near_misses_sampled": len(near),
          "pm_events_with_a_kalshi_twin_sampled": len({j for _, j, _ in twins}),
          "twins_diff_split_set": diff_set, "twins_diff_primary_split": diff_primary,
          "net_new_events_est": round(ns_w - twin_w), "method": f"token TF-IDF cosine on event title+subtitle vs "
          f"pm event_title, best pm event with >=1 day activity overlap and close dates within {TWIN_CLOSE_DAYS} d; "
          f"twin if cos >= {TWIN_SIM}; near-miss {NEAR_LO}-{TWIN_SIM}"}
    # net new independent situations under caps (twins removed)
    for sp, s0, s1 in SPLITS:
        for cap in ("week", "month"):
            seen, tot, tot_s = set(), 0.0, 0
            for i, e in enumerate(k_ns):
                if i in twin_idx or sp not in split_set(e["open"], e["close"]):
                    continue
                anchor = min(max(e["close"], s0), s1 - 1)
                k = (e["series"], (week_key if cap == "week" else month_key)(anchor)) if e["series"] in recurring \
                    else (e["event"],)
                if k in seen:
                    continue
                seen.add(k)
                tot += sw[e["series"]]
                tot_s += 1
            k3[f"net_new_indep_{sp}_cap_{cap}_est"] = round(tot)
            k3[f"net_new_indep_{sp}_cap_{cap}_sampled"] = tot_s

    # ---- K4 ----
    t0, t1 = SPLITS[0][1], SPLITS[0][2]
    listing = Counter()
    resolved = Counter()
    struct = Counter()
    struct_nonrec = Counter()
    struct_core = Counter()
    for e in k_ns:
        if e["mode"] == "full":
            st = structure(e)
            struct[st] += sw[e["series"]]
            if e["scope"] == "core" and e["series"] not in recurring:
                struct_core[st] += sw[e["series"]]
            if e["series"] not in recurring:
                struct_nonrec[st] += sw[e["series"]]
        ms = sorted((m for m in e["markets"] if m.get("open_time")), key=lambda m: iso_ts(m["open_time"]))
        if ms:
            first = iso_ts(ms[0]["open_time"])
            for m in ms:
                o = iso_ts(m["open_time"])
                if o >= first + DAY and t0 <= o < t1:
                    listing["all"] += sw[e["series"]]
                    listing["all_s"] += 1
                    if e["scope"] == "core":
                        listing["core"] += sw[e["series"]]
                        listing["core_s"] += 1
                        if e["series"] not in recurring:
                            listing["core_nonrec"] += sw[e["series"]]
                            listing["core_nonrec_s"] += 1
                    if e["series"] not in recurring:
                        listing["nonrec"] += sw[e["series"]]
                        listing["nonrec_s"] += 1
        for m in e["markets"]:
            if m.get("_sealed") or str(m.get("result") or "").lower() not in ("yes", "no"):
                continue
            st_ts = iso_ts(m.get("settlement_ts")) or iso_ts(m.get("close_time"))
            if st_ts and t0 <= st_ts < t1:
                resolved["all"] += sw[e["series"]]
                resolved["all_s"] += 1
                if e["scope"] == "core":
                    resolved["core"] += sw[e["series"]]
                    resolved["core_s"] += 1
                    if float(m.get("volume_fp") or 0) >= LIQUID_CONTRACTS:
                        resolved["core_liquid_market"] += sw[e["series"]]
                        resolved["core_liquid_market_s"] += 1
                if e["series"] not in recurring:
                    resolved["nonrec"] += sw[e["series"]]
                    resolved["nonrec_s"] += 1
    k4 = {"listing_day_train": {k: round(v) for k, v in listing.items()},
          "resolved_train": {k: round(v) for k, v in resolved.items()},
          "structure_share_all": {k: round(v / max(sum(struct.values()), 1), 3) for k, v in struct.items()},
          "structure_share_nonrecurring": {k: round(v / max(sum(struct_nonrec.values()), 1), 3)
                                           for k, v in struct_nonrec.items()},
          "structure_share_core_nonrecurring": {k: round(v / max(sum(struct_core.values()), 1), 3)
                                                for k, v in struct_core.items()},
          "structure_counts_est_all": {k: round(v) for k, v in struct.items()}}

    # ---- sports / crypto lines (events-only samples) ----
    side = {}
    for g in ("sports", "crypto"):
        for sp, _, _ in SPLITS:
            evs = [e for e in in_range if e["group"] == g and sp in split_set(e["open"], e["close"])]
            side[f"{g}|{sp}"] = {"events_sampled": len(evs), "events_est": round(sum(sw[e["series"]] for e in evs))}

    # ---- headline: independent situations by scope, liquidity, twins removed, Kalshi-internal clustering ----
    # union-find over non-recurring sampled non-sports events: same situation if cos >= TWIN_SIM and close
    # dates within TWIN_CLOSE_DAYS (e.g. "FL primary 2nd place" and "FL primary 3rd place")
    parent = list(range(len(k_ns)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    nonrec_idx = [i for i, e in enumerate(k_ns) if e["series"] not in recurring]
    for a_i, i in enumerate(nonrec_idx):
        for j in nonrec_idx[a_i + 1:]:
            if abs(k_ns[i]["close"] - k_ns[j]["close"]) > TWIN_CLOSE_DAYS * DAY:
                continue
            if cos(kv[i], kv[j]) >= TWIN_SIM:
                parent[find(i)] = find(j)

    def indep(sp, cap, pred, drop_twins=False, cluster=False, wts=None):
        wts = sw if wts is None else wts
        s0, s1 = next((a, b) for n, a, b in SPLITS if n == sp)
        seen, tot, n_s = set(), 0.0, 0
        for i, e in enumerate(k_ns):
            if not pred(e) or sp not in split_set(e["open"], e["close"]):
                continue
            if drop_twins and i in twin_idx:
                continue
            anchor = min(max(e["close"], s0), s1 - 1)
            if e["series"] in recurring:
                k = ("R", e["series"], (week_key if cap == "week" else month_key)(anchor))
            elif cluster:
                k = ("C", find(i))
            else:
                k = ("E", e["event"])
            if e["series"] not in wts:
                continue
            if k in seen:
                continue
            seen.add(k)
            tot += wts[e["series"]]
            n_s += 1
        return round(tot), n_s
    preds = {
        "nonsports_all": lambda e: True,
        "core": lambda e: e["scope"] == "core",
        "soft": lambda e: e["scope"] == "soft",
        "core_liquid": lambda e: e["scope"] == "core" and (e["maxvol"] or 0) >= LIQUID_CONTRACTS,
        "core_liquid_nonrecurring": lambda e: e["scope"] == "core" and (e["maxvol"] or 0) >= LIQUID_CONTRACTS
        and e["series"] not in recurring,
        "core_volume_unknown": lambda e: e["scope"] == "core" and e["maxvol"] is None,
    }
    headline = {}
    for name, pr in preds.items():
        for sp, _, _ in SPLITS:
            for cap in ("week", "month"):
                headline[f"{name}|{sp}|{cap}|events_capped"] = indep(sp, cap, pr)
                headline[f"{name}|{sp}|{cap}|net_new"] = indep(sp, cap, pr, drop_twins=True)
                headline[f"{name}|{sp}|{cap}|net_new_clustered"] = indep(sp, cap, pr, drop_twins=True, cluster=True)
    rb = random.Random(SEED + 1)
    head_ci = {}
    for name in ("core", "core_liquid"):
        for sp, _, _ in SPLITS:
            reps = []
            for b in range(300):
                sel = {}
                for k, lst in strata.items():
                    for s_ in (rb.choice(lst) for _ in lst):
                        sel[s_] = sel.get(s_, 0.0) + sw[s_]
                reps.append(indep(sp, "month", preds[name], True, True, sel)[0])
            reps.sort()
            head_ci[f"{name}|{sp}|month|net_new_clustered"] = [headline[f"{name}|{sp}|month|net_new_clustered"][0],
                                                              reps[7], reps[292]]
    with open(os.path.join(OUTDIR, "headline_independent_situations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filter", "split", "cap", "measure", "estimate", "sampled"])
        for k, (est, n_s) in headline.items():
            w.writerow([*k.split("|"), est, n_s])
    # twins by scope
    k3["twins_core_sampled"] = sum(1 for i in twin_idx if k_ns[i]["scope"] == "core")

    # ---- K1 metadata cost from the request log (successful requests only) ----
    by = defaultdict(lambda: [0, 0, 0.0])
    pulled_series = {r["series"] for r in pulled}
    for line in open(os.path.join(CACHE_DIR, "_requests.log"), encoding="utf-8"):
        ts, code, nb, dt, label = line.rstrip("\n").split("\t", 4)
        if code != "200":
            by["_" + code][0] += 1
            continue
        m_ser = re.search(r"series_ticker=([^&]+)", label)
        if m_ser and m_ser.group(1) not in pulled_series:
            continue  # requests from the stopped first run for series outside this sample
        kind = "candlesticks" if "candlesticks" in label else label.split("?")[0].split("/")[0] + (
            "/markets" if label.startswith("historical/markets") else "")
        by[kind][0] += 1
        by[kind][1] += int(nb)
        by[kind][2] += float(dt)
    n_mk = sum(len(r.get("markets") or []) for r in pulled)
    n_ev = sum(len(r.get("events") or []) for r in pulled)
    mk_bytes = by["markets"][1] + by["historical/markets"][1]
    k1 = {"requests_by_kind": {k: {"n": v[0], "MB": round(v[1] / 1e6, 1), "mean_s": round(v[2] / max(v[0], 1), 3)}
                               for k, v in by.items()},
          "markets_pulled": n_mk, "events_pulled": n_ev,
          "bytes_per_market_metadata": round(mk_bytes / max(n_mk, 1)),
          "bytes_per_event_metadata": round(by["events"][1] / max(n_ev, 1))}

    summary = {"seed": SEED, "k1": k1, "headline": {k: v[0] for k, v in headline.items()}, "headline_ci95": head_ci, "n_series_pulled": len(pulled),
               "errors": sum(1 for r in pulled if r.get("error")),
               "truncated_series": sum(1 for r in pulled if r.get("truncated")),
               "recurring_series_sampled": len(recurring),
               "bootstrap_indep_nonsports": boot, "k3": k3, "k4": k4, "sports_crypto": side,
               "splits": [(n, datetime.fromtimestamp(a, timezone.utc).date().isoformat(),
                           datetime.fromtimestamp(b - DAY, timezone.utc).date().isoformat()) for n, a, b in SPLITS]}
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
