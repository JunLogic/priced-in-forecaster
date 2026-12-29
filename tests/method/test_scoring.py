"""Scorers against hand-computed values, the CI rule, the flagged slice, and what must never be scored."""

import json
import math
from datetime import datetime, timezone

import pytest

from implied.live import score as live
from implied.method import scoring
from implied.method.scoring import TargetIndex, build_rows, load_resolutions, loco_mean, score, target_value, trimmed_mean

from m4_helpers import AS_OF, DUE, loose_targets, rec, tgt  # noqa: F401  (loose_targets is an autouse fixture)

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 19, tzinfo=timezone.utc)


def leaks(records, flagged=(), reasons=("odds_pattern",), incomplete=()):
    return {r.record_id: {"flag": r.record_id in flagged, "reasons": list(reasons) if r.record_id in flagged else [],
                          "complete": r.record_id not in incomplete, "why": "no transcript" if r.record_id in incomplete else None}
            for r in records}


def klh(y, p):
    return y * math.log(y / p) + (1 - y) * math.log((1 - y) / (1 - p))


# ---------------------------------------------------------------- each mode by hand

def test_hidden_price_by_hand():
    targets = [tgt("A1", 0.6, "EA"), tgt("A2", 0.8, "EA"), tgt("B1", 0.3, "EB"), tgt("C1", 0.5, "EC"),
               tgt("T1", 0.1, "ET", stratum="thin"), tgt("S1", 0.9, "ES", "stale_anchor", anchor=0.8), tgt("D1", 0.9, "ED", bank="B2")]
    records = [rec("A1", 0.5), rec("B1", 0.4, p0=0.1)]
    out = score(records, TargetIndex(targets), "hidden_price", leaks(records), now=NOW)
    layer = out["arms"]["frontier-sonnet"]["hidden_price"]
    assert layer["target"] == "price_at_as_of" and layer["primary"]["n_records"] == 2 and layer["primary"]["n_events"] == 2
    rows = {r["task_id"]: r for r in layer["rows"]}
    # leave-one-out: A1 never sees A2 (same event), another stratum, mode or bank; B1 sees A1, A2, C1
    assert rows["A1"]["baselines"]["stratum_base_rate"] == pytest.approx((0.3 + 0.5) / 2)
    assert rows["B1"]["baselines"]["stratum_base_rate"] == pytest.approx((0.6 + 0.8 + 0.5) / 3)
    kl = layer["primary"]["losses"]["kl"]
    agent = (klh(0.6, 0.5) + klh(0.3, 0.4)) / 2
    assert kl["agent_mean"] == pytest.approx(agent)
    assert kl["vs"]["uniform"]["baseline_mean"] == pytest.approx((klh(0.6, 0.5) + klh(0.3, 0.5)) / 2)
    assert kl["vs"]["stratum_base_rate"]["diff"] == pytest.approx(agent - (klh(0.6, 0.4) + klh(0.3, 1.9 / 3)) / 2)
    assert kl["vs"]["own_base_rate"]["diff"] == pytest.approx(agent - (klh(0.6, 0.2) + klh(0.3, 0.1)) / 2)
    assert layer["primary"]["losses"]["brier"]["agent_mean"] == pytest.approx((0.01 + 0.01) / 2)


def test_stale_anchor_by_hand():
    records = [rec("A1", 0.55, "stale_anchor"), rec("B1", 0.3, "stale_anchor")]
    ix = TargetIndex([tgt("A1", 0.6, "EA", "stale_anchor", anchor=0.5), tgt("B1", 0.25, "EB", "stale_anchor", anchor=0.25)])
    v = score(records, ix, "stale_anchor", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["stale_anchor"]
    got = v["primary"]["losses"]["kl"]["vs"]["anchor"]
    assert got["baseline_mean"] == pytest.approx(klh(0.6, 0.5) / 2)          # an unmoved price: KL 0
    assert got["diff"] == pytest.approx((klh(0.6, 0.55) + klh(0.25, 0.3)) / 2 - klh(0.6, 0.5) / 2)


def test_forecast_l2_and_l3_by_hand():
    records = [rec(t, q, "forecast") for t, q in (("A1", 0.4), ("B1", 0.7), ("C1", 0.2))]
    ix = TargetIndex([tgt("A1", 0.3, "EA", "forecast", "thin", t7=0.45, outcome=1.0), tgt("B1", 0.6, "EB", "forecast", "thin", t7=0.6, outcome=0.0),
                      tgt("C1", 0.2, "EC", "forecast", "thin", outcome=1.0)])
    layers = score(records, ix, "forecast", now=LATER)["arms"]["frontier-sonnet"]
    l2 = layers["L2"]
    assert l2["primary"]["n_records"] == 2 and [p["task_id"] for p in l2["left_out"]["pending"]] == ["C1"]
    v = l2["primary"]["losses"]["kl"]["vs"]["no_change"]
    assert v["baseline_mean"] == pytest.approx(klh(0.45, 0.3) / 2)
    assert v["diff"] == pytest.approx((klh(0.45, 0.4) + klh(0.6, 0.7)) / 2 - klh(0.45, 0.3) / 2)
    l3 = layers["L3"]["primary"]["losses"]
    assert l3["brier"]["agent_mean"] == pytest.approx((0.36 + 0.49 + 0.64) / 3)
    assert l3["brier"]["vs"]["market"]["baseline_mean"] == pytest.approx((0.49 + 0.36 + 0.64) / 3)
    # base rate of the other events' outcomes: A1 sees (0, 1), B1 sees (1, 1), C1 sees (1, 0)
    assert l3["brier"]["vs"]["stratum_base_rate"]["baseline_mean"] == pytest.approx((0.25 + 1.0 + 0.25) / 3)
    assert l3["logloss"]["agent_mean"] == pytest.approx(-(math.log(0.4) + math.log(0.3) + math.log(0.2)) / 3)


def test_certain_forecasts_are_clipped_and_counted():
    """q = 0 and q = 1 pass L1 (review M1 N1): every log loss stays finite, and the report says how many were clipped."""
    sure = [rec(t, 0.4, p0=0.2).model_copy(update={"q": q}) for t, q in (("A1", 0.0), ("B1", 1.0), ("C1", 0.4))]
    ix = TargetIndex([tgt("A1", 0.6, "EA"), tgt("B1", 0.3, "EB"), tgt("C1", 0.5, "EC")])
    layer = score(sure, ix, "hidden_price", leaks(sure), now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]
    p = layer["primary"]
    assert p["n_clipped"] == {"q": 2, "y": 0, "stratum_base_rate": 0, "uniform": 0, "own_base_rate": 0}
    assert p["losses"]["kl"]["agent_mean"] == pytest.approx((klh(0.6, 0.01) + klh(0.3, 0.99) + klh(0.5, 0.4)) / 3)
    assert [r["clipped"] for r in layer["rows"]] == [["q"], ["q"], []]
    sure = [r.model_copy(update={"mode": "forecast"}) for r in sure]
    ix = TargetIndex([tgt(t, 0.5, e, "forecast", "thin", outcome=o) for t, e, o in (("A1", "EA", 1.0), ("B1", "EB", 0.0), ("C1", "EC", 1.0))])
    l3 = score(sure, ix, "forecast", now=LATER)["arms"]["frontier-sonnet"]["L3"]["primary"]
    assert l3["losses"]["logloss"]["agent_mean"] == pytest.approx(-(2 * math.log(0.01) + math.log(0.4)) / 3)


def test_median_and_top1_share_show_a_dominating_task():
    prices = {"A1": (0.5, 0.5), "B1": (0.31, 0.3), "C1": (0.9, 0.1)}          # C1 alone makes the mean
    records = [rec(t, q, "stale_anchor") for t, (_, q) in prices.items()]
    ix = TargetIndex([tgt(t, y, "E" + t, "stale_anchor", anchor=0.4) for t, (y, _) in prices.items()])
    p = score(records, ix, "stale_anchor", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["stale_anchor"]["primary"]
    kl = p["losses"]["kl"]
    losses = [0.0, klh(0.31, 0.3), klh(0.9, 0.1)]
    assert kl["agent_median"] == pytest.approx(losses[1]) and kl["agent_top1_share"] == pytest.approx(losses[2] / sum(losses))
    v = kl["vs"]["anchor"]
    d = [0.0 - klh(0.5, 0.4), losses[1] - klh(0.31, 0.4), losses[2] - klh(0.9, 0.4)]
    assert v["diff_top1_share"] == pytest.approx(d[2] / sum(map(abs, d))) and v["top1_record"].startswith("C1")
    assert v["diff_without_top1"] == pytest.approx((d[0] + d[1]) / 2) and v["diff_median"] == pytest.approx(sorted(d)[1])


def test_mean_median_and_trimmed_mean_side_by_side():
    """D-85.5, by hand. 20 stale_anchor records, one per event; the anchor is 0.4. Losses against the price: 18 times 0, one
    KL(0.31, 0.3) and one KL(0.9, 0.1) that makes the mean; 5% of 20 is one record at each end."""
    assert trimmed_mean([1000, *range(1, 20)]) == pytest.approx(10.5) and sum([1000, *range(1, 20)]) / 20 == 59.5
    assert trimmed_mean([1000, *range(1, 19)]) == pytest.approx(1171 / 19)        # 19 values: nothing to trim
    assert trimmed_mean([0, 0, *range(1, 37), 500, 900]) == pytest.approx(18.5)   # 40 values: two at each end
    pq = [(0.4, 0.4)] * 18 + [(0.31, 0.3), (0.9, 0.1)]
    records = [rec(f"T{i:02d}", q, "stale_anchor") for i, (_, q) in enumerate(pq)]
    ix = TargetIndex([tgt(f"T{i:02d}", y, f"E{i:02d}", "stale_anchor", anchor=0.4) for i, (y, _) in enumerate(pq)])
    out = score(records, ix, "stale_anchor", leaks(records), now=NOW)
    p = out["arms"]["frontier-sonnet"]["stale_anchor"]["primary"]
    small, big = klh(0.31, 0.3), klh(0.9, 0.1)
    kl, v = p["losses"]["kl"], p["losses"]["kl"]["vs"]["anchor"]
    assert p["n_trimmed_each_end"] == 1 and out["primary_statistic"].startswith("mean")
    assert (kl["agent_mean"], kl["agent_median"], kl["agent_trimmed_mean"]) == pytest.approx(((small + big) / 20, 0.0, small / 18))
    assert v["baseline_trimmed_mean"] == pytest.approx(klh(0.31, 0.4) / 18)
    # differences: 18 zeros, one negative (trimmed), one large positive (trimmed)
    d1, d2 = small - klh(0.31, 0.4), big - klh(0.9, 0.4)
    assert d1 < 0 < d2 and (v["diff"], v["diff_median"], v["diff_trimmed_mean"]) == pytest.approx(((d1 + d2) / 20, 0.0, 0.0))
    md = scoring.to_markdown(out)
    assert f"{v['diff']:+.4f} / {0:+.4f} / {0:+.4f} (" in md and "mean / median / 5%-trimmed mean" in md


def test_clusters_are_worked_out_again_over_several_banks():
    """Two banks: the same person's question on two days is one cluster, whatever ids the single banks gave."""
    def t(tid, event, bank, links, cid):
        return {**tgt(tid, 0.5, event, bank=bank), "cluster_links": links, "cluster_id": cid}
    ts = [t("A1", "EA", "B1", ["event:EA", "who:smith"], "cluster:EA"), t("A2", "EX", "B2", ["event:EX", "who:smith"], "cluster:EX"),
          t("B1", "EB", "B1", ["event:EB"], "cluster:EB"), t("B2", "EB", "B2", ["event:EB"], "cluster:EB"),
          t("C1", "EC", "B2", ["event:EC"], "cluster:EC")]
    records = [rec(x["task_id"], 0.4) for x in ts]
    out = score(records, TargetIndex(ts), "hidden_price", leaks(records), now=NOW)
    p = out["arms"]["frontier-sonnet"]["hidden_price"]["primary"]
    assert (p["n_records"], p["n_events"], p["n_clusters"]) == (5, 4, 3) and "2 banks" in out["clusters_from"]
    one = TargetIndex(ts[:1] + ts[2:3])  # one bank: its own ids stay
    assert not one.joint and one.by_id["A1"]["cluster_id"] == "cluster:EA" and "cluster_id" not in tgt("Z", 0.5, "EZ")


def test_clusters_replace_events_when_the_bank_has_them():
    """Twins in two events: one cluster in the bootstrap and the 20 rule, and neither sees the other's price."""
    targets = [{**tgt("A1", 0.6, "EA"), "cluster_id": "c1"}, {**tgt("B1", 0.62, "EB"), "cluster_id": "c1"}, tgt("C1", 0.2, "EC")]
    records = [rec("A1", 0.5), rec("B1", 0.5), rec("C1", 0.3)]
    layer = score(records, TargetIndex(targets), "hidden_price", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]
    assert (layer["primary"]["n_events"], layer["primary"]["n_clusters"]) == (3, 2)
    assert [r["baselines"]["stratum_base_rate"] for r in layer["rows"]] == pytest.approx([0.2, 0.2, 0.61])
    assert layer["pool"]["liquid"] == {"n": 3, "median": 0.6, "mean": pytest.approx(1.42 / 3)}
    assert layer["headline_baseline"] == "stratum_base_rate"
    records, ix = many(20)
    for t in ix.by_id.values():
        t["cluster_id"] = t["event_ticker"] if t["event_ticker"] != "E1" else "E0"
    p = score(records, ix, "hidden_price", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]["primary"]
    assert p["n_events"] == 20 and p["n_clusters"] == 19 and p["losses"]["kl"]["vs"]["uniform"]["ci95"] is None


def test_losses_and_bootstrap_are_the_live_scorers():
    assert scoring.LOSSES == {"kl": live.kl, "brier": live.brier, "logloss": live.logloss}
    assert scoring._cluster_mean_ci is live._cluster_mean_ci
    assert (scoring.BOOTS, scoring.SEED) == live._cluster_mean_ci.__defaults__


# ---------------------------------------------------------------- intervals, slices

def many(n_events, per=2):
    records, targets = [], []
    for e in range(n_events):
        for k in range(per):
            t = f"T{e}x{k}"
            records.append(rec(t, 0.3 + 0.02 * ((e * 7 + k) % 10)))
            targets.append(tgt(t, 0.4 + 0.01 * (e % 5), f"E{e}"))
    return records, TargetIndex(targets)


def test_interval_only_from_20_events():
    records, ix = many(19)
    p = score(records, ix, "hidden_price", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]["primary"]
    assert p["n_records"] == 38 and p["n_events"] == 19 and p["label"].startswith("SMOKE")
    assert p["losses"]["kl"]["vs"]["uniform"]["ci95"] is None
    records, ix = many(20)
    layer = score(records, ix, "hidden_price", leaks(records), now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]
    p = layer["primary"]
    v = p["losses"]["kl"]["vs"]["uniform"]
    assert p["label"] == "" and v["ci95"][0] < v["diff"] < v["ci95"][1]
    by_event = {}
    for r in layer["rows"]:
        by_event.setdefault(r["event"], []).append(live.kl(r["y"], r["q"]) - live.kl(r["y"], 0.5))
    want = live._cluster_mean_ci(by_event)
    assert v["ci95"] == pytest.approx(want["ci95"]) and v["diff"] == pytest.approx(want["mean"])


def test_flagged_and_unscanned_records_leave_the_primary_number():
    records, ix = many(4, 1)
    ids = [r.record_id for r in records]
    lk = leaks(records, flagged=[ids[0]], incomplete=[ids[1]])
    layer = score(records, ix, "hidden_price", lk, now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]
    counts = {k: v["n_records"] for k, v in layer["slices"].items()}
    assert layer["primary"]["n_records"] == 2
    assert counts == {"flagged": 1, "all": 4, "not_scanned": 1, "flagged:odds_pattern": 1}
    flagged_row = next(r for r in layer["rows"] if r["flagged"])
    assert layer["slices"]["flagged"]["losses"]["kl"]["agent_mean"] == pytest.approx(flagged_row["loss"]["kl"]["agent"])
    out = score(records, ix, "hidden_price", lk, now=NOW, allow_unscanned=True)
    assert out["arms"]["frontier-sonnet"]["hidden_price"]["primary"]["n_records"] == 3 and "warning" in out
    # no leak report at all: everything is unscanned
    layer = score(records, ix, "hidden_price", None, now=NOW)["arms"]["frontier-sonnet"]["hidden_price"]
    assert layer["primary"]["n_records"] == 0 and layer["slices"]["not_scanned"]["n_records"] == 4


def test_arms_are_scored_apart_and_the_last_record_of_a_task_counts():
    ix = TargetIndex([tgt("A1", 0.6, "EA")])
    records = [rec("A1", 0.5), rec("A1", 0.6, runner="local", model="qwen3-8b")]
    out = score(records, ix, "hidden_price", leaks(records), now=NOW)
    assert sorted(out["arms"]) == ["frontier-sonnet", "local/qwen3-8b"]
    twice = [rec("A1", 0.5), rec("A1", 0.6).model_copy(update={"record_id": "A1|again"})]
    rows, left = build_rows(twice, ix, "hidden_price", "price_at_as_of", ("uniform",), ("kl",))
    assert len(rows) == 1 and rows[0]["q"] == 0.6 and left["replaced_by_later_record"] == ["A1|frontier-sonnet"]


# ---------------------------------------------------------------- targets: due dates, resolutions, lookup

def test_t7_is_never_scored_before_it_is_due():
    t = tgt("A1", 0.3, "EA", "forecast", t7=0.45)
    assert target_value(t, "price_t_plus_7", NOW) == (None, f"due {DUE}")
    assert target_value(t, "price_t_plus_7", LATER) == (0.45, None)
    assert target_value(t, "outcome", LATER)[0] is None
    r = {("A1", "outcome"): {"value": 1, "resolved_at": "2026-12-20T00:00:00Z"}}
    assert target_value(t, "outcome", LATER, r)[0] is None               # resolved after `now`
    assert target_value(t, "outcome", datetime(2026, 12, 21, tzinfo=timezone.utc), r) == (1.0, None)
    assert target_value(t, "outcome", LATER, {("A1", "outcome"): {"value": 0.5}})[0] is None


def test_resolutions_from_jsonl_and_from_a_chain(tmp_path):
    a = tmp_path / "r.jsonl"
    a.write_text('{"task_id": "A1", "kind": "price_t_plus_7", "value": 0.4}\n{"task_id": "A1", "kind": "price_t_plus_7", "value": 0.45}\n')
    b = tmp_path / "chain.jsonl"
    b.write_text(json.dumps({"seq": 1, "kind": "snapshot", "payload": {"task_id": "A1"}}) + "\n" + json.dumps(
        {"seq": 2, "kind": "resolution", "payload": {"task_id": "A1", "kind": "outcome", "value": 1, "resolved_at": AS_OF}}))
    got = load_resolutions([a, b])
    assert got == {("A1", "price_t_plus_7"): {"value": 0.45, "resolved_at": None},
                   ("A1", "outcome"): {"value": 1, "resolved_at": AS_OF}}


def test_target_lookup():
    tid = "hidden_price:kalshi:KXA-1:20261211T184358Z"
    ix = TargetIndex([{**tgt(tid, 0.5, "KXA"), "ticker": "KXA-1", "market_id": "kalshi:KXA-1"},
                      {**tgt(tid.replace("KXA-1", "KXA-10"), 0.6, "KXA"), "ticker": "KXA-10", "market_id": "kalshi:KXA-10"}])
    r = lambda **k: {"mode": "hidden_price", "as_of": AS_OF, "record_id": "x", "question": {"market_ticker": "KXA-1"}, **k}
    assert ix.find(r(record_id=f"{tid}|frontier-sonnet"))["ticker"] == "KXA-1"
    assert ix.find(r(), task_id=tid)["ticker"] == "KXA-1"
    assert ix.find(r())["ticker"] == "KXA-1"                                  # ticker, mode, as_of
    assert ix.find(r(as_of="2026-12-12T18:43:58Z")) is None
    assert ix.find(r(record_id=tid, mode="forecast")) is None                 # the mode contradicts
    assert ix.find(r(record_id=tid, question={"market_ticker": "KXB-1"})) is None
    with pytest.raises(ValueError):
        TargetIndex([tgt("A1", 0.5, "EA"), tgt("A1", 0.6, "EA")])


def test_leave_one_cluster_out_mean():
    m = loco_mean([("s", "a", 0.2), ("s", "a", 0.4), ("s", "b", 0.9), ("t", "c", 0.5)])
    assert m[("s", "a")] == pytest.approx(0.9) and m[("s", "b")] == pytest.approx(0.3) and m[("t", "c")] is None


# ---------------------------------------------------------------- the command

def files(tmp_path, mode="hidden_price", n=3):
    records, ix = many(n, 1)
    if mode == "forecast":
        records = [rec(r.record_id.split("|")[0], r.q, "forecast") for r in records]
        targets = [tgt(k, 0.4, f"E{i}", "forecast", "thin") for i, k in enumerate(ix.by_id)]
    else:
        targets = list(ix.by_id.values())
    rp, tp, lp = tmp_path / "records.jsonl", tmp_path / "bank" / "targets" / "targets.jsonl", tmp_path / "leaks.json"
    rp.write_text("\n".join(json.dumps(r.model_dump(mode="json")) for r in records) + "\nnot json\n", encoding="utf-8")
    tp.parent.mkdir(parents=True)
    tp.write_text("\n".join(json.dumps(t) for t in targets), encoding="utf-8")
    lp.write_text(json.dumps({"records": [{"record_id": r.record_id, "flag": i == 0, "reasons": ["domain"] if i == 0 else [],
                                           "scanned": True, "policy": "denied", "near_target_checked": i != 2}
                                          for i, r in enumerate(records)]}), encoding="utf-8")
    return rp, tp.parent.parent, lp


def test_command(tmp_path, capsys):
    rp, bank, lp = files(tmp_path)
    args = ["--mode", "hidden_price", "--records", str(rp), "--targets", str(bank)]
    assert scoring.main(args) == 2                                            # needs a leak report
    assert "--leaks" in capsys.readouterr().err
    out, md = tmp_path / "o" / "s.json", tmp_path / "o" / "s.md"
    assert scoring.main([*args, "--leaks", str(lp), "--out", str(out), "--md", str(md)]) == 0
    cap = capsys.readouterr()
    rep = json.loads(out.read_text(encoding="utf-8"))
    layer = rep["arms"]["frontier-sonnet"]["hidden_price"]
    assert layer["primary"]["n_records"] == 1                                 # 1 flagged, 1 without the near_target check
    assert len(rep["invalid_records"]) == 1 and "not a valid record" in cap.err
    text = md.read_text(encoding="utf-8")
    assert text.strip() == cap.out.strip() and "SMOKE" in text and "| primary (unflagged) | kl | 1 | 1 | 1 |" in text
    assert "**stratum_base_rate**" in text and "Price pool, liquid: n 3, median 0.410" in text
    assert scoring.main([*args, "--allow-unscanned"]) == 0
    assert "warning" in json.loads(capsys.readouterr().out)


def test_command_forecast_before_and_after_t7(tmp_path, capsys):
    rp, bank, _ = files(tmp_path, "forecast")
    args = ["--mode", "forecast", "--records", str(rp), "--targets", str(bank), "--out", str(tmp_path / "s.json")]
    res = tmp_path / "res.jsonl"
    res.write_text("\n".join(json.dumps({"task_id": f"T{e}x0", "kind": "price_t_plus_7", "value": 0.5}) for e in range(3)))
    assert scoring.main([*args, "--resolutions", str(res), "--now", "2026-12-18T00:00:00Z"]) == 1     # not due yet
    text = capsys.readouterr().out
    assert "pending 3" in text and f"Nothing to score yet. First reason: due {DUE}." in text
    assert scoring.main([*args, "--resolutions", str(res), "--now", DUE]) == 0
    rep = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert rep["arms"]["frontier-sonnet"]["L2"]["primary"]["n_records"] == 3
    capsys.readouterr()


def test_module_is_registered():
    from implied.method.cli import resolve
    assert resolve("score") is scoring.main


# ---------------------------------------------------------------- D-96.2: late records (score-v0.7)

PULL = datetime(2026, 12, 11, 18, 43, 58, tzinfo=timezone.utc)      # the pull's timestamp (= AS_OF here)


def done_at(r, finished):
    """The record with log.finished_at set (None: no finish time at all)."""
    return r.model_copy(update={"log": r.log.model_copy(update={"finished_at": finished})})


def late_day(n=10):
    records = [rec(f"L{i}", 0.4 + 0.01 * i, "forecast") for i in range(n)]
    ix = TargetIndex([tgt(f"L{i}", 0.3, f"EL{i}", "forecast", "thin", t7=0.45, outcome=1.0) for i in range(n)])
    return records, ix


def test_late_is_more_than_10_h_after_the_pull_and_leaves_the_primary():
    records, ix = late_day(4)
    records = [done_at(records[0], "2026-12-12T04:43:57Z"),          # 9 h 59 min 59 s: on time
               done_at(records[1], "2026-12-12T04:43:58Z"),          # exactly 10 h: on time ("more than 10 h" is late)
               done_at(records[2], "2026-12-12T04:43:59Z"),          # 10 h and 1 s: late
               done_at(records[3], None)]                             # no finish time: counted as late
    out = score(records, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10)
    l2 = out["arms"]["frontier-sonnet"]["L2"]
    assert l2["primary"]["n_records"] == 2 and l2["slices"]["late"]["n_records"] == 2 and l2["slices"]["all"]["n_records"] == 4
    late = {r["task_id"]: r["late"] for r in l2["rows"]}
    assert late["L0"] is None and late["L1"] is None and "after the limit" in late["L2"] and late["L3"] == "no finished_at"
    cv = l2["coverage"]["late"]
    assert cv["n_late"] == 2 and cv["n_no_finished_at"] == 1 and cv["limit_utc"] == "2026-12-12T04:43:58Z"
    assert out["late_rule"] == {"pull_time_utc": "2026-12-11T18:43:58Z", "late_hours": 10, "limit_utc": "2026-12-12T04:43:58Z",
                                "rule": "late = finished more than 10 h after the pull (D-96.2)"}
    assert l2["slices"]["late"]["n_records"] == 2 and out["arms"]["frontier-sonnet"]["L3"]["primary"]["n_records"] == 2


def test_late_records_are_not_compared_between_arms():
    ix = TargetIndex([tgt("A1", 0.3, "EA", "forecast", t7=0.45), tgt("B1", 0.3, "EB", "forecast", t7=0.45)])
    on, off = "2026-12-11T20:00:00Z", "2026-12-12T06:00:00Z"
    records = [done_at(rec("A1", 0.4, "forecast"), on), done_at(rec("B1", 0.4, "forecast"), on),
               done_at(rec("A1", 0.5, "forecast", runner="local", model="qwen3-8b"), on),
               done_at(rec("B1", 0.5, "forecast", runner="local", model="qwen3-8b"), off)]
    out = score(records, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10)
    assert next(iter(out["paired"]["L2"].values()))["n_common_tasks"] == 1


@pytest.mark.parametrize("n_late, n_missing, incomplete", [(1, 0, False), (2, 0, True), (0, 1, False), (1, 1, True), (0, 2, True)])
def test_rule_3_more_than_10_percent_missing_or_late_makes_the_pull_incomplete(n_late, n_missing, incomplete):
    records, ix = late_day(10)
    records = [done_at(r, "2026-12-12T06:00:00Z" if i < n_late else "2026-12-11T20:00:00Z") for i, r in enumerate(records)]
    batches = [{"batch": "x", "path": None, "runner_id": "frontier-sonnet",
                "tasks": {f"L{i}": {"mode": "forecast", "outcome": "ok"} for i in range(10)}}]
    kept = records[:10 - n_missing]                                   # the last n_missing asked tasks have no record
    out = score(kept, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10, batches=batches)
    r3 = out["rule3"]
    arm = r3["by_arm"]["frontier-sonnet"]
    assert (arm["tasks_asked"], arm["n_missing"], arm["n_late"]) == (10, n_missing, n_late)
    assert arm["share"] == pytest.approx((n_missing + n_late) / 10) and arm["incomplete"] is incomplete
    assert r3["incomplete"] is incomplete and r3["max_share"] == 0.10
    assert ("INCOMPLETE" in scoring.to_markdown(out)) is incomplete


def test_without_a_pull_time_nothing_is_late():
    records, ix = late_day(2)
    out = score(records, ix, "forecast", now=LATER)
    l2 = out["arms"]["frontier-sonnet"]["L2"]
    assert out["late_rule"] is None and "late" not in l2["slices"] and l2["primary"]["n_records"] == 2
    assert all(r["late"] is None for r in l2["rows"]) and "rule3" not in out
    with pytest.raises(ValueError, match="late_hours"):
        score(records, ix, "forecast", now=LATER, pull_time=PULL)


def test_command_late_flags(tmp_path, capsys):
    records, ix = late_day(2)
    records = [done_at(records[0], "2026-12-11T20:00:00Z"), done_at(records[1], "2026-12-12T05:00:00Z")]
    f, t = tmp_path / "r.jsonl", tmp_path / "t.jsonl"
    f.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    t.write_text("".join(json.dumps(x) + "\n" for x in ix.by_id.values()), encoding="utf-8")
    out = tmp_path / "s.json"
    base = ["--mode", "forecast", "--records", str(f), "--targets", str(t), "--now", "2026-12-19T00:00:00Z", "--out", str(out)]
    assert scoring.main([*base, "--pull-time", "2026-12-11T18:43:58Z", "--late-hours", "10"]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["arms"]["frontier-sonnet"]["L2"]["coverage"]["late"]["n_late"] == 1 and rep["rule3"]["incomplete"] is True
    assert scoring.main([*base, "--late-hours", "10"]) == 2              # a limit without a pull time is a usage error



# ---------------------------------------------------------------- review of 41b50b9 (r1): 56-S1, 56-S2, 56-N1

def test_an_arm_with_asked_tasks_but_no_valid_record_makes_rule_3_incomplete():
    records, ix = late_day(2)
    records = [done_at(r, "2026-12-11T20:00:00Z") for r in records]
    batches = [{"batch": "b", "path": None, "runner_id": "frontier-sonnet", "tasks": {f"L{i}": {"mode": "forecast", "outcome": "ok"} for i in range(2)}},
               {"batch": "g", "path": None, "runner_id": "local", "tasks": {f"L{i}": {"mode": "forecast", "outcome": "no_record"} for i in range(2)}}]
    out = score(records, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10, batches=batches)
    g = out["rule3"]["by_arm"]["local (no valid record)"]
    assert (g["tasks_asked"], g["n_missing"], g["share"], g["incomplete"]) == (2, 2, 1.0, True) and out["rule3"]["incomplete"] is True


def test_late_rows_count_as_missing_in_coverage():
    records, ix = late_day(4)
    records = [done_at(r, "2026-12-12T06:00:00Z" if i == 0 else "2026-12-11T20:00:00Z") for i, r in enumerate(records)]
    batches = [{"batch": "b", "path": None, "runner_id": "frontier-sonnet", "tasks": {f"L{i}": {"mode": "forecast", "outcome": "ok"} for i in range(4)}}]
    l2 = score(records, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10, batches=batches)["arms"]["frontier-sonnet"]["L2"]
    cv = l2["coverage"]
    assert l2["primary"]["n_records"] == 3 and cv["n_scored"] == 3 and cv["n_asked_not_scored"] == 1
    on_time = [r for r in l2["rows"] if not r["late"]]
    diffs = [r["loss"]["kl"]["agent"] - r["loss"]["kl"]["no_change"] for r in on_time]
    assert cv["with_missing_as_baseline"]["n_tasks"] == 4 and cv["with_missing_as_baseline"]["diff"] == pytest.approx(sum(diffs) / 4)


def test_the_limit_is_computed_in_utc_without_cutting_seconds():
    from datetime import timedelta
    records, ix = late_day(2)
    pull = datetime(2026, 12, 12, 5, 43, 58, 900000, tzinfo=timezone(timedelta(hours=11)))    # = 2026-12-11T18:43:58.9Z
    records = [done_at(records[0], "2026-12-12T04:43:58Z"), done_at(records[1], "2026-12-12T04:43:59Z")]
    out = score(records, ix, "forecast", now=LATER, pull_time=pull, late_hours=10)
    late = {r["task_id"]: r["late"] for r in out["arms"]["frontier-sonnet"]["L2"]["rows"]}
    assert late["L0"] is None and late["L1"] is not None and out["late_rule"]["pull_time_utc"].startswith("2026-12-11T18:43:58")


# ---------------------------------------------------------------- 56-S5 (D-97.3): a task that was never started counts as missing

def folders(path, runner, done, started=()):
    """A batch folder as the runner leaves it: one task folder per STARTED task; the rest of the bank leaves no trace."""
    path.mkdir()
    (path / "batch.json").write_text(json.dumps({"config": {"runner_id": runner}}), encoding="utf-8")
    for tid, state in [*((t, "done") for t in done), *((t, "running") for t in started)]:
        d = path / tid.replace(":", "_")
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"task_id": tid, "mode": "forecast", "state": state, "outcome": "ok"}), encoding="utf-8")
    return path


def bank_of(path, targets):
    (path / "targets").mkdir(parents=True)
    (path / "targets/targets.jsonl").write_text("".join(json.dumps(t) + "\n" for t in targets), encoding="utf-8")
    return path


def test_a_batch_that_stopped_early_counts_the_never_started_tasks_as_missing(tmp_path):
    """The reviewer's case: 17 tasks, G0 stops in its 11th. It was "missing 1 of 11, complete"; the truth is 7 of 17."""
    b, ix = late_day(17)
    b = [done_at(r, "2026-12-11T20:00:00Z") for r in b]
    g = [done_at(rec(f"L{i}", 0.5, "forecast", runner="local", model="qwen3-8b"), "2026-12-11T20:00:00Z") for i in range(10)]
    bank, ids = bank_of(tmp_path / "bank", ix.by_id.values()), [f"L{i}" for i in range(17)]
    dirs = [folders(tmp_path / "x-b", "frontier-sonnet", ids), folders(tmp_path / "x-g0", "local", ids[:10], ids[10:11])]
    out = score([*b, *g], ix, "forecast", now=LATER, pull_time=PULL, late_hours=10, batches=scoring.load_batches(dirs, [bank, bank]))
    arms = out["rule3"]["by_arm"]
    assert (arms["frontier-sonnet"]["n_missing"], arms["frontier-sonnet"]["tasks_asked"]) == (0, 17)
    g0 = arms["local/qwen3-8b"]
    assert (g0["n_missing"], g0["n_never_started"], g0["tasks_asked"], g0["incomplete"]) == (7, 6, 17, True) and out["rule3"]["incomplete"] is True
    assert g0["share"] == pytest.approx(7 / 17)
    cv = out["arms"]["local/qwen3-8b"]["L2"]["coverage"]
    assert cv["tasks_asked"] == 17 and cv["n_no_record"] == 7 and cv["outcomes"] == {"never_started": 6, "ok": 10, "unfinished": 1}
    assert cv["with_missing_as_baseline"]["n_tasks"] == 17
    text = scoring.to_markdown(out)
    assert "local/qwen3-8b: missing 7 (6 never started), late 0 of 17 (41%)" in text and "INCOMPLETE" in text


def test_each_batch_has_its_own_bank_and_other_modes_are_not_asked(tmp_path):
    """Mid-week: the arms' banks may differ. A bank's task of another mode isn't asked in this one."""
    _, ix = late_day(4)
    ts = list(ix.by_id.values())
    b, g = bank_of(tmp_path / "b", ts), bank_of(tmp_path / "g0", [*ts[:2], tgt("H1", 0.3, "EH")])
    got = scoring.load_batches([folders(tmp_path / "x-b", "frontier-sonnet", ["L0"]), folders(tmp_path / "x-g0", "local", ["L0", "L1"])], [b, g])
    assert [{t for t, v in x["tasks"].items() if v["mode"] == "forecast"} for x in got] == [{"L0", "L1", "L2", "L3"}, {"L0", "L1"}]
    assert got[0]["tasks"]["L3"] == {"mode": "forecast", "outcome": "never_started"} and got[1]["tasks"]["H1"]["mode"] == "hidden_price"
    with pytest.raises(ValueError, match="one bank per batch"):
        scoring.load_batches([tmp_path / "x-b", tmp_path / "x-g0"], [b])


def test_a_started_folder_without_a_task_id_is_not_counted_twice(tmp_path):
    """A crash before status.json leaves a folder with the cleaned name of the task: it's that task, not one more."""
    t = tgt("forecast:kalshi:KX-1:X", 0.3, "E1", "forecast")
    d = folders(tmp_path / "x-g0", "local", [])
    (d / "forecast_kalshi_KX-1_X").mkdir()
    (d / "forecast_kalshi_KX-1_X/task.json").write_text(json.dumps({"mode": "forecast"}), encoding="utf-8")
    assert len(scoring.load_batches([d], [bank_of(tmp_path / "bank", [t])])[0]["tasks"]) == 1


def test_missing_tasks_without_a_price_are_named_in_coverage(tmp_path):
    """56-N5: a task that neither arm answered has no t+7 price here, so "with missing as baseline" leaves it out and says so."""
    records, ix = late_day(4)
    ix.by_id["L3"]["targets"][0]["value"] = None
    records = [done_at(r, "2026-12-11T20:00:00Z") for r in records[:2]]
    batches = scoring.load_batches([folders(tmp_path / "x-b", "frontier-sonnet", ["L0", "L1"])], [bank_of(tmp_path / "bank", ix.by_id.values())])
    out = score(records, ix, "forecast", now=LATER, pull_time=PULL, late_hours=10, batches=batches)
    wm = out["arms"]["frontier-sonnet"]["L2"]["coverage"]["with_missing_as_baseline"]
    assert (wm["n_tasks"], wm["n_without_target"]) == (3, 1) and "over 3 tasks (1 asked task has no known target here and is left out)" in scoring.to_markdown(out)


def test_command_batch_banks(tmp_path, capsys):
    records, ix = late_day(10)
    f = tmp_path / "r.jsonl"
    f.write_text("".join(done_at(r, "2026-12-11T20:00:00Z").model_dump_json() + "\n" for r in records[:5]), encoding="utf-8")
    bank, d, out = bank_of(tmp_path / "bank", ix.by_id.values()), folders(tmp_path / "x-b", "frontier-sonnet", [f"L{i}" for i in range(5)]), tmp_path / "s.json"
    base = ["--mode", "forecast", "--records", str(f), "--targets", str(bank), "--now", "2026-12-19T00:00:00Z", "--out", str(out),
            "--pull-time", "2026-12-11T18:43:58Z", "--late-hours", "10"]
    assert scoring.main([*base, "--batches", str(d), "--batch-banks", str(bank)]) == 0
    r3 = json.loads(out.read_text(encoding="utf-8"))["rule3"]
    assert (r3["by_arm"]["frontier-sonnet"]["n_missing"], r3["by_arm"]["frontier-sonnet"]["tasks_asked"]) == (5, 10) and r3["incomplete"] is True
    assert scoring.main([*base, "--batch-banks", str(bank)]) == 2                                  # banks without batches
    assert scoring.main([*base, "--batches", str(d), "--batch-banks", str(bank), str(bank)]) == 2  # one bank per batch
    capsys.readouterr()
