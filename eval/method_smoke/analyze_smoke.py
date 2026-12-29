"""M5 live-smoke analysis (SMOKE only; not a result).

Reads a frontier batch and a local batch (runner output, never committed), the scorer's JSON for each mode and the
leak report, and writes eval/method_smoke/analysis.json plus the data block of viewer.html. No model calls, no network.

What it adds to `python -m implied.method score`:
  1. run depth per mode (turns, wall time, tool calls by kind, permission denials, q == anchor),
  2. evidence and base-rate dates against as_of,
  3. a pre-fix estimate of the NEW L1 rule (D-87.5): a record fails when a cited evidence URL or a base-rate count was
     never opened or produced by a logged tool call (two readings: strict = the page was fetched; lenient = the URL
     was at least listed by a search),
  4. an illustrative cluster-bootstrap interval of the mean difference (the scorer refuses below 20 clusters; so the
     interval here is labelled SMOKE and is no claim), next to the scorer's mean, median and 5%-trimmed mean.

Usage: python eval/method_smoke/analyze_smoke.py --frontier <batch> --local <batch> --scores <runs/method_smoke>
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

DENIAL_MARK = "Permission for this tool use was denied"


def jl(p: Path) -> list:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def norm_url(u: str) -> str:
    u = (u or "").strip().split("#")[0]
    u = re.sub(r"^https?://(www\.)?", "", u, flags=re.I)
    return u.rstrip("/").lower()


def tool_kind(entry: dict) -> str:
    t = entry.get("tool", "")
    if t in ("Bash", "python_calc"):
        cmd = json.dumps(entry.get("input", {}))
        if "kalshi-tool" in cmd or "kalshi_tool" in cmd:
            return "kalshi-tool"
        if "check-record" in cmd:
            return "check-record"
        return "Bash"
    if t in ("kalshi_tool",):
        return "kalshi-tool"
    if t in ("web_search",):
        return "WebSearch"
    if t in ("fetch_url",):
        return "WebFetch"
    return t


def transcript_stats(d: Path) -> dict:
    """turns, wall seconds, denials (with the message) from a claude stream-json or a local-runner transcript."""
    rows = jl(d / "transcript.jsonl")
    turns = wall = None
    denials = []
    replies = 0
    for r in rows:
        if r.get("type") == "result":
            turns = (turns or 0) + int(r.get("num_turns") or 0)
            wall = (wall or 0) + (r.get("duration_ms") or 0) / 1000
            for den in r.get("permission_denials") or []:
                denials.append({"tool": den.get("tool_name"),
                                "input_head": re.sub(r"[Cc]:(/|\\\\)+Users(/|\\\\)+[^/\\\\]+", "C:/Users/<user>",
                                                     json.dumps(den.get("tool_input")))[:120]})
        if r.get("type") == "runner" and r.get("event") == "reply":
            replies += 1
            wall = (wall or 0) + float(r.get("wall_s") or 0)
    if turns is None and replies:
        turns = replies
    texts = []
    for r in rows:
        msg = r.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        for c in content if isinstance(content, list) else []:
            if isinstance(c, dict) and c.get("type") == "tool_result":
                cont = c.get("content")
                s = cont if isinstance(cont, str) else json.dumps(cont)
                if DENIAL_MARK in s:
                    texts.append(s)
    return {"turns": turns, "wall_s": round(wall, 1) if wall is not None else None, "denials": denials,
            "denial_texts": texts}


def tool_outputs(d: Path) -> tuple[list, str]:
    tl = jl(d / "tool_log.jsonl")
    return tl, "\n".join(str(t.get("result") or "") for t in tl)


def l1_new(rec: dict, tl: list, outputs: str) -> dict:
    """Pre-fix estimate of D-87.5. Returns strict/lenient pass and the reasons."""
    rlog = rec.get("log", {}).get("retrieval_log") or []
    fetched = {norm_url(x["url"]) for x in rlog if x.get("status") == "ok"}
    listed = {norm_url(x["url"]) for x in rlog}
    kinds = {tool_kind(t) for t in tl}
    opened_out = "\n".join(str(t.get("result") or "") for t in tl if tool_kind(t) != "WebSearch").lower()
    strict, lenient = [], []
    for e in rec.get("evidence") or []:
        u = norm_url(e.get("source_url") or "")
        if not u:
            continue
        if u not in fetched and u not in opened_out:
            strict.append(f"evidence {e.get('id')} not opened: {e.get('source_url')}")
        if u not in listed and not (u in outputs.lower()):
            lenient.append(f"evidence {e.get('id')} never retrieved: {e.get('source_url')}")
    b = rec.get("base_rate") or {}
    src = str(b.get("source") or "")
    why = None
    if src.strip().lower() == "task anchor" and rec.get("mode") == "stale_anchor":
        why = None  # harness-provided anchor; not a count the agent cites
    elif src.lower().startswith("http"):
        u = norm_url(src.split()[0])
        if u not in fetched:
            why = f"base-rate page not opened: {src[:80]}"
            if u not in listed:
                lenient.append(f"base-rate page never retrieved: {src[:80]}")
    elif ("kalshi" in src.lower() and ("tool" in src.lower() or "markets" in src.lower())) and "kalshi-tool" in kinds:
        why = None  # counts from a kalshi-tool output in this run
    elif "base-rate" in src.lower() and "base-rate" in json.dumps(tl):
        why = None
    else:
        why = f"base rate not from a tool output or retrieved page: {src[:80]}"
        lenient.append(why)
    if why:
        strict.append(why)
    return {"strict_pass": not strict, "lenient_pass": not lenient, "strict_reasons": strict,
            "lenient_reasons": lenient}


def boot_ci(rows: list, base: str, boots: int = 2000, seed: int = 20261207):
    """Percentile interval of mean(loss agent - loss base), resampling whole clusters. SMOKE only."""
    by = {}
    for r in rows:
        by.setdefault(r["cluster"], []).append(r["loss"]["kl"]["agent"] - r["loss"]["kl"][base])
    keys = sorted(by)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(boots):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return [round(means[int(0.025 * boots)], 4), round(means[int(0.975 * boots) - 1], 4)]


def trimmed(vals: list, frac: float = 0.05) -> float:
    v = sorted(vals)
    k = int(len(v) * frac)
    v = v[k:len(v) - k] if k else v
    return sum(v) / len(v)


def summarise(rows: list, bases: list) -> dict:
    out = {}
    for sl, keep in (("unflagged", lambda r: not r["flagged"]), ("flagged", lambda r: r["flagged"]),
                     ("all", lambda r: True)):
        rs = [r for r in rows if keep(r)]
        if not rs:
            out[sl] = {"n": 0}
            continue
        ag = [r["loss"]["kl"]["agent"] for r in rs]
        cell = {"n": len(rs), "n_clusters": len({r["cluster"] for r in rs}),
                "n_trimmed_each_end": int(len(rs) * 0.05),
                "agent": {"mean": round(sum(ag) / len(ag), 4), "median": round(statistics.median(ag), 4),
                          "trimmed5": round(trimmed(ag), 4)}, "vs": {}}
        for b in bases:
            bl = [r["loss"]["kl"][b] for r in rs if b in r["loss"]["kl"]]
            df = [r["loss"]["kl"]["agent"] - r["loss"]["kl"][b] for r in rs if b in r["loss"]["kl"]]
            if not bl:
                continue
            cell["vs"][b] = {"baseline_mean": round(sum(bl) / len(bl), 4),
                             "baseline_median": round(statistics.median(bl), 4),
                             "baseline_trimmed5": round(trimmed(bl), 4),
                             "diff_mean": round(sum(df) / len(df), 4), "diff_median": round(statistics.median(df), 4),
                             "diff_trimmed5": round(trimmed(df), 4),
                             "diff_ci95_cluster_boot_SMOKE": boot_ci(rs, b)}
        out[sl] = cell
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--scores", required=True, help="folder with <batch>.<mode>.json and <batch>.leaks.json")
    ap.add_argument("--targets", required=True, help="bank folder (targets/targets.jsonl), read after the runs")
    ap.add_argument("--out", default=str(Path(__file__).with_name("analysis.json")))
    ap.add_argument("--viewer", default=str(Path(__file__).with_name("viewer.html")))
    a = ap.parse_args()
    sc = Path(a.scores)
    targets = {t["task_id"]: t for t in jl(Path(a.targets) / "targets" / "targets.jsonl")}
    result = {"label": "SMOKE: n far below the 20-cluster floor; no claim", "batches": {}}
    cards = []
    for arm, bdir in (("frontier", Path(a.frontier)), ("local", Path(a.local))):
        recs = jl(bdir / "records.jsonl")
        leaks = json.loads((sc / f"{bdir.name}.leaks.json").read_text(encoding="utf-8"))
        flag_by = {}
        for f in leaks.get("records", leaks.get("flags", [])) if isinstance(leaks, dict) else []:
            if isinstance(f, dict) and f.get("record_id"):
                flag_by[f["record_id"]] = f
        score_rows = {}
        scores = {}
        for mode in ("hidden_price", "stale_anchor"):
            p = sc / f"{bdir.name}.{mode}.json"
            if not p.exists():
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            for arm_key, modes in js["arms"].items():
                rows = modes[mode]["rows"]
                for r in rows:
                    score_rows[r["record_id"]] = r
                bases = ["stratum_base_rate", "uniform", "own_base_rate"] if mode == "hidden_price" else \
                    ["anchor", "uniform", "own_base_rate"]
                scores[mode] = {"arm": arm_key, "scorer": js["scorer_version"], "summary": summarise(rows, bases)}
        depth = {}
        for rec in recs:
            tid = rec["record_id"].split("|")[0]
            mode = rec["mode"]
            d = bdir / tid.replace(":", "_")
            st = transcript_stats(d)
            tl, outputs = tool_outputs(d)
            kinds = {}
            for t in tl:
                k = tool_kind(t)
                kinds[k] = kinds.get(k, 0) + 1
            status = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else {}
            tgt = targets.get(tid, {})
            anchor = (tgt.get("anchor") or {}).get("price") if isinstance(tgt.get("anchor"), dict) else tgt.get("anchor")
            if anchor is None:
                anchor = rec.get("log", {}).get("anchor_price")
            sr = score_rows.get(rec["record_id"])
            as_of_day = rec["as_of"][:10]
            late = [e.get("source_url") for e in rec.get("evidence") or []
                    if (e.get("published_at") or "")[:10] > as_of_day]
            bpub = (rec.get("base_rate") or {}).get("source_published_at")
            if bpub and bpub[:10] > as_of_day:
                late.append("base_rate:" + str((rec.get("base_rate") or {}).get("source"))[:60])
            l1n = l1_new(rec, tl, outputs)
            started = rec.get("log", {}).get("started_at")
            info = {"record_id": rec["record_id"], "mode": mode, "turns": st["turns"], "wall_s": st["wall_s"],
                    "tools": kinds, "n_denials": len(st["denials"]), "denials": st["denials"],
                    "denial_says_all_further_denied": any("for the rest of this session" in t
                                                          for t in st["denial_texts"]),
                    "started_at": started, "q": rec["q"], "anchor": anchor,
                    "q_equals_anchor": anchor is not None and abs(rec["q"] - float(anchor)) < 1e-9,
                    "n_evidence": len(rec.get("evidence") or []), "evidence_after_as_of": late,
                    "pages_fetched": status.get("pages_fetched"), "pages_listed": status.get("pages_listed"),
                    "l1_old": status.get("l1_pass"), "l1_new_prefix": l1n,
                    "flagged": bool(sr and sr.get("flagged")), "flag_reasons": (sr or {}).get("reasons", []),
                    "y": (sr or {}).get("y"), "kl": (sr or {}).get("loss", {}).get("kl")}
            depth[rec["record_id"]] = info
            q = rec["question"]
            snap = (tgt.get("snapshot") or {})
            cards.append({"arm": arm, "mode": mode, "ticker": q.get("market_ticker"), "question": q.get("text"),
                          "criteria": q.get("resolution_criteria"), "as_of": rec["as_of"],
                          "stratum": tgt.get("stratum"), "base_rate": rec.get("base_rate"),
                          "evidence": [{k: e.get(k) for k in ("id", "claim", "source_url", "published_at",
                                                              "direction", "log_lr", "enabled")}
                                       for e in rec.get("evidence") or []],
                          "updates": rec.get("updates"), "q": rec["q"], "anchor": anchor,
                          "anchor_as_of": rec.get("log", {}).get("anchor_as_of"),
                          "market_price_seen": rec.get("log", {}).get("market_price_seen"),
                          "y": info["y"], "price_at_as_of": snap.get("price"),
                          "flagged": info["flagged"], "flag_reasons": info["flag_reasons"], "kl": info["kl"],
                          "turns": info["turns"], "wall_s": info["wall_s"], "tools": kinds,
                          "n_denials": info["n_denials"], "l1_new_strict": l1n["strict_pass"],
                          "l1_new_lenient": l1n["lenient_pass"], "l1_new_reasons": l1n["strict_reasons"],
                          "started_at": started})
        by_mode = {}
        for info in depth.values():
            m = by_mode.setdefault(info["mode"], {"n": 0, "turns": [], "wall_s": [], "tools": {}, "denials": 0,
                                                  "records_with_denial": 0, "q_eq_anchor": 0,
                                                  "zero_evidence": 0, "evidence_after_as_of": 0,
                                                  "l1_old_pass": 0, "l1_new_strict_fail": 0,
                                                  "l1_new_lenient_fail": 0, "flagged": 0})
            m["n"] += 1
            m["turns"].append(info["turns"])
            m["wall_s"].append(info["wall_s"])
            for k, v in info["tools"].items():
                m["tools"][k] = m["tools"].get(k, 0) + v
            m["denials"] += info["n_denials"]
            m["records_with_denial"] += info["n_denials"] > 0
            m["q_eq_anchor"] += info["q_equals_anchor"]
            m["zero_evidence"] += info["n_evidence"] == 0
            m["evidence_after_as_of"] += bool(info["evidence_after_as_of"])
            m["l1_old_pass"] += bool(info["l1_old"])
            m["l1_new_strict_fail"] += not info["l1_new_prefix"]["strict_pass"]
            m["l1_new_lenient_fail"] += not info["l1_new_prefix"]["lenient_pass"]
            m["flagged"] += info["flagged"]
        for m in by_mode.values():
            t = [x for x in m.pop("turns") if x is not None]
            w = [x for x in m.pop("wall_s") if x is not None]
            m["turns_min_med_max"] = [min(t), statistics.median(t), max(t)] if t else None
            m["wall_s_min_med_max"] = [min(w), statistics.median(w), max(w)] if w else None
        result["batches"][arm] = {"batch": bdir.name, "n_records": len(recs), "scores": scores,
                                  "leaks_summary": {k: leaks.get(k) for k in ("n_records", "n_flagged",
                                                                              "flag_rate_denied_modes", "by_mode")},
                                  "by_mode": by_mode, "records": depth}
    Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    vp = Path(a.viewer)
    if vp.exists():
        html = vp.read_text(encoding="utf-8")
        blob = json.dumps({"summary": {k: {kk: v[kk] for kk in ("batch", "n_records", "scores", "leaks_summary",
                                                                 "by_mode")}
                                       for k, v in result["batches"].items()}, "cards": cards},
                          ensure_ascii=False).replace("</", "<\\/")
        html = re.sub(r'(<script id="data" type="application/json">).*?(</script>)',
                      lambda m_: m_.group(1) + blob + m_.group(2), html, flags=re.S)
        vp.write_text(html, encoding="utf-8")
    print(json.dumps({k: v["by_mode"] for k, v in result["batches"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
