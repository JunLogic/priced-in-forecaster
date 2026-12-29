"""Scorers for forecast records (DESIGN_method_v0.md, scoring layers L2 and L3 and signals 1 and 1b).

    python -m implied.method score --mode hidden_price|stale_anchor|forecast --records records.jsonl [...]
        --targets <bank>/targets/targets.jsonl [...] [--leaks leak_report.json ...] [--resolutions r.jsonl ...]
        [--out score.json] [--md score.md] [--now TS]

Losses and the bootstrap are the live log's own (``implied.live.score``: ``kl``, ``brier``, ``logloss`` with p clipped to
[0.01, 0.99], so a q of exactly 0 or 1 is finite; ``_cluster_mean_ci``: 2,000 resamples of whole clusters, percentile
interval). Every slice reports how many q, targets and baselines were clipped. Every comparison is a PAIRED difference
``loss(agent) - loss(baseline)`` on the same records: negative = the agent is better. The primary statistic is the MEAN, with
the cluster-bootstrap interval. One record can make most of a mean KL, so next to each mean stand, always (D-85.5), the
median, the 5%-trimmed mean (``trimmed_mean``) and the share of the largest record (``top1_share``: of the sum of the
losses, or of the absolute differences).

A CLUSTER is the target's ``cluster_id`` (near-duplicate events share one) or, when the bank has none, its event_ticker.
It is the unit of the bootstrap, of the leave-one-out base rate and of the 20-event rule. A ``cluster_id`` holds within one
bank; with targets of several banks the clusters are worked out again over all of them (``bank.twins.assign_clusters``).

Labels are read only from a bank that passes ``bank.tasks.check_bank`` (files, labels against the chain, leak and D-54
guards); a failed check stops the command, and the report quotes what was checked.

| mode | target y | loss | baselines |
|---|---|---|---|
| hidden_price | the snapshot price at as_of | KL(y, q) | **stratum_base_rate** (headline), uniform (0.5), own_base_rate |
| stale_anchor | the snapshot price at as_of | KL(y, q) | **anchor** (the price k days before), uniform, own_base_rate |
| forecast L2 | the price at as_of + 7 days | KL(y, q) | **no_change** (the price at as_of), own_base_rate |
| forecast L3 | the outcome, when resolved | Brier, log loss | **market** (the price at as_of), stratum_base_rate, own_base_rate |

* The first baseline of a mode is its headline. In hidden_price that is the base rate, not 0.5: most pool prices are low
  (median 0.19 in the first bank's 40 questions), so 0.5 is easy to beat. ``pool`` prints the cohort's median and mean.
* ``stratum_base_rate`` is computed leave-one-CLUSTER-out, so a question never sees its own event or a twin: for prices,
  the mean snapshot price of the other clusters' questions of the same mode and stratum in the same bank; for outcomes, the mean
  outcome of the resolved questions of the same stratum in other clusters. The mean is the constant that minimises the
  summed KL or log loss, so this is the strongest constant forecast the cohort allows (it uses prices no forecaster
  would have).
* ``own_base_rate`` is the record's base_rate.p0: what the agent would have said without its evidence.

Primary number = records the leak scanner did not flag. Flagged records are their own slice, as are records without a
complete scan; nothing is dropped silently. In hidden_price and stale_anchor mode a leak report is required
(``--allow-unscanned`` overrides and labels the result). A 95% interval is printed only from MIN_EVENTS_CI = 20 clusters;
below that the result is labelled SMOKE. Targets that are not due (as_of + 7 days > now) are never scored.

Coverage (score-v0.3, M4-S1): an arm that fails on hard questions must not be scored on its easy ones only. With
``--batches`` (the run folders), each arm reports the tasks ASKED in this mode and how many ended with no record (no record,
runner error, refused as stale, unfinished), a schema failure, an L1 failure, or a scored row; ``with_missing_as_baseline``
is the mean difference when every asked task without a scored row counts as the headline baseline's own forecast (difference
0 there): the second number next to the primary. Records that fail L1 (rechecked here; ``n_l1_fail``) stay in the primary
slice and are also shown as the slice ``l1_pass_only``. score-v0.4 (FX2-S1): the recheck reads each run's tool outputs from
``--batches``, so it is the runner's L1; without ``--batches`` counts are not compared and the slice is called
``l1_pass_only_unverified`` (``l1_recheck`` in the report says which). Two arms are compared ONLY on the tasks both have in their primary
slice (``paired``: loss(arm A) - loss(arm B), with the cluster interval from MIN_EVENTS_CI clusters). A leak report is
matched by the record's chain hash when both carry one; a report for another run of the same record_id counts as no scan.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from ..live.score import EPS, _cluster_mean_ci, brier, kl, logloss
from .bank.tasks import check_bank, read_targets
from .bank.twins import assign_clusters
from .schema import ForecastRecord, iter_jsonl, parse_utc, record_from_dict
from .version import METHOD_VERSION

SCORER_VERSION = "score-v0.7.1"  # v0.3 (M-FIX2): coverage per arm, missing as baseline, arm-vs-arm on common tasks,
#   L1 count and slice, leak reports matched by record hash, as_of lag
# v0.4 (FIX3): the L1 recheck reads each run's tool outputs from --batches (FX2-S1; without them the slice is labelled
#   l1_pass_only_unverified); stale_anchor reports the q == anchor rate next to KL (D-88.3)
# v0.7 (D-96.2): with --pull-time and --late-hours, a record that finished more than late_hours after its pull is LATE (no
#   finished_at counts as late): left out of the primary and of arm-vs-arm, shown as the slice "late", counted per arm; and
#   prereg section 7 rule 3: more than RULE3_MAX_SHARE of an arm's tasks missing or late makes the pull INCOMPLETE ("rule3")
#   review r1: a late task counts as not scored in coverage (S2); an arm with asked tasks and no valid record is 100% missing
#   (S1); rule 3 states its scope (S3); the limit is exact and in UTC (N1)
# v0.7.1 (56-S5, D-97.3): with --batch-banks every task of the batch's bank counts as asked, so a task that was never started
#   (a batch that stopped early leaves no folder for it) is missing in rule 3 and in coverage
MIN_EVENTS_CI = 20
RULE3_MAX_SHARE = 0.10                 # prereg section 7 rule 3: above this share of missing or late records a pull is incomplete
ANCHOR_EQ_TOL = 0.005                  # stale_anchor: |q - anchor| <= this counts as q == anchor (half a cent)
TRIM = 0.05                            # the trimmed mean leaves out this share of the records at EACH end
BOOTS = 2000
SEED = 20261207                        # the live scorer's
MODES = ("hidden_price", "stale_anchor", "forecast")
LOSSES = {"kl": kl, "brier": brier, "logloss": logloss}
CLIP = EPS                             # the live scorer clips p and y to [CLIP, 1 - CLIP] inside kl and logloss
LAYERS = {                             # mode -> [(layer, target kind, losses, baselines)]; the first of each is the headline
    "hidden_price": [("hidden_price", "price_at_as_of", ("kl", "brier"),
                      ("stratum_base_rate", "uniform", "own_base_rate"))],
    "stale_anchor": [("stale_anchor", "price_at_as_of", ("kl", "brier"), ("anchor", "uniform", "own_base_rate"))],
    "forecast": [("L2", "price_t_plus_7", ("kl", "brier"), ("no_change", "own_base_rate")),
                 ("L3", "outcome", ("brier", "logloss"), ("market", "stratum_base_rate", "own_base_rate"))],
}


# --------------------------------------------------------------------------- targets

def _san(s: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s or "")).strip("_").lower()


class BankError(ValueError):
    """A bank that does not pass ``check_bank``: its labels are not read."""


def check_banks(paths: Iterable[Path]) -> list[dict]:
    """``check_bank`` on the bank of every path (a bank folder or its targets/targets.jsonl), before any label is read."""
    out: dict = {}
    for p in map(Path, paths):
        bank = p if p.is_dir() else p.parent.parent
        if bank in out:
            continue
        if not (bank / "targets" / "targets.jsonl").is_file() or not (bank / "tasks").is_dir():
            raise BankError(f"{p}: not a bank folder or its targets/targets.jsonl, so its labels cannot be checked")
        r = check_bank(bank)
        if not r["ok"]:
            raise BankError(f"{bank} fails check_bank ({len(r['problems'])} problems), first: {r['problems'][0]}")
        out[bank] = {"bank": str(bank), **{k: r[k] for k in ("files_check", "labels_check", "d54_guard", "clusters")}}
    return list(out.values())


class TargetIndex:
    """targets.jsonl lines by task_id, and the lookup from a record to its target."""
    bank_checks: list = []

    def __init__(self, targets: Iterable[dict] = ()):
        self.by_id: dict[str, dict] = {}
        for t in targets:
            old = self.by_id.get(t["task_id"])
            if old is not None and old != t:
                raise ValueError(f"two different targets for task {t['task_id']}")
            self.by_id[t["task_id"]] = t
        self.n_banks = len({t.get("bank_id") for t in self.by_id.values()})
        self.joint = self.n_banks > 1 and any(t.get("cluster_links") for t in self.by_id.values())
        if self.joint:
            ids = assign_clusters(list(self.by_id.values()))
            self.by_id = {k: {**t, "cluster_id": c} for (k, t), c in zip(self.by_id.items(), ids)}
        self._san = {_san(k): k for k in self.by_id}

    def __len__(self) -> int:
        return len(self.by_id)

    @classmethod
    def load(cls, paths: Iterable[Path]) -> "TargetIndex":
        rows, paths = [], [Path(p) for p in paths]
        checks = check_banks(paths)
        for p in paths:
            if p.is_dir():
                p = p / "targets" / "targets.jsonl"
            for line, d in iter_jsonl(p):
                if isinstance(d, Exception) or not isinstance(d, dict) or "task_id" not in d:
                    raise ValueError(f"{p}:{line}: not a target line")
                rows.append(d)
        out = cls(rows)
        out.bank_checks = checks
        return out

    def find(self, record: dict, task_id: Optional[str] = None) -> Optional[dict]:
        """The record's target: by the runner's task id, the record id (exact, or the task id plus a suffix), the
        question id, or (ticker, mode, as_of). A candidate whose mode or ticker contradicts the record is refused."""
        q = record.get("question") or {}
        rid = record.get("record_id")
        for key in (task_id, rid, q.get("question_id")):
            t = self.by_id.get(str(key)) or self.by_id.get(self._san.get(_san(key), "")) if key else None
            if t is not None and self._agrees(t, record):
                return t
        s = _san(rid)
        longest = max((k for k in self._san if s.startswith(k + "_")), key=len, default=None)
        if longest and self._agrees(self.by_id[self._san[longest]], record):
            return self.by_id[self._san[longest]]
        same = [t for t in self.by_id.values() if q.get("market_ticker") in (t["ticker"], t["market_id"])
                and t["mode"] == record.get("mode") and _same_time(t["as_of"], record.get("as_of"))]
        return same[0] if len(same) == 1 else None

    @staticmethod
    def _agrees(t: dict, record: dict) -> bool:
        tick = (record.get("question") or {}).get("market_ticker")
        return t["mode"] == record.get("mode") and (not tick or tick in (t["ticker"], t["market_id"]))


def _same_time(a: Any, b: Any) -> bool:
    try:
        return parse_utc(a) == parse_utc(b)
    except ValueError:
        return False


def load_resolutions(paths: Iterable[Path]) -> dict:
    """{(task_id, kind): {"value", "resolved_at"}} from JSONL lines {task_id, kind, value, resolved_at?}; a line of a
    method hash chain (kind "resolution") is read from its payload. A later line wins."""
    out: dict = {}
    for p in paths:
        for line, d in iter_jsonl(p):
            if not isinstance(d, dict):
                raise ValueError(f"{p}:{line}: not a JSON object")
            if isinstance(d.get("payload"), dict):
                if d.get("kind") != "resolution":
                    continue
                d = d["payload"]
            if d.get("task_id") and d.get("kind") in ("price_t_plus_7", "outcome"):
                out[(d["task_id"], d["kind"])] = {"value": d.get("value"), "resolved_at": d.get("resolved_at"),
                                                  **({"status": d["status"]} if d.get("status") else {})}
    return out


def target_value(target: dict, kind: str, now: datetime, resolutions: Optional[dict] = None) -> tuple:
    """(value, None) when the target is known and due, else (None, why not). A t+7 price is never used before its due
    time, even if a file already carries one."""
    spec = next((t for t in target.get("targets") or [] if t["kind"] == kind), None)
    if spec is None:
        return None, f"no {kind} target"
    res = (resolutions or {}).get((target["task_id"], kind)) or {}
    value = res.get("value") if res.get("value") is not None else spec.get("value")
    due = spec.get("due_utc")
    if kind == "price_t_plus_7" and (not due or parse_utc(due) > now):
        return None, f"due {due}"
    if res.get("resolved_at") and parse_utc(res["resolved_at"]) > now:
        return None, f"resolved later ({res['resolved_at']})"
    if value is None and res.get("status") == "void":
        return None, "voided (the market paid out neither yes nor no; never scored)"
    if value is None:
        return None, f"not resolved (due {due})"
    v = float(value)
    if not 0.0 <= v <= 1.0 or (kind == "outcome" and v not in (0.0, 1.0)):
        return None, f"unusable value {value!r}"
    return v, None


def cluster_of(target: dict) -> str:
    """The unit of independence: near-duplicate events share a ``cluster_id``; without one, the event."""
    return str(target.get("cluster_id") or target["event_ticker"])


def loco_mean(values: Iterable[tuple]) -> dict:
    """values: (stratum, cluster, y). {(stratum, cluster): mean y of that stratum without that cluster, or None}."""
    tot: dict = defaultdict(lambda: [0.0, 0])
    ev: dict = defaultdict(lambda: [0.0, 0])
    for s, e, y in values:
        for d, k in ((tot, s), (ev, (s, e))):
            d[k][0] += y
            d[k][1] += 1
    return {(s, e): (tot[s][0] - a) / (tot[s][1] - n) if tot[s][1] > n else None for (s, e), (a, n) in ev.items()}


# --------------------------------------------------------------------------- rows

def load_leaks(paths: Iterable[Path]) -> dict:
    """{record_id: {"flag", "reasons", "complete", "why", "hash"}} from leak-scan reports, plus the same entries under
    ``hash:<record chain hash>`` when the report carries it (M4-S4). Seen twice: flagged if any is."""
    out: dict = {}
    for p in paths:
        rep = json.loads(Path(p).read_text(encoding="utf-8-sig"))
        for r in rep["records"]:
            why = None if r.get("scanned") else "no transcript"
            if why is None and r.get("policy") == "denied" and not r.get("near_target_checked"):
                why = "near_target rule not checked (run leak-scan with --targets)"
            entry = {"flag": bool(r["flag"]), "reasons": list(r["reasons"]), "complete": why is None, "why": why,
                     "hash": r.get("record_hash")}
            for key in (r["record_id"], *([f"hash:{r['record_hash']}"] if r.get("record_hash") else [])):
                old = out.get(key)
                if old and old["flag"] and not r["flag"]:
                    continue
                out[key] = entry
    return out


def leak_for(leaks: Optional[dict], r: ForecastRecord) -> Optional[dict]:
    """The leak entry of THIS record: by its chain hash, else by record_id unless that report names another hash."""
    if not leaks:
        return None
    h = r.chain.hash if r.chain else None
    if h and f"hash:{h}" in leaks:
        return leaks[f"hash:{h}"]
    e = leaks.get(r.record_id)
    if e and e.get("hash") and h and e["hash"] != h:
        return None  # a report on another run of this record_id (another batch, a rerun): this one is not scanned
    return e


def load_records(paths: Iterable[Path]) -> tuple[list[ForecastRecord], list[dict]]:
    """(valid records, invalid lines). One record per (arm, record_id): the last one in file order wins."""
    good: dict = {}
    bad: list[dict] = []
    for p in paths:
        for line, d in iter_jsonl(p):
            try:
                if isinstance(d, Exception):
                    raise d
                r = record_from_dict(d)
            except Exception as e:  # JSON or pydantic error: reported, never scored
                bad.append({"file": str(p), "line": line, "record_id": d.get("record_id") if isinstance(d, dict) else None,
                            "error": str(e).splitlines()[0][:200]})
                continue
            key = (arm_of(r), r.record_id)
            good.pop(key, None)
            good[key] = r
    return list(good.values()), bad


def arm_of(r: ForecastRecord) -> str:
    return r.log.runner_id if r.log.model in r.log.runner_id else f"{r.log.runner_id}/{r.log.model}"


def _baselines(target: dict, rec: ForecastRecord, loco: dict) -> dict:
    snap = target["snapshot"]["price"]
    base = loco.get((target["stratum"], cluster_of(target)))
    if base is None:                                # the only cluster of its stratum: nothing to learn from (the row says so)
        base = 0.5
    return {"uniform": 0.5, "stratum_base_rate": base, "own_base_rate": rec.base_rate.p0,
            "anchor": (target.get("anchor") or {}).get("price"), "no_change": snap, "market": snap}


def build_rows(records: Sequence[ForecastRecord], index: TargetIndex, mode: str, kind: str, baselines: Sequence[str],
               losses: Sequence[str], leaks: Optional[dict] = None, resolutions: Optional[dict] = None,
               now: Optional[datetime] = None) -> tuple[list[dict], dict]:
    """(one row per scoreable record, what was left out and why). One record per task: the last one wins."""
    now = now or datetime.now(timezone.utc)
    out_of: dict = {"other_mode": 0, "no_target": [], "pending": [], "replaced_by_later_record": []}
    chosen: dict[str, tuple] = {}
    for r in records:
        if r.mode != mode:
            out_of["other_mode"] += 1
            continue
        t = index.find(r.model_dump(mode="json"))
        if t is None:
            out_of["no_target"].append(r.record_id)
            continue
        if t["task_id"] in chosen:
            out_of["replaced_by_later_record"].append(chosen[t["task_id"]][0].record_id)
        chosen[t["task_id"]] = (r, t)
    cohort = []
    for t in index.by_id.values():
        if kind == "outcome" and t["mode"] == mode:
            v, _ = target_value(t, kind, now, resolutions)
            if v is not None:
                cohort.append((t["stratum"], cluster_of(t), v))
    by_bank: dict = {}
    if kind != "outcome":
        banks = defaultdict(list)
        for t in index.by_id.values():
            if t["mode"] == mode:
                banks[t["bank_id"]].append((t["stratum"], cluster_of(t), t["snapshot"]["price"]))
        by_bank = {b: loco_mean(v) for b, v in banks.items()}
    outcome_loco = loco_mean(cohort)
    rows = []
    for task_id, (r, t) in sorted(chosen.items()):
        y, why = target_value(t, kind, now, resolutions)
        if y is None:
            out_of["pending"].append({"task_id": task_id, "why": why, "record_id": r.record_id})
            continue
        loco = outcome_loco if kind == "outcome" else by_bank[t["bank_id"]]
        base = _baselines(t, r, loco)
        leak = leak_for(leaks, r)
        row = {"record_id": r.record_id, "task_id": task_id, "ticker": t["ticker"], "event": t["event_ticker"], "cluster": cluster_of(t),
               "stratum": t["stratum"], "as_of": t["as_of"], "y": y, "q": r.q, "q_raw": r.updates.q_raw,
               "baselines": {b: base[b] for b in baselines},
               "clipped": [k for k, v in (("y", y), ("q", r.q), *((b, base[b]) for b in baselines))
                           if not CLIP <= v <= 1 - CLIP],
               "flagged": bool(leak and leak["flag"]), "reasons": leak["reasons"] if leak else [],
               "scan": "missing" if leak is None else "complete" if leak["complete"] else f"incomplete: {leak['why']}"}
        if "stratum_base_rate" in baselines and loco.get((t["stratum"], cluster_of(t))) is None:
            row["stratum_base_rate_fallback"] = "0.5: no other cluster in this stratum"
        if not _same_time(r.as_of, t["as_of"]):
            row["as_of_mismatch"] = r.as_of
        row["loss"] = {ln: {"agent": LOSSES[ln](y, r.q), **{b: LOSSES[ln](y, base[b]) for b in baselines}}
                       for ln in losses}
        rows.append(row)
    return rows, out_of


# --------------------------------------------------------------------------- summaries

def trimmed_mean(values: Sequence[float], trim: float = TRIM) -> float:
    """The mean without the floor(trim * n) smallest and the floor(trim * n) largest values: at 5%, one at each end from 20
    values on. Below 20 nothing is trimmed and it equals the mean."""
    v = sorted(values)
    k = int(trim * len(v) + 1e-9)
    v = v[k:len(v) - k]
    return sum(v) / len(v)


def _spread(values: Sequence[float]) -> dict:
    """What stands next to a mean: the median, the 5%-trimmed mean, and how much of it is one record: max |v| / sum |v|."""
    tot = sum(abs(v) for v in values)
    return {"median": statistics.median(values), "trimmed_mean": trimmed_mean(values),
            "top1_share": max(abs(v) for v in values) / tot if tot else None}


def summarize(rows: Sequence[dict], losses: Sequence[str], baselines: Sequence[str], boots: int = BOOTS,
              seed: int = SEED) -> dict:
    """Mean, median, 5%-trimmed mean and top-1 share of the agent's and each baseline's loss, and of the paired difference, with a
    cluster-bootstrap 95% interval on the mean difference (only from MIN_EVENTS_CI clusters)."""
    clusters = {r["cluster"] for r in rows}
    enough = len(clusters) >= MIN_EVENTS_CI
    out: dict = {"n_records": len(rows), "n_events": len({r["event"] for r in rows}), "n_clusters": len(clusters),
                 "label": "" if enough else f"SMOKE (n clusters < {MIN_EVENTS_CI}): no interval, no claim",
                 "n_trimmed_each_end": int(TRIM * len(rows) + 1e-9),
                 "n_clipped": {k: sum(k in r["clipped"] for r in rows) for k in ("q", "y", *baselines)}, "losses": {}}
    if "anchor" in baselines:  # D-88.3: always next to KL, so "close to the anchor's KL" cannot hide "copied the anchor"
        an = [r for r in rows if r["baselines"].get("anchor") is not None]
        hit = sum(abs(r["q"] - r["baselines"]["anchor"]) <= ANCHOR_EQ_TOL for r in an)
        out["q_eq_anchor"] = {"n": hit, "of": len(an), "rate": (hit / len(an)) if an else None, "tol": ANCHOR_EQ_TOL}
    if not rows:
        return out
    for ln in losses:
        agent = [r["loss"][ln]["agent"] for r in rows]
        res: dict = {"agent_mean": sum(agent) / len(agent), **{f"agent_{k}": v for k, v in _spread(agent).items()}, "vs": {}}
        for b in baselines:
            base = [r["loss"][ln][b] for r in rows]
            diffs = [x - y for x, y in zip(agent, base)]
            by_cluster: dict = defaultdict(list)
            for r, d in zip(rows, diffs):
                by_cluster[r["cluster"]].append(d)
            top = max(range(len(diffs)), key=lambda i: abs(diffs[i]))
            rest = diffs[:top] + diffs[top + 1:]
            res["vs"][b] = {"baseline_mean": sum(base) / len(base),
                            **{f"baseline_{k}": v for k, v in _spread(base).items()},
                            "diff": sum(diffs) / len(diffs), **{f"diff_{k}": v for k, v in _spread(diffs).items()},
                            "diff_without_top1": sum(rest) / len(rest) if rest else None,
                            "top1_record": rows[top]["record_id"],
                            "ci95": _cluster_mean_ci(by_cluster, boots, seed)["ci95"] if enough else None}
        out["losses"][ln] = res
    return out


def price_pool(index: TargetIndex, mode: str, strata: Iterable[str], banks: Iterable[str]) -> dict:
    """{stratum: n, median and mean snapshot price} of the cohort: the bank's questions of this mode, scored or not."""
    out, banks = {}, set(banks)
    for st in sorted(set(strata)):
        ps = [t["snapshot"]["price"] for t in index.by_id.values()
              if t["mode"] == mode and t["stratum"] == st and t["bank_id"] in banks]
        if ps:
            out[st] = {"n": len(ps), "median": statistics.median(ps), "mean": sum(ps) / len(ps)}
    return out


def _batch_of(item: dict) -> str:
    """The batch folder in a record's ``log.transcript_path`` (``<...>/<batch>/<task folder>/transcript.jsonl``), or ""."""
    parts = str((item.get("log") or {}).get("transcript_path") or "").replace("\\", "/").split("/")
    return parts[-3] if len(parts) >= 3 else ""


def l1_failures(records: Sequence[ForecastRecord], batches: Optional[list] = None) -> set:
    """record_ids that fail L1, rechecked WITH each run's tool outputs (FX2-S1): the outputs are read from the batch folders
    (``batches``: ``load_batches``, which keeps each folder's path), exactly as the runner and ``check --runs`` read them, so
    the base-rate count and tool-match checks run. A record whose run folder is not among them gets ``[]`` (nothing logged:
    its counts fail), like the runner. Two arms have the same folder name per task, so a record is read only from the batch
    that its ``transcript_path`` names. Without batches the scorer does not recheck counts; ``l1_recheck`` says so."""
    from .l1 import check_records, outputs_for_batch
    items = [r.model_dump(mode="json") for r in records]
    outputs = None
    if batches is not None:
        outputs = {r["record_id"]: [] for r in items}
        names = {b["batch"] for b in batches}
        for b in batches:
            if b.get("path"):
                mine = [r for r in items if (_batch_of(r) == b["batch"] if _batch_of(r) in names else len(batches) == 1)]
                outputs.update(outputs_for_batch(b["path"], mine))
    rep = check_records(items, outputs=outputs)
    return {x["record_id"] for x in rep["records"] if not x["pass"]}


def l1_recheck_note(batches: Optional[list]) -> str:
    return ("with each run's tool outputs (--batches): the same L1 as the runner" if batches is not None else
            "records only (no --batches): base-rate counts and tool matches NOT compared; the slice is l1_pass_only_unverified")


def load_batches(paths: Iterable[Path], banks: Optional[Iterable[Path]] = None) -> list[dict]:
    """One entry per batch folder: its runner and, per task folder, the mode and the outcome in ``status.json``. The runner makes
    a folder only when a task starts, so with ``banks`` (the bank each batch was run on, in the same order) every task of that
    bank without a folder is added with the outcome ``never_started`` (56-S5)."""
    from . import seal

    paths = [Path(p) for p in paths]
    banks = [None] * len(paths) if banks is None else [Path(b) for b in banks]
    if len(banks) != len(paths):
        raise ValueError(f"one bank per batch is needed, in the same order: {len(paths)} batches, {len(banks)} banks")
    out = []
    for p, bank in zip(paths, banks):
        seal.require_batch_access(p)
        cfg = json.loads((p / "batch.json").read_text(encoding="utf-8")) if (p / "batch.json").is_file() else {}
        cfg = cfg.get("config", cfg)
        tasks = {}
        statuses = []
        for d in sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith("aborted_")):
            st, task = d / "status.json", d / "task.json"
            if not (st.is_file() or task.is_file()):
                continue
            s = json.loads(st.read_text(encoding="utf-8")) if st.is_file() else {}
            statuses.append(s)
            t = json.loads(task.read_text(encoding="utf-8")) if task.is_file() else {}
            tid = s.get("task_id") or t.get("task_id") or d.name
            tasks[tid] = {"mode": s.get("mode") or t.get("mode"),
                          "outcome": s.get("outcome") if s.get("state") in ("done", "refused", "error") else "unfinished"}
        seal.guard(statuses, f'batch status {p.name}')
        if bank is not None:
            started = {_san(tid) for tid in tasks}             # cleaned names: a folder without a task id carries the cleaned one
            tasks.update({t["task_id"]: {"mode": t["mode"], "outcome": "never_started"} for t in read_targets(bank)
                          if _san(t["task_id"]) not in started})
        out.append({"batch": p.name, "path": str(p), "runner_id": cfg.get("runner_id"), "tasks": tasks})
    return out


def _lag(r: ForecastRecord) -> Optional[int]:
    for c in r.log.tool_calls:
        if c.tool == "runner:setup" and isinstance(c.input, dict) and isinstance(c.input.get("as_of_lag_s"), int):
            return c.input["as_of_lag_s"]
    return None


def _asked(arm_recs: Sequence[ForecastRecord], batches: Optional[list], mode: str) -> dict:
    """{task_id: outcome} of the tasks this arm's batches asked in this mode."""
    runner_ids = {r.log.runner_id for r in arm_recs}
    asked: dict = {}
    for b in batches or []:
        if b["runner_id"] in runner_ids or (not b["runner_id"] and any(
                (c.input or {}).get("batch") == b["batch"] for r in arm_recs for c in r.log.tool_calls
                if c.tool == "runner:setup" and isinstance(c.input, dict))):
            asked.update({tid: v["outcome"] for tid, v in b["tasks"].items() if v["mode"] == mode})
    return asked


def late_reason(r: ForecastRecord, limit: datetime) -> Optional[str]:
    """None when the record finished at or before ``limit``, else why it is late (D-96.2)."""
    if not r.log.finished_at:
        return "no finished_at"
    done = parse_utc(r.log.finished_at)
    return None if done <= limit else f"finished {r.log.finished_at}, after the limit {limit:%Y-%m-%dT%H:%M:%SZ}"


def late_rule(pull_time: Optional[datetime], late_hours: Optional[float]) -> Optional[dict]:
    """The late rule of this score, or None without one. A pull time and a limit go together."""
    if (pull_time is None) != (late_hours is None):
        raise ValueError("pull_time and late_hours go together (D-96.2: late_hours = 10)")
    if pull_time is None:
        return None
    if not late_hours > 0:
        raise ValueError(f"late_hours must be positive, not {late_hours}")
    pull_time = pull_time.astimezone(timezone.utc)                   # 56-N1: an aware non-UTC time is converted, not relabelled
    limit = late_limit(pull_time, late_hours)
    return {"pull_time_utc": _iso_utc(pull_time), "late_hours": late_hours, "limit_utc": _iso_utc(limit),
            "rule": f"late = finished more than {late_hours:g} h after the pull (D-96.2)"}


def late_limit(pull_time: datetime, late_hours: float) -> datetime:
    """The exact limit (no rounding of the pull's seconds, 56-N1)."""
    return pull_time.astimezone(timezone.utc) + timedelta(hours=late_hours)


def _iso_utc(t: datetime) -> str:
    """Whole seconds print as ...SSZ; a fraction is kept (...SS.ffffffZ)."""
    return t.strftime("%Y-%m-%dT%H:%M:%S" + (".%f" if t.microsecond else "") + "Z")


def _coverage(arm_recs: Sequence[ForecastRecord], rows: list[dict], batches: Optional[list], mode: str,
              index: TargetIndex, kind: str, now: datetime, resolutions: Optional[dict], l1_fail: set,
              baseline: str, loss: str) -> dict:
    """Tasks asked vs scored for one arm and layer, and the headline difference with every missing task at the baseline."""
    asked = _asked(arm_recs, batches, mode)
    scored = {r["task_id"] for r in rows}
    lags = [x for x in (_lag(r) for r in arm_recs if r.mode == mode) if x is not None]
    out = {"n_records": sum(r.mode == mode for r in arm_recs), "n_l1_fail": sum(r.mode == mode and r.record_id in l1_fail
                                                                               for r in arm_recs),
           "n_scored": len(rows), "as_of_lag_s": {"n": len(lags), "median": statistics.median(lags) if lags else None,
                                                  "max": max(lags) if lags else None}}
    if batches is None:
        out["tasks_asked"] = "not given (pass --batches): tasks without a record are not counted"
        return out
    outcomes: dict = defaultdict(int)
    for v in asked.values():
        outcomes[v] += 1
    missing = sorted(t for t in asked if t not in scored)
    out.update(tasks_asked=len(asked), outcomes=dict(sorted(outcomes.items())),
               n_no_record=sum(v in ("no_record", "runner_error", "stale_as_of", "unfinished", "never_started") for v in asked.values()),
               n_schema_fail=outcomes.get("schema_fail", 0), n_asked_not_scored=len(missing), asked_not_scored=missing[:50])
    # missing = the headline baseline's forecast: difference 0 on those tasks, over every asked task with a due target
    diffs = [r["loss"][loss]["agent"] - r["loss"][loss][baseline] for r in rows]
    n_extra = 0
    for tid in missing:
        t = index.by_id.get(tid)
        if t is not None and t["mode"] == mode and target_value(t, kind, now, resolutions)[0] is not None:
            n_extra += 1
    n_all = len(diffs) + n_extra
    out["with_missing_as_baseline"] = {"n_tasks": n_all, "n_without_target": len(asked.keys() | scored) - n_all, "baseline": baseline,
                                       "loss": loss, "diff": (sum(diffs) / n_all) if n_all else None}
    return out


def paired(rows_by_arm: dict, loss: str, boots: int = BOOTS, seed: int = SEED) -> dict:
    """Arm against arm on the tasks both have in their primary slice: loss(A) - loss(B), negative = A is better."""
    out = {}
    arms = sorted(rows_by_arm)
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            ra = {r["task_id"]: r for r in rows_by_arm[a]}
            rb = {r["task_id"]: r for r in rows_by_arm[b]}
            common = sorted(set(ra) & set(rb))
            diffs = [ra[t]["loss"][loss]["agent"] - rb[t]["loss"][loss]["agent"] for t in common]
            by_cluster: dict = defaultdict(list)
            for t, d in zip(common, diffs):
                by_cluster[ra[t]["cluster"]].append(d)
            enough = len(by_cluster) >= MIN_EVENTS_CI
            out[f"{a} vs {b}"] = {"loss": loss, "n_common_tasks": len(common), "n_clusters": len(by_cluster),
                                  "only_in_a": len(set(ra) - set(rb)), "only_in_b": len(set(rb) - set(ra)),
                                  "diff": sum(diffs) / len(diffs) if diffs else None,
                                  **({f"diff_{k}": v for k, v in _spread(diffs).items()} if diffs else {}),
                                  "ci95": _cluster_mean_ci(by_cluster, boots, seed)["ci95"] if enough and diffs else None,
                                  "label": "" if enough else f"SMOKE (n clusters < {MIN_EVENTS_CI}): no interval, no claim"}
    return out


def score(records: Sequence[ForecastRecord], index: TargetIndex, mode: str, leaks: Optional[dict] = None,
          resolutions: Optional[dict] = None, now: Optional[datetime] = None, allow_unscanned: bool = False,
          boots: int = BOOTS, seed: int = SEED, batches: Optional[list] = None, pull_time: Optional[datetime] = None,
          late_hours: Optional[float] = None) -> dict:
    """{"arms": {arm: {layer: {...}}}, "paired": {layer: {...}}}: each arm (runner and model) is scored on its own records,
    with its coverage (``batches``: ``load_batches``), and every two arms on their common tasks. With ``pull_time`` and
    ``late_hours`` (D-96.2) late records leave the primary and ``rule3`` says whether the pull is complete."""
    if mode not in LAYERS:
        raise ValueError(f"unknown mode {mode!r}")
    rule = late_rule(pull_time, late_hours)
    limit = late_limit(pull_time, late_hours) if rule else None
    now = now or datetime.now(timezone.utc)
    need_scan = mode != "forecast"
    arms: dict = defaultdict(list)
    for r in records:
        arms[arm_of(r)].append(r)
    report: dict = {"scorer_version": SCORER_VERSION, "method_version": METHOD_VERSION, "mode": mode,
                    "now": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "n_targets": len(index), "boots": boots, "seed": seed,
                    "sign": "diff = loss(agent) - loss(baseline); negative = the agent is better",
                    "primary_statistic": "mean (with the cluster-bootstrap interval)", "bank_checks": index.bank_checks,
                    "clusters_from": f"cluster_id, worked out over {index.n_banks} banks" if index.joint else
                    "cluster_id" if any(t.get("cluster_id") for t in index.by_id.values()) else "event_ticker",
                    "leak_scan": "used" if leaks is not None else "not used", "late_rule": rule, "arms": {}}
    if need_scan and allow_unscanned:
        report["warning"] = "records without a complete leak scan are in the primary slice (--allow-unscanned)"
    l1_fail = l1_failures(records, batches)
    report["l1_recheck"] = l1_recheck_note(batches)
    l1_slice = "l1_pass_only" if batches is not None else "l1_pass_only_unverified"
    primaries: dict = defaultdict(dict)
    rule3: dict = {}
    for arm, recs in sorted(arms.items()):
        report["arms"][arm] = {}
        late_of = {r.record_id: late_reason(r, limit) for r in recs if r.mode == mode} if limit else {}
        for layer, kind, losses, baselines in LAYERS[mode]:
            rows, out_of = build_rows(recs, index, mode, kind, baselines, losses, leaks, resolutions, now)
            if not rows and not any(out_of[k] for k in ("no_target", "pending")):
                continue
            for r in rows:
                r["late"] = late_of.get(r["record_id"])
            late_rows = [r for r in rows if r["late"]]
            unscanned = [r for r in rows if need_scan and not r["flagged"] and r["scan"] != "complete"]
            hidden = [] if allow_unscanned else [r["record_id"] for r in unscanned]
            flagged = [r for r in rows if r["flagged"]]
            primary = [r for r in rows if not r["flagged"] and r["record_id"] not in hidden and not r["late"]]
            s = lambda rs: summarize(rs, losses, baselines, boots, seed)
            slices = {"flagged": s(flagged), "all": s(rows)}
            if unscanned:
                slices["not_scanned"] = s(unscanned)
            if late_rows:
                slices["late"] = s(late_rows)
            for c in sorted({c for r in flagged for c in r["reasons"]}):
                slices[f"flagged:{c}"] = s([r for r in flagged if c in r["reasons"]])
            for r in rows:
                r["l1_pass"] = r["record_id"] not in l1_fail
            if any(not r["l1_pass"] for r in primary):
                slices[l1_slice] = s([r for r in primary if r["l1_pass"]])
            primaries[layer][arm] = primary
            for st in sorted({r["stratum"] for r in primary}) if len({r["stratum"] for r in primary}) > 1 else ():
                slices[f"stratum:{st}"] = s([r for r in primary if r["stratum"] == st])
            mine = [index.by_id[r["task_id"]] for r in rows]
            label = None
            if kind == "outcome":                                # L3 is scored on outcomes from the resolver (resolve.py)
                n_void = sum(str(p["why"]).startswith("voided") for p in out_of["pending"])
                label = (f"L3: outcome-scored (Brier, log loss) against the resolved outcome, vs the market price at as_of, the "
                         f"leave-one-cluster-out stratum base rate and the agent's own base rate; {len(rows)} resolved and scored, "
                         f"{n_void} voided (not scored), {len(out_of['pending']) - n_void} not resolved yet. Outcomes: "
                         f"{'--resolutions (the resolver chain)' if resolutions else 'the bank (none given)'}. Smoke runs are not results.")
            # 56-S2: a late row is not scored; in coverage it counts as asked and not scored (the baseline's own forecast)
            coverage = _coverage(recs, [r for r in rows if not r["late"]], batches, mode, index, kind, now, resolutions, l1_fail,
                                 baselines[0], losses[0])
            if rule:
                # every record of this arm and mode that has a target, scored or still pending: one per task
                have = {r["task_id"]: r["record_id"] for r in rows} | {p["task_id"]: p["record_id"] for p in out_of["pending"]}
                late_ids = sorted(rid for rid in have.values() if late_of.get(rid))
                coverage["late"] = {"limit_utc": rule["limit_utc"], "n_late": len(late_ids),
                                    "n_no_finished_at": sum(late_of[rid] == "no finished_at" for rid in late_ids),
                                    "late_record_ids": late_ids[:50]}
                if layer == LAYERS[mode][0][0]:                   # rule 3 is decided on the headline layer
                    asked = _asked(recs, batches, mode)
                    missing = sorted(set(asked) - set(have))
                    n_all = len(set(asked) | set(have))
                    share = (len(missing) + len(late_ids)) / n_all if n_all else 0.0
                    rule3[arm] = {"layer": layer, "tasks_asked": n_all, "n_missing": len(missing),
                                  "n_never_started": sum(asked[t] == "never_started" for t in missing), "n_late": len(late_ids),
                                  "share": share, "incomplete": share > RULE3_MAX_SHARE + 1e-12,
                                  **({} if batches is not None else {"note": "tasks asked not given (--batches): missing not counted"})}
            report["arms"][arm][layer] = {**({"label": label} if label else {}), "target": kind, "primary_loss": losses[0], "headline_baseline": baselines[0],
                                          "pool": price_pool(index, mode, (t["stratum"] for t in mine),
                                                             (t["bank_id"] for t in mine)),
                                          "primary": s(primary), "slices": slices, "left_out": out_of,
                                          "coverage": coverage, "rows": rows}
    if batches is not None:  # a batch none of whose records is here: all its tasks are missing, say so
        report["batches_without_records"] = [
            {"batch": b["batch"], "runner_id": b["runner_id"], "tasks_asked": sum(v["mode"] == mode for v in b["tasks"].values()),
             "n_never_started": sum(v["mode"] == mode and v["outcome"] == "never_started" for v in b["tasks"].values())}
            for b in batches if b["runner_id"] not in {r.log.runner_id for r in records}]
    if rule:
        for b in report.get("batches_without_records") or []:          # 56-S1: an arm with asked tasks and no valid record
            n = b["tasks_asked"]
            rule3[f"{b['runner_id'] or b['batch']} (no valid record)"] = {
                "layer": LAYERS[mode][0][0], "tasks_asked": n, "n_missing": n, "n_never_started": b["n_never_started"],
                "n_late": 0, "share": 1.0 if n else 0.0, "incomplete": n > 0}
        report["rule3"] = {"rule": f"more than {RULE3_MAX_SHARE:.0%} of an arm's tasks missing or late: the pull is incomplete "
                                   "(prereg section 7 rule 3)", "max_share": RULE3_MAX_SHARE, "by_arm": rule3,
                           "scope": "only the records and batches given to this score (56-S3: score_pilot.py gives the explore "
                                    "stream; the sealed confirm stream is counted at its look)",
                           "incomplete": any(v["incomplete"] for v in rule3.values())}
    report["paired"] = {layer: paired(by_arm, next(x[2][0] for x in LAYERS[mode] if x[0] == layer), boots, seed)
                        for layer, by_arm in primaries.items() if len(by_arm) > 1}
    return report


# --------------------------------------------------------------------------- output

def to_markdown(report: dict) -> str:
    """One line per slice and baseline for each layer's primary loss (all losses for L3)."""
    lines = [f"### Score: {report['mode']} ({report['scorer_version']}, {report['method_version']})", "",
             f"{report['sign']}. 95% intervals: {report['boots']:,} resamples of whole clusters "
             f"({report['clusters_from']}), only from {MIN_EVENTS_CI} clusters; otherwise the number is labelled SMOKE. Each loss cell: mean / "
             f"median / {TRIM:.0%}-trimmed mean (share of the largest single record). The mean is the primary statistic; the trimmed "
             "mean leaves out 5% of the records at each end (none below 20 records). The other slices show the headline baseline only; "
             "the JSON has all.", ""]
    if report.get("warning"):
        lines += [f"**WARNING: {report['warning']}**", ""]
    if report.get("l1_recheck"):
        lines += [f"L1 recheck: {report['l1_recheck']}.", ""]
    if report.get("late_rule"):
        lr, r3 = report["late_rule"], report.get("rule3") or {}
        lines += [f"Late rule: {lr['rule']}: pull {lr['pull_time_utc']}, limit {lr['limit_utc']}. Late records are left out of "
                  "the primary and of arm against arm (slice \"late\").", ""]
        if r3:
            per = "; ".join(f"{a}: missing {v['n_missing']}"
                            + (f" ({v['n_never_started']} never started)" if v["n_never_started"] else "")
                            + f", late {v['n_late']} of {v['tasks_asked']} ({v['share']:.0%})"
                            for a, v in r3["by_arm"].items())
            lines += [f"**Rule 3, on the records scored here: {'INCOMPLETE' if r3['incomplete'] else 'complete'}** ({per}; "
                      f"incomplete above {r3['max_share']:.0%}). Scope: {r3['scope']}.", ""]
    for b in report.get("bank_checks") or []:
        lines += [f"Bank {Path(b['bank']).name}: check_bank passed; files {b['files_check']}; labels {b['labels_check']}; D-54 "
                  f"{b['d54_guard']}.", ""]

    def cell(d: dict, name: str, mean: str, sign: str = "") -> str:
        top = d[f"{name}_top1_share"]
        nums = " / ".join(format(d[k], sign + ".4f") for k in (mean, f"{name}_median", f"{name}_trimmed_mean"))
        return f"{nums} ({'-' if top is None else format(top, '.0%')})"

    for arm, layers in report["arms"].items():
        for layer, r in layers.items():
            lo, c = r["left_out"], r["primary"]["n_clipped"]
            lines += [f"**{arm}, {layer}** (target {r['target']}; headline baseline {r['headline_baseline']}; pending "
                      f"{len(lo['pending'])}, no target {len(lo['no_target'])}; q clipped to [{CLIP}, {1 - CLIP}] for the "
                      f"log losses: {c['q']})", ""]
            if r.get("label"):
                lines += [r["label"], ""]
            cv = r.get("coverage") or {}
            if cv:
                asked = cv.get("tasks_asked")
                wm = cv.get("with_missing_as_baseline") or {}
                lines += [f"Coverage: asked {asked if isinstance(asked, int) else 'not given'}"
                          + (f", no record {cv['n_no_record']}, schema fail {cv['n_schema_fail']}" if isinstance(asked, int) else "")
                          + f", records {cv['n_records']}, L1 fail {cv['n_l1_fail']}, scored {cv['n_scored']}"
                          + (f", late {cv['late']['n_late']}" if cv.get("late") else "")
                          + (f"; with every unscored asked task at {wm['baseline']}: diff {wm['diff']:+.4f} over {wm['n_tasks']} tasks"
                             + (f" ({wm['n_without_target']} asked task{'s have' if wm['n_without_target'] > 1 else ' has'} no known target here and "
                                f"{'are' if wm['n_without_target'] > 1 else 'is'} left out)" if wm.get("n_without_target") else "")
                             if wm.get("diff") is not None else "")
                          + (f"; as_of lag median {cv['as_of_lag_s']['median'] / 3600:.1f} h, max {cv['as_of_lag_s']['max'] / 3600:.1f} h"
                             if cv.get("as_of_lag_s", {}).get("n") else "") + ".", ""]
            lines += [f"Price pool, {st}: n {p['n']}, median {p['median']:.3f}, mean {p['mean']:.3f}." for st, p in r["pool"].items()]
            if not r["rows"]:
                lines += ["Nothing to score yet." + (f" First reason: {lo['pending'][0]['why']}." if lo["pending"] else ""), ""]
                continue
            lines += [*([""] if r["pool"] else []), "| slice | loss | records | events | clusters | agent | baseline | baseline loss | difference | 95% CI of the mean |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for name, s in [("primary (unflagged)", r["primary"]), *r["slices"].items()]:
                n = f"{s['n_records']} | {s['n_events']} | {s['n_clusters']}"
                if not s["losses"]:
                    lines.append(f"| {name} | | {n} | | | | | |")
                for ln, res in s["losses"].items():
                    if ln != r["primary_loss"] and layer != "L3":
                        continue
                    agent = cell(res, "agent", "agent_mean")
                    if s.get("q_eq_anchor") and s["q_eq_anchor"]["of"]:  # D-88.3: next to KL, always
                        qa = s["q_eq_anchor"]
                        agent += f"; q = anchor {qa['n']}/{qa['of']}"
                    for b, v in res["vs"].items():
                        if name != "primary (unflagged)" and b != r["headline_baseline"]:
                            continue
                        ci = f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" if v["ci95"] else "SMOKE"
                        base = cell(v, "baseline", "baseline_mean")
                        diff = cell(v, "diff", "diff", "+")
                        bold = "**" if b == r["headline_baseline"] else ""
                        lines.append(f"| {name} | {ln} | {n} | {agent} | {bold}{b}{bold} | {base} | {diff} | {ci} |")
            lines.append("")
    for layer, pairs in (report.get("paired") or {}).items():
        lines += [f"**Arm against arm, {layer}** (only the tasks both arms have in their primary slice; diff = loss(A) - "
                  "loss(B), negative = A better)", "", "| A vs B | loss | common tasks | clusters | only A | only B | "
                  "diff mean / median / trimmed | 95% CI |", "|---|---|---|---|---|---|---|---|"]
        for name, v in pairs.items():
            d = (f"{v['diff']:+.4f} / {v['diff_median']:+.4f} / {v['diff_trimmed_mean']:+.4f}" if v["diff"] is not None else "")
            ci = f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" if v["ci95"] else "SMOKE"
            lines.append(f"| {name} | {v['loss']} | {v['n_common_tasks']} | {v['n_clusters']} | {v['only_in_a']} | "
                         f"{v['only_in_b']} | {d} | {ci} |")
        lines.append("")
    if not report["arms"]:
        lines.append("No records of this mode.")
    return "\n".join(lines).rstrip() + "\n"


def parse_now(s: Optional[str]) -> datetime:
    return parse_utc(s) if s else datetime.now(timezone.utc)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``score``: 0 at least one record was scored, 1 nothing could be scored (yet), 2 usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method score", description="Score forecast records.")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--records", required=True, nargs="+", help="records.jsonl file(s)")
    ap.add_argument("--targets", required=True, nargs="+", help="targets.jsonl file(s) or bank folder(s)")
    ap.add_argument("--leaks", nargs="+", help="leak-scan report(s); required for hidden_price and stale_anchor")
    ap.add_argument("--allow-unscanned", action="store_true", help="keep records without a leak scan in the primary slice")
    ap.add_argument("--resolutions", nargs="+", default=[], help="JSONL {task_id, kind, value, resolved_at}")
    ap.add_argument("--batches", nargs="+", help="the batch folder(s) of these records: count the tasks asked and those "
                                                 "without a record (M4-S1)")
    ap.add_argument("--batch-banks", nargs="+", help="the bank folder of each --batches folder, in the same order: its tasks that "
                                                     "were never started count as asked and missing (56-S5)")
    ap.add_argument("--out", help="write the full report (JSON)")
    ap.add_argument("--md", help="write the markdown table")
    ap.add_argument("--now", help="UTC time to score at (default: the clock)")
    ap.add_argument("--boots", type=int, default=BOOTS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pull-time", help="the pull's UTC timestamp: with --late-hours, later records are late (D-96.2)")
    ap.add_argument("--late-hours", type=float, help="a record finishing more than this many hours after --pull-time is late "
                                                     "(the pilot: 10)")
    try:
        args = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    if (args.pull_time is None) != (args.late_hours is None):
        print("error: --pull-time and --late-hours go together", file=sys.stderr)
        return 2
    if args.batch_banks and not args.batches:
        print("error: --batch-banks needs --batches", file=sys.stderr)
        return 2
    if args.mode != "forecast" and not args.leaks and not args.allow_unscanned:
        print("error: this mode needs --leaks (run leak-scan first), or --allow-unscanned", file=sys.stderr)
        return 2
    try:
        records, bad = load_records(args.records)
        report = score(records, TargetIndex.load(args.targets), args.mode, load_leaks(args.leaks) if args.leaks else None,
                       load_resolutions(args.resolutions), parse_now(args.now), args.allow_unscanned, args.boots, args.seed,
                       load_batches(args.batches, args.batch_banks) if args.batches else None,
                       parse_utc(args.pull_time) if args.pull_time else None, args.late_hours)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    report["invalid_records"] = bad
    md = to_markdown(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
    print(md if args.out else json.dumps(report, indent=1))
    for b in bad:
        print(f"warning: {b['file']}:{b['line']} is not a valid record: {b['error']}", file=sys.stderr)
    return 0 if any(layer["rows"] for a in report["arms"].values() for layer in a.values()) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
