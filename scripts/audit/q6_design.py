"""Q6 numbers: what a per-event cap does to the train set and to the SFT file (counts only; nothing is trained). TRAIN ONLY."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, RUNS, STRATA, check_db, out_json  # noqa: E402
from cand_matrix import Table, load_rows  # noqa: E402

import numpy as np  # noqa: E402

RHO = 0.1337  # rho_boot of per-task v1.2 KL, overall, from q1_q3.json (effective_sample_size.overall)


def stats(ev_list):
    c = Counter(ev_list)
    n = sum(c.values())
    m_eff = sum(v * v for v in c.values()) / n
    deff = 1 + (m_eff - 1) * RHO
    return {"tasks": n, "events": len(c), "m_eff": m_eff, "deff_at_rho_0.134": deff, "n_eff": n / deff}


def main() -> None:
    before = check_db()
    T = Table(load_rows())
    rng = np.random.default_rng(0)
    out = {"label": "TRAIN ONLY, counts only (nothing trained). Per-event cap = keep at most `cap` tasks per event (seeded random).",
           "rho": RHO, "uncapped": stats(T.ev), "caps": {}}
    ev_idx = {}
    for i, e in enumerate(T.ev):
        ev_idx.setdefault(e, []).append(i)
    for cap in (3, 5, 8, 10, 15, 20, 30):
        keep = []
        for e, idx in ev_idx.items():
            keep += list(rng.permutation(idx)[:cap])
        keep = np.array(sorted(keep))
        out["caps"][str(cap)] = {**stats([T.ev[i] for i in keep]), "stratum_mix": {s: int((T.st[keep] == s).sum()) for s in STRATA}}
    sft = [json.loads(x) for x in open(RUNS / "sft_exec.jsonl", encoding="utf-8")]
    idx = {r["task_id"]: i for i, r in enumerate(T.rows)}
    out["sft_current"] = {**stats([T.ev[idx[s["task_id"]]] for s in sft]), "stratum_mix": dict(Counter(s["stratum"] for s in sft))}
    out["events_per_stratum"] = {s: len({T.ev[i] for i in np.flatnonzero(T.st == s)}) for s in STRATA}
    out["tasks_per_event_by_stratum_median"] = {s: float(np.median(list(Counter([T.ev[i] for i in np.flatnonzero(T.st == s)]).values()))) for s in STRATA}
    out["pm_db_sha256_before"], out["pm_db_sha256_after"] = before, check_db()
    out_json(EVAL / "q6_design.json", out)
    print(json.dumps({k: out[k] for k in ("uncapped", "caps", "sft_current", "events_per_stratum")}, indent=1))


if __name__ == "__main__":
    main()
