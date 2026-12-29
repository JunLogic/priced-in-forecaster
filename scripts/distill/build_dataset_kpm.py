"""Training data of candidates C3 and C5 (eval/qwen_test/candidates.json, D-73): the Kalshi dataset (TRAIN + TUNE,
Prompt 30) followed by the Polymarket TRAIN rows (Prompt 28 contexts, built by Prompt 30's build_dataset_pm.py).

No truth is read here: both inputs already carry their TRAIN targets; TUNE rows stay without one. Both input hashes are
checked against Prompt 30's report; the concatenation goes through ``implied.distill.data.concat_rows`` (venue checks,
no event in both venues, then the full loader guard: windows and seal, TRAIN/TUNE event-disjointness, D-54 events and
market ids in every prompt). Every row keeps its own ``b`` (Polymarket rows: the v1.2 Polymarket B, D-73 item 10).
The output is written once (refuses an existing file) with a report next to it.

    python -I scripts/distill/build_dataset_kpm.py --kalshi <dataset.jsonl> --pm <dataset_pm.jsonl> \
        --out runs/qwen_c/data/dataset_kpm.jsonl --report eval/qwen_c2c5/dataset_kpm.report.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import implied  # noqa: E402
from implied.distill import data as D  # noqa: E402
from implied.distill.manifest import sha256_file  # noqa: E402

KALSHI_SHA256 = "35dbc72bf46a2f6e35552f8191ec02d1dd78ca9173effdc81ade992935f8b0f1"  # Prompt 30 dataset.jsonl
PM_SHA256 = "cc5ca0b02074508bcce1b790982945043f4fbd1f4fcc64bfb9b9b711ab4d5858"  # Prompt 30 dataset_pm.jsonl


def build(kalshi_path, pm_path, out_path, *, kalshi_sha=KALSHI_SHA256, pm_sha=PM_SHA256) -> dict:
    out_path = Path(out_path)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; it is written once")
    got = {"kalshi": sha256_file(kalshi_path), "polymarket": sha256_file(pm_path)}
    for name, want in (("kalshi", kalshi_sha), ("polymarket", pm_sha)):
        if want and got[name] != want:
            raise SystemExit(f"{name} input hash {got[name]} is not the expected {want}")
    k = D.load_rows(kalshi_path, require_targets=False)
    p = D.load_rows(pm_path)
    rows = D.concat_rows(k, p)
    sha = D.write_rows(rows, out_path)
    D.load_rows(out_path)  # read back through the full guard, TRAIN targets required
    train = [r for r in rows if r["split"] == "train"]
    rep = {"out": str(out_path), "sha256": sha256_file(out_path), "rows_sha256": sha, "inputs": {
        "kalshi": {"file": str(kalshi_path), "sha256": got["kalshi"], "rows": len(k)},
        "polymarket": {"file": str(pm_path), "sha256": got["polymarket"], "rows": len(p)}},
        "rows": len(rows), "by_split_venue": {f"{s}/{v}": n for (s, v), n in sorted(collections.Counter(
            (r["split"], D.venue(r)) for r in rows).items())},
        "train_events": {v: len({r["event_id"] for r in train if D.venue(r) == v}) for v in ("kalshi", "polymarket")},
        "b_by_venue_stratum": {f"{v}/{s}": b for v, s, b in sorted({(D.venue(r), r["stratum"], r["b"]) for r in rows})},
        "guards": "concat_rows + load_rows (windows, seal D-49, TRAIN/TUNE event-disjoint, D-54 events and market ids, "
                  "sports D-48, duplicate task ids, no event in both venues)",
        "implied": implied.__file__}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalshi", required=True)
    ap.add_argument("--pm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    rep = build(a.kalshi, a.pm, a.out)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
