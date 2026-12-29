"""How many (target, candidate) pairs would need labelling on train, and how many an LLM would really have to see.

    python scripts/label_bakeoff/pair_universe.py

(a) unique pairs over every train task's k = 20 context (Polymarket; ``pm.db``, train task file only);
(b) pairs the rules contestant labels structural;
(c) pairs an embedding filter would drop as unrelated. all-MiniLM-L6-v2 (cached; mean pooling, L2-normalised, 256
    tokens). The threshold is the lowest similarity of any referee-labelled answer key (either referee says
    EQUIVALENT or BOUND) among the 500 sampled pairs, so none of them is dropped; pairs strictly below it go.
    Rules-labelled pairs are never dropped. Primary text: market title and event title (fixed before looking);
    title only and title + event + rules are reported as variants;
(d) what is left: a - b - c.

No price is used except inside ``build_context`` (through ``world.View``), and no outcome is read.
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter

import numpy as np

os.environ["HF_HOME"] = r"E:\priced-in-pc\hf-cache"
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules  # noqa: E402
from bake_common import ANSWER_KEY, OUT, SAMPLE, check_db, load_train, open_world, read_json, write_json  # noqa: E402
from metrics import REFEREES, load_all  # noqa: E402

from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VARIANTS = ("title+event", "title", "title+event+rules")  # the first is the primary


def text(m, variant: str) -> str:
    s = m.title
    if variant != "title":
        s += " | " + (m.raw or {}).get("event_title", "")
    if variant == "title+event+rules":
        s += " | " + " ".join(m.rules.split())[:600]
    return s


def embed(texts: list, tok, model) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 128):
            enc = tok(texts[i:i + 128], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)
            v = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    check_db("before")
    t0 = time.time()
    world = open_world()
    tasks = load_train()
    first_as_of: dict = {}
    slots = 0
    for n, task in enumerate(tasks, start=1):
        ctx = build_context(world, task, k=20)
        slots += len(ctx.candidates)
        for c in ctx.candidates:
            key = (task.target_id, c.market_id)
            first_as_of[key] = min(first_as_of.get(key, task.as_of), task.as_of)
        if n % 1000 == 0:
            print(f"{n}/{len(tasks)} contexts, {len(first_as_of)} unique pairs [{time.time() - t0:.0f}s]", flush=True)
    pairs = list(first_as_of)
    why = [rules.label(world, t, c, first_as_of[(t, c)]) for t, c in pairs]
    structural = np.array([lab is not None for lab, _ in why])

    sample = read_json(SAMPLE)
    labels, _ = load_all(sample)
    targets = {t["key"]: t for t in sample["targets"]}
    task_target = {t.task_id: t.target_id for t in tasks}
    spairs = [(task_target[targets[p["target"]]["task_id"]], p["candidate_id"]) for p in sample["pairs"]]
    missing = [s for s in spairs if s not in first_as_of]
    if missing:
        raise SystemExit(f"{len(missing)} sampled pairs are not in the train universe")
    ref = {r: [labels[r][p["pair_id"]]["label"] for p in sample["pairs"]] for r in REFEREES}
    key = np.array([any(ref[r][i] in ANSWER_KEY for r in REFEREES) for i in range(len(spairs))])
    both_rest = [ref["opus"][i] if ref["opus"][i] == ref["sol"][i] else "disputed" for i in range(len(spairs))]

    ids = sorted({m for p in pairs for m in p})
    at = {m: i for i, m in enumerate(ids)}
    left = np.array([at[a] for a, _ in pairs]), np.array([at[b] for _, b in pairs])
    sleft = np.array([at[a] for a, _ in spairs]), np.array([at[b] for _, b in spairs])
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    filters = {}
    for v in VARIANTS:
        e = embed([text(world.markets[m], v) for m in ids], tok, model)
        sim = (e[left[0]] * e[left[1]]).sum(1)
        ssim = (e[sleft[0]] * e[sleft[1]]).sum(1)
        keys = np.sort(ssim[key])
        thr = float(keys[0])
        below = sim < thr
        dropped = below & ~structural
        sdrop = ssim < thr
        w = np.array([p["w_slot"] for p in sample["pairs"]])
        filters[v] = {
            "threshold": thr, "second_lowest_key_similarity": float(keys[1]), "n_sample_keys": int(key.sum()),
            "c_below_threshold": int(below.sum()), "c_below_but_rules_labelled": int((below & structural).sum()),
            "c_dropped": int(dropped.sum()), "d_left_for_llm": int((~structural & ~dropped).sum()),
            "sample_dropped": int(sdrop.sum()), "sample_dropped_by_referees": dict(Counter(
                both_rest[i] for i in range(len(spairs)) if sdrop[i])),
            "sample_clues_lost": {r: [int(sum(sdrop[i] and ref[r][i] == "CLUE" for i in range(len(spairs)))),
                                      int(sum(ref[r][i] == "CLUE" for i in range(len(spairs))))] for r in REFEREES},
            "sample_weighted_share_dropped": float(w[sdrop].sum() / w.sum())}
        print(v, filters[v], flush=True)
    targets_n = len({a for a, _ in pairs})
    out = {"train_tasks": len(tasks), "context_slots": slots, "a_unique_pairs": len(pairs),
           "unique_targets": targets_n, "unique_markets": len(ids),
           "pairs_with_sports_candidate": int(sum(is_sports(world.markets[c]) for _, c in pairs)),
           "b_rules_structural": int(structural.sum()),
           "b_by_reason": dict(Counter(w_.split(":")[0] for lab, w_ in why if lab is not None)),
           "b_by_label": dict(Counter(lab for lab, _ in why if lab is not None)),
           "filters": filters, "primary_filter": VARIANTS[0], "embedding_model": MODEL,
           "kalshi": "not counted: kalshi.db is out of bounds for this task and no Kalshi train task file exists",
           "seconds": round(time.time() - t0)}
    check_db("after")
    write_json(os.path.join(OUT, "pair_universe.json"), out)
    print({k: v for k, v in out.items() if k != "filters"}, flush=True)


if __name__ == "__main__":
    main()
