"""Step 3 of the "How a model learns" page: every number that is not already in the film.

    python scripts/learn/measure.py tiny --out E:/priced-in-pc/model_data/learn/measured_tiny.json
    python scripts/learn/measure.py qwen --out E:/priced-in-pc/model_data/learn/measured_qwen.json

`tiny` looks at the trained tiny networks: simple tables of counts as yardsticks, one weight and its slope, one step for all
weights, the map of the letters, and 500 written titles. It runs on the processor in a few minutes and needs no graphics card.

`qwen` reads the stored logs and reports of the real fine-tuning runs. It opens training logs, training-period forecasts and
published result files. It never opens a prediction or a truth of the TUNE set, and for C2 to C5 it reads the training log only.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from tiny_transformer import END, Alphabet, TinyTransformer, average_loss, loss_of, make_batch, write

HOME = Path("E:/priced-in-pc")
LEARN = HOME / "model_data/learn"


# --- the tiny network ---------------------------------------------------------------------------------------------------

def load(run: str, step: int, film: dict) -> TinyTransformer:
    net = TinyTransformer(**film["settings"])
    net.load_state_dict(torch.load(LEARN / run / "weights" / f"step{step:05d}.pt", weights_only=True))
    return net.eval()


def table_of_counts(learn: list[str], test: list[str], back: int, symbols: int) -> float:
    """The cost per letter of a plain table: how often did each letter follow the last `back` letters?

    A beginning that was never seen falls back on a shorter one (each length adds its counts to the guess of the shorter one).
    """
    follow = [collections.defaultdict(collections.Counter) for _ in range(back + 1)]
    for t in learn:
        s = "\n" * back + t + "\n"
        for i in range(back, len(s)):
            for n in range(back + 1):
                follow[n][s[i - n: i]][s[i]] += 1
    cost = letters = 0
    for t in test:
        s = "\n" * back + t + "\n"
        for i in range(back, len(s)):
            p = 1 / symbols
            for n in range(back + 1):
                c = follow[n].get(s[i - n: i])
                if c:
                    total, kinds = sum(c.values()), len(c)
                    p = (c[s[i]] + kinds * p) / (total + kinds)
            cost -= math.log(p)
            letters += 1
    return cost / letters


def by_hand(net: TinyTransformer, alphabet: Alphabet, titles: list[list[int]]) -> dict:
    """One weight of the untrained network, its slope measured and calculated, and one plain step for all weights."""
    net = net.double()
    pick = torch.Generator().manual_seed(0)  # the very 64 titles that training step 1 uses
    chosen = torch.randint(len(titles), (64,), generator=pick).tolist()
    batch = [titles[i] for i in chosen]
    seen, comes_next = make_batch(batch)
    loss = loss_of(net(seen), comes_next)
    loss.backward()
    grad = {n: p.grad.clone() for n, p in net.named_parameters()}

    letter = "l"
    row = alphabet.number[letter]
    k = int(grad["output.weight"][row].abs().argmax())  # of the weights that feed the score of "l", the one that matters most
    w = float(net.output.weight[row, k].detach())
    with torch.no_grad():
        inner = net.look(seen)[0]
        asked = comes_next != -100
        x, true = inner[asked], comes_next[asked]  # what goes into the output table at every position, and the true letters
        base = x @ net.output.weight.T

        def loss_at(value: float) -> float:
            s = base.clone()
            s[:, row] += (value - w) * x[:, k]
            return float(-s.log_softmax(-1).gather(-1, true[:, None]).mean())

        p = base.softmax(-1)
        lessons = (p[:, row] - (true == row).double()) * x[:, k]  # one slope per lesson: (probability - was it right) x input
        # the first title that starts with "Will", at the point where "Wil" has been read
        one = next(i for i, t in enumerate(batch) if alphabet.decode(t).startswith("Will"))
        seen_one, _ = make_batch([alphabet.encode("Wil")])
        h = net.look(seen_one)[0][0, -1]
        s = h @ net.output.weight.T
        rest = float(torch.logsumexp(torch.cat([s[:row], s[row + 1:]]), 0))
        curve = [[w + 0.01 * n, loss_at(w + 0.01 * n)] for n in range(-300, 301)]  # one point every 0.01, w itself in the middle
        best = min(curve, key=lambda c: c[1])
        deep_name = "layers.0.attention.query.weight"
        deep = dict(net.named_parameters())[deep_name]
        spot = int(grad[deep_name].abs().argmax())
        i, j = divmod(spot, deep.shape[1])
        start, eps, two = float(deep[i, j]), 1e-3, []
        for v in (start + eps, start - eps):
            deep[i, j] = v
            two.append(float(loss_of(net(seen), comes_next)))
        deep[i, j] = start
        length2 = sum(float((g ** 2).sum()) for g in grad.values())
        walk, before = [], {n: p.clone() for n, p in net.named_parameters()}
        for eta in [0.0] + [10 ** e for e in np.linspace(-2, 2, 49)]:
            for n, q in net.named_parameters():
                q.copy_(before[n] - eta * grad[n])
            walk.append([round(eta, 6), float(loss_of(net(seen), comes_next))])
        for n, q in net.named_parameters():
            q.copy_(before[n])
    return {
        "letter": letter, "inner_number": k + 1, "weight": w, "lessons": int(asked.sum()), "titles": 64,
        "loss": float(loss), "loss_plus": loss_at(w + 0.01), "nudge": 0.01, "slope_measured": (loss_at(w + 0.01) - loss_at(w)) / 0.01,
        "slope_calculated": float(lessons.mean()), "slope_pytorch": float(grad["output.weight"][row, k]),
        "curve": curve, "best": best,
        "one_lesson": {"title": alphabet.decode(batch[one]), "beginning": "Wil", "input": float(h[k]), "p": float(s.softmax(-1)[row]),
                       "score": float(s[row]), "rest": rest, "slope": float((s.softmax(-1)[row] - 1) * h[k])},
        "deep": {"name": deep_name, "row": i, "column": j, "slope_pytorch": float(grad[deep_name][i, j]),
                 "slope_measured": (two[0] - two[1]) / (2 * eps)},
        "all": {"weights": sum(p.numel() for p in net.parameters()), "slope_length_squared": length2, "walk": walk},
    }


GAME = [("Will the FDA app", "r", "aeiloprs"), ("Israeli legislative el", "e", "adeilosu"), ("Will Trump attend another U", "F", ".AEFKSns"),
        ("When will the NYC nurse st", "r", "aeioruyp"), ("Will Elon win his ca", "s", "blmnrstu")]  # held-out titles; eight answers each
ENDINGS = ["Will the Fed cut rates before March 2027", "Fed rate in March 2027"]
SENTENCES = ["Will the Republican party win the governorship in Texas?", "Will the Democratic party win the governorship in Texas?",
             "Will the moon party win the governorship in Texas?"]


@torch.no_grad()
def after(net: TinyTransformer, alphabet: Alphabet, beginning: str) -> torch.Tensor:
    seen, _ = make_batch([alphabet.encode(beginning)])
    return net(seen)[0, -1].softmax(-1)


@torch.no_grad()
def cost_of_text(net: TinyTransformer, alphabet: Alphabet, title: str) -> float:
    seen, comes_next = make_batch([alphabet.encode(title)])
    return float(loss_of(net(seen), comes_next)) * (len(title) + 1)


def neighbours(film: dict, how_many: int = 5) -> dict:
    """Which symbols have the most similar list of 96 numbers? (Cosine: 1 = same direction, 0 = nothing in common.)"""
    symbols, out, own = film["alphabet"], [], []
    for m in film["moments"]:
        t = np.array(m["letter_table"])
        t = t - t.mean(0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        like = t @ t.T - 2 * np.eye(len(t))
        out.append({s: [[symbols[j], round(float(like[i, j]), 3)] for j in np.argsort(-like[i])[:how_many]]
                    for i, s in enumerate(symbols) if s in "aeotwbr01257DRSW?$"})
        letters = [i for i, s in enumerate(symbols) if s.isalpha()]
        pairs = 0
        for i in letters:  # among the other 51 letters, is the closest one the same letter in the other size?
            best = max((j for j in letters if j != i), key=lambda j: like[i, j])
            pairs += symbols[best] == symbols[i].swapcase()
        own.append(pairs)
    return {"closest": out, "own_other_case": own, "letters": len([s for s in symbols if s.isalpha()])}


@torch.no_grad()
def where_layers_look(net: TinyTransformer, alphabet: Alphabet, titles: list[str]) -> list[dict]:
    """The average share of attention on the last four symbols and on the first six, from the 13th symbol on."""
    near, first, n = np.zeros(3), np.zeros(3), 0
    for t in titles:
        seen, _ = make_batch([alphabet.encode(t)])
        shares = net.look(seen)[1]
        for i in range(12, len(t) + 1):
            for layer, share in enumerate(shares):
                row = share[0, :, i].mean(0)
                near[layer] += float(row[i - 3: i + 1].sum())
                first[layer] += float(row[:6].sum())
            n += 1
    return [{"last_four": near[k] / n, "first_six": first[k] / n} for k in range(3)]


def rounded_copy(net: TinyTransformer) -> TinyTransformer:
    """What the page carries: every weight rounded to one of 255 steps, row by row (see build_page.pack)."""
    from build_page import round_row_by_row
    out = TinyTransformer(**net.shape)
    with torch.no_grad():
        for (_, a), (_, b) in zip(net.named_parameters(), out.named_parameters()):
            a = a.float()
            if a.dim() == 2:
                whole, scale = round_row_by_row(a.numpy())
                b.copy_(torch.from_numpy(whole.astype(np.float32) * scale[:, None]))
            else:
                b.copy_(a)
    return out.eval()


def tiny() -> dict:
    data = json.loads((LEARN / "titles.json").read_text(encoding="utf-8"))
    films = {r: json.loads((LEARN / r / "film.json").read_text(encoding="utf-8")) for r in ("main", "memorise")}
    film, alphabet = films["main"], Alphabet(data["alphabet"])
    learn, held = [r["title"] for r in data["train"]], [r["title"] for r in data["held_out"]]
    learn_n, held_n = [alphabet.encode(t) for t in learn], [alphabet.encode(t) for t in held]
    final = load("main", film["steps"], film)
    written = [alphabet.decode(t) for t in write(final, 500, seed=2)]
    real = set(learn) | set(held)
    fresh = [t for t in dict.fromkeys(written) if t not in real]

    def nearest(t: str) -> list:
        best = max(learn, key=lambda r: difflib.SequenceMatcher(None, t, r, autojunk=False).ratio())
        return [best, difflib.SequenceMatcher(None, t, best, autojunk=False).ratio()]

    memorised = load("memorise", films["memorise"]["steps"], films["memorise"])
    small_set = json.loads((LEARN / "memorise" / "film.json").read_text(encoding="utf-8"))["moments"][-1]
    letters = collections.Counter("".join(learn))
    return {
        "counts": data["counts"],
        "tables": {str(n): table_of_counts(learn, held, n, len(alphabet)) for n in range(0, 7)},
        "by_hand": by_hand(load("main", 0, film), alphabet, learn_n),
        "neighbours": neighbours(film),
        "looks": where_layers_look(final, alphabet, held[:300]),
        "game": [{"beginning": b, "answer": t, "options": o, "whole": next(h for h in held if h.startswith(b + t)),
                  "p": {str(s): float(after(load("main", s, film), alphabet, b)[alphabet.number[t]]) for s in (0, 100, film["steps"])},
                  "favourite": [alphabet.symbols[int(i)] for i in after(final, alphabet, b).topk(3).indices]} for b, t, o in GAME],
        "endings": {b: float(after(final, alphabet, b)[alphabet.number["?"]]) for b in ENDINGS},
        "sentences": {t: cost_of_text(final, alphabet, t) for t in SENTENCES},
        "will_the": {c: sum(t.startswith("Will the " + c) for t in learn) for c in ("Democratic", "Republican")},
        "written": {"titles": written, "copies_of_learned": sum(t in set(learn) for t in written), "copies_of_held_out": sum(t in set(held) for t in written),
                    "nearest": {t: nearest(t) for t in fresh[:24]}, "copy_example": next(t for t in written if t in set(learn) and len(t) < 40)},
        "memorised_copies": small_set["copies"],
        "after_wil": {"count": sum(t.startswith("Wil") for t in learn), "with_l": sum(t.startswith("Will") for t in learn)},
        "after_will_t": dict(collections.Counter(t[6] for t in learn if t.startswith("Will T") and len(t) > 6).most_common()),
        "letter_counts": dict(letters.most_common()),
        "rounded": {f"{r}:{s}": [average_loss(load(r, s, films[r]), held_n), average_loss(rounded_copy(load(r, s, films[r])), held_n)]
                    for r, s in (("main", 0), ("main", 100), ("main", film["steps"]), ("memorise", films["memorise"]["steps"]))},
        "memorised_check": average_loss(memorised, held_n),
    }


# --- the real model -----------------------------------------------------------------------------------------------------

def lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_step(path: Path) -> list[dict]:
    """A run that was stopped and went on from a checkpoint logged some steps twice: the later line counts."""
    rows = {r["step"]: r for r in lines(path)}
    return [rows[s] for s in sorted(rows)]


def whole_groups(rows: list[dict], key: str, size: int = 25) -> list[list[float]]:
    """Average of each full group of `size` steps, placed at its middle (a rest that does not fill a group is left out)."""
    v = [r[key] for r in rows]
    return [[i + (size + 1) / 2, float(np.mean(v[i: i + size]))] for i in range(0, len(v) - size + 1, size)]


def at_commit(repo: Path, commit: str, path: str) -> dict:
    return json.loads(subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True, check=True).stdout)


def how_far_moved(adapter: Path, base: Path) -> dict:
    """How far fine-tuning moved each table of weights, as a share of its own size: |change| / |table|."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale, part, moved, trained = config["lora_alpha"] / config["r"], load_file(adapter / "adapter_model.safetensors"), {}, 0
    files = [safe_open(f, "pt") for f in sorted(base.glob("*.safetensors"))]
    where = {k: f for f in files for k in f.keys()}
    for name in part:
        trained += part[name].numel()
        if ".lora_A." not in name:
            continue
        change = scale * part[name.replace(".lora_A.", ".lora_B.")].float() @ part[name].float()
        plain = name.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")
        table = where[plain].get_tensor(plain).float()
        layer = int(plain.split("layers.")[1].split(".")[0])
        moved.setdefault(plain.split(".")[-2], {})[layer] = float(change.norm() / table.norm())
    whole = sum(math.prod(f.get_slice(k).get_shape()) for f in files for k in f.keys() if k != "lm_head.weight")
    # (Qwen's output table is its input table used again; the file holds it twice and we count it once.)
    return {"by_part": {k: [v[i] for i in sorted(v)] for k, v in moved.items()}, "trained_numbers": trained, "all_numbers": whole}


def moves_out_of_fold(d: Path) -> dict:
    """C1's forecasts for training-period questions that the forecasting copy had not learned from (three copies, each without a
    third of the events), against the price seven days later. Descriptive."""
    want = {r["task_id"]: r for r in lines(d / "dataset.jsonl") if r["split"] == "train"}
    rows = []
    for i in range(3):
        for r in lines(d / f"v1_17b_soft_realised_oof{i}" / f"oof_fold{i}.jsonl"):
            w = want[r["task_id"]]
            rows.append((w["b"], r["p"], w["target_p"], w["event_id"]))
    b, p, t = (np.array([r[i] for r in rows]) for i in range(3))
    events = np.array([r[3] for r in rows])
    right = (np.sign(p - b) == np.sign(t - b)).astype(float)
    names, index = np.unique(events, return_inverse=True)
    n, s = np.bincount(index), np.bincount(index, weights=right)
    rng = np.random.default_rng(20261223)
    draws = rng.integers(0, len(names), (2000, len(names)))
    share = s[draws].sum(1) / n[draws].sum(1)

    def kl(q):
        y, q = np.clip(t, 0.01, 0.99), np.clip(q, 0.01, 0.99)
        return float(np.mean(y * np.log(y / q) + (1 - y) * np.log((1 - y) / (1 - q))))
    pick = np.random.default_rng(1).permutation(len(b))[:700]
    return {"questions": len(b), "events": len(names), "average_move": float(abs(p - b).mean()), "average_needed": float(abs(t - b).mean()),
            "largest_move": float(abs(p - b).max()), "right_direction": float(right.mean()),
            "right_direction_95": [float(v) for v in np.percentile(share, [2.5, 97.5])],
            "kl_reference": kl(b), "kl_model": kl(p), "points": [[round(float(t[i] - b[i]), 3), round(float(p[i] - b[i]), 3)] for i in pick]}


def three_questions(d: Path) -> list[dict]:
    """Three training rows as the model sees them, with the forecast of the copy that had not learned from them."""
    train = [r for r in lines(d / "dataset.jsonl") if r["split"] == "train"]
    forecast = {r["task_id"]: r["p"] for i in range(3) for r in lines(d / f"v1_17b_soft_realised_oof{i}" / f"oof_fold{i}.jsonl")}
    out = []
    for n in (1, 1800, 2160):  # the first row, and two more that are easy to read
        r = train[n - 1]
        shown = json.loads(r["prompt"].split("\n\n", 1)[1])
        out.append({"row": n, "question": shown["question"], "date": shown["as_of_date"], "clues": [[c["question"], c["price"]] for c in shown["clues"]],
                    "reference": r["b"], "week_later": r["target_p"], "model": forecast[r["task_id"]]})
    return out


def qwen() -> dict:
    ddata, c25, old = HOME / "priced-in-ddata", HOME / "priced-in-c25/runs/qwen_c", HOME / "priced-in/runs/g1g2"
    c1_dir = ddata / "runs/distill_data/v1_17b_soft_realised"
    c1, manifest = by_step(c1_dir / "train_log.jsonl"), json.loads((c1_dir / "run_manifest.json").read_text())
    report = at_commit(ddata, "f595632", "eval/qwen_train1/c1_tune_eval.json")
    probe = json.loads((ddata / "eval/qwen_test/probe_base.json").read_text())
    g1, g2 = (json.loads(Path(__file__).resolve().parents[2].joinpath(f"eval/results/train-v1/{g}-dev.json").read_text())["summary"]["overall"] for g in ("G1", "G2"))
    practice = lines(old / "grpo/grpo_steps.jsonl")
    copying = [{"step": r["step"], "copy": 100 * r["families"].get("copy", 0) / r["completions"]} for r in practice]
    others = {}
    for c in ("C2", "C3", "C4", "C5"):
        rows = by_step(c25 / c / "main/train_log.jsonl")
        m = json.loads((c25 / c / "main/run_manifest.json").read_text())
        others[c] = {"steps": len(rows), "loss": whole_groups(rows, "loss"), "rows": m["rows_used"], "seconds": m["wall_seconds"],
                     "model": "4B" if "4B" in m["model_path"] else "1.7B", "target": m["config"]["target_mode"]}
    epoch = len(c1) / 2
    return {
        "c1": {"steps": len(c1), "rows": manifest["rows_used"], "seconds": manifest["wall_seconds"], "extra_loss": whole_groups(c1, "kl"),
               "each_step": [round(r["kl"], 4) for r in c1], "loss": whole_groups(c1, "loss"),
               "first_pass": float(np.mean([r["kl"] for r in c1 if 25 < r["step"] <= epoch])),
               "second_pass": float(np.mean([r["kl"] for r in c1 if r["step"] > epoch])),
               "last_50": float(np.mean([r["kl"] for r in c1[-50:]])), "first_25": float(np.mean([r["kl"] for r in c1[:25]]))},
        "c1_result": {"n": report["tune"]["n"], "events": report["tune"]["events"], "mean_kl": report["tune"]["mean_kl"],
                      "vs_reference": report["tune"]["vs_B"], "raw_vs_reference": report["tune"]["raw_vs_B"], "vs_old_formula": report["tune"]["vs_v1.2"],
                      "shrink": report["tune"]["lam"]},
        "three_questions": three_questions(ddata / "runs/distill_data"),
        "c1_moves": moves_out_of_fold(ddata / "runs/distill_data"),
        "c1_weights": how_far_moved(c1_dir / "final", Path(manifest["model_path"])),
        "untouched_probe": {k: probe["sets"]["post_cutoff"][k] for k in ("auc", "lo", "hi", "items", "yes", "no")},
        "imitation": {"loss": [[r["step"], r["loss"]] for r in lines(old / "sft/sft_steps.jsonl") if "loss" in r], "vs_formula": g1["vs_heuristic"], "valid": g1["valid_rate"],
                      "copy_share": g1["share_copy_any"], "mean_kl": g1["mean_kl"]},
        "sft_rows": sum(1 for _ in open(HOME / "priced-in/runs/sft/train_v1_d32/final_k20/sft_final.jsonl", encoding="utf-8")),
        "practice": {"reward": whole_groups(practice, "reward_mean"), "copying": whole_groups(copying, "copy"), "steps": len(practice),
                     "vs_formula": g2["vs_heuristic"], "copy_share": g2["share_copy_any"], "mean_kl": g2["mean_kl"]},
        "not_scored": others,
    }


def outcome() -> dict:
    """Attempt 4: the stored tuning results of the ladder of TRAINING_PLAN.md, and the reward curves. It takes no look: every number
    is in the ledger or in a done.json already. Nothing of the locked test is read."""
    root = HOME / "model_data"
    look = {r["config"]: r for r in lines(root / "looks.jsonl") if r["dataset"] == "07ecc5af"}
    done = {c: json.loads(p.read_text(encoding="utf-8")) for c in look if (p := root / "runs/07ecc5af" / c / "done.json").exists()}

    def against(c: str, other: str) -> dict:
        return {k: done[c]["against"][other][k] for k in ("diff", "lo", "hi")}
    seeds = [c for c in ("G2", "G2-s1", "G2-s2") if c in look and done[c]["status"] == "ok"]
    brier = {c: r["official"]["brier"] for c, r in look.items()}
    curves = {}
    for c in ("G1", "G2"):
        steps: dict = {}
        for r in lines(root / "runs/07ecc5af" / c / "answers.jsonl"):
            steps.setdefault(r["step"], []).append(r["reward"])
        curves[c] = whole_groups([{"step": s, "reward": float(np.mean(v))} for s, v in sorted(steps.items())], "reward")
    # all three seeds: the mean of their errors, written by scripts/outcome_model/seeds.py on branch outcome-night (the ledger already has every look)
    g2 = {"g2_vs_untrained": against("G2", "U3"), "g2_vs_formula": against("G2", "B1")}
    if len(seeds) == 3:
        three = json.loads((root / "learn/g2_seeds.json").read_text(encoding="utf-8"))
        assert set(three["seeds"]) == set(seeds)
        g2 = {name: {k: three["against"][c]["mean"][k] for k in ("diff", "lo", "hi")} for name, c in (("g2_vs_untrained", "U3"), ("g2_vs_formula", "B1"))}
    train = done["G2"]["training"]
    trained = [c for c in ("T1", "T2", "T3", "T4", "T5", "T6", "G1", *seeds)]
    old = {c: at_commit(HOME / "priced-in-sels2", "cc1971c", f"eval/qwen_select/{c}_tune_eval.json")["tune"]["vs_B"] for c in ("C2", "C3", "C4", "C5")}
    return {"events": 875, "questions": look["B1"]["official"]["n"], "clusters": done["G2"]["against"]["B1"]["clusters"], "yes": look["B1"]["official"]["yes_rate"],
            "practised_on": train["questions"], "seconds": train["sum_step_s"], "brier": brier, "curves": curves, "seeds": len(seeds), "seed_scores": [brier[c] for c in seeds],
            "g2_mean": float(np.mean([brier[c] for c in seeds])), **g2,
            "g1_vs_formula": against("G1", "B1"),
            # both are in the ledger already; written by implied.outcome_model.looks.compare(G1, U7) on branch outcome-night
            "g1_vs_untrained": {k: json.loads((root / "learn/g1_minus_u7.json").read_text())[k] for k in ("diff", "lo", "hi")}, "t2_vs_formula": against("T2", "B1"), "best_trained": min(brier[c] for c in trained),
            "looks": len(look), "vs_formula": {c: against(c, "B1") for c in ("U7", "G1", "U3", "G2", "T2", "T4") if "B1" in done[c].get("against", {})}, "older": old}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tiny", "qwen", "outcome"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    out = {"tiny": tiny, "qwen": qwen, "outcome": outcome}[a.what]()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
