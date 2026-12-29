"""Step 2 of the "How a model learns" page: train the tiny network and film it.

`tiny_transformer.py` does all the learning. This file only looks in at chosen moments (often at the beginning, where most
things change) and writes down what it sees: the loss on titles it learns from and on titles it never saw, what it writes, how
it would go on after a few fixed beginnings, its table of letters, who looks at whom, and the weights themselves.

    python scripts/learn/train_film.py --run main     --out E:/priced-in-pc/model_data/learn/main
    python scripts/learn/train_film.py --run memorise --out E:/priced-in-pc/model_data/learn/memorise

It is made for the GPU queue: it saves when asked to stop, and the same command goes on from there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

from tiny_transformer import Alphabet, TinyTransformer, average_loss, make_batch, train, write

try:  # present when the GPU queue runs this file
    from gpuq_job import STOPPED, progress, should_stop
except ImportError:
    STOPPED = 75

    def progress(text):
        print(text, flush=True)

    def should_stop():
        return False

MOMENTS = [0, 1, 2, 3, 5, 8, 12, 17, 25, 35, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1100, 1500, 2000, 2700, 3500, 4500, 6000]
SETTINGS = dict(width=96, heads=4, layers=3, longest=96, drop=0.2)
RUNS = {
    "main": dict(steps=6000, titles=None, moments=MOMENTS),
    "memorise": dict(steps=6000, titles=200, moments=MOMENTS),  # the same network with only 200 titles to learn from
}
BEGINNINGS = ["", "W", "Wi", "Will ", "Will the Fe", "Will Trump ", "Who will win the 2026 ", "Highest temperature in ", "Will the U"]
WATCHED = "Will Elon win his case against OpenAI?"  # a held-out title: its letters are filmed one by one
SAMPLES, COPY_TEST = 8, 500


def words(titles) -> set[str]:
    return {w for t in titles for w in re.findall(r"[A-Za-z]{3,}", t)}


@torch.no_grad()
def look_in(net, alphabet, learn, learn_check, held_out, known_words, real_titles) -> dict:
    device = next(net.parameters()).device
    net.eval()
    written = [alphabet.decode(t) for t in write(net, COPY_TEST, seed=1)]
    found = [w for t in written for w in re.findall(r"[A-Za-z]{3,}", t)]
    next_letter = {}
    for b in BEGINNINGS:
        seen, _ = make_batch([alphabet.encode(b)])
        next_letter[b] = [round(p, 6) for p in net(seen.to(device))[0, -1].softmax(-1).tolist()]
    seen, comes_next = make_batch([alphabet.encode(WATCHED)])
    scores = net(seen.to(device))[0].log_softmax(-1).cpu()
    _, shares = net.look(seen.to(device))
    return {
        "loss_learned_titles": average_loss(net, learn_check),
        "loss_held_out": average_loss(net, held_out),
        "written": written[:SAMPLES],
        "copies": sum(t in real_titles for t in written), "written_count": len(written),
        "different": len(set(written)),
        "real_words": sum(w in known_words for w in found), "words": len(found),
        "next_letter": next_letter,
        "watched_cost": [round(float(-scores[i, c]), 5) for i, c in enumerate(comes_next[0].tolist())],
        "letter_table": [[round(v, 4) for v in row] for row in net.letter.weight.tolist()],
        "attention": [[[[round(v, 4) for v in row[: i + 1]] for i, row in enumerate(head)] for head in layer[0].tolist()]
                      for layer in shares],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RUNS, required=True)
    ap.add_argument("--titles", default="E:/priced-in-pc/model_data/learn/titles.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, run = Path(a.out), RUNS[a.run]
    (out / "weights").mkdir(parents=True, exist_ok=True)
    text = Path(a.titles).read_text(encoding="utf-8")
    data = json.loads(text)
    alphabet = Alphabet(data["alphabet"])
    train_titles = [r["title"] for r in data["train"]]
    if run["titles"]:
        chosen = torch.randperm(len(train_titles), generator=torch.Generator().manual_seed(7))[: run["titles"]].tolist()
        train_titles = [train_titles[i] for i in chosen]
    learn = [alphabet.encode(t) for t in train_titles]
    check = learn if len(learn) <= 700 else [learn[i] for i in torch.randperm(len(learn), generator=torch.Generator().manual_seed(8))[:700].tolist()]
    held_out = [alphabet.encode(r["title"]) for r in data["held_out"]]
    known, real = words(r["title"] for r in data["train"] + data["held_out"]), set(train_titles)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = TinyTransformer(len(alphabet), **SETTINGS).to(device)
    film = {"run": a.run, "settings": net.shape, "weights": sum(p.numel() for p in net.parameters()), "steps": run["steps"],
            "titles_learned": len(learn), "titles_held_out": len(held_out), "titles_checked": len(check), "alphabet": data["alphabet"],
            "titles_sha256": hashlib.sha256(text.encode()).hexdigest(), "watched": WATCHED, "batch": 64,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "torch": torch.__version__,
            "moments": [], "loss_each_step": [], "seconds": 0.0}
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05, betas=(0.9, 0.99))
    start, saved = 0, out / "checkpoint.pt"
    if saved.exists():
        c = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(c["net"])
        optimiser.load_state_dict(c["optimiser"])
        torch.set_rng_state(c["rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(c["rng_gpu"].cpu())
        start, film = c["step"], json.loads((out / "film_so_far.json").read_text(encoding="utf-8"))
        progress(f"going on from step {start}")

    def film_moment(step):
        rng = torch.get_rng_state()
        shot = {"step": step, **look_in(net, alphabet, learn, check, held_out, known, real)}
        torch.set_rng_state(rng)
        film["moments"].append(shot)
        torch.save({k: v.cpu().clone() for k, v in net.state_dict().items()}, out / "weights" / f"step{step:05d}.pt")
        progress(f"{a.run} step {step}: learned {shot['loss_learned_titles']:.3f}, held-out {shot['loss_held_out']:.3f}, {shot['written'][0]!r}")

    began, before = time.time(), film["seconds"]

    def each_step(step, loss, opt):
        film["loss_each_step"].append(round(float(loss.detach()), 5))
        if step in run["moments"]:
            film_moment(step)
        if step % 50 == 0 and step < run["steps"] and should_stop():
            film["seconds"] = before + time.time() - began
            torch.save({"net": net.state_dict(), "optimiser": opt.state_dict(), "step": step, "rng": torch.get_rng_state(),
                        "rng_gpu": torch.cuda.get_rng_state() if device == "cuda" else torch.zeros(1)}, saved)
            (out / "film_so_far.json").write_text(json.dumps(film), encoding="utf-8")
            sys.exit(STOPPED)

    if start == 0:
        film_moment(0)
    train(net, learn, run["steps"], batch=64, start=start, optimiser=optimiser, each_step=each_step)
    film["seconds"] = round(before + time.time() - began, 1)
    (out / "film.json").write_text(json.dumps(film, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
