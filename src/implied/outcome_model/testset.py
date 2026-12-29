"""Forecasts for the test QUESTIONS, made before the one look and without any way to the answers (amendment 6).

``make(data, group)`` runs in the GPU queue and writes one file of forecasts per method to ``runs\\<version>\\TEST``. ``derive``
adds, on the CPU, the methods that are sums of others (calibrations, the stack, the average). ``check_on_tuning`` repeats those
sums on the tuning rows and compares them with what was scored there; it reads no answer. ``freeze`` writes TEST_FREEZE.json.
Nothing here imports a loader for answers of the test: ``data.load_labels`` refuses that split.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Optional

from . import baselines as B, calibrate, data as D, ladder as G, looks as L
from .messages import clip
from .models import load, progress, read_jsonl, write_json

__all__ = ["GROUPS", "make", "derive", "check_on_tuning", "freeze"]

GROUPS = {"cpu": ("B0", "B1", "B2", "B3", "B4", "constant"), "core": ("U3", "G2", "G2-s1", "G2-s2"), "u3": ("U3",),
          "direct": ("U2", "U4", "T1", "T2", "T3", "T4", "T5", "T6"), "small": ("U7", "G1"), "headlines": ("HT",), "ollama": ("U5",)}
GRPO_SIZE = {"G1": "1.7b", "G2": "4b", "G2-s1": "4b", "G2-s2": "4b"}
DERIVED = ("C2", "C3", "C4", "C5", "S", "A")


def folder_of(store) -> Path:
    return store.dir / "TEST"


def _write(path: Path, p: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps({"row_id": k, "p": float(v)}, sort_keys=True) + "\n" for k, v in sorted(p.items())),
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def read(path) -> dict:
    return {x["row_id"]: float(x["p"]) for x in read_jsonl(path)}


def _final(path: Path, rows) -> dict:
    """The model's own file with the plan's rule for unreadable answers (the topic's starting rate), not clipped."""
    from .infer import collect

    p = collect(path, rows, raw=True)
    if len(p) != len(rows):
        raise SystemExit(f"{path}: {len(p)} of {len(rows)} forecasts")
    return p


def make(data, group: str, *, news: Optional[str] = None, runs=G.RUNS, ledger=L.LEDGER, device: str = "cuda") -> dict:
    """Forecast the official test rows with every method of a group. Goes on after a stop."""
    from . import infer as I, trainer as T

    store = G.Store(D.version_of(data), runs, ledger)
    out = folder_of(store)
    if D.version_of(data) != store.version or group not in GROUPS:
        raise SystemExit(f"unknown group {group}")
    rows = D.primary(D.load_test_rows(news if group == "headlines" else data))
    if group == "headlines" and {r["row_id"] for r in rows} != {r["row_id"] for r in D.primary(D.load_test_rows(data))}:
        raise D.DataError("the headline build has other test questions")
    has_news = bool(json.loads((Path(data) / "manifest.json").read_text(encoding="utf-8"))["headlines"])
    field = "prompt" if has_news else "prompt_nonews"
    facts, base = {}, {r["row_id"]: float(p) for r, p in zip(rows, B.b1(rows))}
    if group == "cpu":
        if store.baseline()["name"] != "B1":
            raise SystemExit("the frozen baseline is not B1")
        train = D.load_rows(data, "train")
        labels = D.load_labels(data, "train", train)
        y = {k: int(v["outcome"]) for k, v in labels.items()}
        for name in GROUPS["cpu"]:
            if name == "constant":
                rate = sum(r["weight"] * y[r["row_id"]] for r in train) / sum(r["weight"] for r in train)
                p = {r["row_id"]: rate for r in rows}
            else:
                got = {"B0": B.b0, "B1": B.b1}[name](rows) if name in ("B0", "B1") else B.fit_predict(name, train, y, rows)[0]
                p = {r["row_id"]: float(v) for r, v in zip(rows, got)}
            _write(out / f"{name}.jsonl", p)
            facts[name] = len(p)
    for name in () if group == "cpu" else GROUPS[group]:
        raw = out / f"{name}.raw.jsonl"
        raw.parent.mkdir(parents=True, exist_ok=True)
        label = f"test forecasts {name}"
        if len(read_jsonl(raw)) < len(rows):
            if name == "U5":
                I.reasoned_ollama(rows, raw, model="qwen3:8b", field=field, label=label)
            elif name in G.UNTRAINED:
                u = G.UNTRAINED[name]
                lm, tok = load(u.size, device)
                (I.direct if u.readout == "direct" else I.reasoned)(lm, tok, rows, raw, field=field, device=device, label=label)
                del lm
            elif name in GRPO_SIZE:
                from peft import PeftModel

                from implied.distill.manifest import sha256_file

                run = store.folder(name)
                done = json.loads((run / "done.json").read_text(encoding="utf-8"))
                if done["status"] != "ok" or sha256_file(run / "final" / "adapter_model.safetensors") != done["look"]["adapter_sha256"]:
                    raise SystemExit(f"{name}: not finished, or not the weights that were scored on tuning")
                lm, tok = load(GRPO_SIZE[name], device)
                lm = PeftModel.from_pretrained(lm, str(run / "final"))
                I.reasoned(lm, tok, rows, raw, field=field, device=device, label=label)
                del lm
            else:
                T.predict(store.folder(name), rows, raw, anchors=base, device=device, label=label)
            _free(device)
        _write(out / f"{name}.jsonl", _final(raw, rows))
        facts[name] = len(rows)
    d = {"group": group, "methods": facts, "rows": len(rows), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / f"done-{group}.json", d)
    return d


def _free(device: str) -> None:
    import gc

    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def _derived(store, p: dict) -> dict:
    """C2 to C5, S and A from the forecasts of their parts (not clipped), exactly as rungs 3 and 7 made them on tuning."""
    out, keys = {}, sorted(p["U3"])

    def fit(name):
        return json.loads((store.folder(name) / "fit.json").read_text(encoding="utf-8"))

    for u in ("U2", "U3", "U4", "U5"):
        v = calibrate.apply(fit(f"C{u[1]}"), [[p[u][k] for k in keys]])
        out[f"C{u[1]}"] = {k: clip(x) for k, x in zip(keys, v)}
    v = calibrate.apply(fit("S"), [[p[u][k] for k in keys] for u in ("U2", "U3", "U4", store.baseline()["name"])])
    out["S"] = {k: clip(x) for k, x in zip(keys, v)}
    members = store.lines()["A"]["members"]
    parts = {**{m: {k: clip(p[m][k]) for k in keys} for m in members if m in p}, **out}
    from .scoring import logit, sigmoid

    out["A"] = {k: clip(float(sigmoid(sum(float(logit(parts[m][k])) for m in members) / len(members)))) for k in keys}
    return out


def check_on_tuning(data, *, runs=G.RUNS, ledger=L.LEDGER) -> dict:
    """The same sums on the tuning rows against what was scored there: the largest difference per method. Reads no answer."""
    store = G.Store(D.version_of(data), runs, ledger)
    rows = D.primary(D.load_rows(data, "tune"))
    p = {u: _final(store.folder(u) / "tune.jsonl", rows) for u in ("U2", "U3", "U4", "U5")}
    base = store.forecasts("B1")
    p["B1"] = {r["row_id"]: base[r["row_id"]] for r in rows}
    out = {}
    for name, got in _derived(store, p).items():
        scored = store.forecasts(name)
        out[name] = max(abs(got[k] - scored[k]) for k in got)
    if max(out.values()) > 1e-6:
        raise SystemExit(f"the sums differ from what was scored on tuning: {out}")
    return out


def derive(data, *, runs=G.RUNS, ledger=L.LEDGER) -> list:
    check_on_tuning(data, runs=runs, ledger=ledger)
    store = G.Store(D.version_of(data), runs, ledger)
    out = folder_of(store)
    p = {u: read(out / f"{u}.jsonl") for u in ("U2", "U3", "U4", "U5", "B1")}
    for name, got in _derived(store, p).items():
        _write(out / f"{name}.jsonl", got)
    return list(DERIVED)


def freeze(data, locked, commit: str, write, *, runs=G.RUNS, ledger=L.LEDGER) -> dict:
    """TEST_FREEZE.json for the final scorer. The candidate comes from the rule of section 7, not from a choice made here."""
    from implied.distill.manifest import sha256_file

    store = G.Store(D.version_of(data), runs, ledger)
    out, lines = folder_of(store), store.lines()
    if not {"G2", "G2-s1", "G2-s2"} <= set(lines):
        raise SystemExit("G2 has no three scored seeds, so section 7 has to be read again by a person before a candidate is named")
    if {"best-s1", "best-s2"} & set(lines) or any("-s" in c and not c.startswith(("G2", "HT")) for c in lines) or {"HT-s1", "HT-s2"} <= set(lines):
        raise SystemExit("another configuration has three seeds too; compare them by section 7 first")

    def entry(*names):
        return {"files": [{"path": str(out / f"{n}.jsonl"), "sha256": sha256_file(out / f"{n}.jsonl")} for n in names], "calibration": None}

    singles = [n for g in GROUPS.values() for n in g if not n.startswith("G2")] + list(DERIVED)
    z = {"dataset": str(Path(data)), "locked": str(Path(locked)), "rows_test_sha256": D.manifest_hash(data, "rows_test.jsonl"),
         "scorer_commit": commit, "methods": {"G2": entry("G2", "G2-s1", "G2-s2"), **{n: entry(n) for n in singles}},
         "candidate": "G2", "p1_reference": "C3", "p2_reference": store.baseline()["name"], "candidate_is_average": False,
         "beside_p1": ["U3"], "adapters": {n: lines[n]["adapter_sha256"] for n in ("G2", "G2-s1", "G2-s2")}}
    write_json(write, z)
    write = Path(write)
    rows = "\n".join(f"| {n} | {' and '.join(f['sha256'][:16] for f in m['files'])} |" for n, m in z["methods"].items())
    write.with_suffix(".md").write_text(f"""# What the one look at the test will score, frozen before it

Written by `night.py freeze` from `{write.name}`, which holds the full paths and hashes. No answer of the test was read to make it.

- **Candidate** (section 7): {z["candidate"]}, three seeds. Weights: {", ".join(f"{k} `{v[:16]}`" for k, v in z["adapters"].items())}
- **P1, training helps:** against {z["p1_reference"]}, the untrained 4B with its two-number calibration. Shown beside it: {", ".join(z["beside_p1"])}, without the calibration.
- **P2, the model adds something:** against {z["p2_reference"]}, tested only if P1 holds.
- **What P1 may be called:** amendment 7. If the candidate is not clearly better than U3 as well, P1 is reported as passed by the rule, with the sentence that this may come from the reference's bias, and "training helped" is not claimed.
- Dataset `{z["dataset"]}`, test questions `{str(z["rows_test_sha256"])[:16]}`. Scoring code: `{commit}`.
- Every other method is description only (amendment 6, point 2).

| Method | Forecast files (start of the SHA-256) |
|---|---|
{rows}
""", encoding="utf-8", newline="\n")
    return z


def head_commit(root) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()


def say(d) -> None:
    progress(json.dumps(d, default=str)[:200])
