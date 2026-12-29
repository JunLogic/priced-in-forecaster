"""One queue job = one configuration of the ladder: forecast or train, forecast the tuning rows, score them once.

Every job ends with ``done.json`` in its own folder: "ok", "skipped" (a gate of the plan said no) or "self_stopped" (the run
ended itself). All three end the queue job normally, so that the jobs after it go on; each later job asks its own gate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import calibrate, data as D, ladder as G, looks as L
from .messages import clip
from .models import MODELS, code_commit, load, progress, write_json
from .trainer import SelfStop

__all__ = ["Context", "run", "rung1", "RUNG3_EVENTS"]

RUNG3_EVENTS = 300  # training events for the calibration of the reasoned models (plan, rung 3)


class Context:
    """The rows, the training answers and the results of one dataset build. ``main``: for the headline arm, the build
    without headlines whose ladder this belongs to; the rows must be the same ones with the same answers."""

    def __init__(self, folder, runs=G.RUNS, ledger=L.LEDGER, device: str = "cuda", main=None):
        self.folder, self.device = Path(folder), device
        self.version = D.version_of(main or folder)
        self.store = G.Store(self.version, runs, ledger)
        self.headlines = bool(json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))["headlines"])
        self.train, self.tune = D.load_rows(folder, "train"), D.load_rows(folder, "tune")
        both = {r["cluster_id"] for r in self.train} & {r["cluster_id"] for r in self.tune}
        both |= {r["event_id"] for r in self.train} & {r["event_id"] for r in self.tune}
        if both:
            raise D.DataError(f"in training and in tuning: {sorted(both)[:3]}")
        self.labels = D.load_labels(folder, "train", self.train)
        if main is not None:
            for name in ("labels_train.jsonl", "labels_tune.jsonl"):
                if D.manifest_hash(main, name) != D.manifest_hash(folder, name):
                    raise D.DataError(f"{folder} does not have the answers of {main}")
        self.arm = main is not None

    def field(self, name: str) -> str:
        """A build without headlines has nothing to show there, so its full message is the one without that part."""
        return "prompt_nonews" if name == "prompt" and not self.headlines else name

    def outcomes(self) -> dict:
        return {k: int(v["outcome"]) for k, v in self.labels.items()}

    def score(self, config: str, forecasts: dict, rung: int, note: str = "", raw: Optional[dict] = None, **extra) -> dict:
        """The one look of a configuration: forecasts are saved first, then scored through the ledger."""
        out = self.store.folder(config)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "tune_forecasts.json", {k: float(v) for k, v in forecasts.items()})
        note = "; ".join(x for x in (note, "" if self.headlines else "build without headlines") if x)
        line = L.look(self.folder, self.tune, forecasts, config, rung, note=note, extra=extra, ledger=self.store.ledger,
                      dataset=self.version, raw=raw)
        write_json(out / "look.json", line)
        s = line["official"]
        progress(f"{config}: tuning Brier {s['brier']:.4f}, AUC {s['auc']:.3f} (look {line['look']} of {L.LIMIT})")
        return line

    def against(self, config: str, *others) -> dict:
        """Paired differences to configurations that are in the ledger already. Descriptive."""
        have, out = self.store.lines(), {}
        for o in others:
            if o in have and o != config:
                out[o] = L.compare(self.folder, self.tune, self.store.forecasts(config), self.store.forecasts(o))
        return out


def _finish(ctx: Context, config: str, status: str, **facts) -> dict:
    d = {"config": config, "dataset": ctx.version, "status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
         "code_commit": code_commit(), **facts}
    write_json(ctx.store.folder(config) / "done.json", d)
    progress(f"{config}: {status}" + (f" ({facts['why']})" if facts.get("why") else ""))
    return d


def _favourite(path, label: str) -> dict:
    """The check of every reasoned run (amendment 4): warns when one number makes up over 30% of the answers."""
    from .infer import most_common_share
    from .models import read_jsonl

    c = most_common_share([p for x in read_jsonl(path) for p in x["parts"]])
    if c["warning"]:
        progress(f"WARNING {label}: {c['share']:.0%} of the answers are {c['value']}")
    return c


# ------------------------------------------------------------------ rungs 1 to 3
def rung1(ctx: Context) -> dict:
    """The five baselines; the one with the lowest tuning Brier score becomes the baseline."""
    from . import baselines as B

    out = B.run_all(ctx.train, ctx.outcomes(), ctx.tune)
    lines = {}
    for name in B.NAMES:
        write_json(ctx.store.folder(name) / "fit.json", out[name]["info"])
        write_json(ctx.store.folder(name) / "train_forecasts.json",
                   {r["row_id"]: float(p) for r, p in zip(ctx.train, out[name]["train"])})
        lines[name] = ctx.score(name, {r["row_id"]: float(p) for r, p in zip(ctx.tune, out[name]["new"])}, 1,
                                settings=out[name]["info"].get("settings"))
    best = min(lines, key=lambda c: (lines[c]["official"]["brier"], c))
    write_json(ctx.store.dir / "baseline.json", {"name": best, "train": json.loads(
        (ctx.store.folder(best) / "train_forecasts.json").read_text(encoding="utf-8")), "tune": ctx.store.forecasts(best)})
    progress(f"the baseline is {best}")
    return {"baseline": best, "lines": lines}


def calibration_rows(ctx: Context, readout: str) -> list:
    """All training rows for a direct model; the official row of the 300 latest training events for a reasoned one."""
    if readout == "direct":
        return ctx.train
    one = sorted(D.primary(ctx.train), key=lambda r: (r["deadline"], D.hash_int("rung3", r["event_id"])), reverse=True)
    return one[:RUNG3_EVENTS]


def headline_reference(ctx: Context) -> tuple:
    """(best training run of T1 to T4, the untrained model of its size): what the headline arm repeats with headlines."""
    best = G.best_so_far(ctx.store, ("T1", "T2", "T3", "T4"))
    return best, "U2" if ctx.store.settings(best)["size"] == "4b" else "U4"


def untrained(ctx: Context, config: str) -> dict:
    from . import infer as I

    u = G.UNTRAINED[headline_reference(ctx)[1] if config == "HU" else config]
    out = ctx.store.folder(config)
    out.mkdir(parents=True, exist_ok=True)
    field = ctx.field(u.field)
    if config == "U7":
        ctx.store.need("G1")  # only needed to judge G1
    # a reasoned forecast is slow, so it is made for the official rows only; a direct one for all rows
    parts = [("tune", ctx.tune if u.readout == "direct" else D.primary(ctx.tune))]
    if u.calibrate:
        parts.append(("train", calibration_rows(ctx, u.readout)))
    facts, lm, line = {}, None, None
    for part, rows in parts:
        path = out / f"{part}.jsonl"
        if u.size not in MODELS:
            facts[part] = I.reasoned_ollama(rows, path, model=u.size, field=field, label=f"{config} {part}")
        else:
            if lm is None:
                lm, tok = load(u.size, ctx.device)
            facts[part] = (I.direct if u.readout == "direct" else I.reasoned)(lm, tok, rows, path, field=field, device=ctx.device,
                                                                           label=f"{config} {part}")
        extra = {} if u.readout == "direct" else {"most_common_answer": _favourite(path, f"{config} {part}")}
        facts[part].update(extra)
        if part == "tune":
            warn = "; WARNING: one number is over 30% of the answers" if extra and extra["most_common_answer"]["warning"] else ""
            line = ctx.score(config, I.collect(path, rows), 2, f"untrained {u.size}, {u.readout}, {field}{warn}",
                             raw=I.collect(path, rows, raw=True), **extra)
    return {"look": line, "speed": facts}


def rung3(ctx: Context) -> dict:
    """Two-number calibration of U2 to U5 on training rows, and the stack of U2, U3, U4 and the baseline."""
    from . import infer as I

    y = ctx.outcomes()
    of = {r["row_id"]: r for r in ctx.train}
    base, train_p, tune_p, out = ctx.store.baseline(), {}, {}, {}

    def raw_tune(u):
        scored = ctx.store.forecasts(u)
        got = I.collect(ctx.store.folder(u) / "tune.jsonl", [r for r in ctx.tune if r["row_id"] in scored], raw=True)
        if any(abs(clip(got[k]) - v) > 1e-9 for k, v in scored.items()):
            raise SystemExit(f"{u}: tune.jsonl is not what was scored")
        return got

    for u in ("U2", "U3", "U4", "U5"):
        path = ctx.store.folder(u) / "train.jsonl"
        if u not in ctx.store.lines() or not path.exists():
            progress(f"{u} has no forecasts, so C{u[1]} is left out")
            continue
        rows = calibration_rows(ctx, G.UNTRAINED[u].readout)
        train_p[u] = I.collect(path, rows, raw=True)  # a calibration sees the model's answer before clipping (amendment 5)
        if len(train_p[u]) != len(rows):
            raise SystemExit(f"{path} is not complete")
        ids = sorted(train_p[u])
        w = [of[i]["weight"] for i in ids] if G.UNTRAINED[u].readout == "direct" else None  # the reasoned set has one row an event
        fit = calibrate.fit([[train_p[u][i] for i in ids]], [y[i] for i in ids], w)
        tune = tune_p[u] = raw_tune(u)
        keys = sorted(tune)
        p = calibrate.apply(fit, [[tune[k] for k in keys]])
        name = f"C{u[1]}"
        write_json(ctx.store.folder(name) / "fit.json", fit)
        out[name] = ctx.score(name, {k: clip(v) for k, v in zip(keys, p)}, 3, f"{u} with a two-number calibration from training rows")
    if {"U2", "U3", "U4"} <= set(train_p):
        ids = sorted(train_p["U3"])
        fit = calibrate.fit([[train_p[u][i] for i in ids] for u in ("U2", "U3", "U4")] + [[base["train"][i] for i in ids]],
                            [y[i] for i in ids], c=1.0)
        tune = [tune_p[u] for u in ("U2", "U3", "U4")] + [base["tune"]]
        keys = sorted(tune[1])
        p = calibrate.apply(fit, [[t[k] for k in keys] for t in tune])
        write_json(ctx.store.folder("S") / "fit.json", fit)
        out["S"] = ctx.score("S", {k: clip(v) for k, v in zip(keys, p)}, 3, f"stack of U2, U3, U4 and {base['name']}")
    return {"lines": out}


# ------------------------------------------------------------------ rung 4
def trained(ctx: Context, config: str, seed: int = 0, like: Optional[str] = None) -> dict:
    """``config``: T1 to T6, TX, or HT with its seeds. ``like``: the run whose settings are repeated."""
    from . import trainer as T

    name = config if like is None or config.startswith("HT") else f"{like}-s{seed}"
    out = ctx.store.folder(name)
    if (out / "resolved.json").exists():  # a gate is asked once; a stopped run goes on with the same settings
        s = json.loads((out / "resolved.json").read_text(encoding="utf-8"))
    else:
        s = G.resolve_training(config, ctx.store) if like is None else {**{k: ctx.store.settings(like)[k] for k in (
            "size", "anchor", "target", "field", "lr")}, "why": f"like {like}, seed {seed}"}
        s["field"] = "prompt" if ctx.arm else ctx.field("prompt")
        write_json(out / "resolved.json", s)
    cfg = T.Config(**{k: s[k] for k in ("size", "anchor", "target", "field", "lr")}, seed=seed)
    base = ctx.store.baseline() if cfg.anchor == "baseline" else None
    facts = T.train(cfg, ctx.train, ctx.labels, out, anchors=base and base["train"], device=ctx.device, data_key=ctx.version, label=name)
    T.predict(out, ctx.tune, out / "tune.jsonl", anchors=base and base["tune"], device=ctx.device, label=f"{name} forecasts")
    from .infer import collect

    line = ctx.score(name, collect(out / "tune.jsonl", ctx.tune), 4, s["why"], raw=collect(out / "tune.jsonl", ctx.tune, raw=True), seed=seed, settings={k: s[k] for k in s if k != "why"},
                     adapter_sha256=facts["adapter_sha256"], head_sha256=facts["head_sha256"])
    d = {"look": line, "training": facts,
         "against": ctx.against(name, ctx.store.baseline()["name"], *(("U2", "C2") if cfg.size == "4b" else ("U4", "C4")),
                              *(("HU", like) if ctx.arm else ()))}
    if config == "TX":
        d["leak_check"] = _leak(ctx, line, cfg)
    return d


def _leak(ctx: Context, line: dict, cfg) -> dict:
    from .scoring import brier, paired_interval

    official = D.primary(ctx.tune)
    labels = D.load_labels(ctx.folder, "tune", ctx.tune)  # TX is in the ledger already; its start is a baseline or a constant
    y = np.array([labels[r["row_id"]]["outcome"] for r in official], float)
    if cfg.anchor == "baseline":
        b = ctx.store.baseline()
        start, name = np.array([clip(b["tune"][r["row_id"]]) for r in official]), b["name"]
    else:
        w = [r["weight"] for r in ctx.train]
        rate = float(np.average([ctx.labels[r["row_id"]]["outcome"] for r in ctx.train], weights=w))
        start, name = np.full(len(official), rate), f"always the training YES rate ({rate:.3f})"
    f = ctx.store.forecasts("TX")
    p = np.array([f[r["row_id"]] for r in official])
    v = G.leak_check(line, {"brier": brier(start, y), "name": name},
                     paired_interval((p - y) ** 2 - (start - y) ** 2, [r["cluster_id"] for r in official]))
    if v["stop"]:
        write_json(ctx.store.dir / "STOP_LEAK.json", v)
    return v


def headline_run(ctx: Context, config: str) -> dict:
    """HT: the best of T1 to T4 once more, with headlines. Its two further seeds need the gate of the other seeds."""
    if config != "HT":
        G.gate_headline_seeds(ctx.store)
    best = ctx.store.settings("HT") if config != "HT" else None
    like = "HT" if best else headline_reference(ctx)[0]
    return {"like": like, **trained(ctx, config, int(config[-1]) if best else 0, like=like)}


def more_seeds(ctx: Context, seed: int) -> dict:
    path = ctx.store.dir / "best_for_seeds.json"
    if not path.exists():
        write_json(path, {"best": G.gate_seeds(ctx.store), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    best = json.loads(path.read_text(encoding="utf-8"))["best"]
    return {"best": best, **trained(ctx, best, seed, like=best)}


# ------------------------------------------------------------------ rungs 5 and 7
def grpo(ctx: Context, name: str, size: str, seed: int, max_questions: int) -> dict:
    from . import grpo as R, infer as I
    from peft import PeftModel

    why = G.gate_g1(ctx.store) if size == "1.7b" else G.gate_g2(ctx.store)
    if max_questions and max_questions < 400:
        raise G.Gate(f"only {max_questions} questions fit in 6 hours; the plan wants at least 400")
    out = ctx.store.folder(name)
    field = ctx.field("prompt")
    facts = R.train(R.Config(size=size, field=field, seed=seed, max_questions=max_questions), ctx.train, ctx.labels, out,
                    device=ctx.device, label=name, data_key=ctx.version)
    import gc
    import torch

    gc.collect()
    if ctx.device == "cuda":
        torch.cuda.empty_cache()
    lm, tok = load(size, ctx.device)
    rows = D.primary(ctx.tune)
    I.reasoned(PeftModel.from_pretrained(lm, str(out / "final")), tok, rows, out / "tune.jsonl", field=field, device=ctx.device,
               label=f"{name} forecasts")
    line = ctx.score(name, I.collect(out / "tune.jsonl", rows), 5, why, raw=I.collect(out / "tune.jsonl", rows, raw=True), seed=seed, adapter_sha256=facts["adapter_sha256"],
                     most_common_answer=_favourite(out / "tune.jsonl", name))
    return {"look": line, "training": facts, "against": ctx.against(name, ctx.store.baseline()["name"], "U7" if size == "1.7b" else "U3")}


def average(ctx: Context) -> dict:
    m = G.rung7_members(ctx.store)
    line = ctx.score("A", G.log_odds_mean(m, ctx.store), 7, "mean log-odds of " + ", ".join(m), members=m)
    return {"look": line, "members": m, "against": ctx.against("A", *m)}


def run(ctx: Context, config: str, *, max_questions: int = 0) -> dict:
    """Run one configuration and write its done.json. ``config``: one of the names in ``ladder.LOOKS``."""
    if (config in G.HEADLINE) != ctx.arm or (ctx.arm and not ctx.headlines):
        raise SystemExit("HU and HT need the build with headlines as --data and the other one as --main; all other runs need no --main")
    try:
        ctx.store.check_leak_stop()
        ctx.store.check_budget(config)
        if config == "rung1":
            d = rung1(ctx)
        elif config in G.UNTRAINED or config == "HU":
            d = untrained(ctx, config)
        elif config == "rung3":
            d = rung3(ctx)
        elif config in G.TRAINED:
            d = trained(ctx, config)
        elif config in G.HEADLINE:
            d = headline_run(ctx, config)
        elif config in ("best-s1", "best-s2"):
            d = more_seeds(ctx, int(config[-1]))
        elif config == "G1":
            d = grpo(ctx, "G1", "1.7b", 0, max_questions)
        elif config in ("G2", "G2-s1", "G2-s2"):
            d = grpo(ctx, config, "4b", int(config[-1]) if "-s" in config else 0, max_questions)
        elif config == "A":
            d = average(ctx)
        else:
            raise SystemExit(f"unknown configuration {config}")
    except (G.Gate, L.LooksExhausted) as e:
        return _finish(ctx, config, "skipped", why=str(e))
    except SelfStop as e:
        return _finish(ctx, config, "self_stopped", why=str(e))
    return _finish(ctx, config, "ok", **d)
