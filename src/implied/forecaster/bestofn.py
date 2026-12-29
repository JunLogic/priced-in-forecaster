"""Best-of-N: the go / no-go test before spending GPU time on RL.

For each task the policy proposes N specs; each is executed and scored against
the truth. Per task we record:

* ``base``: the baseline (nearest market / no change / market price);
* ``single``: the expected loss of one sample (invalid samples fall back to the baseline);
* ``ensemble``: the logit-median of the valid samples (self-consistency; honest);
* ``validated``: (forecast / resolve) the sample that scored best on the same target one
  horizon earlier, where the truth is already known at as_of (honest selection);
* ``oracle``: the best sample in hindsight (an upper bound on what selection could buy);
* ``null_oracle``: the best of N *noise* perturbations of the baseline with the same
  spread as the samples. ``oracle - null_oracle`` is the headroom that is not just
  luck from picking the best of N noisy guesses.

The decision rule (written up in the superforecaster spec):
GO if oracle beats null_oracle with a CI excluding zero on a stratum you care
about. If ensemble or validated also beat the baseline, there is already usable
signal without training.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..eval.metrics import paired_bootstrap
from .executor import Executor
from .reward import baseline, kl
from .spec import spec_inputs
from .tasks import ForecastTask, build_context
from .world import DAY, LeakError, World

__all__ = ["TaskResult", "run_bestofn", "summarise", "format_summary"]


def _lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sg(x):
    return 1 / (1 + math.exp(-x))


@dataclass
class TaskResult:
    task_id: str
    mode: str
    stratum: str
    truth: float
    base_name: str
    base: float
    single: float
    ensemble: float
    oracle: float
    null_oracle: float
    validated: Optional[float]
    n_valid: int
    n: int
    best_family: str = ""
    families: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def _validation_task(task: ForecastTask, world: World) -> Optional[ForecastTask]:
    """Same target, one horizon earlier, with truth = price at as_of (already visible)."""
    h = task.horizon_days if task.mode == "forecast" else 7.0
    t0 = int(task.as_of - h * DAY)
    p_now = world.cache.at(task.target_id, task.as_of)
    if p_now is None or world.cache.at(task.target_id, t0) is None:
        return None
    mode = "forecast"
    return ForecastTask(task.task_id + ":val", task.target_id, t0, h, mode, task.stratum, list(task.hidden), p_now, {})


def run_bestofn(world: World, tasks: Sequence[ForecastTask], policy, n: int = 8, k: int = 30, seed: int = 0,
                progress: bool = False) -> list[TaskResult]:
    ex = Executor(world)
    rng = np.random.default_rng(seed)
    out = []
    for i, task in enumerate(tasks):
        ctx = build_context(world, task, k=k)
        bname, bp = baseline(world, task, ctx)
        bkl = kl(task.truth, bp)
        props = policy.propose(ctx, n)
        preds, specs, errors = [], [], []
        for pr in props:
            if pr.spec is None:
                errors.append(pr.error)
                continue
            try:
                preds.append(ex.predict(pr.spec, task))
                specs.append(pr.spec)
            except LeakError:
                raise
            except Exception as e:
                errors.append(f"exec: {e}"[:200])
        kls = [kl(task.truth, p) for p in preds]
        single = float(np.mean(kls + [bkl] * (len(props) - len(kls)))) if props else bkl
        if preds:
            ens = kl(task.truth, _sg(float(np.median([_lg(p) for p in preds]))))
            j = int(np.argmin(kls))
            orc, best_fam = kls[j], specs[j]["family"]
            sd = float(np.std([_lg(p) for p in preds])) if len(preds) > 1 else 0.0
            noise = [kl(task.truth, _sg(_lg(bp) + sd * z)) for z in rng.standard_normal(len(preds))]
            null = min(noise + [bkl]) if sd > 0 else bkl
        else:
            ens = orc = null = bkl
            best_fam = ""
        validated = None
        if task.mode in ("forecast", "resolve") and len(specs) > 1:
            vt = _validation_task(task, world)
            if vt is not None:
                vkl = []
                for s in specs:
                    try:
                        vkl.append(kl(vt.truth, ex.predict(s, vt)))
                    except LeakError:
                        raise
                    except Exception:
                        vkl.append(float("inf"))
                validated = kls[int(np.argmin(vkl))]
        out.append(TaskResult(task.task_id, task.mode, task.stratum, task.truth, bname, bkl, single, ens, orc, null,
                              validated, len(preds), len(props), best_fam, [s["family"] for s in specs], errors[:3]))
        if progress and (i + 1) % 25 == 0:
            print(f"  best-of-N {i + 1}/{len(tasks)}", flush=True)
    return out


def summarise(results: Sequence[TaskResult], n_boot: int = 2000) -> dict:
    """Mean KL improvement over the baseline (positive = better), with 95% bootstrap CIs, by mode x stratum."""
    groups: dict = {}
    for r in results:
        for key in [(r.mode, "all"), (r.mode, r.stratum)]:
            groups.setdefault(key, []).append(r)
    out = {}
    for (mode, stratum), rs in sorted(groups.items()):
        base = np.array([r.base for r in rs])
        row = {"n": len(rs), "mean_base_kl": float(base.mean()),
               "valid_rate": float(np.mean([r.n_valid / max(r.n, 1) for r in rs]))}
        for name in ("single", "ensemble", "oracle", "null_oracle"):
            vals = np.array([getattr(r, name) for r in rs])
            row[name] = paired_bootstrap(base, vals, n_boot=n_boot) if len(rs) > 1 else None
        orc = np.array([r.oracle for r in rs])
        nul = np.array([r.null_oracle for r in rs])
        row["headroom"] = paired_bootstrap(nul, orc, n_boot=n_boot) if len(rs) > 1 else None
        val = [(r.base, r.validated) for r in rs if r.validated is not None]
        if len(val) > 1:
            b, v = map(np.array, zip(*val))
            row["validated"] = paired_bootstrap(b, v, n_boot=n_boot)
        fams: dict = {}
        for r in rs:
            if r.best_family:
                fams[r.best_family] = fams.get(r.best_family, 0) + 1
        row["oracle_family_counts"] = dict(sorted(fams.items(), key=lambda kv: -kv[1]))
        out[f"{mode}/{stratum}"] = row
    return out


def format_summary(summary: dict) -> str:
    lines = ["KL improvement over baseline (positive = better), mean [95% CI]",
             f"{'group':<26}{'n':>5} {'base KL':>8}  {'single':>24}  {'ensemble':>24}  {'validated':>24}  {'oracle':>24}  {'headroom':>24}"]
    for g, r in summary.items():
        def f(x):
            return f"{x.mean_diff:+.4f} [{x.ci_low:+.4f},{x.ci_high:+.4f}]" if x is not None else "-"
        lines.append(f"{g:<26}{r['n']:>5} {r['mean_base_kl']:>8.4f}  {f(r['single']):>24}  {f(r['ensemble']):>24}  "
                     f"{f(r.get('validated')):>24}  {f(r['oracle']):>24}  {f(r['headroom']):>24}")
    return "\n".join(lines)
