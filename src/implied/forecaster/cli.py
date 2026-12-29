"""`implied forecaster ...` subcommands.

    implied forecaster ingest  --db pm.db --closed-from 2026-06-01 --closed-to 2026-11-11 --events 700
    implied forecaster tasks   --db pm.db --out tasks.jsonl --n 600 --modes masked,forecast --horizon 7 \
                               [--from 2026-07-01 --to 2026-11-01] [--balanced]
    implied forecaster show    --db pm.db --tasks tasks.jsonl --i 0          # print the prompt for one task
    implied forecaster bestofn --db pm.db --tasks tasks.jsonl --policy random --n 16
    implied forecaster bestofn --db pm.db --tasks tasks.jsonl --policy llm --preset rtx3080-infer --n 8
    implied forecaster export  --db pm.db --tasks tasks.jsonl --out grpo.jsonl
    implied forecaster sft-data --db pm.db --tasks train_tasks.jsonl --out sft.jsonl --n 16    # expert iteration
    implied forecaster sft     --sft sft.jsonl --preset rtx3080 --out runs/sft               # warm start
    implied forecaster train   --db pm.db --tasks tasks.jsonl --preset rtx3080 --init runs/sft --out runs/grpo
    implied forecaster presets
    implied forecaster demo                                                # synthetic universe, no network
"""

from __future__ import annotations

import json
import time


def _world(db):
    from ..data import MarketStore
    from .world import World

    return World(MarketStore(db))


def _policy(args):
    from .policies import HeuristicPolicy, LLMPolicy, RandomPolicy

    if args.policy == "heuristic":
        return HeuristicPolicy()
    if args.policy == "random":
        return RandomPolicy(seed=args.seed)
    from ..nl.llm import OpenAICompatibleLLM, llm_from_env
    from .presets import get_preset

    if args.preset and not args.model:
        p = get_preset(args.preset)
        llm = OpenAICompatibleLLM(model=p.ollama_tag, base_url=args.base_url or "ollama", temperature=args.temperature)
    else:
        llm = llm_from_env(args.provider, args.model)
        if hasattr(llm, "temperature"):
            llm.temperature = args.temperature
    return LLMPolicy(llm)


def cmd(args) -> None:
    from ..data.models import to_ts

    if args.action == "presets":
        from .presets import PRESETS

        for p in PRESETS.values():
            print(f"{p.name:<14} {p.purpose}\n{'':<14} train: {p.hf_model}  infer: {p.ollama_tag or '-'}  4bit={p.load_in_4bit} "
                  f"G={p.num_generations}\n{'':<14} {p.notes}\n")
        return
    if args.action == "demo":
        from .bestofn import format_summary, run_bestofn, summarise
        from .policies import HeuristicPolicy, RandomPolicy
        from .synthetic import make_event_universe
        from .tasks import TaskBuilder
        from .world import World

        w = World(make_event_universe(seed=args.seed))
        tasks = TaskBuilder(w, seed=args.seed).build(args.n, modes=("masked", "forecast"), horizon_days=args.horizon)
        for pol, n in ((HeuristicPolicy(), 1), (RandomPolicy(seed=args.seed), args.samples)):
            print(f"\n== policy: {pol.name}, N={n}, synthetic universe ==")
            print(format_summary(summarise(run_bestofn(w, tasks, pol, n=n))))
        return
    if args.action == "sft":
        from .train import train_sft

        print(f"saved adapter to {train_sft(args.sft, preset=args.preset or 'rtx3080', out=args.out, max_steps=args.steps, model=args.model)}")
        return
    if args.action == "ingest":
        from ..data import MarketStore
        from ..data.ingest import ingest_polymarket_events

        s = MarketStore(args.db)
        ingest_polymarket_events(s, closed=True, end_date_min=f"{args.closed_from}T00:00:00Z",
                                 end_date_max=f"{args.closed_to}T00:00:00Z", max_events=args.events,
                                 min_volume=args.min_volume)
        if args.active_events:
            ingest_polymarket_events(s, closed=False, max_events=args.active_events, min_volume=args.min_volume)
        return
    w = _world(args.db)
    from .tasks import TaskBuilder, build_context, load_tasks, save_tasks

    if args.action == "tasks":
        quota = {"ladder": 1, "siblings": 1, "isolated": 1, "hidden-event": 1} if args.balanced else None
        tasks = TaskBuilder(w, seed=args.seed).build(
            args.n, modes=tuple(args.modes.split(",")), horizon_days=args.horizon,
            start=to_ts(args.date_from) if args.date_from else None, end=to_ts(args.date_to) if args.date_to else None,
            hide_event_frac=args.hide_event, strata_quota=quota)
        save_tasks(tasks, args.out)
        from collections import Counter

        print(f"wrote {len(tasks)} tasks to {args.out}: {dict(Counter((t.mode, t.stratum) for t in tasks))}")
        return
    tasks = load_tasks(args.tasks)
    from .gates import refuse_reserved_dev

    refuse_reserved_dev(tasks, allow_dev=args.allow_dev)
    if args.limit:
        tasks = tasks[: args.limit]
    if args.action == "show":
        t = tasks[args.i]
        print(build_context(w, t).render())
        print(f"\n[truth hidden from the policy: {t.truth}]")
        return
    if args.action == "bestofn":
        from .bestofn import format_summary, run_bestofn, summarise

        pol = _policy(args)
        t0 = time.time()
        res = run_bestofn(w, tasks, pol, n=args.n, seed=args.seed, progress=True)
        summ = summarise(res)
        print(f"\npolicy {pol.name}, N={args.n}, {len(res)} tasks, {time.time() - t0:.0f}s")
        print(format_summary(summ))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump({"policy": pol.name, "n": args.n, "summary": summ,
                           "results": [r.__dict__ for r in res]}, f, indent=1, default=str)
        return
    if args.action == "export":
        from .rl import build_rows, write_dataset

        from .presets import get_preset

        rows = build_rows(w, tasks, k=get_preset(args.preset).context_k if args.preset else 30)
        write_dataset(rows, args.out)
        print(f"wrote {len(rows)} GRPO prompts to {args.out}")
        return
    if args.action == "sft-data":
        from .policies import HeuristicPolicy, RandomPolicy
        from .rl import build_sft_rows, write_dataset

        from .presets import get_preset

        k = get_preset(args.preset).context_k if args.preset else 30
        rows = build_sft_rows(w, tasks, [HeuristicPolicy(), RandomPolicy(seed=args.seed)], n=args.n, k=k)
        write_dataset(rows, args.out)
        print(f"wrote {len(rows)} expert-iteration examples (of {len(tasks)} tasks) to {args.out}")
        return
    if args.action == "train":
        from .train import train

        out = train(args.db, args.tasks, preset=args.preset or "rtx3080", out=args.out, max_steps=args.steps,
                    model=args.model, init_adapter=args.init)
        print(f"saved adapter to {out}")


def add_parser(sub) -> None:
    p = sub.add_parser("forecaster", help="superforecaster: tasks, best-of-N gate, GRPO training")
    p.add_argument("action", choices=["ingest", "tasks", "show", "bestofn", "export", "sft-data", "sft", "train", "presets", "demo"])
    p.add_argument("--db")
    p.add_argument("--tasks")
    p.add_argument("--out", default="tasks.jsonl")
    p.add_argument("--n", type=int, default=8, help="tasks to build, or samples per task for bestofn")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--modes", default="masked,forecast")
    p.add_argument("--horizon", type=float, default=7.0)
    p.add_argument("--from", dest="date_from")
    p.add_argument("--to", dest="date_to")
    p.add_argument("--hide-event", type=float, default=0.2)
    p.add_argument("--balanced", action="store_true", help="equal quotas per stratum")
    p.add_argument("--policy", choices=["heuristic", "random", "llm"], default="random")
    p.add_argument("--preset", default=None)
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--i", type=int, default=0)
    p.add_argument("--json", default=None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--sft", default=None, help="SFT jsonl for the sft action")
    p.add_argument("--init", default=None, help="warm-start adapter directory for train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-dev", action="store_true",
                   help="allow tasks in the reserved train-v1 dev window (only under a pushed pre-registration)")
    p.add_argument("--closed-from", default="2026-06-01")
    p.add_argument("--closed-to", default="2026-11-11")
    p.add_argument("--events", type=int, default=700)
    p.add_argument("--active-events", type=int, default=300)
    p.add_argument("--min-volume", type=float, default=20_000)
    p.set_defaults(func=cmd)
