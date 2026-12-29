"""Command-line interface.

    implied demo                              # worked examples from the specification
    implied bounds --atom W=0.38:0.40 --atom P=0.34:0.36 --constraint "P -> W" --target "W & ~P"
    implied ingest polymarket --db markets.db --limit 2000 --closed --prices
    implied ingest kalshi --db markets.db --status settled --limit 2000 --prices
    implied search "taiwan blockade" --db markets.db [--as-of 2026-10-01]
    implied ask "question" --demo --plan examples/plans/taiwan.json [--override B=0.25]
    implied ask "question" --db markets.db --provider ollama --model qwen2.5:14b
    implied eval synthetic [--markets 150 --factors 10 --k 10 --targets 100]
    implied eval e1 --db markets.db --targets 200 --k 5 [--provider ollama --model ...]
    implied eval calibrate --db markets.db --lead-days 7
    implied forecaster <ingest|tasks|show|bestofn|export|train|presets|demo> ...   (see implied/forecaster/cli.py)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

__all__ = ["main"]


def _ts(s: Optional[str]) -> int:
    from .data.models import to_ts

    if not s:
        return int(time.time())
    v = to_ts(s)
    if v is None:
        raise SystemExit(f"Cannot parse date {s!r} (use YYYY-MM-DD or ISO 8601)")
    return v


def _store(args):
    from .data import MarketStore, demo_store

    if getattr(args, "demo", False):
        return demo_store()
    if not getattr(args, "db", None):
        raise SystemExit("Pass --db PATH (or --demo for the offline illustrative universe)")
    return MarketStore(args.db)


def cmd_demo(args) -> None:
    from .demos import print_results, run_all

    print("All quotes are ILLUSTRATIVE placeholders (see the specification, Section 7).")
    print_results(run_all(args.samples))


def cmd_bounds(args) -> None:
    from .logic import PricedEvent, WorldSpace, check_coherence, exact_decomposition, maxent_estimate, probability_bounds

    events, symbols = [], []
    for spec in args.atom:
        try:
            name, rng = spec.split("=", 1)
            lo, hi = (float(x) for x in rng.split(":")) if ":" in rng else (float(rng), float(rng))
        except ValueError:
            raise SystemExit(f"--atom must look like NAME=LO:HI or NAME=P, got {spec!r}")
        events.append(PricedEvent(name, lo, hi, name=name))
        symbols.append(name)
    space = WorldSpace.from_formulas(symbols + [args.target], args.constraint)
    coh = check_coherence(space, events)
    print(f"atoms: {space.atoms}  feasible worlds: {space.n_worlds}")
    print(f"coherent: {coh.coherent}" + ("" if coh.coherent else f"  violation {coh.violation:.4f}  adjust {coh.adjustments}"))
    b = probability_bounds(space, events, args.target)
    print(f"bounds on P({args.target}): {b}")
    dec = exact_decomposition(space, events, args.target)
    print(f"exact recipe: {'P = ' + str(dec) if dec else 'none (not generically identified)'}")
    print(f"max-entropy point: {maxent_estimate(space, events, args.target)[0]:.4f}")


def cmd_ingest(args) -> None:
    from .data import MarketStore

    store = MarketStore(args.db)
    t0 = time.time()
    if args.venue == "polymarket":
        from .data.sources.polymarket import PolymarketClient

        client = PolymarketClient()
        markets = list(client.iter_markets(closed=args.closed, limit=args.limit))
        store.upsert_markets(markets)
        if args.prices:
            for i, m in enumerate(markets):
                try:
                    store.insert_prices(client.price_history(m))
                except Exception as e:  # keep going: one bad market should not stop ingestion
                    print(f"  prices failed for {m.id}: {e}", file=sys.stderr)
                if (i + 1) % 50 == 0:
                    print(f"  prices {i + 1}/{len(markets)}")
    else:
        from .data.sources.kalshi import KalshiClient

        client = KalshiClient()
        markets = list(client.iter_markets(status=args.status, limit=args.limit, historical=args.historical))
        store.upsert_markets(markets)
        if args.prices:
            for i, m in enumerate(markets):
                if not (m.open_time and m.close_time):
                    continue
                try:
                    store.insert_prices(client.candlesticks(m, m.open_time, m.close_time, historical=args.historical))
                except Exception as e:
                    print(f"  candlesticks failed for {m.id}: {e}", file=sys.stderr)
                if (i + 1) % 50 == 0:
                    print(f"  prices {i + 1}/{len(markets)}")
    print(f"ingested {len(markets)} markets in {time.time() - t0:.0f}s -> {store.count()}")


def cmd_search(args) -> None:
    from .nl.planner import format_candidates
    from .nl.retrieval import retrieve_as_of

    store = _store(args)
    as_of = _ts(args.as_of) if args.as_of else (_demo_as_of() if args.demo else int(time.time()))
    hits = retrieve_as_of(store, args.query, as_of, k=args.k)
    print(format_candidates(hits, store, as_of, rules_chars=0 if not args.rules else 200))


def _demo_as_of() -> int:
    from .data import DEMO_AS_OF

    return DEMO_AS_OF


def cmd_ask(args) -> None:
    if not (args.plan or args.demo or args.provider or args.override):
        from .app.cli import cmd_app_ask  # v1 app pipeline (docs/BUILD.md); old engine below

        return cmd_app_ask(args)
    from .inference import Engine
    from .nl import Planner, ScriptedLLM, llm_from_env, validate_plan

    store = _store(args)
    as_of = _ts(args.as_of) if args.as_of else (_demo_as_of() if args.demo else int(time.time()))
    overrides = {}
    for o in args.override or []:
        k, v = o.split("=", 1)
        overrides[k] = float(v)
    engine = Engine(store, n_samples=args.samples)
    if args.plan:
        with open(args.plan, encoding="utf-8") as f:
            d = json.load(f)
        if args.question:
            d["question"] = args.question
        known = {m.id for m in store.markets_open_at(as_of)}
        plan = validate_plan(d, known, model_name="human")
    else:
        llm = llm_from_env(args.provider, args.model)
        plan = Planner(llm, store, k=args.k).plan(args.question, as_of)
    report = engine.run_plan(plan, as_of, overrides=overrides or None)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.to_text())


def cmd_eval(args) -> None:
    import numpy as np

    from .eval import compare_selectors, make_universe, selectors_for

    if args.which == "synthetic":
        u = make_universe(n_markets=args.markets, n_factors=args.factors, seed=args.seed)
        sel = selectors_for(u, seed=args.seed + 1)
        end = lambda t: u.start + int(u.days * 0.8) * 86400
        r = compare_selectors(u.store, u.ids[: args.targets], sel, k=args.k, end=end)
        print(f"E1 on a synthetic universe: {args.markets} markets, {args.factors} factors, k={args.k}, "
              f"{r['n_targets']} targets. Metric: {r['metric']}")
        for n, v in r["median_r2"].items():
            print(f"  {n:<26} median R^2 {v:+.3f}")
        for n, v in r["vs_random"].items():
            print(f"  {n:<26} vs random  {v}")
        from .eval.metrics import paired_bootstrap

        per = r["per_target"]
        sem, lex = np.clip(per["semantic (simulated LLM)"], -1, 1), np.clip(per["lexical tf-idf"], -1, 1)
        print(f"  semantic vs lexical        {paired_bootstrap(sem, lex)}  (mean of clipped R^2 differences)")
        return
    store = _store(args)
    if args.which == "calibrate":
        from .pricing import LogitRecalibrator, horizon_bucket

        from .forecaster.exclusions import check_markets

        ps, ys, gs = [], [], []
        resolved = store.resolved_markets()
        check_markets(resolved, "calibrate")  # a fit: no event kept for evaluation (D-54, D-56)
        for m in resolved:
            if m.close_time is None:
                continue
            as_of = int(m.close_time - args.lead_days * 86400)
            pp = store.price_at(m.id, as_of)
            if pp is None or pp.mid() is None:
                continue
            ps.append(pp.mid())
            ys.append(m.outcome)
            gs.append((m.category or m.venue, horizon_bucket(args.lead_days)))
        if len(ps) < 50:
            raise SystemExit(f"only {len(ps)} resolved markets with prices; ingest more first")
        rc = LogitRecalibrator().fit(ps, ys, gs)
        a, b = rc.global_params
        print(f"n={len(ps)} lead={args.lead_days}d  global: a={a:+.3f} b={b:.3f}  (b>1 = prices underconfident)")
        for g, (a, b) in sorted(rc.group_params.items(), key=lambda kv: -rc.group_counts[kv[0]]):
            print(f"  {str(g):<40} n={rc.group_counts[g]:<6} a={a:+.3f} b={b:.3f}")
        return
    if args.which == "e1":
        import random as _r

        from .eval.llm_selector import make_llm_selector
        from .nl.retrieval import retrieve_as_of

        resolved = [m for m in store.resolved_markets() if m.close_time and m.open_time]
        _r.Random(args.seed).shuffle(resolved)
        targets = [m.id for m in resolved[: args.targets]]
        mk = {m.id: m for m in resolved}
        as_of_fn = lambda t: int(mk[t].open_time + 0.5 * (mk[t].close_time - mk[t].open_time))
        rng = np.random.default_rng(args.seed)

        def lexical(t, k):
            m = mk[t]
            return [h.market.id for h in retrieve_as_of(store, m.title, as_of_fn(t), k=k, exclude=[t])]

        def random_sel(t, k):
            pool = [m.id for m in store.markets_open_at(as_of_fn(t)) if m.id != t]
            return list(rng.choice(pool, size=min(k, len(pool)), replace=False)) if pool else []

        sels = {"lexical tf-idf": lexical, "random": random_sel}
        if args.model:
            from .nl import llm_from_env

            sels["llm"] = make_llm_selector(llm_from_env(args.provider, args.model), store, as_of_fn)
        r = compare_selectors(store, targets, sels, k=args.k, end=lambda t: int(mk[t].close_time - 3 * 86400))
        print(json.dumps({k: (v if k != "vs_random" else {a: str(b) for a, b in v.items()})
                          for k, v in r.items() if k != "per_target"}, indent=2, default=str))


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(prog="implied", description="Market-implied inference engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="run the specification's worked examples")
    p.add_argument("--samples", type=int, default=600)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("bounds", help="coherence, bounds and exact recipe for a target formula")
    p.add_argument("--atom", action="append", required=True, help="NAME=LO:HI or NAME=P (priced atom)")
    p.add_argument("--constraint", action="append", default=[], help="hard logical constraint, e.g. 'P -> W'")
    p.add_argument("--target", required=True)
    p.set_defaults(func=cmd_bounds)

    p = sub.add_parser("ingest", help="download markets (and prices) into a SQLite store")
    p.add_argument("venue", choices=["polymarket", "kalshi"])
    p.add_argument("--db", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--closed", action="store_true", help="polymarket: closed markets only")
    p.add_argument("--status", default=None, help="kalshi: open|closed|settled")
    p.add_argument("--historical", action="store_true", help="kalshi: use /historical endpoints")
    p.add_argument("--prices", action="store_true", help="also fetch daily price history")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("search", help="retrieve markets open at as-of")
    p.add_argument("query")
    p.add_argument("--db")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--as-of")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--rules", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="answer a question: app pipeline (default) or the old engine (--plan/--demo/--provider)")
    p.add_argument("question", nargs="?", default="")
    p.add_argument("--no-llm", action="store_true", help="app: rules only (no Ollama)")
    p.add_argument("--venue", action="append", choices=["polymarket", "kalshi"], help="app: restrict venues")
    p.add_argument("--live", action="store_true", help="app: treat --db as a live store")
    p.add_argument("--db")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--as-of", help="YYYY-MM-DD: historical mode on pm.db (default: live.db now)")
    p.add_argument("--plan", help="old engine: JSON plan file (skips the LLM)")
    p.add_argument("--provider", default=None, help="ollama|groq|openrouter|gemini|together|openai|anthropic|<url>")
    p.add_argument("--model", default=None)
    p.add_argument("--k", type=int, default=40, help="candidates shown to the planner")
    p.add_argument("--override", action="append", help="SYMBOL=PROB analyst override")
    p.add_argument("--samples", type=int, default=400)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="evaluation harnesses")
    p.add_argument("which", choices=["synthetic", "e1", "calibrate"])
    p.add_argument("--db")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--markets", type=int, default=150)
    p.add_argument("--factors", type=int, default=10)
    p.add_argument("--targets", type=int, default=100)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lead-days", type=float, default=7.0)
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.set_defaults(func=cmd_eval)

    from .forecaster.cli import add_parser as _add_forecaster

    _add_forecaster(sub)

    from .app.cli import add_parsers as _add_app

    _add_app(sub)

    from .app.offline import maybe_install_from_env

    maybe_install_from_env()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
