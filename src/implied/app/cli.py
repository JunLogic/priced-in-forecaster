"""CLI commands for the app: ``llm-check``, ``sync``, ``ask`` (new pipeline), ``evaluate``."""

from __future__ import annotations

import json
import sys

__all__ = ["add_parsers"]


def cmd_llm_check(args) -> None:
    from .config import load_config
    from .llm import OllamaLLM, llm_check

    cfg = load_config()
    out = llm_check(OllamaLLM(args.model or cfg.llm_model, cfg.ollama_url, seed=cfg.seed))
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if not out.get("ok"):
            print(f"LLM check FAILED: {out.get('error')}")
            print("Start Ollama with `ollama serve` (or the Ollama app); the app still works in no-LLM mode.")
        else:
            print(f"model            {out['model']} @ {out['base_url']}")
            print(f"load (cold/warm) {out['load_s']} s")
            print(f"structured call  {out['latency_s']} s  -> {out['reply']}")
            print(f"tokens/s         {out['tokens_per_s']} (short), {out['tokens_per_s_long']} (120-token reply)")
    if not out.get("ok"):
        sys.exit(1)


def cmd_sync(args) -> None:
    from .config import load_config
    from .offline import offline_enabled
    from .sync import backup_history, sync_live

    cfg = load_config()
    if not offline_enabled():
        backup_history(cfg.pm_db)
    db = args.db or cfg.live_db
    out = sync_live(db, max_events=args.events, min_volume=args.min_volume, kalshi_pages=args.kalshi_pages,
                    log=lambda s: None)
    print(f"synced {out['markets']} markets ({out['new']} new, {out['updated']} updated) from {out['events']} events "
          f"in {out['seconds']} s -> {out['store']}  by venue {out['by_venue']}  store {out['store_counts']}")
    if out.get("kalshi_error"):
        print(f"kalshi skipped: {out['kalshi_error']}")


BAND_LABEL = "90% band (dev-fitted)"


def has_band(a) -> bool:
    """True when the answer's `range` is the padded band rather than the raw spread itself."""
    return bool(a.reconstruction_padding) and any(c.id == a.selected and c.family != "prior" for c in a.candidates)


def format_answer(a) -> str:
    """Plain-text rendering of an Answer for the terminal."""
    lines = []
    pv = a.provenance
    head = "no number (no basis)" if a.p is None else f"{a.p * 100:.1f}%"
    rng = ""
    if a.spread is not None:
        rng = f"   spread {a.spread[0] * 100:.1f}-{a.spread[1] * 100:.1f}% (input and model)"
    if a.range is not None and has_band(a):
        rng += f"   {BAND_LABEL} {a.range[0] * 100:.1f}-{a.range[1] * 100:.1f}%"
    elif a.range is not None and a.spread is None:
        rng = f"   range {a.range[0] * 100:.1f}-{a.range[1] * 100:.1f}%"
    bnd = "" if a.bounds is None else f"   bounds {a.bounds[0] * 100:.1f}-{a.bounds[1] * 100:.1f}%"
    lines.append(f"Q: {a.question.raw}")
    lines.append(f"A: {head}{rng}{bnd}   [{a.case}]  ({a.question.kind}, parsed by {a.question.parser})")
    lines.append(f"How: {a.how}")
    for w in a.warnings:
        lines.append(f"  ! {w}")
    used = [r for r in a.inputs if r.role == "used"]
    if used:
        lines.append("Inputs used:")
        for r in used[:12]:
            stale = " STALE" if r.stale else ""
            book = f" bid/ask {r.bid:.3f}/{r.ask:.3f}" if r.bid is not None and r.ask is not None else ""
            lines.append(f"  {r.price * 100:5.1f}%  d/dp {r.sensitivity:+.2f}  {r.relation:27} {r.title[:70]}{book}{stale}")
        if len(used) > 12:
            lines.append(f"  ... {len(used) - 12} more")
    cons = [r for r in a.inputs if r.role == "considered"]
    if cons:
        lines.append(f"Considered, not used: {len(cons)} (e.g. {cons[0].title[:60]})")
    if a.nearest:
        lines.append("Nearest markets:")
        for n in a.nearest:
            pr = "n/a" if n.get("price") is None else f"{n['price'] * 100:.1f}%"
            lines.append(f"  {pr:>6}  {n['title'][:80]}")
    if len(a.candidates) > 1:
        lines.append("Candidate models:")
        for c in a.candidates:
            mark = "*" if c.id == a.selected else " "
            p = "invalid" if c.p is None else f"{c.p * 100:.1f}%"
            lines.append(f" {mark} {c.id:14} {p:>8}  {c.why[:90]}")
    if a.assumptions:
        lines.append("Assumptions: " + ", ".join(f"{x.name}={x.value:g} (d/dx {x.sensitivity:+.3f})"
                                                for x in a.assumptions))
    lines.append(f"Provenance: as of {pv.as_of:%Y-%m-%d %H:%M}Z · {pv.mode} · {pv.store}#{pv.store_hash} · "
                 f"llm {pv.llm_model} · prompts {pv.prompt_version} · commit {pv.commit} · seed {pv.seed} · "
                 f"{a.timings.get('total_ms', 0):.0f} ms")
    return "\n".join(lines)


def open_data(cfg, as_of_given: bool, db: str = None, live: bool = False):
    """(MarketData, label): pm.db for as-of questions, live.db for live ones."""
    from pathlib import Path

    from .data import MarketData

    if as_of_given and (live or (db and cfg.live_db and Path(db).resolve() == Path(cfg.live_db).resolve())):
        raise SystemExit("As-of questions require a historical store. Pass --db with a historical snapshot.")
    if db:
        return MarketData(db, mode="live" if live else "as_of"), Path(db).name
    if not as_of_given and cfg.live_db and Path(cfg.live_db).exists():
        return MarketData(cfg.live_db, mode="live"), "live.db"
    if cfg.pm_db is None or not Path(cfg.pm_db).exists():
        raise SystemExit("No market store found: run `implied sync` (live) or set IMPLIED_PM_DB / put pm.db in the "
                         "working directory (as-of).")
    return MarketData(cfg.pm_db, mode="as_of"), "pm.db"


def cmd_app_ask(args) -> None:
    from ..data.models import to_ts
    from .config import load_config
    from .llm import make_llm
    from .pipeline import Pipeline

    cfg = load_config()
    data, label = open_data(cfg, bool(args.as_of), args.db, live=getattr(args, "live", False))
    llm = make_llm(cfg, "none" if args.no_llm else "auto")
    pl = Pipeline(data, llm=llm, seed=cfg.seed, top_k=cfg.top_k, store_label=label)
    as_of = to_ts(args.as_of) if args.as_of else None
    a = pl.ask(args.question, as_of=as_of, venues=args.venue or None)
    print(a.model_dump_json(indent=2) if args.json else format_answer(a))


def cmd_evaluate(args) -> None:
    import hashlib
    import re
    from pathlib import Path

    from . import PROMPT_VERSION
    from .config import load_config
    from .data import MarketData
    from .evaluate import FRESH_DB, FRESH_PREREGISTRATION, TestSplitGuard, evaluate_cli, guard_test_split
    from .llm import CachedLLM, make_llm
    from .pipeline import Pipeline
    from .provenance import code_commit

    cfg = load_config()
    db = args.db or cfg.pm_db
    if not db or not Path(db).exists():
        raise SystemExit("pm.db not found: pass --db or set IMPLIED_PM_DB")
    if args.split in ("test", "fresh"):
        from .provenance import inside_checkout

        if inside_checkout(db):  # review item 1, concern 2: keep the sealed file out of the code checkout
            raise SystemExit("held-out runs refuse a database inside the code checkout: keep the sealed snapshot "
                             "outside it until the pre-registration is pushed (docs/build/SEALED_WINDOW.md)")
    out = Path(args.out)
    snapshot_sha256 = None
    if args.split == "fresh":
        from .offline import offline_enabled

        if (not offline_enabled() or Path(db).name != FRESH_DB
                or out.resolve() != Path("eval/results").resolve() or args.n is not None or args.seed != 0
                or args.llm != "none" or args.start or args.end or args.no_heuristic or args.uncalibrated
                or not args.both_arms or cfg.top_k != 30 or not args.sha256):
            raise SystemExit("use the registered offline fresh command with both arms, n=all, seed 0 and the sealed SHA-256")
        test_log = out.parent / "TEST_LOG.md"
        registration = test_log.read_text(encoding="utf-8").partition(FRESH_PREREGISTRATION)[2] if test_log.is_file() else ""
        if not registration or f"`{args.sha256}`" not in registration:
            raise SystemExit("the expected SHA-256 must appear in the fresh-window pre-registration")
        with Path(db).open("rb") as handle:
            snapshot_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        if snapshot_sha256 != args.sha256:
            raise SystemExit("sealed snapshot SHA-256 does not match the pre-registration")
    elif Path(db).resolve().name == FRESH_DB:
        raise SystemExit("the sealed snapshot is reserved for the pre-registered fresh split")
    llm = make_llm(cfg, "none" if args.llm == "none" else "ollama")
    if args.llm != "none":
        if not llm.available():
            raise SystemExit(f"Ollama model {cfg.llm_model} not available (ollama serve; ollama pull {cfg.llm_model})")
        llm = CachedLLM(llm, cfg.cache_dir / "llm", namespace="as_of")
    llm_name = "none" if args.llm == "none" else cfg.llm_model
    try:
        guard_test_split(args.split, out.parent / "TEST_LOG.md", code_commit(), llm_name, args.reason or "")
    except TestSplitGuard as e:
        raise SystemExit(f"refused: {e}")
    data = MarketData(db)
    options = {"reconstruction_padding": 0.0} if args.uncalibrated else {}
    pl = Pipeline(data, llm=llm, seed=args.seed, top_k=cfg.top_k, store_label=Path(db).name, **options)
    window = (args.start, args.end) if args.start else None
    cache = {"hits": llm.hits, "misses": llm.misses} if isinstance(llm, CachedLLM) else None
    arm_slug = re.sub(r"[^a-z0-9.]+", "-", llm_name.lower()).strip("-") or "none"
    version = f"v1.1-{arm_slug}" + ("-raw" if args.uncalibrated else "")
    res = evaluate_cli(data, args.split, args.n, args.seed, pl, llm_name, out, window=window,
                       heuristic=not args.no_heuristic, version=version,
                       llm_cache_stats=(lambda: {"hits": llm.hits, "misses": llm.misses})
                       if cache is not None else None, both_arms=args.both_arms, snapshot_sha256=snapshot_sha256)
    from .evaluate import to_markdown

    print(to_markdown(res))


def add_parsers(sub) -> None:
    from argparse import ArgumentTypeError

    def eval_count(text):
        if text == "all":
            return None
        try:
            count = int(text)
        except ValueError as exc:
            raise ArgumentTypeError("use a positive task count or 'all'") from exc
        if count < 1:
            raise ArgumentTypeError("use a positive task count or 'all'")
        return count

    def serve(args):
        from .serve import cmd_serve
        cmd_serve(args)

    p = sub.add_parser("serve", help="open the local market calculator")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--bundle", default="demo")
    p.set_defaults(func=serve)

    def demo_pack(args):
        from .config import load_config
        from .demo import DemoBundleError, build_demo_bundle, demo_archive_path
        from .serve import built_web

        try:
            result = build_demo_bundle(args.out, load_config(), built_web())
        except DemoBundleError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Packed {len(result.questions)} questions in {result.root} and {demo_archive_path(result.root)}")

    p = sub.add_parser("demo-pack", help="freeze stores, local model outputs and the built web app")
    p.add_argument("--out", default="demo")
    p.set_defaults(func=demo_pack)

    p = sub.add_parser("evaluate", help="end-to-end reconstruction eval (BUILD.md §6); test split is guarded")
    p.add_argument("--split", choices=["dev", "dev2", "test", "fresh"], default="dev")
    p.add_argument("--n", type=eval_count, default=100, help="task count or 'all' eligible market-days")
    p.add_argument("--seed", type=int, default=0)
    arm = p.add_mutually_exclusive_group()
    arm.add_argument("--no-llm", action="store_const", const="none", dest="llm", help="use the rules-only pipeline (default)")
    arm.add_argument("--llm", choices=["none", "ollama"], default="none", help="app pipeline LLM (default none)")
    p.add_argument("--db", default=None)
    p.add_argument("--out", default="eval/results")
    p.add_argument("--reason", default=None, help="required for --split test (logged)")
    p.add_argument("--start", default=None, help="explicit window start YYYY-MM-DD")
    p.add_argument("--end", default=None, help="explicit inclusive window end YYYY-MM-DD")
    p.add_argument("--no-heuristic", action="store_true")
    p.add_argument("--both-arms", action="store_true", help="score the calculator with and without the heuristic fallback")
    p.add_argument("--uncalibrated", action="store_true", help="record the raw spread for fitting on dev")
    p.add_argument("--sha256", help="pre-registered SHA-256 of the sealed fresh snapshot")
    p.set_defaults(func=cmd_evaluate, llm="none")

    p = sub.add_parser("sync", help="pull active markets into live.db (Polymarket; Kalshi optional)")
    p.add_argument("--db", default=None, help="default ~/.implied/live.db")
    p.add_argument("--events", type=int, default=400)
    p.add_argument("--min-volume", type=float, default=1000.0)
    p.add_argument("--kalshi-pages", type=int, default=0, help="Kalshi pages of 1000 open markets (0 = skip)")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("llm-check", help="check the local Ollama model: load time, latency, tokens/s")
    p.add_argument("--model", default=None, help="default: config / IMPLIED_LLM_MODEL / qwen3:4b")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_llm_check)
