"""``python -m implied.method forecast|demo-page|demo-index|harness-snapshot``.

    forecast "<question>" [--ticker X] [--model claude|claude:<alias>|ollama:<name>] [--mode live|comparison]
             [--use-target-price] [--no-market] [--question-json F [--question-id ID]] [--snapshot DIR|latest|new]
             [--stage all|plan|choose|prepare|finish] [--judgement F] [--harness v0.4|v0.3] --out DIR

**harness-v0.4** (the default of this command, ``run4``): the question is broken into parts, markets are chosen without their prices, a
market that asks the question is hidden until the end. Stages in a session: plan, choose, prepare, finish; each prints the next step.
``--harness v0.3`` runs the version described below (benchmarks and track records call it through ``run_forecast``, whose default it is).

* ``--mode live``: Claude searches the web itself (WebSearch); a local model has no web search and gets the GKG
  news-search. ``--mode comparison``: everyone gets the frozen GKG news-search (the benchmark's equal-tools setting).
* ``--stage prepare`` (the /forecast skill in a Claude Code session): Steps A-D only; writes ``pack.json`` and
  ``prompt.txt``; Claude does Step E in the session and writes ``judgement.json``; then ``--stage finish`` runs Step F.
* ``--stage all`` with ``--model claude``: Step E by one headless ``claude -p`` (Sonnet unless ``claude:<alias>``).
* Free text needs Step A: ``--question-json`` (the QUESTION_SCHEMA JSON), else the model writes it (one extra call).

Outputs in ``--out``: record.json, pack.json, judgement.json, result.json, report.html (``demo-page``).

    demo-page <folder>/record.json --out F [--design broadsheet|path|brief] [--story F] [--classic]

The report is the explaining page (``report.py``); ``--classic`` gives the older expert table (``page.py``). A ``story.json`` next
to the record (plain sentences for an old record, see ``explain.py``) is used when it is there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from . import skill_data as K, snapshot as S
from .assemble import finish, write_outputs
from .judge import ClaudeJudge, parse_json, prompt_for, repair_prompt, validate
from .pack import QUESTION_SCHEMA, build_pack, model_view
from .explain import build_view
from .page import render_index, render_page as render_classic, write_open_script
from .report import DEFAULT_DESIGN, DESIGNS, render_page, report_html

__all__ = ["main_forecast", "main_page", "main_index", "main_snapshot", "run_forecast", "get_snapshot",
           "question_prompt", "SNAPSHOT_MAX_AGE_H"]

SNAPSHOT_MAX_AGE_H = 6
SKILL_WARN_AGE_H = 30  # the daily refresh runs once every 24 h


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_snapshot(arg: Optional[str]) -> "S.Snapshot":
    """``None`` / "latest": the newest daily skill snapshot (``skill_data``), whatever its age, with a warning when it is old;
    without skill data, the newest harness snapshot under 6 h old, else a new pull. "new": pull now into ``skill_data``."""
    if arg and arg not in ("latest", "new"):
        return S.load(arg)
    err = lambda m: print(m, file=sys.stderr)  # noqa: E731
    if arg == "new":
        folder = S.take(K.DEFAULT_ROOT / "snapshots", say=err)
        K.link_news(folder)
        return S.load(folder)
    p = K.newest()
    if p is not None:
        snap = S.load(p)
        age = (time.time() - snap.as_of) / 3600
        if age > SKILL_WARN_AGE_H:
            err(f"WARNING: the newest snapshot ({p.name}) is {age:.0f} hours old. The daily refresh has not run; use --snapshot new "
                "for prices of this minute.")
        return snap
    p = S.latest(S.DEFAULT_ROOT)
    if p is not None:
        snap = S.load(p)
        if time.time() - snap.as_of <= SNAPSHOT_MAX_AGE_H * 3600 or arg == "latest":
            return snap
    return S.load(S.take(say=err))


def question_prompt(text: str, as_of: str) -> str:
    return ("Turn this forecasting question into a precise, resolvable yes/no question. It is now " + as_of + ".\n"
            f"Question: {text}\n"
            "Answer with ONE JSON object only, with these fields: text (the yes/no question), resolution_criteria (what "
            "exactly counts as YES, and the source that decides), deadline (YYYY-MM-DD, the last day it can resolve YES), "
            "category (one of elections, politics, geopolitics, economics, financials, commodities, companies, science, "
            "climate, world, entertainment, other), edge_cases (at most 5 short strings), search_terms (1 to 3 short "
            "news-search queries). JSON schema: " + json.dumps(QUESTION_SCHEMA))


def pick_question(spec, qid: Optional[str]):
    """A bank file ({"questions": [{"id", "mode", "spec"}]}) needs ``--question-id``; a plain spec takes none."""
    if isinstance(spec, dict) and isinstance(spec.get("questions"), list):
        if not qid:
            raise SystemExit("a question bank needs --question-id: " + ", ".join(str(q.get("id")) for q in spec["questions"]))
        hit = [q for q in spec["questions"] if q.get("id") == qid]
        if len(hit) != 1:
            raise SystemExit(f"--question-id {qid!r} is not in the bank")
        errs = _check_spec(hit[0].get("spec"))
        if errs:
            raise SystemExit(f"{qid}: {errs}")
        return hit[0]["spec"]
    if qid:
        raise SystemExit("--question-id needs a bank file in --question-json")
    return spec


def _check_spec(d) -> list:
    errs = []
    if not isinstance(d, dict):
        return ["not a JSON object"]
    for k in QUESTION_SCHEMA["required"]:
        if not d.get(k):
            errs.append(f"missing {k}")
    import re
    if d.get("deadline") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(d["deadline"])):
        errs.append("deadline must be YYYY-MM-DD")
    return errs


def judge_backend(model: str):
    """("claude", ClaudeJudge) or ("ollama", OllamaJudge)."""
    if model == "claude" or model.startswith("claude:"):
        return "claude", ClaudeJudge(model=model.split(":", 1)[1] if ":" in model else "sonnet")
    if model.startswith(("ollama:", "ollama-search:", "ollama-think:")):
        try:
            from .local import OllamaJudge
        except ImportError:
            raise SystemExit("small-model mode (ollama) lives on branch forecast-local (Prompt 75)") from None
        return "ollama", OllamaJudge(model=model.split(":", 1)[1], enforce_search=model.startswith("ollama-search:"),
                                     think=model.startswith("ollama-think:"))
    raise SystemExit(f"unknown --model {model!r}: claude, claude:<alias> or ollama:<name>")


def run_forecast(snap, out_dir, *, ticker: Optional[str] = None, text: Optional[str] = None,
                 question_spec: Optional[dict] = None, model: str = "claude", mode: str = "live",
                 use_target_price: bool = False, use_market: bool = True, record_id: Optional[str] = None,
                 counter=None, label: str = "LIVE DEMO: not a scored result", harness: str = "v0.3", reuse=None, votes: int = 1,
                 keep_steps=(), compare_with: Optional[str] = None, starts: str = "one", drawing_idea: bool = False) -> dict:
    """``harness``: "v0.3" (the default, so that benchmarks and track records keep running what they were frozen with) or "v0.4"
    (``run4.run_parts``; what the ``forecast`` command runs). Steps A-F with a headless model. ``counter(kind)`` is called before every model invocation (the run cap).
    Returns the result dict (also written to ``out_dir``)."""
    if harness == "v0.4":
        from .run4 import run_parts
        return run_parts(snap, out_dir, ticker=ticker, text=text, question_spec=question_spec, model=model, mode=mode,
                         use_target_price=use_target_price, use_market=use_market, record_id=record_id, counter=counter, label=label, reuse=reuse, votes=votes, keep_steps=keep_steps,
                         compare_with=compare_with, starts=starts, drawing_idea=drawing_idea)
    if harness != "v0.3":
        raise ValueError(f"unknown harness {harness!r}: v0.3 or v0.4")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, started = time.time(), _now()
    kind, backend = judge_backend(model)
    calls = []
    if ticker is None and question_spec is None:
        if not text:
            raise ValueError("give a ticker, a question spec or the question text")
        p = question_prompt(text, snap.as_of_utc)
        if kind == "claude":
            if counter:
                counter("step_a")
            r = backend.run(p, out / "step_a", news="none", mode="hidden_price", as_of=snap.as_of_utc)
            calls.append({"step": "A", **{k: r[k] for k in ("status", "wall_s", "model")}})
            question_spec = parse_json(r["reply"])
        else:
            from .pack import QUESTION_SCHEMA as QS
            r = backend.ask_json(p, QS)
            calls.append({"step": "A", "stats": r["stats"]})
            question_spec = parse_json(r["reply"])
        errs = _check_spec(question_spec)
        if errs:
            raise RuntimeError(f"Step A failed: {errs}; reply: {str(r.get('reply'))[:300]}")
        (out / "question.json").write_text(json.dumps(question_spec, indent=1), encoding="utf-8")
    if kind == "claude":
        news = "web" if mode == "live" else "gkg"
    else:
        news = "gkg"
    pk = build_pack(snap, ticker=ticker, question_spec=question_spec, use_market=use_market,
                    news="gkg" if news == "gkg" else "none", use_target_price=use_target_price, record_id=record_id)
    view = model_view(pk)
    run_mode = "hidden_price"  # the denied-domain list of the denied modes, for every harness run
    meta = {"model": model, "mode": mode, "news": news, "calls": calls, "started_at": started}
    if kind == "claude":
        prompt = prompt_for(view, news, backend.tool_cmd() if news == "gkg" else None)
        if counter:
            counter("step_e")
        r = backend.run(prompt, out, news=news, mode=run_mode, as_of=pk["as_of"],
                        event=pk["question"].get("event_ticker"), news_index=pk["news"]["index"])
        meta["calls"].append({"step": "E", **{k: r[k] for k in ("status", "wall_s", "model", "num_turns", "subtype")},
                              "rate_limit": r.get("rate_limit")})
        if r["status"] != "ok":
            meta["wall_s"] = round(time.time() - t0, 2)
            (out / "result.json").write_text(json.dumps({"valid": False, "failed": [f"model_{r['status']}"],
                                                          "meta": meta, "reply": r["reply"][-500:]}, indent=1), encoding="utf-8")
            return {"valid": False, "failed": [f"model_{r['status']}"], "meta": meta, "status": r["status"]}
        j = parse_json(r["reply"])
        errs = validate(j, pk, allow_web=news in ("web", "gkg"))
        meta["schema_errors_first"] = errs
        tool_log, retrieved, transcript = r["tool_log"], r["retrieval_log"], r["transcript"]
        if errs:
            if counter:
                counter("repair")
            rp = (prompt + "\n\nYour previous answer:\n" + str(r["reply"])[-6000:] + "\n\n" + repair_prompt(errs))
            r2 = backend.run(rp, out, news="none", mode=run_mode, as_of=pk["as_of"], tag="_repair")
            meta["calls"].append({"step": "E-repair", **{k: r2[k] for k in ("status", "wall_s", "model")}})
            j = parse_json(r2["reply"])
            errs = validate(j, pk, allow_web=news in ("web", "gkg"))
        meta["schema_errors_final"] = errs
        if errs:
            j = {"items": [], "summary": "schema failure: no judgement used", "_invalid": True}
        res = finish(pk, j, runner_id=f"harness-claude:{backend.model}", model=r.get("model") or backend.model,
                     model_tool_log=tool_log, model_retrieved=retrieved, transcript_path=transcript, started_at=started)
        if errs:
            res["valid"], res["failed"] = False, res["failed"] + ["judgement_schema"]
    else:
        from .local import run_local_judgement
        j, res, lmeta = run_local_judgement(backend, pk, view, out, started)
        meta.update(lmeta)
    meta["wall_s"] = round(time.time() - t0, 2)
    write_outputs(out, pk, res, j, meta)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    (out / "report.html").write_text(report_html(res["record"], result, pk, j, label=label), encoding="utf-8")
    return {**{k: v for k, v in res.items() if k != "record"}, "meta": meta, "status": "ok",
            "snapshot": pk["snapshot"]}


def _log_forecast(folder) -> None:
    """One line per /forecast run in ``skill_data/forecast_log.jsonl`` (benchmark runs are not logged). Never fatal."""
    try:
        from . import scoreboard
        scoreboard.append(folder)
    except Exception as e:  # noqa: BLE001 - the forecast itself is done and saved
        print(f"WARNING: forecast not logged for the scoreboard: {type(e).__name__}: {e}", file=sys.stderr)


# ------------------------------------------------------------------ CLI
SHOWN = "price_shown.json"  # written by --stage finish before it shows the target's price: the judgement is final then


def _judgement_sha(j: dict) -> str:
    return hashlib.sha256(json.dumps(j, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _why(res: dict) -> dict:
    """{failed check: its detail}, so that a failed record can be corrected without opening the stored files."""
    checks = {**res["l1"]["checks"], **res["harness"]}
    return {k: str((checks.get(k) or {}).get("detail"))[:400] for k in res["failed"]}


def main_forecast(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method forecast")
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--ticker")
    ap.add_argument("--model", default="claude")
    ap.add_argument("--mode", choices=("live", "comparison"), default="live")
    ap.add_argument("--use-target-price", action="store_true")
    ap.add_argument("--no-market", action="store_true", help="drop Step B (the benchmark's S arm)")
    ap.add_argument("--question-json", help="a QUESTION_SCHEMA file, or a no-market bank file with --question-id")
    ap.add_argument("--question-id", help="pick one question from a bank file (eval/no_market/questions_v1.json)")
    ap.add_argument("--snapshot", default=None, help="a snapshot folder, 'latest' or 'new' (default: the newest daily skill_data snapshot)")
    ap.add_argument("--stage", choices=("all", "plan", "choose", "prepare", "finish"), default="all")
    ap.add_argument("--harness", choices=("v0.4", "v0.3"), default="v0.4", help="v0.3: the version before the question was broken into parts")
    ap.add_argument("--judgement")
    ap.add_argument("--votes", type=int, default=None, help="v0.4: how often the judge is asked; the middle answer counts (default: 3 with Claude, else 1)")
    ap.add_argument("--starts", choices=("one", "three"), default="one", help="v0.4 with three votes: 'three' lets the judge runs begin at the count, the broad rate and halfway (not tested yet)")
    ap.add_argument("--drawing-idea", action="store_true", help="v0.4: one more model call, after the forecast is fixed, that proposes how to draw the page (not tried yet)")
    ap.add_argument("--reuse", help="v0.4: an earlier run's folder; its steps are taken over where the prompt is word for word the same")
    ap.add_argument("--keep", default="", help="v0.4, with --reuse: 'plan' or 'plan,choose' are taken over even if their prompt has changed since")
    ap.add_argument("--compare-with", metavar="TICKER", help="v0.4: a Kalshi market that you know asks this question; it stays hidden and is shown at the end")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    spec = json.loads(Path(a.question_json).read_text(encoding="utf-8")) if a.question_json else None
    spec = pick_question(spec, a.question_id)
    if a.stage in ("plan", "choose") or (a.stage == "prepare" and a.harness == "v0.4"):
        from . import run4
        if a.harness != "v0.4":
            raise SystemExit("--stage plan and --stage choose belong to harness v0.4")
        rc, msg = run4.stage_plan(get_snapshot(a.snapshot), out, ticker=a.ticker, text=a.question or None, question_spec=spec, mode=a.mode,
                                  use_market=not a.no_market, use_target_price=a.use_target_price) if a.stage == "plan" else \
            run4.stage_choose(out) if a.stage == "choose" else run4.stage_prepare(out)
        print(json.dumps(msg, indent=1, ensure_ascii=False))
        return rc
    if a.stage == "finish":
        pk = json.loads((out / "pack.json").read_text(encoding="utf-8"))
        j = json.loads(Path(a.judgement or out / "judgement.json").read_text(encoding="utf-8"))
        parts = str(pk.get("harness_version")).startswith("harness-v0.4")
        if parts:
            from .run4 import session_finish
            res, errs = session_finish(pk, j)
        else:
            errs = validate(j, pk, allow_web=pk["news"]["source"] in ("web", "gkg"))
        if errs:
            print(json.dumps({"ok": False, "schema_errors": errs}, indent=1, ensure_ascii=False))
            return 1
        shown, sha = out / SHOWN, _judgement_sha(j)
        if shown.exists() and json.loads(shown.read_text(encoding="utf-8"))["judgement_sha256"] != sha:
            print(json.dumps({"ok": False, "error": "this forecast is finished, logged and shown: its "
                              "judgement cannot change any more. Put judgement.json back as it was."}, indent=1))
            return 2
        if parts:
            pk = res.pop("pack")
        else:
            web = [{"url": w["source_url"], "retrieved_at": _now(), "how": "in-session WebSearch (declared)"}
                   for w in j.get("web_items") or [] if isinstance(w, dict) and w.get("source_url")]
            res = finish(pk, j, runner_id="harness-claude:session", model="claude-code-session", model_retrieved=web,
                         extra_notes="Step E in an interactive Claude Code session: web URLs are declared, not logged.")
        if res["record"] is not None:
            keep = json.loads((out / "pack.json").read_text(encoding="utf-8"))  # the pack as prepared: a cited count belongs to the judgement
            write_outputs(out, keep if not res["valid"] else pk, res, j, {"model": "claude-code-session", "stage": "finish"}, hide_target=not res["valid"])
        if parts and res["valid"]:  # only now: the pack on disk held no hidden price so far
            from .run4 import session_target
            pk = session_target(out, pk)
            write_outputs(out, pk, res, j, {"model": "claude-code-session", "stage": "finish"})
        if not res["valid"]:  # the judgement may still be corrected, so neither the output nor a report shows the price
            print(json.dumps({"ok": True, "q": res["q"], "valid": False, "failed": res["failed"], "why": _why(res),
                              "next": "correct judgement.json and run --stage finish again (the market's price is shown "
                                      "only after a valid record)"}, indent=1))
            return 1
        if (parts or pk.get("_target")) and not shown.exists():  # a v0.4 forecast is logged and has its page; one of v0.3 without a price may be done again (R-N1)
            shown.write_text(json.dumps({"judgement_sha256": sha, "at": _now()}), encoding="utf-8")
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        (out / "report.html").write_text(report_html(res["record"], result, pk, j), encoding="utf-8")
        _log_forecast(out)
        tp = pk.get("_target") or {}
        print(json.dumps({"ok": True, "snapshot": pk.get("snapshot"), "q": res["q"], "valid": res["valid"], "failed": res["failed"],
                          **({"parts": {s["name"]: round(s["p"], 4) for s in res["record"]["decomposition"]["sub_questions"]},
                              "notes": res["flags"], "market_that_asks_this": tp.get("title")} if parts else {}),
                          "market_price_shown_last": tp.get("price"), "report": str(out / "report.html")}, indent=1))
        return 0
    snap = get_snapshot(a.snapshot)
    if a.stage == "prepare":
        if not a.ticker and spec is None:
            print(json.dumps({"ok": False, "error": "free text needs --question-json (write it with the QUESTION_SCHEMA "
                              "fields first)", "schema": QUESTION_SCHEMA}, indent=1))
            return 2
        news = "web" if a.mode == "live" else "gkg"
        pk = build_pack(snap, ticker=a.ticker, question_spec=spec, use_market=not a.no_market,
                        news="gkg" if news == "gkg" else "none", use_target_price=a.use_target_price)
        pk["news"]["source"] = news
        out.mkdir(parents=True, exist_ok=True)
        (out / "pack.json").write_text(json.dumps(pk, indent=1, ensure_ascii=False), encoding="utf-8")
        view = model_view(pk)
        (out / "model_view.json").write_text(json.dumps(view, indent=1, ensure_ascii=False), encoding="utf-8")
        (out / "prompt.txt").write_text(prompt_for(view, news), encoding="utf-8")
        print(json.dumps({"ok": True, "as_of": pk["as_of"], "snapshot": pk["snapshot"], "p0": pk["p0"], "market_items": len(pk["market"]["items"]),
                          "news_items": len(pk["news"]["items"]), "prompt": str(out / "prompt.txt"),
                          "next": f"write {out / 'judgement.json'} then run --stage finish --out {out}"}, indent=1))
        return 0
    res = run_forecast(snap, out, ticker=a.ticker, text=a.question or None, question_spec=spec, model=a.model,
                       mode=a.mode, use_target_price=a.use_target_price, use_market=not a.no_market, harness=a.harness, reuse=a.reuse,
                       keep_steps=tuple(x for x in a.keep.split(",") if x), compare_with=a.compare_with, starts=a.starts, drawing_idea=a.drawing_idea,
                       votes=a.votes or (3 if a.model.startswith("claude") and a.harness == "v0.4" else 1))
    if res.get("status") == "ok":
        _log_forecast(out)
    print(json.dumps({k: res.get(k) for k in ("status", "q", "valid", "failed", "snapshot")} | {"report": str(out / "report.html")},
                     indent=1))
    return 0 if res.get("valid") else 1


def main_page(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method demo-page")
    ap.add_argument("record")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", help="a short line at the top (default: Forecast)")
    ap.add_argument("--design", choices=tuple(DESIGNS), default=DEFAULT_DESIGN)
    ap.add_argument("--story", help="plain sentences for an old record (default: story.json next to the record, if there is one)")
    ap.add_argument("--graphic", choices=("auto", "squares", "track", "river", "none"), help="how to draw “How we got here”; the default, auto, picks a form from the shape of the question (drawing.py); broadsheet only")
    ap.add_argument("--idea", help="a JSON file with a model's idea for the drawing (drawing_idea.py); refused ideas fall back to auto")
    ap.add_argument("--classic", action="store_true", help="the older page: one expert table with sliders")
    a = ap.parse_args(argv)
    rp = Path(a.record)
    rec = json.loads(rp.read_text(encoding="utf-8"))
    d = rp.parent
    def read(p, empty=None):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else empty
    result, pk = read(d / "result.json", {}), read(d / "pack.json", {})
    if a.classic:
        page = render_classic(rec, result, pk, label=a.label or "LIVE DEMO: not a scored result")
    else:
        if a.story and not Path(a.story).exists():
            ap.error(f"no such file: {a.story}")
        story = read(Path(a.story) if a.story else d / "story.json")
        page = render_page(build_view(rec, result, pk, story=story, judgement=read(d / "judgement.json"), label=a.label), a.design, a.graphic,
                           read(Path(a.idea)) if a.idea else None)
    Path(a.out).write_text(page, encoding="utf-8")
    print(a.out)
    return 0


def index_row(d: Path, href_base: Path) -> Optional[dict]:
    if not (d / "record.json").exists():
        return None
    rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
    res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    used = sum(1 for e in rec["evidence"] if e["enabled"] and e["id"].startswith("m"))
    tgt = res.get("target") or {}
    href = (d / "report.html").relative_to(href_base).as_posix() if (d / "report.html").is_relative_to(href_base) else \
        (d / "report.html").as_uri()
    return {"question": rec["question"]["text"], "q": rec["q"], "market_price": tgt.get("price"),
            "n_market_used": used, "valid": bool(res.get("valid")), "wall_s": (res.get("meta") or {}).get("wall_s"),
            "href": href, "model": rec["log"]["model"]}


TRACE_TITLES = {"d1_home_sales_sonnet_vs_qwen30b": "Step by step: Claude and the local model on US home sales",
                "d5_rba_february_sonnet_vs_qwen30b": "Step by step: Claude and the local model on the RBA in February"}


def index_links(base: Path) -> list:
    """[(href, text)] of the scoreboard and the trace pages that exist next to the index."""
    out = [("scoreboard.html", "Scoreboard: every forecast so far and how it turned out")] if (base / "scoreboard.html").is_file() else []
    for p in sorted((base / "traces").glob("*.html")) if (base / "traces").is_dir() else []:
        out.append((f"traces/{p.name}", TRACE_TITLES.get(p.stem, f"Step by step: {p.stem.replace('_', ' ')}")))
    return out


def main_index(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method demo-index")
    ap.add_argument("dirs", nargs="+", help="forecast output folders (each with record.json and report.html)")
    ap.add_argument("--out", required=True, help="index.html path (open_demo.ps1 is written next to it)")
    ap.add_argument("--bench", help="a markdown file whose table is added (the benchmark REPORT table)")
    ap.add_argument("--local", nargs="*", default=[], help="local-model forecast folders shown side by side")
    a = ap.parse_args(argv)
    out = Path(a.out)
    base = out.parent
    rows = [r for r in (index_row(Path(d), base) for d in a.dirs) if r]
    lrows = [r for r in (index_row(Path(d), base) for d in a.local) if r]
    bench = Path(a.bench).read_text(encoding="utf-8") if a.bench else None
    out.write_text(render_index(rows, bench, lrows, links=index_links(base)), encoding="utf-8")
    write_open_script(base / "open_demo.ps1")
    print(json.dumps({"index": str(out), "rows": len(rows), "local_rows": len(lrows)}))
    return 0


def main_snapshot(argv: Optional[Sequence[str]] = None) -> int:
    p = S.take(say=lambda m: print(m, file=sys.stderr))
    print((p / "snapshot.json").read_text(encoding="utf-8"))
    return 0
