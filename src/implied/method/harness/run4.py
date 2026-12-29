"""harness-v0.4 from question to report, headless or in a session.

Headless (``run_parts``): three model calls, plan, choose and judge, each with a JSON schema, and at most ONE repair of these in the whole run. In
live mode a part with a weak start gets one more call before the judge: a count of past cases from a page (``counts``), with one correction of its own. The
transcript of every count and judge step is read for betting odds on the question (``odds_seen``): such a try is dropped and asked again once; if it
happens again the run is kept, and the record's check and the page say so. The
repair goes to a plan of a free-text question that cannot be read, to a choice that cannot be read (then no judgement gets one), or to a judgement that fails its checks or gives an
invalid record. Claude (``claude -p``) searches the web in the count and judge steps only (``--mode live``); a local model gets our own news index,
which code searches with the plan's searches, and answers through ollama's structured output.

When the number is known, the main reason (``because``) is checked against it. A local model always writes it again then, in one small call that knows which side the answer
is on; Claude only if its sentence contradicts the number. If that fails too, code writes the sentence (``main_reason``). The number never changes in this step.

In a session (``stage_*``, the /forecast skill): plan -> choose -> prepare (twice if a count is needed) -> finish. Each stage prints what to read, what to write and
the next command. ``state.json`` keeps the snapshot, so all stages read the same prices. ``choice_commit.json`` is written before the
prices are: from then on the plan and the choice cannot change any more.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

from . import HARNESS_VERSION_PARTS, agree as A, counts as C, odds_seen as O, snapshot as S
from .assemble import write_outputs
from .judge import parse_json
from .pack import question_for_text, question_for_ticker
from .plan import (BEFORE_LINKS, CHOICE_SCHEMA, PLAN_SCHEMA, PLAN_SCHEMA_TEXT, choose_prompt, clean_choice, clean_plan, commitment, plan_prompt, single_plan, unlinked)
from .explain import build_view
from .report import report_html
from .reason import _span, _utc_now, finish_parts, judge_prompt, judge_schema, open_candidates, reveal, reveal_target, target_reference, validate_parts, view_of

__all__ = ["run_parts", "stage_plan", "stage_choose", "stage_prepare", "stage_finish", "is_parts_pack"]

EMPTY = {"items": [], "because": "No judgement could be used.", "would_change": [], "unknowns": [], "_invalid": True}
LOCAL_PREDICT = 6000


def is_parts_pack(pack: dict) -> bool:
    return str(pack.get("harness_version")).startswith("harness-v0.4")


def _write(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _same_kind():
    from ..signals import same_kind
    return same_kind.load()


def _question(snap, ticker, spec) -> tuple:
    """(question block or None, target row or None, category)."""
    if ticker:
        q, row = question_for_ticker(snap, ticker)
        return q, row, row.get("category")
    return (question_for_text(spec), None, spec.get("category")) if spec else (None, None, None)


def _spec_of(raw) -> tuple[Optional[dict], list]:
    """The question a plan of free text wrote down."""
    from .cli import _check_spec
    spec = raw.get("question") if isinstance(raw, dict) else None
    if not isinstance(spec, dict):
        return None, ["'question' is missing"]
    errs = _check_spec({**spec, "search_terms": ["x"]})
    return (None, errs) if errs else (spec, [])


# ------------------------------------------------------------------ headless
class _Stop(Exception):
    def __init__(self, status: str, reply: str = ""):
        super().__init__(status)
        self.status, self.reply = status, reply


class _Asker:
    """One model behind the three steps. ``ask`` returns the parsed JSON (or None)."""

    def __init__(self, kind: str, backend, out: Path, as_of: str, counter, reuse=None, keep_steps=()):
        self.keep_steps, self.unlogged = set(keep_steps), 0
        self.kind, self.backend, self.out, self.as_of, self.counter = kind, backend, out, as_of, counter
        self.calls, self.tool_log, self.retrieved, self.transcript, self.last, self.model = [], [], [], None, "", None
        old = _read(out / "result.json")[0] or {}
        # the account's limit, a cap or a kill stopped the last run in this folder: keep the steps that were done
        resume = "model_limit" in (old.get("failed") or []) or not (self.out / "result.json").exists()
        self.keep = ([self.out] if resume else []) + ([Path(reuse)] if reuse else [])

    def _done(self, step: str, prompt: str, web: bool) -> Optional[dict]:
        """The reply of a finished step that asked exactly the same thing: of a run in this folder that was stopped before its result, or of the run given as ``reuse``
        (a rerun after a repair of the code pays only for the steps that changed)."""
        for f in self.keep:
            p, old = f / "steps" / step / "prompt.txt", _read(f / "steps" / step / "reply.json")[0]
            same = p.exists() and (p.read_text(encoding="utf-8") == prompt or step in self.keep_steps)
            if old and same and not (web and "retrieval_log" not in old):
                break
        else:
            return None
        got = {"tool_log": [], "retrieval_log": [], "transcript": None, "model": None, **old, "status": "ok", "wall_s": 0}
        here, there = self.out / "steps" / step / "transcript.jsonl", f / "steps" / step / "transcript.jsonl"
        if there.is_file():  # the stored path may name a folder that was moved since
            if there.resolve() != here.resolve():
                shutil.copyfile(there, here)
            got["transcript"] = str(here)
        return {**got, "asked": p.read_text(encoding="utf-8")}  # the prompt that this answer belongs to, also when the step was kept under a newer one

    def ask(self, step: str, prompt: str, schema: dict, web: bool = False, event: Optional[str] = None):
        d = self.out / "steps" / step
        d.mkdir(parents=True, exist_ok=True)
        t0, kept = time.time(), self._done(step, prompt, web) if self.kind == "claude" else None
        if self.counter and not kept:
            self.counter(step)
        if self.kind == "claude":
            r = kept or self.backend.run(prompt, d, news="web+pages" if web else "none", mode="hidden_price", as_of=self.as_of, event=event, schema=schema)
            self.calls.append({"step": step, **{k: r.get(k) for k in ("status", "wall_s", "model", "num_turns", "subtype")},
                               "rate_limit": r.get("rate_limit"), **({"reused": True} if kept else {})})
            if kept:
                (d / "prompt.txt").write_text(kept["asked"], encoding="utf-8")
            if r["status"] != "ok":
                raise _Stop(r["status"], str(r.get("reply")))
            self.tool_log += r.get("tool_log") or []
            self.retrieved += r.get("retrieval_log") or []
            self.model = r.get("model") or self.model
            if web or self.transcript is None:
                self.transcript = r.get("transcript")
            self.step_transcript = r.get("transcript")
        else:
            (d / "prompt.txt").write_text(prompt, encoding="utf-8")
            r = self.backend.ask_json(prompt, schema, think=getattr(self.backend, "think", False), num_predict=LOCAL_PREDICT)
            self.calls.append({"step": step, "status": "ok", "model": f"ollama:{self.backend.model}", "wall_s": round(time.time() - t0, 2),
                               "stats": r.get("stats")})
            with open(self.out / "transcript.jsonl", "a", encoding="utf-8") as f:
                for m in ({"role": "user", "content": prompt}, {"role": "assistant", "content": r["reply"]}):
                    f.write(json.dumps({"message": m}, ensure_ascii=False) + "\n")
            self.transcript = str(self.out / "transcript.jsonl")
        self.last = str(r["reply"])
        _write(d / "reply.json", {"reply": self.last, **({k: r.get(k) for k in ("model", "tool_log", "retrieval_log", "transcript")} if self.kind == "claude" else {})})
        return parse_json(self.last)

    def ask_unseen(self, step: str, prompt: str, schema: dict, question: dict, log: list):
        """A step with web search -> (parsed answer, ``odds_seen.scan`` of its searches). If they showed betting odds or a published chance on the question, the whole
        try is dropped, with what it read, and the step is asked once more; the second try stands, whatever it saw."""
        before = list(self.tool_log), list(self.retrieved)
        raw = self.ask(step, prompt, schema, web=True, event=question.get("event_ticker"))
        seen = O.scan(self.step_transcript, question)
        if seen["hits"]:
            log.append({"step": step, "dropped": True, "hits": seen["hits"]})
            self.tool_log, self.retrieved = before
            raw = self.ask(step + "-again", prompt + O.AGAIN, schema, web=True, event=question.get("event_ticker"))
            seen = O.scan(self.step_transcript, question)
            if seen["hits"]:
                log.append({"step": step + "-again", "dropped": False, "hits": seen["hits"]})
        return raw, seen

    def repair(self, prompt: str, errors: list, schema: dict, step: str = "repair"):
        """The run's one second try: the same brief, the first answer and what was wrong with it. No tools."""
        p = (prompt + "\n\nYour previous answer:\n" + self.last[-14000:] + "\n\nIt did not pass the checks:\n- " + "\n- ".join(errors[:14])
             + "\n\nAnswer again with the complete corrected JSON object. Keep what was fine. Do not search again.")
        return self.ask(step, p, schema)


def run_parts(snap, out_dir, *, ticker: Optional[str] = None, text: Optional[str] = None, question_spec: Optional[dict] = None,
              model: str = "claude", mode: str = "live", use_target_price: bool = False, use_market: bool = True, record_id: Optional[str] = None,
              counter=None, label: str = "LIVE DEMO: not a scored result", backend=None, same_kind="default", search=None, open_page=None, reuse=None, votes: int = 1,
              keep_steps=(), compare_with: Optional[str] = None, starts: str = "one", drawing_idea: bool = False) -> dict:
    """``drawing_idea``: ask the model how to draw the finished page (drawing_idea.py; opt-in, never tried with a model yet). ``starts``: "three" lets the three judge runs begin at the count, at the broad rate and halfway (``counts.other_start``; opt-in, not tested yet). ``keep_steps``: steps (of "plan" and "choose") that a rerun takes over from ``reuse`` even if their prompt has changed since; the choice must have had the same markets
    on offer. ``compare_with``: a market that the user says asks the question (hidden, and shown at the end). The whole v0.4 run; the same arguments and result as ``cli.run_forecast``. ``reuse``: the folder of an earlier run whose steps are taken over where the
    prompt is word for word the same. ``votes``: how often the judge is asked, independently; the middle answer is the forecast and the page shows them all. More than
    one also means two counts of past cases, pooled. ``backend``, ``same_kind``, ``search`` and ``open_page`` are
    for tests."""
    from .cli import judge_backend
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, started = time.time(), _utc_now()
    kind, be = (("claude", None) if model.startswith("claude") else ("ollama", None)) if backend is not None else judge_backend(model)
    be = backend if backend is not None else be
    web = kind == "claude" and mode == "live"
    look = web and not use_target_price  # read what its searches showed; with --use-target-price the price is no secret
    sk = _same_kind() if same_kind == "default" else same_kind
    question, row, category = _question(snap, ticker, question_spec)
    if question is None and not text:
        raise ValueError("give a ticker, a question spec or the question text")
    if set(keep_steps) - {"plan", "choose"} or keep_steps and not reuse:
        raise ValueError("only plan and choose can be kept, and only from a run given with reuse")
    asker, repaired, odds = _Asker(kind, be, out, snap.as_of_utc, counter, reuse, keep_steps), False, []
    meta = {"model": model, "mode": mode, "harness": HARNESS_VERSION_PARTS, "news": "web" if web else "gkg", "calls": asker.calls, "started_at": started,
            **({"reused_from": str(reuse)} if reuse else {}), **({"kept_steps": list(keep_steps)} if keep_steps else {}), "odds_seen": odds}

    def stopped(e: _Stop) -> dict:
        meta["wall_s"] = round(time.time() - t0, 2)
        res = {"valid": False, "failed": [f"model_{e.status}"], "meta": meta}
        _write(out / "result.json", {**res, "reply": e.reply[-500:]})
        return {**res, "status": e.status}
    try:
        # ---- 1. plan
        free = question is None
        prompt, schema = plan_prompt(question, snap.as_of_utc, text), PLAN_SCHEMA_TEXT if free else PLAN_SCHEMA
        raw = asker.ask("plan", prompt, schema)
        if free:
            spec, errs = _spec_of(raw)
            if errs:
                repaired, raw = True, asker.repair(prompt, errs, schema)
                spec, errs = _spec_of(raw)
                if errs:
                    raise RuntimeError(f"the question could not be written down: {errs}; reply: {asker.last[:300]}")
            question, category = question_for_text(spec), spec.get("category")
            _write(out / "question.json", spec)
        plan, errs = clean_plan(raw, question, category)
        if plan is None:
            meta["plan_errors"] = errs
            plan = single_plan(question, "", category=category)
        _write(out / "plan.json", plan)
        # ---- 2. choose, without prices
        cand, hidden = open_candidates(snap, question, plan, row, use_market=use_market, use_target_price=use_target_price, same_kind=sk)
        if "choose" in keep_steps:
            old = ((_read(Path(reuse) / "pack.json")[0] or {}).get("choice") or {})
            if old.get("offered_markets") != cand["market_ids"]:
                raise ValueError("the kept choice was made from another list of markets, so its ids would point to the wrong ones: ask again")
        choice = asker.ask("choose", choose_prompt(question, plan, cand), CHOICE_SCHEMA) if cand["market_ids"] or cand["past_ids"] else {}
        if not isinstance(choice, dict) and not repaired:  # nothing was dropped on purpose: ask once more, and say so on the page if that fails too
            repaired, choice = True, asker.repair(choose_prompt(question, plan, cand), ["it was not one complete JSON object"], CHOICE_SCHEMA, "repair-choose")
        if not isinstance(choice, dict):
            meta["choice_unread"] = True
        # ---- prices and counts, then 3. judge
        pk = reveal(snap, question, plan, cand, hidden, choice, target_row=row, news="gkg", use_market=use_market, use_target_price=use_target_price,
                    same_kind=sk, category=category, search=search, record_id=record_id, compare_with=compare_with)
        pk["news"]["source"] = "web" if web else "gkg"
        counted = None  # what the count steps saw of the answer
        if web and C.needs_count(pk):
            prompt = C.count_prompt(pk, _left(pk))
            pages: dict = {}
            page = lambda u: pages.setdefault(u, (open_page or C.open_page)(u))  # noqa: E731 - one visit per page
            found, tries, before = [], [], list(asker.retrieved)
            for k in range(2 if votes > 1 else 1):  # a forecast that is asked several times also counts twice, and the cases are pooled (``counts.pool``)
                step = "count" + (str(k + 1) if k else "")
                asker.retrieved, got = list(before), {}
                raw, seen = asker.ask_unseen(step, prompt, C.COUNT_SCHEMA, question, odds) if look else \
                    (asker.ask(step, prompt, C.COUNT_SCHEMA, web=True, event=question.get("event_ticker")), {"hits": []})
                counted = counted or (seen["hits"][0] if seen["hits"] else None)
                bad = C.apply(pk, raw, asker.retrieved, page, got)
                meta[f"{step}_problems_first"], refused, replies = bad, pk["counts"]["refused"], [raw]
                if bad:
                    raw = asker.repair(prompt, bad, C.COUNT_SCHEMA, f"{step}-repair")
                    meta[f"{step}_problems_final"] = C.apply(pk, raw, asker.retrieved, page, got)
                    refused, replies = refused + pk["counts"]["refused"], [*replies, raw]
                tries.append((got, refused, replies))
                _write(out / f"{step}.json", raw)
                found.append(got)
                before = list(asker.retrieved)
            pk["refused_counts"] = C.lost([t[:2] for t in tries])
            C.settle(pk, found, C.unconfirmed(pk["parts"], tries))
        view = view_of(pk)
        prompt, schema = judge_prompt(view, pk, web), judge_schema(web)
        _write(out / "model_view.json", view)
        (out / "prompt.txt").write_text(prompt, encoding="utf-8")
        head = {k: list(getattr(asker, k)) for k in ("tool_log", "retrieved")}  # what the steps before the judge looked at; each vote adds only its own

        spread = C.three_starts(pk) if starts == "three" and votes >= 3 else []  # empty: there are no three places to begin

        def vote(step: str, may_repair: bool, pk: dict, prompt: str) -> dict:
            asker.tool_log, asker.retrieved, asker.transcript = list(head["tool_log"]), list(head["retrieved"]), None
            j, seen = asker.ask_unseen(step, prompt, schema, question, odds) if look else (asker.ask(step, prompt, schema, web=web, event=question.get("event_ticker")), None)
            if seen and counted and not seen["hits"]:  # the start was counted by a step that had seen odds
                seen = {**seen, "hits": [{**counted, "step": "count"}]}
            searched = asker.transcript
            name = asker.model or getattr(be, "model", model)
            name = name if kind == "claude" else f"ollama{'-think' if getattr(be, 'think', False) else ''}:{be.model}"

            def finish(j) -> dict:
                return finish_parts(pk, j, runner_id=f"harness-{kind if kind == 'claude' else ''}{':' if kind == 'claude' else ''}{name}", model=name,
                                    model_tool_log=asker.tool_log, model_retrieved=asker.retrieved, transcript_path=searched or asker.transcript, started_at=started, seen=seen)
            errs = validate_parts(j, pk, web)
            v = {"schema_errors_first": errs, "repaired": False}
            res = None if errs else finish(j)
            why = errs if errs else ([] if res["valid"] else [f"{k}: {x}" for k, x in failures(res).items()])
            lost = lost_items(res, j) if res is not None and not why else []
            why = why or [LOST.format(x=x, as_of=pk["as_of"], pages="; ".join(r["url"] for r in asker.retrieved if r.get("via") == "WebFetch" and r.get("status") in (None, "ok"))[:3000]) for x in lost]
            if why and may_repair:
                v["repaired"], first = True, (j, res)
                j2 = asker.repair(prompt, why, schema, "repair" + step.removeprefix("judge"))
                errs2 = validate_parts(j2, pk, web, strict=False)
                if not errs2:
                    j, res, errs = j2, finish(j2), []
                else:
                    (j, res), errs = first, errs if res is None else []
                    v["repair_errors"] = errs2
            if errs and res is None and not validate_parts(j, pk, web, strict=False):  # only a label was too long
                res, errs = finish(j), []
            return {**v, "schema_errors_final": errs, "j": j, "res": res, "seen": seen, "pk": pk}

        got = []
        for k in range(max(1, votes)):
            try:
                mine = spread[k % 3] if spread else pk
                got.append(vote("judge" + (str(k + 1) if k else ""), not repaired, mine, judge_prompt(view_of(mine), mine, web) if spread else prompt))
            except _Stop as e:
                if not any(v["res"] and v["res"]["valid"] for v in got):
                    raise
                meta["votes_stopped"] = e.status  # the votes that are in still make a forecast
                break
        good = sorted((v for v in got if v["res"] and v["res"]["valid"]), key=lambda v: v["res"]["q"])
        best = good[(len(good) - 1) // 2] if good else got[0]  # the middle one, whole: its numbers and its sentences belong together
        if votes > 1:
            meta["votes_asked"] = votes
            meta["votes"] = [{"q": v["res"]["q"] if v["res"] else None, "valid": bool(v["res"] and v["res"]["valid"]), "shown": v is best, "saw_odds": bool(v["seen"] and v["seen"]["hits"]),
                              **({"start": C.THREE[i % 3], "starts": {p["id"]: round(p["start"]["p"], 4) for p in v["pk"]["parts"]}} if spread else {})} for i, v in enumerate(got)]
        if spread:  # the folder shows what the judge that counts was given
            _write(out / "model_view.json", view_of(best["pk"]))
            (out / "prompt.txt").write_text(judge_prompt(view_of(best["pk"]), best["pk"], web), encoding="utf-8")
        j, res, errs, pk = best["j"], best["res"], best["schema_errors_final"], best["pk"]
        repaired = repaired or best["repaired"]
        priced = _priced(got, good, best, counted)
        meta.update({k: best[k] for k in ("schema_errors_first", "repair_errors") if k in best})
    except _Stop as e:
        return stopped(e)
    meta["schema_errors_final"], meta["repaired"] = errs, repaired
    if res is None:
        j, res = EMPTY, finish_parts(pk, EMPTY, runner_id=f"harness-{kind}", model=asker.model or model, model_tool_log=asker.tool_log, model_retrieved=asker.retrieved,
                                     transcript_path=asker.transcript, started_at=started, seen=best["seen"])
        res["valid"], res["failed"] = False, res["failed"] + ["judgement_schema"]
    res["price_seen"] = priced
    res["harness"].update(O.others_saw(priced, res["harness"].get("answer_hidden")))
    if res["record"] is not None and res["valid"]:
        meta["because"] = main_reason(asker, res, j, always=kind == "ollama")
    for x in odds:
        res["flags"].append(f"{x['step']}: a web search showed {'betting odds' if x['hits'][0]['kind'] == 'betting' else 'a published chance'} on the question "
                            f"(\"{x['hits'][0]['quote']}\"); " + ("this try was dropped and asked again" if x["dropped"] else "it was the second try, so it stands"))
    meta["wall_s"] = round(time.time() - t0, 2)
    return save(out, res, j, meta, label, asker if drawing_idea else None)


def main_reason(asker, res: dict, j: dict, always: bool) -> dict:
    """The sentence at the top of the page, made to fit the finished number. Changes ``story.because`` of the record and ``because`` of the judgement, nothing else.
    -> who wrote it, the judge's first sentence and what was wrong with it."""
    rec, pk = res["record"], res["pack"]
    first = str(j.get("because") or "")
    wrong = A.because_conflict(first, rec["q"], rec["question"]["text"])
    if not wrong and not always:
        return {"by": "judge"}
    if A._middle(float(rec["q"])):  # there is no likelier side to explain
        rec["story"]["because"] = j["because"] = A.code_because(rec)
        return {"by": "code", "first": first, "first_problem": wrong}
    log = {"by": "second call", "first": first, "first_problem": wrong}
    texts = [rec["question"]["resolution_criteria"]]
    try:
        raw = asker.ask("because", A.because_prompt(rec), A.BECAUSE_SCHEMA)
        said, errs = A.because_errors(raw, rec, texts, pk["denied"]["tickers"] if not pk.get("use_target_price") else ())
    except Exception as e:  # noqa: BLE001 - the forecast is done; a limit or a dead server must not lose it
        said, errs = "", [f"the call failed: {type(e).__name__}"]
    if errs:
        log.update(by="code", second=said, second_problems=errs)
        said = A.code_because(rec)
    rec["story"]["because"] = said
    j["because_first"], j["because"] = first, said
    return log


def _priced(got: list, good: list, best: dict, counted: Optional[dict]) -> Optional[dict]:
    """For the page (``odds_seen.told``): did the count, the run shown or another run behind the middle answer see odds on the question?"""
    votes = good or got
    hit = [v for v in votes if v["seen"] and v["seen"]["hits"]]
    if not hit:
        return None
    if counted:
        return {"where": "count", "kind": counted["kind"], "quote": counted["quote"], "votes": len(votes), "of": len(votes)}
    v = best if any(x is best for x in hit) else hit[0]
    h = v["seen"]["hits"][0]
    return {"where": "shown" if v is best else "other", "kind": h["kind"], "quote": h["quote"], "votes": len(hit), "of": len(votes)}


LOST = ("{x}. An item that is left out does not count, and no sentence may rest on it. If another page that you opened reports the same and is dated before {as_of}, "
        "cite that page with its own date; otherwise take the item out, and what \"because\" says on the strength of it. You opened: {pages}")


def lost_items(res: dict, j: dict) -> list:
    """What code left out although the judge gave it weight. The strongest evidence of a run was once lost that way, with a sentence that still rested on it."""
    heavy = {f"w{k}" for k, w in enumerate(j.get("web_items") or [], 1) if isinstance(w, dict) and isinstance(w.get("log_lr"), (int, float)) and abs(w["log_lr"]) >= 0.2}
    return [f for f in res.get("flags") or [] if " left out: " in f and f.split(" ")[0] in heavy]


def _left(pk: dict) -> str:
    from .pack import _days
    return _span(_days(pk["as_of"], pk["question"]["deadline"])).removeprefix("about ")


def failures(res: dict) -> dict:
    checks = {**res["l1"]["checks"], **res["harness"]}
    return {k: str((checks.get(k) or {}).get("detail"))[:400] for k in res["failed"]}


def _idea(asker, record: dict, result: dict, pack: dict, j: dict, out: Path):
    """A model's proposal for the drawing, after everything else is fixed and saved (``--drawing-idea``). None if the call fails; drawing.py checks what it says."""
    from . import drawing_idea as I
    try:
        raw = asker.ask("drawing", I.prompt(build_view(record, result, pack, judgement=j)), I.SCHEMA)
        _write(out / "drawing.json", raw)
        return raw
    except Exception as e:  # noqa: BLE001 - the forecast is done
        print(f"NOTE: no idea for the drawing ({type(e).__name__})", file=sys.stderr)
        return None


def save(out: Path, res: dict, j: dict, meta: dict, label: str, asker=None) -> dict:
    """``asker``: only with ``--drawing-idea``; it is asked how to draw the finished page."""
    pk = res.pop("pack")
    slim = {k: v for k, v in res.items() if k != "record"}
    if res["record"] is None:
        _write(out / "pack.json", pk)
        _write(out / "judgement.json", j)
        _write(out / "result.json", {**slim, "meta": meta, "target": None})
        return {**slim, "meta": meta, "status": "ok", "snapshot": pk["snapshot"]}
    write_outputs(out, pk, res, j, meta)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    idea = _idea(asker, res["record"], result, pk, j, out) if asker is not None else None
    (out / "report.html").write_text(report_html(res["record"], result, pk, j, label=label, proposal=idea), encoding="utf-8")
    return {**slim, "meta": meta, "status": "ok", "snapshot": pk["snapshot"]}


# ------------------------------------------------------------------ in a session
CMD = "py -m implied.method forecast"


def _state(out: Path) -> dict:
    p = out / "state.json"
    if not p.is_file():
        raise SystemExit(f"{p} is not there: start with --stage plan")
    return json.loads(p.read_text(encoding="utf-8"))


def _read(p: Path) -> tuple[Optional[dict], Optional[str]]:
    if not p.is_file():
        return None, f"{p} is not there yet"
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        return (d, None) if isinstance(d, dict) else (None, f"{p} is not one JSON object")
    except ValueError as e:
        return None, f"{p} is not valid JSON: {e}"


def _open(out: Path) -> tuple:
    st = _state(out)
    snap = S.load(st["snapshot_path"])
    raw, err = _read(out / "plan.json")
    if err:
        return st, snap, None, None, None, None, [err]
    spec, errs = (st["question_spec"], []) if st["ticker"] or st["question_spec"] else _spec_of(raw)
    if errs:
        return st, snap, None, None, None, None, errs
    q, row, cat = _question(snap, st["ticker"], spec)
    plan, errs = clean_plan(raw, q, cat)
    return st, snap, q, row, cat, plan, errs


def stage_plan(snap, out: Path, *, ticker=None, text=None, question_spec=None, mode="live", use_market=True, use_target_price=False) -> tuple[int, dict]:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "choice_commit.json").is_file():
        return 2, {"ok": False, "error": f"{out} already holds a forecast whose prices were read. Use a new folder."}
    q, _, _ = _question(snap, ticker, question_spec)
    if q is None and not text:
        return 2, {"ok": False, "error": "give the question, a --ticker or a --question-json"}
    _write(out / "state.json", {"harness": HARNESS_VERSION_PARTS, "snapshot_path": str(snap.path), "snapshot_id": snap.snapshot_id, "ticker": ticker,
                                "text": text, "question_spec": question_spec, "mode": mode, "use_market": use_market, "use_target_price": use_target_price})
    (out / "plan_prompt.txt").write_text(plan_prompt(q, snap.as_of_utc, text), encoding="utf-8")
    from .pack import snapshot_info
    return 0, {"ok": True, "stage": "plan", "snapshot": snapshot_info(snap), "read": str(out / "plan_prompt.txt"), "write": str(out / "plan.json"),
               "then": f"{CMD} --stage choose --out {out}"}


def stage_choose(out: Path) -> tuple[int, dict]:
    st, snap, q, row, cat, plan, errs = _open(out)
    if errs:
        return 1, {"ok": False, "stage": "choose", "problems": errs, "fix": str(out / "plan.json"), "then": f"{CMD} --stage choose --out {out}"}
    if (out / "choice_commit.json").is_file():
        return 2, {"ok": False, "error": "the prices were already read for this folder's choice. Use a new folder to plan again."}
    cand, hidden = open_candidates(snap, q, plan, row, use_market=st["use_market"], use_target_price=st["use_target_price"], same_kind=_same_kind())
    (out / "choose_prompt.txt").write_text(choose_prompt(q, plan, cand), encoding="utf-8")
    return 0, {"ok": True, "stage": "choose", "parts": [f"{p['id']}: {p['name']}" for p in plan["parts"]], "markets_found": len(cand["market_ids"]),
               "past_questions_found": len(cand["past_ids"]), "markets_hidden_because_they_ask_the_question": len(hidden["tickers"]),
               "read": str(out / "choose_prompt.txt"), "write": str(out / "choice.json"), "then": f"{CMD} --stage prepare --out {out}"}


def stage_prepare(out: Path) -> tuple[int, dict]:
    st, snap, q, row, cat, plan, errs = _open(out)
    raw, err = _read(out / "choice.json")
    if errs or err:
        return 1, {"ok": False, "stage": "prepare", "problems": errs or [err], "then": f"{CMD} --stage prepare --out {out}"}
    sk = _same_kind()
    cand, hidden = open_candidates(snap, q, plan, row, use_market=st["use_market"], use_target_price=st["use_target_price"], same_kind=sk)
    if isinstance(raw, dict) and re.fullmatch(r"harness-v0\.4(?:\.[0-6])?", str(st.get("harness") or "")):
        raw = {**raw, BEFORE_LINKS: True}
    bare = [] if (out / "choice_commit.json").is_file() else unlinked(raw)  # a choice whose prices were read stays as it is
    if bare:
        return 1, {"ok": False, "stage": "prepare", "problems": [f"{i}: give 'shared', 'link' and 'if_yes' for this market, or take it out" for i in bare],
                   "fix": str(out / "choice.json"), "then": f"{CMD} --stage prepare --out {out}"}
    choice, dropped = clean_choice(raw, plan, cand)
    sha, cp = commitment(plan, cand, choice), out / "choice_commit.json"
    if cp.is_file() and json.loads(cp.read_text(encoding="utf-8"))["sha256"] != sha:
        return 2, {"ok": False, "error": "the prices of the first choice were already read, so plan.json and choice.json cannot change any more. Put them "
                   "back, or start again in a new folder."}
    if not cp.is_file():
        _write(cp, {"sha256": sha, "at": _utc_now(), "choice": choice})
    pk = reveal(snap, q, plan, cand, hidden, raw, target_row=row, use_market=st["use_market"], use_target_price=st["use_target_price"], same_kind=sk,
                category=cat)
    web = st["mode"] == "live"
    pk["news"]["source"] = "web" if web else "gkg"
    if web and C.needs_count(pk):
        cf, again = out / "count.json", f"{CMD} --stage prepare --out {out}"
        if not cf.is_file():
            (out / "count_prompt.txt").write_text(C.count_prompt(pk, _left(pk)), encoding="utf-8")
            return 0, {"ok": True, "stage": "prepare, first half", "why": "these parts have only a weak starting point: "
                       + ", ".join(p["name"] for p in C.needs_count(pk)), "read": str(out / "count_prompt.txt"), "write": str(cf), "then": again}
        got, err = _read(cf)
        cited = [{"url": x.get("source_url"), "retrieved_at": _utc_now(), "how": "in-session page (declared)"} for x in [*((got or {}).get("counts") or []), *((got or {}).get("own_records") or [])] if isinstance(x, dict)]
        taken, rf = {}, out / "count_refused.json"
        bad = [err] if err else C.apply(pk, got, cited, into=taken)
        refused = ((_read(rf)[0] or {}).get("refused") or []) + (pk["counts"]["refused"] if not err else [])
        if refused:
            _write(rf, {"refused": refused})
        if not bad:
            pk["refused_counts"] = C.lost([(taken, refused)])
            C.settle(pk, [taken])
        if bad:
            return 1, {"ok": False, "stage": "prepare, first half", "problems": bad, "fix": str(cf), "or": "take the count out of 'counts' if no page gives an honest one",
                       "then": again}
    view = view_of(pk)
    _write(out / "pack.json", target_reference(pk))  # without the hidden price: the model that judges can read this file
    _write(out / "model_view.json", view)
    (out / "prompt.txt").write_text(judge_prompt(view, pk, web), encoding="utf-8")
    return 0, {"ok": True, "stage": "prepare", "starting_points": [f"{p['name']}: {p['start']['sentence']}" + (" (weak)" if p["start"]["weak"] else "")
                                                                  for p in pk["parts"]],
               "markets_used": len(pk["market"]["items"]), "news_found": len(pk["news"]["items"]), "left_out": dropped, "read": str(out / "prompt.txt"),
               "write": str(out / "judgement.json"), "then": f"{CMD} --stage finish --out {out}"}


def session_target(out: Path, pk: dict) -> dict:
    """The pack with the hidden price, looked up again in the snapshot now that the forecast is final."""
    return reveal_target(pk, S.load(_state(out)["snapshot_path"])) if pk.get("_target_ref") else pk


def session_finish(pk: dict, j: dict) -> tuple[Optional[dict], list]:
    """(result, problems) of a judgement written in a session: its web pages are declared, not logged. What a search showed is known only from the
    judgement itself: odds in a claim, or the optional field "saw_odds" ("the summary said 80% on Polymarket")."""
    web = pk["news"]["source"] == "web"
    errs = validate_parts(j, pk, web)
    if errs:
        return None, errs
    pages = [x.get("source_url") for x in j.get("web_items") or [] if isinstance(x, dict)]
    got = [{"url": u, "retrieved_at": _utc_now(), "how": "in-session WebSearch (declared)"} for u in dict.fromkeys(pages) if u]
    said = " ".join(str(j.get("saw_odds") or "").split())
    hits = [{"kind": "betting", "value": None, "quote": said[:170]}] if said else []
    for w in j.get("web_items") or []:
        hits += O.odds_in(str(w.get("claim") or ""), pk["question"])[0] if isinstance(w, dict) else []
    seen = {"scanned": False, "hits": hits, "other": []} if web and not pk.get("use_target_price") else None
    res = finish_parts(pk, j, runner_id="harness-claude:session", model="claude-code-session", model_retrieved=got,
                        extra_notes="Judged in an interactive Claude Code session: web pages are declared, not logged.", seen=seen)
    if res["valid"] and (wrong := A.because_conflict(j.get("because"), res["q"], pk["question"]["text"])):
        return None, [f"'because': {wrong}. Rewrite only this sentence, so that it explains the answer that your steps lead to. Leave every item and number as it is."]
    res["price_seen"] = {"where": "shown", "kind": hits[0]["kind"], "quote": hits[0]["quote"], "votes": 1, "of": 1} if seen and hits else None
    return res, []
