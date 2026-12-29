"""Small-model mode for Step E (Prompt 75, branch forecast-local): a local model on the running ollama server.

``OllamaJudge``: ``POST /api/chat`` (inference only; nothing on the server is started, stopped or changed). An optional
native tool round (``news_search`` over the frozen GKG index, at most ``judge.MAX_TOOL_CALLS`` calls), then the final
answer with ollama's structured output, ``format = judge.JUDGEMENT_SCHEMA``, ``think: false``. The prompt is the same
short fixed prompt as every model's (``judge.prompt_for``); the evidence list is pre-computed by code (market inputs, base
rate, news hits). One repair retry on a schema failure (``repair``). The model never types a number code computed: the
runner fills defaults and p0, and the harness L1 checks them.

**Enforced search** (``--model ollama-search:<name>``, arm L30S+M, Prompt 79). In skill-bench-1 the local models made 0 news calls
in 40 runs, and qwen3:30b-a3b (a thinking-only build) ignored ``think: false`` and wrote about 6,000 tokens of reasoning in the
tool round. So the runner asks for the searches as structured output (``SEARCH_SCHEMA``: at least ``MIN_SEARCHES`` different
queries; the grammar leaves no room for a thinking block), runs them itself, shows the hits, then asks for the judgement. After
one retry a run with fewer searches gives an invalid record (``min_searches``).

**Thinking on while it searches** (``--model ollama-think:<name>``, arm L30T+M, WORKLIST_dec21b item 3). The cause of the 0 calls:
qwen3:30b-a3b's chat template always opens a ``<think>`` block, and with ``think: false`` the server hands the reasoning back as plain
``content``. In all 40 benchmark runs the model reasoned through to a finished answer there, so the tool round ended without a call
and that text went back into the prompt. With ``think: true`` the server separates reasoning, tool calls and answer:

1. search rounds (at most ``THINK_ROUNDS``): tools on, thinking on, until ``MIN_SEARCHES`` different searches have run. An answer before
   that is sent back with a short reminder. If the model still has not searched, the structured search round above does it
   (``searches_by: structured fallback``), so every run has its searches;
2. the answer: thinking on AND ``format = JUDGEMENT_SCHEMA`` (the server applies the grammar after the reasoning);
3. an answer cut off while thinking is asked for once more with thinking off: the grammar then leaves room for JSON only. The usual one
   repair (also with thinking off) stays available for a reply that fails the checks. (In skill-bench-2 the cut-off still used up the
   repair; that cost 1 of 20 records and was changed after the run.)

It is an option, not the default: in skill-bench-2 it searched on 20 of 20 tasks but was not closer to the crowd price than L30+M
(``eval/skill_benchmark/REPORT.md``).

Reasoning of earlier rounds stays in the context (the template expects it inside a tool loop) unless it would overflow ``num_ctx``.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional

from .judge import JUDGEMENT_SCHEMA, MAX_TOOL_CALLS, repair_prompt

__all__ = ["OllamaJudge", "ollama_ps", "MODELS"]

MODELS = ("qwen3:30b-a3b", "qwen3:8b")
OLLAMA = os.environ.get("IMPLIED_OLLAMA_URL") or "http://127.0.0.1:11434"
MIN_SEARCHES, MAX_SEARCHES = 2, 3
THINK_ROUNDS = 4
SEARCH_PREDICT, ANSWER_PREDICT = 6000, 7000  # token limits per call with thinking on (a runaway block is cut and repaired)
THINK_ASK = (f"\n- Required: call the news_search tool at least {MIN_SEARCHES} times, with different key words, before you answer. "
             "Keep the thinking short while you search.")
THINK_AGAIN = ("You have made {k} of the " + str(MIN_SEARCHES) + " required news_search calls. Do not answer yet: call news_search now "
               "with different key words.")
SEARCH_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["queries"], "properties": {
    "queries": {"type": "array", "minItems": MIN_SEARCHES, "maxItems": MAX_SEARCHES, "items": {"type": "string"}}}}
SEARCH_ASK = (f"First search the news. Reply with JSON only: {{\"queries\": [...]}} with {MIN_SEARCHES} to {MAX_SEARCHES} different "
              "searches of 2 to 5 key words each (names, places, the event), for news that would change the probability. "
              "You get the headlines next, and answer the question after that.")


class OllamaJudge:
    """Step E by a local model on the running ollama server (inference only; nothing on the server is changed)."""

    def __init__(self, model: str = "qwen3:30b-a3b", host: str = OLLAMA, num_ctx: int = 16384,
                 timeout_s: float = 900, tools: bool = True, options: Optional[dict] = None,
                 enforce_search: bool = False, think: bool = False):
        self.enforce_search, self.think = bool(enforce_search), bool(think)
        self.model, self.host, self.num_ctx, self.timeout_s, self.tools = model, host.rstrip("/"), int(num_ctx), \
            float(timeout_s), bool(tools)
        # G0's sampling (temperature 0.7, top-p 0.8, top-k 20); no presence penalty (it fights JSON's repeated tokens).
        self.options = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "num_ctx": self.num_ctx, **(options or {})}

    def _chat(self, messages: list, fmt=None, tools=None, think: bool = False, num_predict: Optional[int] = None) -> dict:
        opts = {**self.options, **({"num_predict": int(num_predict)} if num_predict else {})}
        body = {"model": self.model, "messages": messages, "stream": False, "think": bool(think), "options": opts}
        if fmt is not None:
            body["format"] = fmt
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    @staticmethod
    def _news_tool() -> dict:
        return {"type": "function", "function": {
            "name": "news_search", "description": "Search a frozen news-headline index (first seen before as_of).",
            "parameters": {"type": "object", "required": ["query"],
                           "properties": {"query": {"type": "string", "description": "key words"}}}}}

    def run(self, prompt: str, as_of: str, search=None, log: Optional[list] = None) -> dict:
        """-> {"reply", "messages", "calls", "stats": [...], "tool_calls_made", "tool_errors"}."""
        log = log if log is not None else []
        msgs = [{"role": "user", "content": prompt}]
        stats, calls, tool_errors = [], [], 0
        if self.think:
            return self._run_thinking(prompt, as_of, search)
        if self.enforce_search:
            if search is None:
                raise ValueError("enforced search needs a search function")
            stats, calls, tool_errors = self._searches(msgs, as_of, search)
        elif self.tools and search is not None:
            r = self._chat(msgs, tools=[self._news_tool()])
            stats.append(_stat(r))
            m = r.get("message") or {}
            tcs = m.get("tool_calls") or []
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs} if tcs else
                        {"role": "assistant", "content": m.get("content") or ""})
            for tc in tcs[:MAX_TOOL_CALLS]:
                fn = (tc.get("function") or {})
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                q = str(args.get("query") or "").strip()
                if fn.get("name") != "news_search" or not q:
                    tool_errors += 1
                    msgs.append({"role": "tool", "content": "error: unknown tool or empty query"})
                    continue
                try:
                    hits = search(q, as_of=as_of)
                    text = "\n".join(f"- {h.get('snippet') or h.get('title')} <{h['url']}>" for h in hits) or "(no hits)"
                    calls.append({"tool": "news_search", "input": q, "n": len(hits), "hits": hits})
                except Exception as e:  # noqa: BLE001
                    tool_errors += 1
                    text = f"error: {str(e)[:200]}"
                    calls.append({"tool": "news_search", "input": q, "error": text})
                msgs.append({"role": "tool", "content": text})
            msgs.append({"role": "user", "content": "Now answer with the JSON object only."})
        r = self._chat(msgs, fmt=JUDGEMENT_SCHEMA)
        stats.append(_stat(r))
        reply = (r.get("message") or {}).get("content") or ""
        msgs.append({"role": "assistant", "content": reply})
        return {"reply": reply, "messages": msgs, "calls": calls, "stats": stats, "tool_errors": tool_errors}

    def _run_thinking(self, prompt: str, as_of: str, search) -> dict:
        """Search rounds and answer with thinking on (module docstring). ``messages`` keeps all reasoning for the transcript."""
        if search is None:
            raise ValueError("thinking mode needs a search function")
        msgs = [{"role": "user", "content": prompt + THINK_ASK}]
        stats, calls, errors, seen, dropped = [], [], 0, set(), False
        spec, by = [self._news_tool()], "tool calls"

        def fits(ms: list) -> list:
            """Drop earlier reasoning from what is SENT when the last call's tokens plus an answer would not fit."""
            nonlocal dropped
            s = stats[-1] if stats else None
            if s and s["prompt_tokens"] + s["eval_tokens"] + ANSWER_PREDICT > self.num_ctx:
                dropped = True
                return [{k: v for k, v in m.items() if k != "thinking"} for m in ms]
            return ms
        ok = lambda: sum("error" not in c for c in calls)  # noqa: E731
        for _ in range(THINK_ROUNDS):
            r = self._chat(fits(msgs), tools=spec, think=True, num_predict=SEARCH_PREDICT)
            stats.append(_stat(r))
            m = r.get("message") or {}
            tcs = [{**tc, "id": tc.get("id") or f"t{len(msgs)}_{i}"} for i, tc in enumerate(m.get("tool_calls") or [])]
            msgs.append({"role": "assistant", "content": m.get("content") or "",
                         **({"thinking": m["thinking"]} if m.get("thinking") else {}), **({"tool_calls": tcs} if tcs else {})})
            for tc in tcs:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                q = " ".join(str(args.get("query") or "").split())
                if fn.get("name") != "news_search" or not q:
                    errors += 1
                    text = "error: unknown tool or empty query"
                elif q.lower() in seen:
                    text = "already searched: use different key words"
                elif ok() >= MAX_SEARCHES:
                    text = f"no more searches: the limit is {MAX_SEARCHES}"
                else:
                    seen.add(q.lower())
                    try:
                        hits = search(q, as_of=as_of)
                        text = "\n".join(f"- {h.get('snippet') or h.get('title')} <{h['url']}>" for h in hits) or "(no hits)"
                        calls.append({"tool": "news_search", "input": q, "n": len(hits), "hits": hits})
                    except Exception as e:  # noqa: BLE001 - a failed search is shown to the model and counted
                        errors += 1
                        text = f"error: {str(e)[:200]}"
                        calls.append({"tool": "news_search", "input": q, "error": text})
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "tool_name": "news_search", "content": text})
            if ok() >= MIN_SEARCHES:
                break
            if not tcs:
                msgs.append({"role": "user", "content": THINK_AGAIN.format(k=ok())})
        else:
            by = "structured fallback"
            s2, c2, e2 = self._searches(msgs, as_of, search)
            stats, calls, errors = stats + s2, calls + c2, errors + e2
        r = self._chat(fits(msgs), fmt=JUDGEMENT_SCHEMA, think=True, num_predict=ANSWER_PREDICT)
        stats.append(_stat(r))
        m = r.get("message") or {}
        reply = m.get("content") or ""
        msgs.append({"role": "assistant", "content": reply, **({"thinking": m["thinking"]} if m.get("thinking") else {})})
        if not reply.strip() or stats[-1]["done"] == "length":  # cut off: not a wrong answer, so it must not cost the one repair
            msgs.append({"role": "user", "content": "Now answer with the JSON object only."})
            r = self._chat(msgs, fmt=JUDGEMENT_SCHEMA)
            stats.append(_stat(r))
            reply = (r.get("message") or {}).get("content") or ""
            msgs.append({"role": "assistant", "content": reply})
        return {"reply": reply, "messages": msgs, "calls": calls, "stats": stats, "tool_errors": errors, "extra": {
            "searches_by": by, "reasoning_dropped": dropped, "cut_off": sum(s["done"] == "length" for s in stats),
            "thinking_chars": sum(len(x.get("thinking") or "") for x in msgs)}}

    def _searches(self, msgs: list, as_of: str, search) -> tuple[list, list, int]:
        """The enforced search round: the model writes the queries, the runner runs them. Extends ``msgs``."""
        stats, queries = [], []
        ask = SEARCH_ASK
        for _ in range(2):
            r = self._chat(msgs + [{"role": "user", "content": ask}], fmt=SEARCH_SCHEMA)
            stats.append(_stat(r))
            try:
                got = json.loads((r.get("message") or {}).get("content") or "").get("queries")
            except (ValueError, AttributeError):
                got = None
            for q in got if isinstance(got, list) else []:
                q = " ".join(str(q).split())
                if q and q.lower() not in {x.lower() for x in queries}:
                    queries.append(q)
            if len(queries) >= MIN_SEARCHES:
                break
            ask = SEARCH_ASK + f" Your last reply had {len(queries)} usable searches; give at least {MIN_SEARCHES} different ones."
        calls, errors, tcs, results = [], 0, [], []
        for k, q in enumerate(queries[:MAX_SEARCHES], 1):
            try:
                hits = search(q, as_of=as_of)
                text = "\n".join(f"- {h.get('snippet') or h.get('title')} <{h['url']}>" for h in hits) or "(no hits)"
                calls.append({"tool": "news_search", "input": q, "n": len(hits), "hits": hits})
            except Exception as e:  # noqa: BLE001 - a failed search is shown to the model and counted
                errors += 1
                text = f"error: {str(e)[:200]}"
                calls.append({"tool": "news_search", "input": q, "error": text})
            tcs.append({"id": f"s{k}", "type": "function", "function": {"name": "news_search", "arguments": {"query": q}}})
            results.append({"role": "tool", "tool_call_id": f"s{k}", "tool_name": "news_search", "content": text})
        msgs.append({"role": "user", "content": SEARCH_ASK})
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        msgs += results
        msgs.append({"role": "user", "content": "Now answer with the JSON object only. Report a useful headline with web_items."})
        return stats, calls, errors

    def repair(self, messages: list, errors: list) -> dict:
        msgs = list(messages) + [{"role": "user", "content": repair_prompt(errors)}]
        r = self._chat(msgs, fmt=JUDGEMENT_SCHEMA)
        reply = (r.get("message") or {}).get("content") or ""
        return {"reply": reply, "messages": msgs + [{"role": "assistant", "content": reply}], "stats": [_stat(r)]}

    def ask_json(self, prompt: str, schema: dict, think: bool = False, num_predict: Optional[int] = None) -> dict:
        r = self._chat([{"role": "user", "content": prompt}], fmt=schema, think=think, num_predict=num_predict)
        return {"reply": (r.get("message") or {}).get("content") or "", "stats": [_stat(r)]}


def _stat(r: dict) -> dict:
    ev, ed = r.get("eval_count") or 0, r.get("eval_duration") or 0
    pe, pd = r.get("prompt_eval_count") or 0, r.get("prompt_eval_duration") or 0
    return {"eval_tokens": ev, "eval_s": round(ed / 1e9, 3), "tok_per_s": round(ev / (ed / 1e9), 2) if ed else None,
            "prompt_tokens": pe, "prompt_s": round(pd / 1e9, 3), "total_s": round((r.get("total_duration") or 0) / 1e9, 3),
            "load_s": round((r.get("load_duration") or 0) / 1e9, 3), "done": r.get("done_reason")}


def ollama_ps(host: str = "http://127.0.0.1:11434") -> list:
    """The loaded models with their memory use (``GET /api/ps``): size, size_vram."""
    with urllib.request.urlopen(f"{host.rstrip('/')}/api/ps", timeout=10) as r:
        return json.loads(r.read().decode("utf-8")).get("models", [])


def run_local_judgement(backend: "OllamaJudge", pk: dict, view: dict, out, started: str):
    """Step E by a local model, then Step F. -> (judgement, result, meta). The transcript (OpenAI-style messages) is
    written to ``<out>/transcript.jsonl`` so the leak scanner reads it like any other."""
    import time
    from datetime import datetime, timezone
    from pathlib import Path
    from ..runners.local_tools import skill_news_search
    from .assemble import finish
    from .judge import parse_json, prompt_for, validate
    from .pack import NEWS_INDEX
    out = Path(out)
    now = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    search = skill_news_search(pk["news"].get("index") or NEWS_INDEX)
    prompt = prompt_for(view, "gkg", tool_cmd="the news_search tool, query =")
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    t0 = time.time()
    r = backend.run(prompt, pk["as_of"], search=search)
    stats = list(r["stats"])
    msgs = list(r["messages"])
    j = parse_json(r["reply"])
    errs_first = validate(j, pk, allow_web=True)
    errs = errs_first
    repaired = False
    if errs:
        r2 = backend.repair(msgs, errs)
        stats += r2["stats"]
        msgs = r2["messages"]
        j = parse_json(r2["reply"])
        errs = validate(j, pk, allow_web=True)
        repaired = True
    with open(out / "transcript.jsonl", "w", encoding="utf-8") as f:
        for m in msgs:
            f.write(json.dumps({"message": m}, ensure_ascii=False) + "\n")
    retrieved = [{"url": h["url"], "retrieved_at": now(), "how": "news_search listing (local tool)"}
                 for c in r["calls"] for h in c.get("hits") or []]
    tool_log = [{"tool": "news_search", "input": c["input"], "at": now()} for c in r["calls"]]
    invalid = bool(errs)
    if invalid:
        j = {"items": [], "summary": "schema failure: no judgement used", "_invalid": True}
    name = f"ollama{'-think' if backend.think else ''}:{backend.model}"
    res = finish(pk, j, runner_id=f"harness-{name}", model=name,
                 model_tool_log=tool_log, model_retrieved=retrieved, transcript_path=str(out / "transcript.jsonl"),
                 started_at=started)
    if invalid:
        res["valid"], res["failed"] = False, res["failed"] + ["judgement_schema"]
    if (backend.enforce_search or backend.think) and sum(1 for c in r["calls"] if "error" not in c) < MIN_SEARCHES:
        res["valid"], res["failed"] = False, res["failed"] + ["min_searches"]
    try:
        ps = [{"name": m.get("name"), "size": m.get("size"), "size_vram": m.get("size_vram")} for m in ollama_ps(backend.host)]
    except Exception:  # noqa: BLE001 - memory use is reported when available
        ps = []
    ev = sum(s["eval_tokens"] for s in stats)
    es = sum(s["eval_s"] for s in stats)
    meta = {"local_stats": stats, "eval_tokens": ev, "eval_s": round(es, 3),
            "tok_per_s": round(ev / es, 2) if es else None, "judge_wall_s": round(time.time() - t0, 2),
            "schema_errors_first": errs_first, "schema_errors_final": errs, "repaired": repaired,
            "tool_calls_made": len(r["calls"]), "tool_errors": r["tool_errors"], "ollama_ps": ps, **r.get("extra", {}),
            "calls": [{"step": "E", "status": "ok", "model": f"ollama:{backend.model}"}] +
                     ([{"step": "E-repair", "status": "ok"}] if repaired else [])}
    return j, res, meta
