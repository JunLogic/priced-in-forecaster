"""Stands in for claude.exe in the runner tests: reads the prompt on stdin, prints a stream-json transcript, and writes
``record.json`` in its working directory, following the scenario ``$FAKE_AGENT/scenario.json`` (a list: one entry per
invocation, the last one repeats). It logs every invocation to ``$FAKE_AGENT/calls.jsonl``. No network, no model."""
import json
import math
import os
import sys
import time
from pathlib import Path

home = Path(os.environ["FAKE_AGENT"])
prompt = sys.stdin.buffer.read().decode("utf-8")
log = home / "calls.jsonl"
n = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "env": sorted(os.environ), "prompt": prompt,
                        "pythonpath": os.environ.get("PYTHONPATH"), "run_file": os.environ.get("IMPLIED_METHOD_RUN_FILE"),
                        "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
scenario = json.loads((home / "scenario.json").read_text(encoding="utf-8"))
step = scenario[min(n, len(scenario) - 1)]


def say(**e):
    sys.stdout.buffer.write((json.dumps(e, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.flush()


def line(key):
    return next(x for x in prompt.splitlines() if x.startswith(f"- {key}: ")).split(": ", 1)[1]


def result(**kw):
    say(**{"type": "result", "subtype": "success", "is_error": False, "num_turns": 4, "result": "q = 0.27", "total_cost_usd": 0.1,
           "usage": {"input_tokens": 10, "output_tokens": 20}, "modelUsage": {"claude-fake-5": {}}, "permission_denials": [],
           **kw})


if step == "limit":  # refused before the model did anything
    result(is_error=True, num_turns=1, result="You've hit your limit · resets 3pm", api_error_status=429)
    sys.exit(1)
if step == "crash":
    sys.stderr.write("boom\n")
    sys.exit(3)
say(type="system", subtype="init", model="claude-fake-5", claude_code_version="9.9.9", tools=["WebSearch", "WebFetch", "Bash"])
if step == "hang":
    time.sleep(120)
say(type="rate_limit_event", rate_limit_info={"status": "allowed"})  # ordinary traffic, not a limit
say(type="assistant", message={"model": "claude-fake-5", "content": [
    {"type": "text", "text": "Looking."},
    {"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "bill floor vote"}}]})
links = [{"title": "Bill news", "url": "https://example.org/news/bill"}, {"title": "Odds", "url": "https://kalshi.com/markets/x"}]
say(type="user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content":
    "Web search results for query: \"bill floor vote\"\n\nLinks: " + json.dumps(links) + "\n\nSummary."}]})
say(type="assistant", message={"model": "claude-fake-5", "content": [
    {"type": "tool_use", "id": "t2", "name": "WebFetch", "input": {"url": "https://example.com/a", "prompt": "facts"}}]})
say(type="user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": [
    {"type": "text", "text": "The committee passed it. Of the 40 bills at this stage since 2001, 8 passed."}]}]})
# method-v0.4 (D-88.2): one base-rate answer; the runner copies its n, k, rate and query hash into base_rate.tool
# fix3b F3-M3: a real answer's query carries the run's as_of and own event, and query_hash = hash(query)
_rf = json.loads(Path(os.environ["IMPLIED_METHOD_RUN_FILE"]).read_text(encoding="utf-8")) \
    if os.environ.get("IMPLIED_METHOD_RUN_FILE") and Path(os.environ["IMPLIED_METHOD_RUN_FILE"]).is_file() else {}
_q = {"question": "bills at this stage", "horizon_days": 30.0, "as_of": _rf.get("as_of"),
      "exclude_events": sorted({str(e).upper() for e in [_rf.get("event_ticker")] if e})}
import hashlib
br_out = {"p0": 0.2, "n": 40, "n_yes": 8, "p0_event_weighted": 0.21, "ci95": [0.1, 0.35],
          "query_hash": hashlib.sha256(json.dumps(_q, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16],
          "query": _q}
br_in = {"question": "bills at this stage", "horizon_days": 30}
if step != "no_server" and _rf.get("tools_log_path"):  # D-92.1: what the runner's tool server writes in a real run
    with open(_rf["tools_log_path"], "a", encoding="utf-8", newline="\n") as f:
        for row in ({"event": "start"}, {"event": "listed"}, {"event": "call", "n": 1, "tool": "base_rate", "input": br_in,
                    "is_error": False, "result": json.dumps(br_out if step != "changed_log" else {**br_out, "n": 41}, indent=1),
                    "tool_use_id": "t3"}):
            f.write(json.dumps(row) + "\n")
say(type="assistant", message={"model": "claude-fake-5", "content": [
    {"type": "tool_use", "id": "t3", "name": "mcp__method__base_rate", "input": br_in}]})
say(type="user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3",
                                                       "content": json.dumps(br_out, indent=1)}]})
rec = {
    "record_id": line("record_id"), "mode": line("mode"), "as_of": line("as_of"),
    "question": json.loads(prompt.split("## Question block (copy verbatim into `question`)\n```json\n")[1].split("\n```")[0]),
    "base_rate": {"reference_class": "bills at this stage", "p0": 0.2, "n": 40, "source": "https://example.com/a",
                  "computation": "8/40", "source_published_at": "2026-11-30"},
    "decomposition": None,
    "evidence": [
        {"id": "e1", "claim": "committee vote", "source_url": "https://example.com/a", "published_at": "2026-12-01",
         "retrieved_at": None, "direction": "up", "log_lr": 0.7, "reason": "r", "enabled": True},
        {"id": "e2", "claim": "calendar", "source_url": "https://example.org/news/bill", "published_at": "2026-12-02",
         "retrieved_at": None, "direction": "down", "log_lr": -0.3, "reason": "r", "enabled": True}],
    "updates": {"prior_source": "base_rate", "prior": 0.2, "logit_prior": -1.3862943611198906, "sum_log_lr": 0.4,
                "logit_q_raw": -0.9862943611198906, "q_raw": 0.27164456724576296},
    "calibration": {"method": "identity", "params": {}, "q": 0.27164456724576296}, "q": 0.27164456724576296,
    "coherence": [], "log": json.loads(prompt.split("the runner fills the rest)\n```json\n")[1].split("\n```")[0]),
    "chain": {"prev_hash": None, "hash": None}, "change_log": [], "notes": None}
if rec["log"]["anchor_price"] is not None:  # stale_anchor: the prior is the anchor
    p0 = rec["log"]["anchor_price"]
    lp = math.log(p0 / (1 - p0))
    q = 1 / (1 + math.exp(-(lp + 0.4)))
    rec["base_rate"].update(reference_class="market price at the anchor", p0=p0, n=1, source="task anchor", computation="anchor",
                            source_published_at=None)
    rec["updates"].update(prior=p0, logit_prior=lp, logit_q_raw=lp + 0.4, q_raw=q)
    rec["calibration"]["q"] = rec["q"] = q
if step == "bad_arithmetic":
    rec["updates"]["q_raw"] = rec["calibration"]["q"] = rec["q"] = 0.5
if step == "wrong_facts":
    rec.update(as_of="2030-01-01T00:00:00Z", mode="no_market", record_id="mine")
    rec["evidence"][0]["source_url"] = "https://never-opened.example.net/x"
if step == "malformed":
    Path("record.json").write_text('{"record_id": "x", "mode": ', encoding="utf-8")
elif step not in ("no_record", "max_turns"):
    Path("record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    say(type="assistant", message={"content": [
        {"type": "tool_use", "id": "record-write", "name": "Write", "input": {"file_path": "record.json"}}]})
    say(type="user", message={"content": [
        {"type": "tool_result", "tool_use_id": "record-write", "content": "wrote record.json"}]})
if step == "max_turns":
    result(subtype="error_max_turns", is_error=True, result="")
    sys.exit(1)
if step == "killed_midway":  # the runner process dies here in the test: no result line
    sys.exit(0)
result()
