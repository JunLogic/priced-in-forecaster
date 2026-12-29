"""Tasks in, prompt out, record back: everything both runners do the same way around one agent run.

The prompt is the skill (``.claude/skills/bayes-forecast/SKILL.md``, verbatim) plus the task's **agent view** and nothing
else: ``load_tasks`` refuses any path inside a ``targets`` folder and reads only ``tasks/*.jsonl``, and every view passes
the bank's structural leak guard again before it is used.

``finalise`` turns the agent's JSON into the stored record. The runner owns the facts that are not judgement (ids, mode,
as_of, the question block, the log): it takes them from the Task, never from the record, and reports every difference
(``task_mismatches``). So L1 judges source dates against the task's as_of even if the agent wrote another one. It never touches
the base rate, the evidence, the updates, the calibration or q.
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ..bank.tasks import MODES, Task, TaskLeakError, check_agent_view, question_block
from ..version import METHOD_VERSION
from . import RUNNER_VERSION
from .denylist import DENIED_MODES, domains_for
from .transcript import record_tool_calls

__all__ = ["REPO", "SKILL_PATH", "skill_text", "sha256_text", "load_tasks", "select_tasks", "safe_name", "question_block",
           "related_questions", "record_id_for", "task_section", "build_prompt", "repair_prompt", "extract_json", "task_mismatches",
           "finalise", "bank_roots"]

REPO = Path(__file__).resolve().parents[4]
SKILL_PATH = REPO / ".claude" / "skills" / "bayes-forecast" / "SKILL.md"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def skill_text(path: Optional[Path] = None) -> str:
    """The skill with ``\\n`` line ends, so its hash is the same on every machine."""
    return Path(path or SKILL_PATH).read_text(encoding="utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------ tasks
def _no_targets(p: Path) -> Path:
    if any(part.lower() == "targets" for part in p.parts) or p.name.lower().startswith("targets"):
        raise TaskLeakError(f"a runner never reads targets: {p}")
    return p


def _view_ok(v: dict) -> dict:
    Task(**{"visible_price": None, "anchor": None, "family": None, "horizon_days": None, **v})
    check_agent_view(v, v["mode"], [])  # structure only: the runner has no target to compare with
    return v


def load_tasks(sources: Sequence, sealed_runner: bool = False) -> list[dict]:
    """Agent views from bank folders (``<bank>/tasks/<mode>.jsonl``), task files or glob patterns, in order.

    Every file goes through ``seal.guard``: a mid-week update task of the confirm stream (its ``prior_record`` holds the
    arm's earlier q) is refused without a look (B-M1). ``sealed_runner``: the batch runner's in-store exemption: a file
    INSIDE the sealed store is read unguarded, because the runner keeps a confirm batch's prompts, records and output in
    the store and prints nothing of them (``BatchRunner.select_stream``)."""
    from .. import seal
    files: list[Path] = []
    for s in sources:
        matches = sorted(glob.glob(str(s))) if any(c in str(s) for c in "*?[") else [str(s)]
        if not matches:
            raise FileNotFoundError(f"no task file matches {s}")
        for m in matches:
            p = _no_targets(Path(m))
            if p.is_dir():
                d = p if p.name == "tasks" else p / "tasks"
                found = [d / f"{mode}.jsonl" for mode in MODES if (d / f"{mode}.jsonl").exists()]
                if not found:
                    raise FileNotFoundError(f"no tasks/<mode>.jsonl under {p}")
                files += found
            else:
                files.append(p)
    out, seen = [], set()
    store = seal.sealed_root().resolve() if sealed_runner else None
    for p in files:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").split("\n") if line.strip()]
        if store is None or not _store_task_file(p, store):
            rows = seal.guard(rows, "tasks", [p])
        for i, row in enumerate(rows, 1):
            try:
                v = _view_ok(row)
            except Exception as e:  # noqa: BLE001 - B2-M2: never echo a row's values (a records file holds q)
                keys = sorted(row)[:12] if isinstance(row, dict) else type(row).__name__
                raise ValueError(f"{p.name} line {i} is not a task ({type(e).__name__}; keys {keys})") from None
            if v["task_id"] not in seen:
                seen.add(v["task_id"])
                out.append(v)
    return out


def _store_task_file(p: Path, store: Path) -> bool:
    """B2-M2: the runner's in-store exemption covers only a bank's task files, ``<store>/banks/**/tasks/<mode>.jsonl``,
    never a records, status or chain file that happens to lie in the store."""
    rp = p.resolve()
    if not rp.is_relative_to(store):
        return False
    rel = rp.relative_to(store).parts
    return len(rel) >= 3 and rel[0] == "banks" and rel[-2] == "tasks" and rel[-1] in {f"{m}.jsonl" for m in MODES}


def bank_roots(sources: Sequence) -> list[Path]:
    """Folders the agent must never see, for the given task sources: each bank, or its parent when that holds all the banks
    (``runs/method/bank``: other banks' forecast tasks show prices, and ``raw/`` holds every quote)."""
    out = set()
    for s in sources:
        p = Path(str(s)).resolve()
        while any(c in str(p) for c in "*?["):
            p = p.parent
        bank = p.parent.parent if p.suffix == ".jsonl" and p.parent.name == "tasks" else p.parent if (
            p.suffix == ".jsonl" or p.name == "tasks") else p
        out.add(bank.parent if bank.parent.name == "bank" else bank)
    return sorted(out)


def select_tasks(tasks: list[dict], per_mode: Optional[dict] = None, per_event: Optional[int] = None,
                 ids: Optional[Iterable[str]] = None, limit: Optional[int] = None) -> list[dict]:
    """File order, at most ``per_event`` tasks of one event within a mode and ``per_mode[mode]`` tasks of a mode (a mode
    missing from ``per_mode`` is left out; the modes run in the order ``per_mode`` names them). ``ids`` picks exact task ids or tickers. Deterministic, so a resumed batch
    selects the same tasks."""
    want = set(ids or ())
    n_mode: dict = {}
    n_event: dict = {}
    out = []
    for t in tasks:
        m, e = t["mode"], (t["mode"], t["event_ticker"])
        if want and not {t["task_id"], t["ticker"]} & want:
            continue
        if per_mode is not None and n_mode.get(m, 0) >= per_mode.get(m, 0):
            continue
        if per_event is not None and n_event.get(e, 0) >= per_event:
            continue
        n_mode[m], n_event[e] = n_mode.get(m, 0) + 1, n_event.get(e, 0) + 1
        out.append(t)
    if per_mode is not None:
        order = list(per_mode)
        out.sort(key=lambda t: order.index(t["mode"]))  # stable
    return out[:limit] if limit else out


def safe_name(task_id: str, limit: int = 90) -> str:
    """A task id as a Windows-safe folder name; unique (a changed or cut name carries a short hash when needed)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id).strip("._ ")
    if len(s) > limit or s.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL"}:
        s = s[:limit - 9].rstrip("._ ") + "_" + hashlib.sha256(task_id.encode()).hexdigest()[:8]
    return s


# ------------------------------------------------------------------ the prompt
def record_id_for(task: dict, runner_id: str) -> str:
    return f"{task['task_id']}|{runner_id}"


def related_questions(task: dict) -> list[dict]:
    fam = task.get("family")
    if not fam:
        return []
    return [{"question_id": f"{task['venue']}:{t}", "label": fam["labels"].get(t, "")} for t in fam["members"]]


_RELATION_TEXT = {
    "ladder_above": "a ladder of rising thresholds, listed in order: P(YES) must not rise along the list",
    "ladder_below": "a ladder listed in order (later date or higher cap): P(YES) must not fall along the list",
    "mutually_exclusive": "mutually exclusive outcomes: at most one resolves YES, so the probabilities sum to <= 1",
    "other": "questions of the same event with no fixed order"}


def _log_block(task: dict, runner_id: str, model: str) -> dict:
    vis, anc = task.get("visible_price"), task.get("anchor")
    return {"runner_id": runner_id, "model": model, "method_version": METHOD_VERSION, "tool_calls": [],
            "retrieval_log": [], "market_price_seen": vis["price"] if vis else None,
            "anchor_price": anc["price"] if anc else None, "anchor_as_of": anc["at"] if anc else None,
            "transcript_path": None, "started_at": None, "finished_at": None}


def task_section(task: dict, runner_id: str, model: str, output_path: str) -> str:
    """The task as text: agent-view facts only, the same for every runner."""
    q = task["question"]
    lines = ["# YOUR TASK", "", f"- record_id: {record_id_for(task, runner_id)}", f"- output_path: {output_path}",
             f"- mode: {task['mode']}", f"- as_of: {task['as_of']}", "", task["instructions"], "",
             "## Question block (copy verbatim into `question`)", "```json",
             json.dumps(question_block(task), ensure_ascii=False, indent=1), "```", "", "## More facts about the question",
             f"- event: {q.get('event_title')}", f"- trading closes: {q.get('close_time')}; settled at the latest: "
             f"{q.get('expiration_time')}",
             "- settlement sources: " + ("; ".join(f"{s.get('name')} {s.get('url')}".strip()
                                                   for s in q["settlement_sources"]) or "not stated")]
    if task.get("visible_price"):
        v = task["visible_price"]
        lines += ["", "## Market price at as_of", f"- price {v['price']} (bid {v['bid']}, ask {v['ask']}, {v['source']}) at "
                  f"{v['at']}; put {v['price']} in `log.market_price_seen`."]
    if task.get("prior_record"):
        pr = task["prior_record"]
        lines += ["", "## Earlier record (this is an UPDATE)",
                  f"- Your earlier record of this question, made at {pr.get('as_of')}, is below. Follow the skill's daily "
                  "UPDATE rule: copy it, change only what changed since then (new dated evidence, the new market price), "
                  "append one `change_log` entry, and give the NEW record_id, as_of, question block and log block of this "
                  "task.", "```json", json.dumps(pr, ensure_ascii=False, indent=1), "```"]
    if task.get("anchor"):
        a = task["anchor"]
        lines += ["", "## Anchor", f"- The market's price {a['k_days']} days before as_of was {a['price']} (at {a['at']}). "
                  f"Use it as p0; put it in `log.anchor_price` and {a['at']} in `log.anchor_as_of`."]
    if task.get("family"):
        lines += ["", "## Related questions in the same family", f"- Relation: {_RELATION_TEXT[task['family']['relation']]}.",
                  *(f"- {r['question_id']}: {r['label']}" + ("  <- this question" if r["question_id"] == task["market_id"]
                                                              else "") for r in related_questions(task)),
                  "- For Step 7, entries for the nearest one or two of these (the next rungs, or the main rivals) are enough."]
    lines += ["", "## Log block (copy into `log`; the runner fills the rest)", "```json",
              json.dumps(_log_block(task, runner_id, model), ensure_ascii=False), "```"]
    if task["mode"] in DENIED_MODES:
        lines += ["", "## Off limits", "These sites are blocked, and any page that quotes their odds is off limits too: "
                  + ", ".join(domains_for(task["mode"])) + ".", "Do not search for market odds, betting odds or market-implied "
                  "probabilities of this question. The market tool refuses: " + ", ".join(task["denied_tickers"]) + "."]
    else:
        lines += ["", "## Off limits", "Live pages of prediction-market sites are blocked: they show prices newer than as_of. "
                  "The market tool gives prices up to as_of."]
    return "\n".join(lines) + "\n"


def build_prompt(task: dict, runner_id: str, model: str, output_path: str, tools_section: str,
                 skill: Optional[str] = None) -> str:
    return ("Forecast one question with the bayes-forecast skill below, then stop. Nobody will answer questions.\n\n"
            "<skill name=\"bayes-forecast\">\n" + (skill or skill_text()).strip() + "\n</skill>\n\n"
            + task_section(task, runner_id, model, output_path) + "\n" + tools_section.strip() + "\n")


def repair_prompt(prompt: str, problem: str, current: Optional[str], retrieved: Sequence[str], last_text: str) -> str:
    """The one repair re-ask: the same prompt, what is wrong, the record as it stands and the pages already seen."""
    parts = [prompt.rstrip(), "", "# REPAIR (second and last attempt)", "An earlier session worked on this task and its "
             "record did not pass. Problem:", problem.strip()]
    if current:
        parts += ["", "The record as it stands (it is also at output_path):", "```json", current.strip()[:20000], "```",
                  "Fix only what the problem needs, rewrite the file, run the check command, stop. Keep the evidence unless a "
                  "check failed because of it; do not start the research again."]
    else:
        parts += ["", "No usable record was written. Write one now, with few further searches."]
        if last_text.strip():
            parts += ["Last message of the earlier session:", last_text.strip()[-3000:]]
    if retrieved:
        parts += ["", "Pages the earlier session opened or listed:", *(f"- {u}" for u in list(retrieved)[:40])]
    return "\n".join(parts) + "\n"


# ------------------------------------------------------------------ the record
def extract_json(text: str) -> Optional[dict]:
    """The first JSON object in a text: the whole text, a fenced block, or the first balanced ``{...}``."""
    if not text or not text.strip():
        return None
    dec = json.JSONDecoder()
    for cand in (text.strip(), *(m.strip() for m in re.findall(r"```(?:json)?\s*(.*?)```", text, re.S))):
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except ValueError:
            pass
    for m in re.finditer(r"\{", text):
        try:
            d, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(d, dict) and len(d) > 1:
            return d
    return None


def task_mismatches(rec: dict, task: dict, runner_id: str) -> dict:
    """{field: what the record says} for every runner-owned field that differs from the Task (record_id, mode, as_of, the whole
    question block, the visible price and the anchor). Empty for a record that belongs to this task."""
    log = rec.get("log") if isinstance(rec.get("log"), dict) else {}
    q = rec.get("question") if isinstance(rec.get("question"), dict) else {}
    want_log = _log_block(task, runner_id, "")
    out = {k: rec.get(k) for k, v in (("record_id", record_id_for(task, runner_id)), ("mode", task["mode"]),
                                      ("as_of", task["as_of"])) if rec.get(k) != v}
    out.update({f"question.{k}": q.get(k) for k, v in question_block(task).items() if q.get(k) != v})
    out.update({f"log.{k}": log.get(k) for k in ("market_price_seen", "anchor_price", "anchor_as_of")
                if log.get(k) != want_log[k]})
    return out


def finalise(raw: dict, task: dict, *, runner_id: str, model: str, setup: dict, tool_log: list, retrieval_log: list,
             transcript_path: str, started_at: str, finished_at: str) -> tuple[dict, dict]:
    """(record dict to validate, notes). Notes: ``task_mismatches`` (what the agent wrote where the task says otherwise)
    and ``unretrieved_sources`` (evidence URLs that no search listed and no fetch opened in this run)."""
    rec = json.loads(json.dumps(raw))
    mismatches = task_mismatches(rec, task, runner_id)
    log = _log_block(task, runner_id, model)
    if setup.get('news_snapshot') is not None:
        log['news_snapshot'] = setup['news_snapshot']
    rec.update(record_id=record_id_for(task, runner_id), mode=task["mode"], as_of=task["as_of"], question=question_block(task))
    log["tool_calls"] = [{"tool": "runner:setup", "input": {**setup, "runner_version": RUNNER_VERSION,
                                                            "method_version": METHOD_VERSION}, "at": started_at}]
    log["tool_calls"] += record_tool_calls(tool_log)
    report = agent_report(rec, mismatches)
    if report:  # M3-S5: what the agent itself said it saw is kept (the runner-owned field is still the task's)
        log["tool_calls"].append({"tool": AGENT_REPORT_TOOL, "input": report, "at": finished_at})
    log["retrieval_log"] = retrieval_log
    log.update(transcript_path=transcript_path, started_at=started_at, finished_at=finished_at)
    rec["log"] = log
    rec["chain"] = {"prev_hash": None, "hash": None}
    seen = {_norm(r["url"]) for r in retrieval_log}
    ev = [e for e in rec.get("evidence") or [] if isinstance(e, dict)]
    missing = [e.get("source_url") for e in ev if e.get("source_url") and _norm(str(e["source_url"])) not in seen]
    return rec, {"task_mismatches": mismatches, "unretrieved_sources": missing}


AGENT_REPORT_TOOL = "runner:agent_report"
_MARKET_NOTE = re.compile(r"\b(?:kalshi|polymarket|predictit|manifold|metaculus|prediction[- ]markets?|betting|odds|"
                          r"market (?:price|odds|probability)|traders?|implied probability|contaminat\w*)\b", re.I)


def agent_report(raw: dict, mismatches: dict) -> dict:
    """What the agent reported about prices it saw, kept apart from the runner-owned fields (M3-S5): a
    ``log.market_price_seen`` the task does not show (``agent_reported_price``), and ``notes`` that name a market or odds
    (``notes_market_mention``, for a hand check). The leak scanner flags the first as ``self_reported`` in denied modes."""
    out = {}
    if "log.market_price_seen" in mismatches and mismatches["log.market_price_seen"] is not None:
        out["agent_reported_price"] = mismatches["log.market_price_seen"]
    m = _MARKET_NOTE.search(str(raw.get("notes") or ""))
    if m:
        out["notes_market_mention"] = m.group(0)
    return out


def _norm(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip().lower()).split("#")[0].rstrip("/")
