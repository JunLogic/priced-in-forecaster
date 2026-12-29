"""``trace-review``: put one or two harness runs side by side for designing the method (WS-10b).

NOT a scoring tool. It shows what each run saw and did, step by step: the prompt, every model turn (text, tool calls,
tool results), the final answer, the evidence items with their log_lr and reason, and the L1 checks. Each step has a
note box. The notes stay in the page until the reviewer presses "Download notes", which saves one local JSON file;
"Load notes" reads such a file back. The page is self-contained: no external loads and no network calls.

Input folders are harness output folders (``forecast --out``) or benchmark task folders. Both transcript formats are
read: Claude Code's stream-json (``claude -p``) and the local runner's ``{"message": {...}}`` lines.

Blindness: a record that the seal classifies as sealed confirm-stream content is refused (``seal.guard``), as is any
folder inside the sealed store. Nothing is scored here and no truth is read.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["load_run", "parse_transcript", "render_trace", "main"]

BODY_PREVIEW = 600
BODY_MAX = 20000


def _e(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _cut(s: str, n: int = BODY_MAX) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + f"\n... [{len(s) - n} more characters cut]"


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _content_text(c) -> str:
    """Text of a tool_result / message content that may be a string or a list of parts."""
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for part in c:
            if isinstance(part, dict):
                out.append(str(part.get("text") if "text" in part else json.dumps(part, ensure_ascii=False)))
            else:
                out.append(str(part))
        return "\n".join(out)
    return json.dumps(c, ensure_ascii=False)


def _step(kind: str, title: str, body: str = "") -> dict:
    return {"kind": kind, "title": title, "body": _cut(body)}


def parse_transcript(lines: Sequence[str]) -> list:
    """Steps from a transcript in either format. Unknown lines are skipped; empty thinking blocks are dropped."""
    steps = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        t = d.get("type")
        if t in ("assistant", "user") and isinstance(d.get("message"), dict) and "role" in d["message"] and \
                isinstance(d["message"].get("content"), list):
            for part in d["message"]["content"]:
                if not isinstance(part, dict):
                    continue
                pt = part.get("type")
                if pt == "text" and (part.get("text") or "").strip():
                    steps.append(_step("text" if t == "assistant" else "prompt",
                                       "model text" if t == "assistant" else "user message", part["text"]))
                elif pt == "thinking" and (part.get("thinking") or "").strip():
                    steps.append(_step("thinking", "model thinking", part["thinking"]))
                elif pt == "tool_use":
                    steps.append(_step("tool_call", f"tool call: {part.get('name')}",
                                       json.dumps(part.get("input"), ensure_ascii=False, indent=1)))
                elif pt == "tool_result":
                    err = " (error)" if part.get("is_error") else ""
                    steps.append(_step("tool_result", f"tool result{err}", _content_text(part.get("content"))))
            continue
        if t == "result":
            meta = {k: d.get(k) for k in ("subtype", "num_turns", "duration_ms", "is_error") if k in d}
            steps.append(_step("final", "run end", json.dumps(meta) + ("\n\n" + str(d.get("result")) if d.get("result")
                                                                         else "")))
            continue
        if t in ("system", "rate_limit_event"):
            continue
        m = d.get("message")
        if isinstance(m, dict) and "role" in m:  # the local runner's lines
            role = m.get("role")
            text = _content_text(m.get("content"))
            if m.get("thinking"):
                steps.append(_step("thinking", "model thinking", str(m["thinking"])))
            if role == "user" or role == "system":
                steps.append(_step("prompt", f"{role} message", text))
            elif role == "assistant":
                if text.strip():
                    steps.append(_step("text", "model text", text))
                for tc in m.get("tool_calls") or ():
                    fn = (tc or {}).get("function") or {}
                    steps.append(_step("tool_call", f"tool call: {fn.get('name')}",
                                       json.dumps(fn.get("arguments"), ensure_ascii=False, indent=1)))
            elif role == "tool":
                steps.append(_step("tool_result", f"tool result: {m.get('tool_name') or m.get('name') or ''}".strip(),
                                   text))
    return steps


BATCH_NAMES = ("forecast_", "hidden_price_", "stale_anchor_")  # the batch runner's folders: a cleaned task id


def _in_a_sealed_store(d: Path) -> bool:
    """Is ``d`` in ANY checkout's sealed store (47-M1)? The pilot's is in another checkout than this one. A store is known by its
    marker files or its place (runs/method/sealed); this checkout's own also by file identity, however the path is written."""
    from .. import seal
    try:
        own = seal.sealed_root()
    except seal.SealError:
        own = None  # no seal config in this checkout
    for form in {Path(os.path.abspath(d)), d.resolve()}:
        names = [x.lower() for x in form.parts]
        if any(names[i:i + 3] == ["runs", "method", "sealed"] for i in range(len(names))):
            return True
        for up in (form, *form.parents):
            if (up / seal.STORE_FILE).exists() or (up / seal.WITNESS_FILE).exists():
                return True
            if own is not None and own.exists() and os.path.samefile(up, own):
                return True
    return False


def _refuse_sealed(d: Path, rec: Optional[dict]) -> None:
    """Fails closed: a folder that can't be told apart from a sealed run is not shown."""
    from .. import seal
    if _in_a_sealed_store(d):
        raise seal.SealedContentError(f"{d} is inside a sealed store: trace-review never opens it")
    if rec is not None:
        seal.guard([rec], "trace-review")
    elif (d / "task.json").exists() or (d / "status.json").exists() or d.name.lower().startswith(BATCH_NAMES):
        raise seal.SealedContentError(f"{d.name} is a batch run without record.json: it can't be checked against the seal")


def load_run(folder) -> dict:
    """Everything trace-review shows for one run folder."""
    d = Path(folder)
    if not d.is_dir():
        raise SystemExit(f"{d} is not a folder")
    rec = _read_json(d / "record.json")
    _refuse_sealed(d, rec)
    res = _read_json(d / "result.json") or {}
    judg = _read_json(d / "judgement.json")
    tp = d / "transcript.jsonl"
    steps = []
    if (d / "prompt.txt").exists():
        steps.append(_step("prompt", "prompt (prompt.txt)", (d / "prompt.txt").read_text(encoding="utf-8")))
    if tp.exists():
        tsteps = parse_transcript(tp.read_text(encoding="utf-8").split("\n"))
        if steps and tsteps and tsteps[0]["kind"] == "prompt" and tsteps[0]["body"].strip() == steps[0]["body"].strip():
            tsteps = tsteps[1:]  # the local transcript repeats prompt.txt as its first message
        steps += tsteps
    if judg is not None:
        steps.append(_step("answer", "Step E answer (judgement.json)", json.dumps(judg, ensure_ascii=False, indent=1)))
    meta = res.get("meta") or {}
    model = ((rec or {}).get("log") or {}).get("model") or meta.get("model")
    l1 = (res.get("l1") or {}).get("checks") or {}
    harness = res.get("harness") or {}
    return {
        "folder": str(d), "name": d.name, "model": model, "q": (rec or {}).get("q", res.get("q")),
        "p0": ((rec or {}).get("base_rate") or {}).get("p0"), "valid": res.get("valid"),
        "wall_s": meta.get("wall_s"), "question": (((rec or {}).get("question") or {}).get("text")),
        "evidence": (rec or {}).get("evidence") or [], "l1": l1, "harness": harness,
        "warnings": (res.get("l1") or {}).get("warnings") or [], "steps": steps,
    }


CSS = """
body{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
main{max-width:1500px;margin:0 auto;padding:20px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:16px;margin:22px 0 8px}
.banner{background:#fff4d6;border:1px solid #e8c766;padding:8px 12px;border-radius:6px;margin-bottom:12px}
.cols{display:grid;gap:14px} .card{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:10px 12px;margin:8px 0}
.muted{color:#5b6475;font-size:12.5px} pre{white-space:pre-wrap;word-break:break-word;margin:6px 0;font-size:12.5px}
table{border-collapse:collapse;width:100%;font-size:12.5px} th,td{border-bottom:1px solid #e6e9ef;padding:4px 5px;text-align:left;vertical-align:top}
th{background:#f0f2f6} .ok{color:#1d6b38} .bad{color:#9b1c1c;font-weight:600} .off{opacity:.5}
.k-tool_call{border-left:4px solid #1f5fbf} .k-tool_result{border-left:4px solid #8fa8d6} .k-text{border-left:4px solid #2e8b57}
.k-thinking{border-left:4px solid #b0b7c3} .k-prompt{border-left:4px solid #e0a030} .k-answer{border-left:4px solid #8e44ad}
.k-final{border-left:4px solid #555} textarea{width:100%;box-sizing:border-box;min-height:38px;font:12.5px system-ui;margin-top:4px}
.bar{position:sticky;top:0;background:#f6f7f9;padding:6px 0;z-index:2} button{margin-right:8px}
"""

JS = r"""
const META = JSON.parse(document.getElementById('meta').textContent);
function collect() {
  const notes = {};
  document.querySelectorAll('textarea[data-key]').forEach(t => { if (t.value.trim()) notes[t.dataset.key] = t.value; });
  return {tool: 'trace-review', not_a_score: true, saved_at: new Date().toISOString(), runs: META.runs, notes: notes};
}
function download() {
  const blob = new Blob([JSON.stringify(collect(), null, 1)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'trace_notes_' + META.page_id + '.json'; document.body.appendChild(a); a.click(); a.remove();
}
function load(ev) {
  const f = ev.target.files[0]; if (!f) return;
  f.text().then(txt => {
    const d = JSON.parse(txt); let n = 0;
    Object.entries(d.notes || {}).forEach(([k, v]) => {
      const t = document.querySelector('textarea[data-key="' + CSS.escape(k) + '"]'); if (t) { t.value = v; n++; }
    });
    document.getElementById('loaded').textContent = n + ' notes loaded';
  });
}
document.getElementById('dl').addEventListener('click', download);
document.getElementById('ld').addEventListener('change', load);
"""


def _key(side: int, i: int, step: dict) -> str:
    h = hashlib.sha256((step["kind"] + "\0" + step["title"] + "\0" + step["body"]).encode("utf-8")).hexdigest()[:10]
    return f"{side}:{i}:{h}"


def _summary(r: dict) -> str:
    fails = [k for k, v in r["l1"].items() if isinstance(v, dict) and not v.get("ok")]
    hf = [k for k, v in r["harness"].items() if isinstance(v, dict) and not v.get("ok")]
    l1 = ("<span class=ok>all pass</span>" if r["l1"] and not fails else
          (f"<span class=bad>fail: {_e(', '.join(fails))}</span>" if fails else "<span class=muted>none</span>"))
    q = "—" if r["q"] is None else f"{float(r['q']):.3f}"
    p0 = "—" if r["p0"] is None else f"{float(r['p0']):.3f}"
    return (f'<div class="card"><b>{_e(r["name"])}</b> <span class="muted">{_e(r["folder"])}</span><br>'
            f'model <b>{_e(r["model"])}</b> · p0 {p0} · q <b>{q}</b> · valid {_e(r["valid"])} · wall {_e(r["wall_s"])} s'
            f'<br>L1: {l1}' + (f' · harness fail: <span class=bad>{_e(", ".join(hf))}</span>' if hf else "") +
            (f'<br><span class="muted">warnings: {_e(", ".join(str(w.get("check")) for w in r["warnings"]))}</span>'
             if r["warnings"] else "") + '</div>')


def _evidence(r: dict, side: int) -> str:
    rows = []
    for x in r["evidence"]:
        cls = "" if x.get("enabled", True) else ' class="off"'
        lr = x.get("log_lr")
        rows.append(f'<tr{cls}><td><b>{_e(x.get("id"))}</b></td><td class="num">'
                    f'{"" if lr is None else f"{float(lr):+.2f}"}</td><td>{_e(x.get("claim"))}'
                    f'<br><span class="muted">{_e(x.get("reason"))}</span></td></tr>')
    body = "".join(rows) or '<tr><td colspan="3" class="muted">no evidence items</td></tr>'
    key = f"{side}:evidence"
    return (f'<div class="card"><table><tr><th>id</th><th>log_lr</th><th>claim / reason</th></tr>{body}</table>'
            f'<textarea data-key="{_e(key)}" placeholder="note on the evidence choice"></textarea></div>')


def _steps(r: dict, side: int) -> str:
    out = []
    for i, s in enumerate(r["steps"]):
        body = s["body"]
        if len(body) > BODY_PREVIEW:
            shown = (f'<pre>{_e(body[:BODY_PREVIEW])}</pre><details><summary class="muted">show all '
                     f'({len(body)} characters)</summary><pre>{_e(body)}</pre></details>')
        else:
            shown = f'<pre>{_e(body)}</pre>'
        out.append(f'<div class="card k-{_e(s["kind"])}"><span class="muted">step {i + 1}</span> <b>{_e(s["title"])}</b>'
                   f'{shown}<textarea data-key="{_e(_key(side, i, s))}" placeholder="note"></textarea></div>')
    return "".join(out) or '<div class="card muted">no transcript</div>'


def render_trace(runs: Sequence[dict], title: str = "Trace review") -> str:
    if not 1 <= len(runs) <= 2:
        raise ValueError("trace-review shows one or two runs")
    page_id = hashlib.sha256("|".join(r["folder"] for r in runs).encode("utf-8")).hexdigest()[:12]
    meta = {"page_id": page_id, "runs": [{"folder": r["folder"], "model": r["model"], "q": r["q"]} for r in runs]}
    ncol = len(runs)
    grid = f'style="grid-template-columns:repeat({ncol},minmax(0,1fr))"'
    qs = {r["question"] for r in runs if r["question"]}
    qline = (f'<p><b>Question:</b> {_e(next(iter(qs)))}</p>' if len(qs) == 1 else
             "".join(f'<p><b>Question {i + 1}:</b> {_e(r["question"])}</p>' for i, r in enumerate(runs)))
    sections = [("Summary", _summary), ("Evidence used (log_lr and reason)", _evidence), ("Steps", _steps)]
    body = []
    for name, fn in sections:
        cols = "".join(f'<div>{fn(r, i) if fn is not _summary else fn(r)}</div>' for i, r in enumerate(runs))
        body.append(f'<h2>{_e(name)}</h2><div class="cols" {grid}>{cols}</div>')
    data = json.dumps(meta).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<style>{CSS}</style></head><body><main>
<div class="banner"><b>Trace review: NOT a scoring tool.</b> It shows what each run saw and did, for designing the method.
Notes stay in this page until you press "Download notes" (one local JSON file); nothing is sent anywhere.</div>
<h1>{_e(title)}</h1>{qline}
<div class="bar"><button id="dl">Download notes</button><label>Load notes <input id="ld" type="file" accept=".json"></label>
<span id="loaded" class="muted"></span></div>
{''.join(body)}
</main><script type="application/json" id="meta">{data}</script><script>{JS}</script></body></html>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method trace-review",
                                 description="One or two harness run folders side by side, with a note box per step "
                                             "(NOT a scoring tool).")
    ap.add_argument("runs", nargs="+", help="one or two run folders (with transcript.jsonl, record.json, result.json)")
    ap.add_argument("--out", required=True, help="the HTML file to write")
    ap.add_argument("--title", default="Trace review")
    a = ap.parse_args(argv)
    if len(a.runs) > 2:
        ap.error("at most two run folders")
    runs = [load_run(p) for p in a.runs]
    Path(a.out).write_text(render_trace(runs, a.title), encoding="utf-8")
    print(json.dumps({"out": a.out, "runs": [r["folder"] for r in runs], "steps": [len(r["steps"]) for r in runs]}))
    return 0
