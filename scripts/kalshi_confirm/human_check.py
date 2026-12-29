"""Write the human check sheet for the Kalshi cohort (PR 6 step 4, D-64g).

    python -I scripts/kalshi_confirm/human_check.py [--out E:\\priced-in-pc\\HUMAN_CHECK_kalshi_cohort.html]

One self-contained HTML file, no network. 40 cohort tasks drawn with seed 640: target title, rules summary, stated
deadline and its source, as-of date, and the clue titles the model would see with their labels; plus 20 pairs that the
D-60 merge removed as answer keys. Tick boxes and an Export CSV button. No price, no outcome, no truth.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.data.kalshi_world import load_kalshi_world  # noqa: E402

CONFIRM = ROOT / "eval" / "signal_confirm"
SEED, N_TASKS, N_PAIRS = 640, 40, 20
KALSHI_DB = r"E:\priced-in-pc\kalshi.db"
WINDOW = ("2026-09-01", "2026-11-23")
RULES_CHARS = 450


def short(text: str, n: int = RULES_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def pick(contexts: dict, tasks: dict, merged: dict, world):
    rng = random.Random(SEED)
    task_ids = rng.sample(sorted(contexts["rows"]), N_TASKS)
    keys = sorted((p[0], p[1], p[3], p[4]) for p in merged["pairs"] if p[2] == "key")
    pairs = rng.sample(keys, N_PAIRS)
    return task_ids, pairs


def task_card(i: int, tid: str, row: dict, task: dict, world) -> str:
    m = world.markets[row["target_id"]]
    clues = "".join(
        f'<li><label><input type="checkbox" class="clue" data-task="{esc(tid)}" data-clue="{esc(c["id"])}"> '
        f'<b>{esc(c["question"])}</b></label> <span class="lab">CLUE, strength {c["strength"]}</span>'
        f'<details><summary>rules</summary><p>{esc(short(world.markets[c["id"]].rules, 300))}</p></details></li>'
        for c in row["clues"]) or "<li><i>no clue is shown for this task</i></li>"
    return f"""<section class="card task" data-id="{esc(tid)}">
<h3>Task {i}: {esc(m.title)}</h3>
<p class="meta">as-of {esc(row["as_of_date"])} &middot; stratum {esc(row["stratum"])} &middot; event {esc(row["event"])}</p>
<p><b>Stated deadline:</b> {esc(task["meta"]["deadline"])} <span class="lab">source: {esc(task["meta"]["deadline_source"])}</span></p>
<p class="rules"><b>Rules (summary):</b> {esc(short(m.rules))}</p>
<p><b>Clues the model would see ({len(row["clues"])}):</b></p><ul>{clues}</ul>
<p class="ticks"><label><input type="checkbox" class="deadline_ok"> deadline right?</label>
<label><input type="checkbox" class="any_key"> any clue that is really an answer key?</label>
<input type="text" class="note" placeholder="note (optional)"></p></section>"""


def pair_card(i: int, pair: tuple, world) -> str:
    target, cand, rules_label, haiku_label = pair
    t, c = world.markets[target], world.markets[cand]
    why = " and ".join(x for x in (f"structure rules: {rules_label}" if rules_label else "",
                                   f"Haiku: {haiku_label}" if haiku_label in ("EQUIVALENT", "BOUND") else "") if x)
    return f"""<section class="card pair" data-target="{esc(target)}" data-cand="{esc(cand)}">
<h3>Removed pair {i}</h3>
<p><b>Target:</b> {esc(t.title)}</p><p class="rules">{esc(short(t.rules, 300))}</p>
<p><b>Removed candidate:</b> {esc(c.title)}</p><p class="rules">{esc(short(c.rules, 300))}</p>
<p class="meta">removed by {esc(why)}</p>
<p class="ticks"><label><input type="checkbox" class="really_key"> removed pair really a key?</label>
<input type="text" class="note" placeholder="note (optional)"></p></section>"""


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kalshi cohort human check</title><style>
:root{--bg:#fff;--fg:#1c1c1c;--card:#f5f5f2;--line:#d8d8d0;--acc:#1f5fbf;--mute:#666}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e4;--card:#222;--line:#3a3a36;--acc:#7ab0ff;--mute:#999}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:900px;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:12px 0}
h1{font-size:1.3em}h2{margin-top:28px}h3{margin:.2em 0;font-size:1.05em}.meta,.lab{color:var(--mute);font-size:.88em}
.rules{font-size:.92em}ul{margin:.3em 0 .5em;padding-left:1.2em}.ticks{display:flex;flex-wrap:wrap;gap:14px;align-items:center}
.note{flex:1;min-width:160px;padding:4px}button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:8px 16px;font-size:1em;cursor:pointer}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center}
details{display:inline}summary{cursor:pointer;color:var(--acc);font-size:.88em}
</style></head><body>
<h1>Kalshi confirmation cohort: human check</h1>
<p>Please judge the stated deadline of each task (is the date shown the last day the question covers?), whether any clue shown
is really an answer key for the target (it settles the target, or is the same question, or a bound that decides it), and
whether each removed pair is really a key. Tick what is right. Nothing here shows a price or an outcome.
Your ticks stay in this page; press Export CSV to save them.</p>
<div id="bar"><button id="export">Export CSV</button><span id="count" class="meta"></span></div>
<h2>A. 40 cohort tasks (seed 640)</h2>
%TASKS%
<h2>B. 20 pairs removed as answer keys (seed 640)</h2>
%PAIRS%
<script>
function row(cells){return cells.map(function(c){c=String(c==null?"":c);return /[",\\n]/.test(c)?'"'+c.replace(/"/g,'""')+'"':c}).join(",")}
function count(){var n=document.querySelectorAll("input[type=checkbox]:checked").length;
 document.getElementById("count").textContent=n+" boxes ticked"}
document.addEventListener("change",function(e){
 if(e.target.classList.contains("clue")&&e.target.checked){var c=e.target.closest(".card").querySelector(".any_key");c.checked=true}
 count()});
document.getElementById("export").addEventListener("click",function(){
 var out=[row(["kind","task_or_target","candidate","deadline_right","any_clue_is_key","clue_ids_marked_key","removed_pair_really_key","note"])];
 document.querySelectorAll(".task").forEach(function(s){
  var marked=Array.prototype.map.call(s.querySelectorAll(".clue:checked"),function(x){return x.dataset.clue}).join(" ");
  out.push(row(["task",s.dataset.id,"",s.querySelector(".deadline_ok").checked?1:0,s.querySelector(".any_key").checked?1:0,marked,"",s.querySelector(".note").value]))});
 document.querySelectorAll(".pair").forEach(function(s){
  out.push(row(["pair",s.dataset.target,s.dataset.cand,"","","",s.querySelector(".really_key").checked?1:0,s.querySelector(".note").value]))});
 var blob=new Blob([out.join("\\n")+"\\n"],{type:"text/csv"});var a=document.createElement("a");
 a.href=URL.createObjectURL(blob);a.download="HUMAN_CHECK_kalshi_cohort.csv";document.body.appendChild(a);a.click();a.remove()});
count();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\priced-in-pc\HUMAN_CHECK_kalshi_cohort.html")
    args = ap.parse_args()
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))
    body = json.loads((CONFIRM / "tasks.json").read_text(encoding="utf-8"))
    tasks = {t["task_id"]: t for t in body["tasks"]}
    merged = json.loads((CONFIRM / "labels_merged.json").read_text(encoding="utf-8"))
    world = load_kalshi_world(KALSHI_DB, window=WINDOW)
    task_ids, pairs = pick(contexts, tasks, merged, world)
    page = (PAGE.replace("%TASKS%", "\n".join(task_card(i, t, contexts["rows"][t], tasks[t], world)
                                              for i, t in enumerate(task_ids, 1)))
            .replace("%PAIRS%", "\n".join(pair_card(i, p, world) for i, p in enumerate(pairs, 1))))
    Path(args.out).write_bytes(page.encode("utf-8"))
    print(f"wrote {args.out}: {len(task_ids)} tasks, {len(pairs)} removed pairs, {len(page):,} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
