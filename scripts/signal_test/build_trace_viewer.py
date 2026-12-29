"""Build a write-once, offline viewer from the verified Qwen v3c train run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter

from . import run_think_v3c as run
from .baselines import LABEL_DIR, OUT, ROOT, SEED, check_db, open_world, read_labels, sha256
from .full_run import prompt_hash
from .relaunch_common import write_new_json
from .relaunch_score import done_record
from .score_think_v3c import PER_TASK, RESULT
from .think_common import cohort_jobs, messages

HTML = ROOT.parent / "trace_viewer.html"
SELECTION = OUT / "trace_viewer_selection.json"
GROUPS = {
    "wins": ("Biggest P wins vs B", 8),
    "losses": ("Biggest P losses vs B", 8),
    "truncated": ("Length-truncated P", 8),
    "anchor": ("P within ±0.01 of B", 6),
    "random": ("Random valid P", 6),
    "disagreement": ("Largest P vs P0 differences", 4),
}
TAGS = (
    "misread how a clue relates to the target", "got the direction wrong", "ignored a strong clue",
    "over-trusted a weak clue", "copied the base rate", "copied a clue's price", "looped / indecisive",
    "confused about dates/timeframes", "used outside knowledge", "clue is actually an answer key (mislabel)",
    "reasoning sound, answer fine", "reasoning sound, answer off",
)
ARMS = {"B": "base", "V": "v12_clues", "C": "C", "A": "A", "P": "P", "P0": "P0"}


def valid(row, arm):
    return row[f"status_{arm}"] == "valid"


def select(rows):
    """Reserve ranked extremes, sample the other groups, then shuffle the deck."""
    rng = random.Random(SEED)
    ties = {row["task_id"]: rng.random() for row in sorted(rows, key=lambda r: r["task_id"])}
    events, used, deck = set(), set(), []
    strata = Counter()

    def tie(row):
        return ties[row["task_id"]]

    def gain(row):
        return float(row["kl_base"]) - float(row["kl_P"])

    def gap(row):
        return abs(float(row["p_P"]) - float(row["p_P0"]))

    def take(group, candidates, key=None):
        within = Counter()
        for _ in range(GROUPS[group][1]):
            available = [r for r in candidates if r["task_id"] not in used]
            if not available:
                raise ValueError(f"too few tasks for {group}")
            fresh = [r for r in available if r["event"] not in events]
            if key is None:
                row = min(fresh or available, key=lambda r: (within[r["stratum"]], strata[r["stratum"]], tie(r)))
            else:
                row = min(fresh or available, key=lambda r: (key(r), tie(r)))
            deck.append((group, row))
            used.add(row["task_id"])
            events.add(row["event"])
            within[row["stratum"]] += 1
            strata[row["stratum"]] += 1

    good = [r for r in rows if valid(r, "P")]
    take("wins", [r for r in good if gain(r) > 0], lambda r: -gain(r))
    take("losses", [r for r in good if gain(r) < 0], gain)
    take("disagreement", [r for r in good if valid(r, "P0")], lambda r: -gap(r))
    take("truncated", [r for r in rows if r["status_P"] == "length"])
    take("anchor", [r for r in good if abs(float(r["p_P"]) - float(r["p_base"])) <= 0.01 + 1e-12])
    take("random", good)
    rng.shuffle(deck)
    return deck


def verify_prompt(job, entry):
    rebuilt = messages(job, "P")
    digest = prompt_hash(rebuilt)
    if digest != entry["prompt_sha256"]:
        raise ValueError(f"STOP: rebuilt P prompt hash mismatch on {job.row['task_id']}")
    return rebuilt, digest


def load_scores():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    if sha256(PER_TASK) != result["per_task_sha256"]:
        raise ValueError("v3c per-task results differ from their scoring manifest")
    with PER_TASK.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != run.TASKS or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("invalid v3c task coverage")
    return rows, result


def read_selected_labels(targets, sources):
    labels = []
    for name, count in (("labels_haiku.jsonl", 47_522), ("labels_terra.jsonl", 11_636)):
        path = LABEL_DIR / name
        if sha256(path) != sources[name]:
            raise ValueError(f"{name} differs from the labels used by the baseline")
        labels.append(read_labels(path, targets, count))
    return labels


def clue_rows(job, world, haiku, terra):
    members = json.loads(job.row["clues"])
    if len(members) != len(job.clues):
        raise ValueError(f"{job.row['task_id']}: clue membership differs")
    clues = []
    for (mid, strength), feature in zip(members, job.clues):
        market = world.markets[mid]
        if feature["question"] != market.title or strength != feature["strength"]:
            raise ValueError(f"{job.row['task_id']}: clue order or strength differs")
        key = job.row["target_id"], mid
        clues.append({**feature, "rules": market.rules, "haiku": haiku[key].kind if key in haiku else None,
                      "terra": terra[key].kind if key in terra else None})
    return clues


def build():
    done = done_record(run, run.CHECK, "cap_check_sha256")
    rows, previous = load_scores()
    if previous["run"] != done:
        raise ValueError("scored v3c cohort differs from the completion marker")
    deck = select(rows)
    jobs = cohort_jobs()
    lookup = {job.row["task_id"]: job for job in jobs}
    if set(lookup) != {r["task_id"] for r in rows}:
        raise ValueError("rebuilt tasks differ from the scored cohort")
    ledger = run.replay(jobs, done["config"])
    if ledger.paired != len(jobs) or ledger.counts != done["counts"]:
        raise ValueError("incomplete v3c journal")
    sources = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))["input_sha256"]
    haiku, terra = read_selected_labels({r["target_id"] for _, r in deck}, sources)
    cards, choices = [], []
    world = open_world()
    try:
        for index, (group, row) in enumerate(deck, 1):
            tid = row["task_id"]
            job = lookup[tid]
            p, p0 = ledger.tasks[tid].terminal
            rebuilt, digest = verify_prompt(job, p)
            from_original = ("target_id", "as_of", "event", "stratum", "n_clues")
            if any(job.row[k] != row[k] for k in from_original):
                raise ValueError(f"{tid}: v3c task metadata differs from scoring")
            for arm, original in (("P", p), ("P0", p0)):
                if (float(row[f"p_{arm}"]) != original["p"] or row[f"status_{arm}"] != original["status"]
                        or not math.isclose(float(row[f"kl_{arm}"]), original["kl"], abs_tol=1e-12)):
                    raise ValueError(f"{tid}: journal and scored {arm} prediction differ")
            for field in ("p_base", "p_v12_clues", "p_C", "p_A", "kl_base", "kl_v12_clues", "kl_C", "kl_A"):
                if not math.isclose(float(row[field]), float(job.row[field]), abs_tol=1e-12):
                    raise ValueError(f"{tid}: earlier-arm result {field} differs from scoring")
            base = float(row["p_base"])
            choice = {"card": index, "task_id": tid, "event": row["event"], "group": group, "stratum": row["stratum"],
                      "as_of": row["as_of"], "prompt_sha256": digest}
            choices.append(choice)
            cards.append({
                **choice, "group_name": GROUPS[group][0], "question": job.question,
                "rules": world.markets[row["target_id"]].rules, "base": base,
                "base_decimal": f"{base:.2f}", "base_percent": f"{base * 100:.0f}%",
                "clues": clue_rows(job, world, haiku, terra), "thinking": p.get("thinking") or "",
                "prompt": rebuilt, "cut_off": p["status"] == "length",
                "p_fallback": p["used_base_rate"], "p0_fallback": p0["used_base_rate"],
                "predictions": {arm: float(row[f"p_{name}"]) for arm, name in ARMS.items()},
                "truth_price_7d": job.truth, "losses": {arm: float(row[f"kl_{name}"]) for arm, name in ARMS.items()},
            })
    finally:
        world.store.conn.close()
    manifest = {
        "seed": SEED, "cohort": "Qwen thinking v3c, 1,237 D-32 train tasks", "v3c_freeze": done["config"]["freeze_commit"],
        "source_sha256": {"attempts": done["attempts_sha256"], "per_task_results": previous["per_task_sha256"],
                          "labels_haiku": sources["labels_haiku.jsonl"], "labels_terra": sources["labels_terra.jsonl"]},
        "selection_rule": [
            "Reserve wins, losses and disagreement first. Rank wins by largest positive KL(B) minus KL(P) and losses "
            "by most negative, with valid P only. Rank disagreement by absolute P minus P0, with both arms valid.",
            "Then sample length-truncated P, valid P within 0.01 of B, and random valid P in that order. "
            "Spread these selections by preferring less represented strata within each group, then across the deck.",
            "Prefer an unused event at every pick. Use seeded random tie-breaking and shuffle the final deck so card "
            "order does not reveal which group a task came from. Every task is unique.",
        ],
        "counts": {group: sum(c["group"] == group for c in choices) for group in GROUPS},
        "strata": dict(Counter(c["stratum"] for c in choices)), "unique_events": len({c["event"] for c in choices}),
        "prompt_hash_mismatches": 0, "cards": choices,
    }
    return cards, manifest


def render_html(cards):
    deck_id = hashlib.sha256(json.dumps([c["task_id"] for c in cards]).encode("utf-8")).hexdigest()[:16]
    payload = json.dumps({"deck": deck_id, "cards": cards, "tags": TAGS}, ensure_ascii=False, separators=(",", ":"))
    # Keep serialized text inside the inert script even if a market title contains HTML.
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return PAGE.replace("__TRACE_PAYLOAD__", payload)


def main():
    for path in (HTML, SELECTION):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before trace viewer")
    try:
        cards, manifest = build()
        output = render_html(cards)
    finally:
        after = check_db("after trace viewer")
    manifest["pm_db_sha256"] = {"before": before, "after": after}
    with HTML.open("x", encoding="utf-8", newline="\n") as out:
        out.write(output)
    write_new_json(SELECTION, manifest)
    print(f"{HTML} · {len(cards)} cards · {manifest['unique_events']} events · 0 prompt hash mismatches")


# Kept inline so the generator has no template, package or runtime dependencies for the browser.
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Qwen v3c reasoning traces</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #f7f6f2; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65;
    --line: #e2e0d8; --accent: #534ab7; --soft: #efedf9; --repeat: #fff1c7;
    --warn: #875015; --warn-bg: #fff1d8; --code: #faf9f6;
    font: 16px/1.55 system-ui, sans-serif;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #b3b2aa;
      --line: #3a3a37; --accent: #b8b0f6; --soft: #393353; --repeat: #54421f;
      --warn: #ffd295; --warn-bg: #47351d; --code: #1f1f1e;
    }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; background: var(--bg); color: var(--ink); }
  main { max-width: 1100px; margin: auto; padding: 24px 20px 38px; }
  h1, h2, h3, p { margin: 0; }
  h1 { font-size: clamp(1.65rem, 4vw, 2.2rem); line-height: 1.2; letter-spacing: -.025em; }
  h2 { font-size: 1.07rem; font-weight: 660; }
  h3 { font-size: 1.2rem; line-height: 1.38; }
  .stack { display: grid; gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px; min-width: 0; }
  .row { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; }
  .between { justify-content: space-between; }
  .muted { color: var(--muted); font-size: .875rem; }
  .status { min-height: 1.4em; }
  .task-id { overflow-wrap: anywhere; }
  .reminder { background: var(--soft); color: var(--accent); padding: 9px 13px; border-radius: 9px; font-weight: 600; }
  .nav { margin-top: 3px; }
  .jump { width: 4.1rem; }
  progress { display: block; flex: 1 1 110px; height: .55rem; border: 0; background: var(--line); accent-color: var(--accent); }
  progress::-webkit-progress-bar { background: var(--line); }
  progress::-webkit-progress-value { background: var(--accent); }
  button, input, textarea { font: inherit; color: var(--ink); }
  button, input[type=number], textarea {
    padding: 7px 11px; border-radius: 8px; border: 1px solid var(--line); background: var(--card);
  }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button:disabled { opacity: .48; cursor: default; }
  button.primary { background: var(--soft); color: var(--accent); border-color: var(--accent); font-weight: 650; }
  :focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
  summary { cursor: pointer; color: var(--muted); font-size: .875rem; }
  summary:hover { color: var(--accent); }
  .rules { white-space: pre-wrap; overflow-wrap: anywhere; margin: 6px 0 0; font-size: .9rem; color: var(--muted); }
  .scroll-table { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: .9rem; }
  th, td { padding: 8px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); font-weight: 620; }
  tbody tr:last-child td { border-bottom: 0; }
  td.clue-question { min-width: 13rem; }
  td.numeric, .number { white-space: nowrap; font-variant-numeric: tabular-nums; }
  mark, .pill { border-radius: 4px; padding: .06em .24em; color: var(--ink); }
  .base-hit { color: var(--accent); background: var(--soft); }
  .clue-hit { background: hsl(var(--clue-hue, 165) 51% 87%); color: #222; }
  .both-hit { box-shadow: inset 0 -2px hsl(var(--clue-hue, 165) 55% 42%); }
  @media (prefers-color-scheme: dark) {
    .clue-hit { background: hsl(var(--clue-hue, 165) 35% 30%); color: #fafafa; }
  }
  .repeat-hit { background: var(--repeat); }
  .cutoff { color: var(--warn); background: var(--warn-bg); border-radius: 5px; padding: 3px 8px; font-size: .85rem; font-weight: 690; }
  .thinking, .prompt {
    max-height: 28rem; overflow: auto; overscroll-behavior: contain; padding: 13px;
    background: var(--code); border: 1px solid var(--line); border-radius: 8px;
    white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.65;
  }
  .prompt { max-height: 18rem; font: .83rem/1.55 ui-monospace, monospace; margin: 7px 0 0; }
  .answers { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 16px; }
  .answer { border-left: 3px solid var(--line); padding-left: 11px; }
  .answer strong { display: block; font-size: 1.3rem; margin-top: 1px; }
  .axis, .scale-row { display: grid; grid-template-columns: minmax(7.5rem, 10rem) 1fr 5.5rem; gap: 11px; align-items: center; }
  .ticks { display: flex; justify-content: space-between; color: var(--muted); font-size: .8rem; }
  .scale-row { margin: 4px 0; min-height: 25px; font-size: .9rem; }
  .scale-row output { text-align: right; font-variant-numeric: tabular-nums; }
  .rail { position: relative; height: 2px; background: var(--line); }
  .dot { position: absolute; left: var(--pos); top: 50%; width: 11px; height: 11px; border-radius: 50%; transform: translate(-50%, -50%); background: var(--muted); }
  .actual .dot { background: var(--accent); }
  .actual strong { color: var(--accent); }
  .diagnoses { display: grid; grid-template-columns: 1fr 1fr; gap: 5px 12px; border: 0; margin: 0; padding: 0; }
  .diagnoses label { display: flex; gap: 8px; align-items: flex-start; cursor: pointer; }
  input[type=checkbox] { flex: 0 0 auto; margin-top: .42em; accent-color: var(--accent); }
  label[for=note] { display: block; font-weight: 600; margin-bottom: 4px; }
  textarea { display: block; width: 100%; resize: vertical; }
  @media (max-width: 640px) {
    main { padding: 14px 11px 29px; }
    .card { padding: 13px; }
    .diagnoses { grid-template-columns: 1fr; }
    .axis, .scale-row { grid-template-columns: minmax(4.5rem, 6rem) 1fr 4.8rem; gap: 8px; }
  }
</style>
</head>
<body>
<main class="stack">
  <header class="stack">
    <div class="row between"><h1>Qwen v3c reasoning traces</h1><button type="button" id="export">Export CSV</button></div>
    <p class="reminder">Export CSV every ~10 cards</p>
    <div class="row nav">
      <button type="button" id="prev">Previous</button><button type="button" id="next">Next</button>
      <label class="muted" for="jump">Jump to card</label><input class="jump" type="number" id="jump" min="1" step="1">
      <button type="button" id="jump-go">Go</button>
      <span class="muted">← / K previous · → / J next · R reveal</span>
    </div>
    <div class="row"><progress id="review-progress" aria-label="Cards reviewed" value="0"></progress><span id="review-count" class="muted"></span></div>
  </header>

  <article class="stack" id="current-card">
    <header class="card row between" aria-live="polite">
      <strong id="card-count"></strong><span class="muted task-id" id="task-id"></span>
      <span class="muted"><span id="stratum"></span> · <time id="as-of"></time><span id="group" hidden></span></span>
    </header>

    <section class="card stack" aria-labelledby="target">
      <h2 id="target">Target</h2><h3 id="question"></h3>
      <div>Base rate given to P <mark class="base-hit number" id="base"></mark></div>
      <details id="target-details"><summary>Full market rules</summary><p class="rules" id="target-rules"></p></details>
    </section>

    <section class="card stack" aria-labelledby="clues">
      <h2 id="clues">Clues the model saw</h2>
      <p class="muted" id="empty-clues" hidden>No clues.</p>
      <div class="scroll-table" id="clue-table">
        <table aria-label="Clues in original prompt order">
          <thead><tr><th scope="col">Clue</th><th scope="col">As-of price</th><th scope="col">Strength</th><th scope="col">Haiku</th><th scope="col">Terra</th></tr></thead>
          <tbody id="clue-rows"></tbody>
        </table>
      </div>
    </section>

    <section class="card stack" aria-labelledby="reasoning">
      <div class="row between">
        <h2 id="reasoning">Reasoning</h2>
        <div class="row"><span class="muted" id="words"></span><strong class="cutoff" id="cutoff" hidden>CUT OFF (ran out of room)</strong></div>
      </div>
      <div class="row muted" aria-label="Trace highlighting legend">
        <span class="pill repeat-hit">Repeated sentence</span><span class="pill base-hit">Base rate</span><span class="pill clue-hit">Matches a clue price</span>
      </div>
      <div class="thinking" id="thinking" tabindex="0" role="region" aria-label="Full P reasoning trace"></div>
      <details id="prompt-details"><summary>Exact P prompt</summary><pre class="prompt" id="prompt"></pre></details>
    </section>

    <section class="card stack" aria-labelledby="answer">
      <h2 id="answer">Answer</h2>
      <div class="answers">
        <div class="answer"><span class="muted">P · with clues</span><strong id="p" class="number"></strong></div>
        <div class="answer"><span class="muted">P0 · without clues</span><strong id="p0" class="number"></strong></div>
      </div>
    </section>

    <section class="card stack" aria-labelledby="reveal-label">
      <div class="row between"><h2 id="reveal-label">Outcome and comparison</h2>
        <button type="button" id="reveal" class="primary" aria-expanded="false" aria-controls="outcome">Reveal [R]</button>
      </div>
      <div id="outcome" class="stack" hidden></div>
    </section>

    <section class="card stack" aria-labelledby="diagnosis">
      <div class="row between"><h2 id="diagnosis">Your diagnosis</h2><span class="muted" id="phase"></span></div>
      <fieldset class="diagnoses" id="diagnosis-tags" aria-label="Diagnosis tags"></fieldset>
      <div><label for="note">Note</label><textarea id="note" rows="3"></textarea></div>
      <details id="blind-snapshot" hidden><summary>Before-reveal diagnosis</summary><p class="rules" id="blind-snapshot-text"></p></details>
    </section>
  </article>
  <div class="row between"><span class="muted status" id="status" role="status"></span></div>
</main>
<script type="application/json" id="trace-data">__TRACE_PAYLOAD__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const payload = JSON.parse($("trace-data").textContent);
const deck = payload.cards;
const storageKey = "signal_trace_viewer_v1:" + payload.deck;
let state = {index: 0, notes: {}};
try {
  const saved = JSON.parse(localStorage.getItem(storageKey) || "null");
  if (saved && Number.isInteger(saved.index) && saved.notes) state = saved;
} catch (error) {
  $("status").textContent = "Browser storage is unavailable. Export CSV before closing.";
}
let index = Math.min(deck.length - 1, Math.max(0, state.index));
let revealed = false;

const armLabels = {
  Truth: "Actual price · +7d", B: "B · base rate", V: "V · v1.2 on clues", C: "C · no thinking",
  A: "A · anchored", P: "P · thinking with clues", P0: "P0 · thinking without clues"
};
const arms = ["B", "V", "C", "A", "P", "P0"];

function elem(tag, text, style) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (style) node.className = style;
  return node;
}

function price(value) {
  return String(value);
}

function savedNote() {
  const key = deck[index].task_id;
  if (!state.notes[key]) {
    state.notes[key] = {before: {tags: [], note: "", timestamp: ""}, after: {tags: [], note: "", timestamp: ""}, revealedAt: ""};
  }
  return state.notes[key];
}

function save() {
  state.index = index;
  try {
    localStorage.setItem(storageKey, JSON.stringify(state));
    $("status").textContent = "Saved in this browser.";
  } catch (error) {
    $("status").textContent = "Browser storage is unavailable. Export CSV before closing.";
  }
}

function hasDiagnosis(stage) {
  return stage && (stage.tags.length || stage.note.trim());
}

function renderProgress() {
  const n = deck.filter(card => {
    const note = state.notes[card.task_id];
    return note && (hasDiagnosis(note.before) || hasDiagnosis(note.after));
  }).length;
  $("review-progress").max = deck.length;
  $("review-progress").value = n;
  $("review-count").textContent = n + " / " + deck.length + " reviewed";
}

const tagInputs = payload.tags.map(tag => {
  const label = elem("label");
  const input = elem("input");
  input.type = "checkbox";
  input.value = tag;
  input.addEventListener("change", updateDiagnosis);
  label.append(input, document.createTextNode(tag));
  $("diagnosis-tags").append(label);
  return input;
});

function updateDiagnosis() {
  const note = savedNote();
  if (!revealed && note.revealedAt) return;
  const stage = note[revealed ? "after" : "before"];
  stage.tags = tagInputs.filter(input => input.checked).map(input => input.value);
  stage.note = $("note").value;
  stage.timestamp = new Date().toISOString();
  save();
  renderProgress();
}

function renderDiagnosis() {
  const note = savedNote();
  const stage = note[revealed ? "after" : "before"];
  const locked = !revealed && Boolean(note.revealedAt);
  $("phase").textContent = revealed ? "After reveal" : locked ? "Before reveal · saved snapshot" : "Before reveal";
  $("diagnosis-tags").disabled = locked;
  $("note").readOnly = locked;
  $("note").value = stage.note;
  tagInputs.forEach(input => { input.checked = stage.tags.includes(input.value); });
  $("blind-snapshot").hidden = !revealed || !hasDiagnosis(note.before);
  $("blind-snapshot").open = false;
  $("blind-snapshot-text").textContent = [note.before.tags.join("; "), note.before.note].filter(Boolean).join("\n");
}

function clueColors(clues) {
  const matches = new Map();
  clues.forEach((clue, i) => {
    if (!matches.has(clue.price)) matches.set(clue.price, {hue: Math.round((165 + 137.508 * matches.size) % 360), indices: []});
    matches.get(clue.price).indices.push(i + 1);
  });
  return matches;
}

function renderClues(card, colors) {
  const target = $("clue-rows");
  target.replaceChildren();
  $("empty-clues").hidden = Boolean(card.clues.length);
  $("clue-table").hidden = !card.clues.length;
  card.clues.forEach((clue, index) => {
    const row = elem("tr");
    const question = elem("td", undefined, "clue-question");
    const details = elem("details");
    const title = elem("summary", (index + 1) + ". " + clue.question);
    details.append(title, elem("p", clue.rules || "No rules text saved.", "rules"));
    question.append(details);
    const amount = elem("td", undefined, "numeric");
    const mark = elem("mark", price(clue.price), "clue-hit");
    mark.style.setProperty("--clue-hue", colors.get(clue.price).hue);
    amount.append(mark);
    const strength = elem("td", price(Number(clue.strength.toPrecision(8))), "numeric");
    strength.title = price(clue.strength);
    row.append(question, amount, strength,
               elem("td", clue.haiku || "—"), elem("td", clue.terra || "—"));
    target.append(row);
  });
}

function sentences(text) {
  if (typeof Intl.Segmenter === "function") {
    return Array.from(new Intl.Segmenter("en", {granularity: "sentence"}).segment(text), entry => entry.segment);
  }
  return text.split(/(?<=[.!?])(?=\s|$)|(?<=\n)/);
}

function appendNumbers(node, text, card, colors) {
  const number = /(?<![\p{L}\p{N}_.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:[ \t]*%)?(?![\p{L}\p{N}_]|\.\d)/gu;
  const baseValues = [card.base, Number(card.base_decimal), Number(card.base_percent.slice(0, -1)) / 100];
  let offset = 0;
  for (const match of text.matchAll(number)) {
    const raw = match[0];
    const percent = raw.endsWith("%");
    const value = Number(raw.replace(/[%\s,]/g, "")) / (percent ? 100 : 1);
    const baseMatch = baseValues.some(p => Math.abs(p - value) <= 1e-12);
    const clueMatch = [...colors].find(([p]) => Math.abs(p - value) <= 1e-12);
    if (!baseMatch && !clueMatch) continue;
    node.append(document.createTextNode(text.slice(offset, match.index)));
    const kind = baseMatch ? (clueMatch ? "base-hit both-hit" : "base-hit") : "clue-hit";
    const mark = elem("mark", raw, kind);
    if (clueMatch) mark.style.setProperty("--clue-hue", clueMatch[1].hue);
    const clueLabels = clueMatch ? "clue " + clueMatch[1].indices.join(", ") : "";
    mark.title = [baseMatch ? "base rate" : "", clueLabels].filter(Boolean).join(" and ");
    node.append(mark);
    offset = match.index + raw.length;
  }
  node.append(document.createTextNode(text.slice(offset)));
}

function renderThinking(card, colors) {
  const trace = $("thinking");
  trace.replaceChildren();
  trace.scrollTop = 0;
  const sections = sentences(card.thinking);
  const normalized = sections.map(part => part.trim().replace(/\s+/g, " ").toLocaleLowerCase("en"));
  const counts = new Map();
  for (const segment of normalized) {
    if (segment) counts.set(segment, (counts.get(segment) || 0) + 1);
  }
  sections.forEach((part, i) => {
    const repeat = counts.get(normalized[i]) || 0;
    if (repeat > 1) {
      const span = elem("span", undefined, "repeat-hit");
      span.title = "This sentence appears " + repeat + " times";
      appendNumbers(span, part, card, colors);
      trace.append(span);
    } else {
      appendNumbers(trace, part, card, colors);
    }
  });
  if (!card.thinking) trace.textContent = "No reasoning text was recorded.";
  const words = card.thinking.match(/[\p{L}\p{N}]+(?:[’'.-][\p{L}\p{N}]+)*/gu) || [];
  $("words").textContent = words.length.toLocaleString("en") + " words";
  $("cutoff").hidden = !card.cut_off;
  $("prompt-details").open = false;
  $("prompt").textContent = card.prompt.map(item => item.role.toUpperCase() + "\n" + item.content).join("\n\n");
}

function displayAnswer(p, useBase) {
  return useBase ? "fallback = base rate (" + price(p) + ")" : price(p);
}

function probabilityLine(card) {
  const scale = elem("div", undefined, "scale");
  scale.setAttribute("aria-label", "0 to 1 probability scale");
  const axis = elem("div", undefined, "axis");
  const ticks = elem("div", undefined, "ticks");
  ["0", "0.25", "0.50", "0.75", "1"].forEach(x => ticks.append(elem("span", x)));
  axis.append(elem("span"), ticks, elem("span"));
  scale.append(axis);
  for (const arm of ["Truth", ...arms]) {
    const p = arm === "Truth" ? card.truth_price_7d : card.predictions[arm];
    const row = elem("div", undefined, "scale-row" + (arm === "Truth" ? " actual" : ""));
    const label = elem(arm === "Truth" ? "strong" : "span", armLabels[arm]);
    const rail = elem("div", undefined, "rail");
    rail.setAttribute("aria-hidden", "true");
    const dot = elem("span", undefined, "dot");
    dot.style.setProperty("--pos", (100 * p) + "%");
    rail.append(dot);
    row.append(label, rail, elem("output", price(p)));
    if (arm === "Truth") row.id = "actual-price";
    scale.append(row);
  }
  return scale;
}

function losses(card) {
  const result = elem("table");
  const caption = elem("caption", "Per-arm KL loss (nats)", "muted");
  const head = elem("thead");
  const columns = elem("tr");
  ["Arm", "KL loss"].forEach(text => {
    const th = elem("th", text);
    th.scope = "col";
    columns.append(th);
  });
  head.append(columns);
  const body = elem("tbody");
  arms.forEach(arm => {
    const row = elem("tr");
    row.append(elem("td", armLabels[arm]), elem("td", card.losses[arm].toFixed(6), "numeric"));
    body.append(row);
  });
  result.append(caption, head, body);
  return result;
}

function renderOutcome() {
  const card = deck[index];
  const node = $("outcome");
  node.replaceChildren();
  const group = $("group");
  group.textContent = revealed ? " · " + card.group_name : "";
  group.hidden = !revealed;
  node.hidden = !revealed;
  $("reveal").setAttribute("aria-expanded", String(revealed));
  $("reveal").textContent = revealed ? "Hide outcome [R]" : "Reveal [R]";
  if (revealed) node.append(probabilityLine(card), losses(card));
}

function toggleReveal() {
  revealed = !revealed;
  if (revealed && !savedNote().revealedAt) {
    savedNote().revealedAt = new Date().toISOString();
    save();
  }
  renderOutcome();
  renderDiagnosis();
}

function render() {
  const card = deck[index];
  $("card-count").textContent = "Card " + (index + 1) + " / " + deck.length;
  $("task-id").textContent = card.task_id;
  $("stratum").textContent = card.stratum;
  $("as-of").textContent = card.as_of;
  $("as-of").dateTime = card.as_of;
  $("question").textContent = card.question;
  $("target-rules").textContent = card.rules || "No rules text saved.";
  $("target-details").open = false;
  $("base").textContent = card.base_decimal + " (" + card.base_percent + ")";
  $("base").title = "Exact rate " + price(card.base);
  $("p").textContent = displayAnswer(card.predictions.P, card.p_fallback);
  $("p0").textContent = displayAnswer(card.predictions.P0, card.p0_fallback);
  $("jump").max = deck.length;
  $("jump").value = index + 1;
  $("prev").disabled = index === 0;
  $("next").disabled = index === deck.length - 1;
  const colors = clueColors(card.clues);
  renderClues(card, colors);
  renderThinking(card, colors);
  renderOutcome();
  renderDiagnosis();
  renderProgress();
}

function go(target) {
  const next = Math.max(0, Math.min(deck.length - 1, target));
  if (next === index) return;
  index = next;
  revealed = false;
  save();
  render();
  window.scrollTo(0, 0);
}

function jump() {
  const n = Number($("jump").value);
  if (Number.isInteger(n) && n >= 1 && n <= deck.length) go(n - 1);
  else $("jump").reportValidity();
}

function csvCell(value) {
  let text = String(value ?? "");
  if (/^\s*[=+\-@]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

function exportCsv() {
  const rows = [["task_id", "group", "tags_before_reveal", "tags_after_reveal", "note_before_reveal",
                 "note_after_reveal", "timestamp_before_reveal", "timestamp_after_reveal", "timestamp"]];
  for (const card of deck) {
    const note = state.notes[card.task_id] || {};
    const before = note.before || {}, after = note.after || {};
    rows.push([card.task_id, card.group_name, before.tags?.join("; "), after.tags?.join("; "), before.note, after.note,
               before.timestamp, after.timestamp, after.timestamp || note.revealedAt || before.timestamp]);
  }
  const csv = "\ufeff" + rows.map(row => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
  const link = elem("a");
  link.href = url;
  link.download = "trace_viewer_arjun.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $("status").textContent = "CSV exported.";
}

$("prev").addEventListener("click", () => go(index - 1));
$("next").addEventListener("click", () => go(index + 1));
$("jump-go").addEventListener("click", jump);
$("jump").addEventListener("keydown", event => { if (event.key === "Enter") jump(); });
$("reveal").addEventListener("click", toggleReveal);
$("note").addEventListener("input", updateDiagnosis);
$("export").addEventListener("click", exportCsv);
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest?.("textarea, input:not([type=checkbox]), select, [contenteditable=true]")) return;
  const key = event.key.toLowerCase();
  if (key === "arrowleft" || key === "k") { event.preventDefault(); go(index - 1); }
  if (key === "arrowright" || key === "j") { event.preventDefault(); go(index + 1); }
  if (key === "r" && !event.repeat) { event.preventDefault(); toggleReveal(); }
});
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
