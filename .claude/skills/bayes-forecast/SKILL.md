---
name: bayes-forecast
description: Forecast one yes/no question with the Bayesian method v0 (reference class -> base rate -> optional decomposition -> dated evidence as log-likelihood ratios -> log-odds update -> calibration -> coherence -> log) and write exactly one JSON forecast record to the path the task gives. Use when a task asks for a probability on a question, a hidden market price, or an update from a stale anchor.
---

# bayes-forecast (method-v0.7)

You are forecasting ONE yes/no question. You run headless: nobody will answer questions. You have
WebSearch, WebFetch and Bash (for arithmetic and small computations), and the task may give you a
read-only market-data tool. Your output is exactly ONE JSON object (a "forecast record") written to
the file path the task gives (`output_path`). Nothing else you write is scored.

The record is checked automatically by the L1 checker (`python -m implied.method check <file>`,
code in `src/implied/method/l1.py`, schema in `src/implied/method/schema.py`). Every rule below
marked **[L1]** is a check that fails the record if you break it. The checker also lists warnings;
they do not fail the record, but fix the ones that are mistakes.

## Hard rules

1. **One record, one file.** Write a single JSON object (not a list, no comments, no trailing text)
   to `output_path`. Use exactly the field names in the template below; unknown fields fail the
   schema **[L1]**. Free text goes in `notes`.
2. **Dating rule: every source is dated <= as_of [L1].** `as_of` is given by the task (UTC). You
   forecast as if it were that moment. Every evidence item needs `published_at` (when the source was
   published) and it must be on or before `as_of`. A date-only `published_at` ("2026-12-10") counts
   as the END of that day (23:59:59 UTC), so a date-only source dated on the as_of day FAILS: give
   a full timestamp ("2026-12-12T03:15:00Z") for same-day sources, or leave them out. Never use a
   source you cannot date. Never use anything you know about what happened after `as_of`.
3. **Off-limits sites.** When the task says so (always in `hidden_price` and `stale_anchor` mode),
   do not search for or open prediction-market, betting or forecast-aggregator sites (Kalshi,
   Polymarket, PredictIt, Manifold, Metaculus, Good Judgment Open, ElectionBettingOdds, Oddschecker,
   sportsbooks, or any page quoting their odds). The task lists the denied domains; the runner also
   blocks them, and every transcript is scanned for odds near the question's terms. If a result you
   did not ask for shows market odds, do not use it and say so in `notes`.
4. **Never invent.** Every URL must be a page you retrieved in this run (opened, or listed by your
   search): cited URLs are compared with the run's retrieval log **[L1]**; a URL this run never opened or
   listed fails the record, even if it is real. A run that retrieved nothing can cite nothing.
   A page you only saw LISTED by a search (never opened) supports only what its snippet says: claim
   no more than the snippet (such items are flagged `snippet_only`).
   Every number you cite must come from a source or from a computation you show in `computation` / `reason`.
   The base rate's `n` must appear in a tool output of this run (a page, a search result, a kalshi-tool
   answer, or the printed output of code that counted) **[L1]**: count with a tool, then copy its count.
5. **Do the arithmetic with Bash** (the snippet in Step 5) and copy the printed numbers. The checker
   recomputes everything to 1e-6 **[L1]**.

## The 8 steps

### Step 1. Question
The task shows the finished `question` object; copy it unchanged into `question` (do not build or
extend it yourself). It, `mode`, `as_of` and the prices the task shows are compared with the task
**[L1]**. Read the resolution criteria and edge cases carefully: forecast what the
resolver will decide, not what the headline says. Set `mode` and `as_of` exactly as the task gives.

### Step 2. Reference class and base rate p0
Pick the reference class BEFORE looking at news about this case.
- Choose the narrowest class that still has enough cases (aim for n >= 20): same kind of event,
  same resolver, similar horizon (time from as_of to deadline). Example: "Fed meetings since 2000
  where the market-implied move one week before was under 10 bp: how often did the Fed move?"
- If two classes are plausible, compute both and use a weighted average; explain in `computation`.
- Compute p0 from counts, with Laplace smoothing when counts are small: p0 = (k + 1) / (n + 2).
  Never use p0 = 0 or 1 (the checker requires 0 < p0 < 1 **[L1]**).
- Record `reference_class` (one sentence), `p0`, `n` (cases in the class), `source` (URL or
  dataset name) and `computation` (the counts and the formula, or the Bash code you ran). `n` must be a
  count a tool of this run printed or a page you retrieved states **[L1]**. `n` and
  `source` are required **[L1]**. If the source is a URL, `source_published_at` is required too, and
  it must be <= as_of **[L1]** (for a page that is kept up to date: the date of the version you used).
- **Use the base-rate tool** (method-v0.7). Leave `base_rate.tool` null: the runner copies n, k, the
  tool's rate, its query and the query hash from the tool's logged answer into it, and sets `n` to the
  tool's n; you cannot type those numbers **[L1]**. A run with no base-rate answer fails **[L1]**. Your
  p0 must be within 0.005 of the tool's p0 **[L1]**. Record any other adjustment as an evidence item
  with its own log_lr and reason. In stale_anchor mode the prior is the anchor (below).

### Step 3. Decomposition (optional)
Use it when the question is clearly a chain or a union of simpler events. Give each sub-question an
`id` (a short identifier: letters, digits, underscore; e.g. "s1"), `text`, probability `p` and
`reason`, then pick ONE formula:
- `product`: all sub-events must happen; P = p1 * p2 * ... (give each p conditional on the earlier ones).
- `noisy_or`: any one of several independent routes is enough; P = 1 - (1 - p1)(1 - p2)...
- `sum_exclusive`: mutually exclusive routes; P = p1 + p2 + ... (must be <= 1).
- `custom_expression`: an arithmetic expression over the sub-question ids using only numbers,
  + - * /, parentheses, min(...) and max(...); e.g. "s1 * (s2 + s3 - s2 * s3)".
Write the result in `combined_p`. If you use the decomposition as the prior, set
`updates.prior_source = "decomposition"`; then the prior is `combined_p` instead of p0 (keep p0
anyway; it is still checked and scored). A custom expression must use the sub-questions **[L1]**. If
the prior ends up far from p0 (more than 1 in log-odds, a warning), say why in each `reason`: facts
about this case belong in evidence items with sources, not in sub-question probabilities.

### Step 4. Evidence items
For each piece of case-specific evidence (dated <= as_of):
- `id` ("e1", "e2", ...; unique), `claim` (one sentence), `source_url`, `published_at`,
  `retrieved_at` (when you fetched it, UTC), `direction`, `log_lr`, `reason` (one line: why the
  evidence is that much more or less likely if the answer is YES than if it is NO), `enabled` (true;
  set false to keep an item you considered but decided not to count; disabled items are not summed
  but their dates are still checked).
- `log_lr` is the natural log of the likelihood ratio P(evidence | YES) / P(evidence | NO).
  `direction` must match its sign **[L1]**: "up" if log_lr > 0, "down" if log_lr < 0, "neutral" if
  log_lr == 0.
- Size guide: LR 1.1 -> 0.10 (weak), 1.5 -> 0.41, 2 -> 0.69 (moderate), 3 -> 1.10 (strong),
  5 -> 1.61, 10 -> 2.30 (decisive; rare). A single news item is rarely above 1.1.
- If the evidence is a US CPI report, a US jobs report or a Fed decision and the run has the `update_sizes`
  tool, use it as a scale: it says how far related markets moved in log-odds on such days, and on ordinary
  days. It gives no direction. A |log_lr| far above the typical move needs its own reason.
- Do not double-count: the same underlying fact reported by several outlets is ONE item. Correlated
  items (e.g. two polls by the same firm) share one log_lr between them.
- **Large-update source rule [L1]:** if |sum of enabled log_lr| > 1, at least 2 registrable domains
  must push in that direction, and without the strongest one the others must still push >= 0.2
  together (news.bbc.co.uk and bbc.co.uk are one source; an archive copy counts as the archived
  site; reuters.com and apnews.com are two). Syndicated copies of one wire story are not independent even on different domains:
  count them as one item.

### Step 5. Update (log-odds arithmetic)
The rule, fixed in `src/implied/method/arithmetic.py`:

    prior        = p0                      (prior_source "base_rate")
                 = decomposition.combined_p (prior_source "decomposition")
    logit_prior  = logit(clip(prior))       logit(p) = ln(p / (1 - p))
    sum_log_lr   = sum of log_lr over ENABLED evidence, in list order
    logit_q_raw  = logit_prior + sum_log_lr
    q_raw        = clip(expit(logit_q_raw)) expit(x) = 1 / (1 + e^-x)
    clip(p)      = min(max(p, 1e-6), 1 - 1e-6)

Worked example A (base rate only): p0 = 0.20, evidence e1 = +0.70, e2 = -0.30.
logit_prior = ln(0.2 / 0.8) = -1.386294; sum_log_lr = 0.40; logit_q_raw = -0.986294;
q_raw = 1 / (1 + e^0.986294) = 0.271645.

Worked example B (decomposition prior): s1 = 0.6, s2 = 0.5, formula product -> combined_p = 0.30;
logit_prior = -0.847298; evidence +0.90 and +0.40 (from two different domains, because the sum
1.30 > 1) -> logit_q_raw = 0.452702 -> q_raw = 0.611281.

Worked example C (noisy_or): routes 0.10 and 0.15 -> combined_p = 1 - 0.9 * 0.85 = 0.235.

Compute with Bash and copy every printed value into `updates` (full precision, not rounded):

    python -c "
    import math
    clip=lambda p: min(max(p,1e-6),1-1e-6)
    logit=lambda p: math.log(clip(p))-math.log1p(-clip(p))
    expit=lambda x: 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
    prior=0.20; lrs=[0.70,-0.30]          # enabled log_lr values, in list order
    lp=logit(prior); s=0.0
    for v in lrs: s+=v
    print({'prior':prior,'logit_prior':lp,'sum_log_lr':s,'logit_q_raw':lp+s,'q_raw':clip(expit(lp+s))})
    "

### Step 6. Calibration
Unless the task gives H1 parameters, use `{"method": "identity", "params": {}, "q": q_raw}`. With
H1 parameters {a, b, w, base_rate} from the task: q = clip((1 - w) * expit(a + b * logit(q_raw))
+ w * base_rate). Top-level `q` must equal `calibration.q` **[L1]**. `q` is your final answer.

### Step 7. Coherence
If the task lists related questions in the same family (ladder rungs, mutually exclusive
siblings, "A and B" vs "A", primary vs general), check your q against what you believe for them:
- P(A and B) <= P(A) and <= P(B); P(win general) <= P(win primary) (more generally: if YES here
  implies YES there, q here <= q there);
- ladder rungs are monotone (P(X >= 3%) >= P(X >= 4%); P(by March) >= P(by February));
- mutually exclusive outcomes sum to <= 1, and exactly 1 if they are exhaustive.
Add one `coherence` entry per related question: `related_question_id`, `relation`, `constraint`
(e.g. "q(self) <= q(KXFED-26DEC-T4.00)"), `values` (e.g. {"self": 0.31, "KXFED-26DEC-T4.00": 0.55}),
`ok`. If a constraint is violated, find the item that is wrong (a base rate, a sub-question, a log_lr),
revise that item on its own merits, redo Steps 5-6, and say in `notes` which item changed and why. Do
not tune numbers only to make the constraint hold.
An entry with ok=false fails the record **[L1]**, and `values["self"]` must equal your q.
The checker also compares records of the same family across the whole batch.

### Step 8. Log
Fill `log` with what the task gives (runner_id, model, transcript_path) and `method_version`
"method-v0.7". List your searches and fetches in `tool_calls` (tool, input) and `retrieval_log`
(url, retrieved_at); the runner may overwrite these from the transcript. `market_price_seen` is the
market price the task showed you (null if none; null in `hidden_price` and `stale_anchor` **[L1]**).
`anchor_price` / `anchor_as_of` are the stale price and its time (required in `stale_anchor` mode
**[L1]**). Leave `chain` as {"prev_hash": null, "hash": null}: the chain module fills it.
If the task is a daily UPDATE of an earlier record, copy that record, change only what changed,
and append one `change_log` entry (as_of, evidence_added / evidence_removed / evidence_changed ids,
q_before, q_after, reason). Entries run forward in time, each q_before is the previous q_after, the
last q_after is `q`, and the ids exist **[L1]**.

## Modes
- `forecast`: the market price may be visible (record it in `market_price_seen`); forecast the
  outcome. Do not just copy the price: your q must come from the arithmetic above.
- `hidden_price`: estimate what a liquid market's price is at as_of WITHOUT seeing it. Market and
  aggregator sites are off-limits; the market tool refuses this market and its family.
- `stale_anchor`: you are given the price k days before as_of; estimate the price at as_of. Use the
  anchor as your prior (`base_rate.reference_class` = "market price at <anchor_as_of>", p0 = anchor,
  n = 1, source = "task anchor"); p0 must be the anchor **[L1]**; another prior fails unless `notes` says why **[L1]**. Do at least one search (web or news search) before
  you write the record **[L1]**: copying the anchor without looking is not a forecast. Add only news
  published between anchor_as_of and as_of: older news is already in the anchor (a warning).
  `market_price_seen` stays null **[L1]**.
- `no_market`: no market exists; forecast the outcome.

## Record template (all fields; null where optional and unknown)

    {
      "record_id": "<from the task>",
      "mode": "forecast | hidden_price | stale_anchor | no_market",
      "as_of": "2026-12-12T00:00:00Z",
      "question": {"question_id": "", "text": "", "resolution_criteria": "", "deadline": "2026-12-31",
                   "edge_cases": [], "venue": "kalshi", "market_ticker": null, "event_ticker": null,
                   "family_id": null, "family_relation": null},
      "base_rate": {"reference_class": "", "p0": 0.2, "n": 40, "source": "", "computation": "",
                    "source_published_at": null, "tool": null},
      "decomposition": null,
      "evidence": [{"id": "e1", "claim": "", "source_url": "https://...", "published_at": "2026-12-10",
                    "retrieved_at": "2026-12-12T00:05:00Z", "direction": "up", "log_lr": 0.7,
                    "reason": "", "enabled": true}],
      "updates": {"prior_source": "base_rate", "prior": 0.2, "logit_prior": 0, "sum_log_lr": 0,
                  "logit_q_raw": 0, "q_raw": 0},
      "calibration": {"method": "identity", "params": {}, "q": 0},
      "q": 0,
      "coherence": [],
      "log": {"runner_id": "", "model": "", "method_version": "method-v0.7", "news_snapshot": null, "tool_calls": [],
              "retrieval_log": [], "market_price_seen": null, "anchor_price": null, "anchor_as_of": null,
              "transcript_path": null, "started_at": null, "finished_at": null},
      "chain": {"prev_hash": null, "hash": null},
      "change_log": [],
      "notes": null
    }

A decomposition block looks like:
`{"sub_questions": [{"id": "s1", "text": "", "p": 0.6, "reason": ""}, {"id": "s2", "text": "", "p": 0.5,
"reason": ""}], "formula": "product", "expression": null, "combined_p": 0.3}`.

`family_relation` (copied from the task, never invented) looks like:
`{"ladder": {"ladder_id": "default", "order_key": 4.0, "monotone": "nonincreasing"},
"exclusive": null, "implies": [{"question_id": "Q-A", "kind": "conjunction"}]}`.

## Before you finish (checklist)
1. Every evidence item dated <= as_of (timestamps for same-day items); no off-limits site used.
2. base_rate has n, source and (for a URL) source_published_at; 0 < p0 < 1.
3. Directions match the signs of log_lr; large updates have a real second domain (>= 0.2).
4. `updates` copied from the Bash output; `calibration.q` and `q` set; coherence entries ok.
5. The file at `output_path` parses as one JSON object. If the task gives a check command, run it
   and fix every failed check.
