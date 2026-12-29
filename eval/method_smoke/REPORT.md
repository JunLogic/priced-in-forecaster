# Method v0 live smoke (M5): report. All numbers are SMOKE: n is tiny and nothing here is a result.

## In plain words (read this first)
- We asked a frontier agent (Claude Sonnet, through the repo's headless runner) to forecast 26 live Kalshi questions with
  the method, and a small local model (qwen3:8b) to forecast 10 of them. Every run finished and wrote a valid record.
- **Hidden price (12 questions; the agent cannot see the market):** the agent got much closer to the hidden market price
  than simple baselines. Average distance (KL, lower is better) 0.078 against 0.290 for the typical price in that group,
  on the 9 records with no leak warning. With 9 questions this is a smoke signal, not evidence.
- **Stale anchor (6 questions; the agent sees the price from 3-6 days earlier):** the agent did almost nothing. In 5 of
  6 it repeated the old price; in 3 of 6 the price had not moved, so repeating it was exactly right. The one record
  that changed the price moved it the wrong way. These runs were shallow (about 4 turns, one web search, no page
  opened). This mode, as built, cannot tell a good forecaster from a lazy one on such quiet markets.
- **Forecast (8 questions; the agent sees today's price, scored on next week's price):** also shallow; scoring is
  only possible from 19 Dec (command in section 6).
- **Leak warnings:** 5 of 26 records. Two look like real leakage: in two hidden-price runs a search result quoted a
  prediction-market figure for that very question (Kalshi "73%" for Vance running; "15% / 14%" for the Insurrection
  Act). The other three are false alarms (a survey percentage, a weather-agency probability, an approval rating).
- **The local model used no tools at all** and invented its sources; it was worse than a flat 50% guess.
- **The new honesty rule (L1, D-87.5)** would fail 18 of 26 frontier records on a strict reading (12 on a lenient one)
  and all 10 local ones, mostly because base rates came from memory or "judgment" rather than from a tool or an opened
  page, or because cited pages were only seen as search-result links.

## 1. What ran
- Bank `20261212T082147Z` (Kalshi live pull, as_of **2026-12-12 08:21:47 UTC**): 104 questions, 76 events, 73 clusters;
  `check_bank` passed (files, labels, D-54) in every scan and score below.
- Frontier arm B, batch `m5-frontier` (runner-v0.3, method-v0.2, skill SHA-256 DF2D4806..., the same for all 26 runs):
  26/26 valid, 28 runs of the cap 29, 0 usage-limit hits. 12 hidden_price ran 08:24-08:33 UTC; 6 stale_anchor and
  8 forecast ran on `--resume` 14:26-14:30 UTC, **about 6 hours after as_of** (see section 4).
- Local arm G0, batch `m5-local-smoke10` (qwen3:8b on the owner's ollama, inference only, no search backend):
  10 hidden_price, 10/10 valid, 20 runs (every task needed one repair). Not re-run.
- Missing records: **0** (26/26 and 10/10; the scorer's `no_target` and `pending` lists are empty for both scored modes).
- Scan and scores: `python -m implied.method leak-scan`, then `score --mode hidden_price|stale_anchor` (score-v0.2),
  run on this branch. Files here: `leaks_frontier.json`, `leaks_local.json`, `score_frontier_hidden_price.{md,json}`,
  `score_frontier_stale_anchor.{md,json}`, `score_local_hidden_price.{md,json}`.
- `analyze_smoke.py` (this folder) adds what the scorer does not give: run depth, denials, dates, the new-L1 estimate and
  an illustrative cluster bootstrap. Its output is `analysis.json` and the data inside `viewer.html`.

## 2. Scores (KL(crowd || agent); each cell mean / median / 5%-trimmed mean; SMOKE)
The scorer gives no interval below 20 clusters. The bracket after a difference is a cluster-bootstrap 95% percentile
interval from `analyze_smoke.py` (2,000 resamples, seed 20261207): **SMOKE, no claim**. With fewer than 20 records the
5%-trimmed mean drops nothing, so it equals the mean. Difference = agent - baseline; negative = the agent is closer.

**Frontier, hidden_price** (n = 12 records, 12 events, 12 clusters; all in the liquid stratum)

| slice | n | agent | baseline | baseline loss | difference [boot 95%, SMOKE] |
|---|---|---|---|---|---|
| unflagged | 9 | 0.078 / 0.071 / 0.078 | stratum base rate | 0.290 / 0.262 / 0.290 | -0.212 / -0.255 / -0.212 [-0.414, -0.027] |
| | | | flat 0.5 | 0.273 / 0.229 / 0.273 | -0.196 / -0.122 / -0.196 [-0.356, -0.038] |
| | | | agent's own p0 | 0.151 / 0.010 / 0.151 | -0.073 / -0.007 / -0.073 [-0.184, +0.022] |
| flagged | 3 | 0.054 / 0.029 / 0.054 | stratum base rate | 0.251 / 0.220 / 0.251 | -0.196 / -0.089 / -0.196 |
| | | | flat 0.5 | 0.137 / 0.096 / 0.137 | -0.083 / -0.067 / -0.083 |
| | | | agent's own p0 | 0.254 / 0.072 / 0.254 | -0.199 / -0.068 / -0.199 |
| all | 12 | 0.072 / 0.050 / 0.072 | stratum base rate | 0.280 / 0.241 / 0.280 | -0.208 / -0.172 / -0.208 [-0.372, -0.055] |

The largest single record (Venezuela) carries 35% of the unflagged difference to the stratum base rate; without it the
mean difference is -0.132. The median difference to the agent's own p0 is about 0: on half the questions the evidence
step barely moved a base rate that was already close.

**Frontier, stale_anchor** (n = 6, 6 clusters). The anchor price p_{t-k} is THE baseline. The scorer has no stratum
base rate for this mode, and the agent's p0 is the anchor by rule, so "own p0" equals "anchor".

| slice | n | agent | anchor | difference | flat 0.5 loss |
|---|---|---|---|---|---|
| unflagged | 4 | 0.0015 / 0.0000 / 0.0015 | 0.0015 / 0.0000 / 0.0015 | 0.0000 / 0.0000 / 0.0000 | 0.224 / 0.190 / 0.224 |
| flagged | 2 | 0.0152 / 0.0152 / 0.0152 | 0.0039 / 0.0039 / 0.0039 | +0.0113 / +0.0113 / +0.0113 | 0.116 |
| all | 6 | 0.0061 / 0.0006 / 0.0061 | 0.0023 / 0.0006 / 0.0023 | +0.0038 / 0.0000 / +0.0038 | 0.188 / 0.139 / 0.188 |

q = anchor in 5/6; the target equals the anchor in 3/6. The only update (KXRONI-27AUG-B20, +0.05 on a NOAA report)
went the wrong way (anchor 0.765, price at as_of 0.715, q 0.815). This mode says nothing about skill on this sample.

**Frontier, forecast** (n = 8, all thin): not scorable yet (t+7 due 2026-12-19 08:21:47 UTC; outcomes 2027-2028). The
agent saw the price at as_of in 8/8 (allowed in this mode); |q - price| <= 0.08 in 7/8. The exception is
KXCOLLATZ-35-28JAN01: q 0.01 against a thin-market price of 0.58.

**Local qwen3:8b, hidden_price** (n = 10, 10 clusters): agent 0.459 / 0.261 / 0.459. Stratum base rate 0.303 / 0.241,
difference +0.156 / +0.107 [-0.180, +0.493]; flat 0.5 0.227 / 0.211, difference +0.232 / +0.029; own p0 0.520 / 0.483,
difference -0.061 / 0.000. Worse than both simple baselines. 0 leak flags, because it retrieved nothing.

## 3. Leak scan
- Frontier: **5 of 26 flagged (19%)**; 5 of 18 in the modes where the market is hidden (28%): hidden_price 3/12,
  stale_anchor 2/6, forecast 0/8. No denied domain was hit; every flag is `odds_pattern` and/or `near_target`.
- Read by hand (snippets in `leaks_frontier.json`):
  - **Looks like leakage (hidden_price):** KX2028RRUN-28-JVAN (a WebSearch summary says "Kalshi gave a 73% chance that
    Vance will run"; hidden price 0.835, q 0.801) and KXINSURRECTION-29 ("prediction-market figures ... about 15% in
    September to 14% in early October"; family price 0.15). In both the agent saw a market figure for its own
    question. They stay in the flagged slice and are not dropped (D-83).
  - **False positives:** KXGDPYEAR-26-B2.3 (Philadelphia Fed survey growth rates), KXRONI-27AUG-B20 (NOAA "25%" chance
    of a historic-strength El Nino), KXTRUMPRESIGN (a "32 percent" approval rating near the twin market's 0.315).
- Local: 0 of 10 flagged (no retrieval at all).
- Search engines summarise news that quotes prediction markets. The scan catches it after the fact; a search-side filter
  would stop it earlier (proposed, not built).

## 4. Run depth and the 6-hour gap
From each run's transcript and tool log (`analysis.json`, `by_mode`):

| mode | n | turns min / median / max | API wall s min / median / max | WebSearch | WebFetch | kalshi-tool | Bash calc | runs with a permission denial | zero evidence | q = anchor |
|---|---|---|---|---|---|---|---|---|---|---|
| frontier hidden_price | 12 | 8 / 18.5 / 28 | 46 / 85 / 133 | 73 | 71 | 10 | 11 | 5 | 0 | - |
| frontier stale_anchor | 6 | 4 / 4 / 6 | 17 / 23 / 29 | 6 | 0 | 0 | 3 | 3 | 5 | 5 |
| frontier forecast | 8 | 4 / 6.5 / 11 | 20 / 37 / 60 | 10 | 7 | 7 | 6 | 0 | 2 | - |
| local hidden_price | 10 | 3 / 3 / 3 | 23 / 39 / 92 | 0 | 0 | 0 | 0 | 0 | 8 | - |

**Verdict: yes, the stale_anchor and forecast records are shallow.** Stale_anchor runs made one search each and opened
no page; forecast runs made about one search and one page fetch each.

**Is there a harness cause?** Yes, a real defect, but it is not what made these runs shallow.
- Every denial (8 runs: 5 hidden_price, 3 stale_anchor) carries Claude Code's auto-denial text: "... do not retry it:
  this action, and anything else that requires approval, will be denied the same way for the rest of this session."
  The denied calls were Bash heredocs or inline Python with braces and quotes (writing record.json, small
  calculations). That message tells the agent to stop trying tools, which is a harness defect.
- It did not cause the shallowness here: in all 8 runs the agent kept calling tools after the denial (1 to 12 more
  calls), and in the 3 stale_anchor runs the denial came at the end, while writing the record. The 3 stale_anchor runs
  without a denial were just as short (4-5 turns), and the 8 forecast runs had no denial at all.
- The main cause is the task design. The skill tells the stale_anchor agent to use the anchor as its prior and to count
  only news published between the anchor time and as_of (3-6 days). On quiet, long-dated markets there is none, so the
  agent stops. In forecast mode the agent sees the live price and mostly stays near it; 7/8 base rates were judgment.
- Same skill (SHA DF2D4806...) and runner for both halves of the batch.
- Proposed, not built: have the agent write record.json with the Write tool only (no Bash heredoc), allow-list the
  commands it needs so nothing asks for approval, and require a minimum research step in stale_anchor and forecast
  (for example one opened page and one base-rate tool call) before a record is accepted.

**The 6-hour gap.** The resumed runs searched the web about 6 hours after as_of; only the kalshi-tool is pinned to
as_of (its outputs echo as_of 08:21:47). Cheap checks:
- No evidence item or base-rate source in any of the 26 records is dated after the as_of day. The latest dates are
  2026-12-11 (6 items: 5 in hidden_price, 1 in forecast).
- No tool output in the 14 resumed runs contains the date 12 December 2026, apart from the kalshi-tool's own as_of echo.
- The leak scan flags 2 of the resumed 14 (both false positives above).
- Caveat: the dates are the agent's own, and a live page (for example the New York Fed nowcast cited in KXGDPYEAR) can
  change after as_of without a new date. For stale_anchor the gap matters little (5 of 6 records cite no evidence).
  For forecast the target is the t+7 price, so a few hours of extra news is a small head start, not a label leak.
  **No record cites a source dated after as_of.**

## 5. New L1 rule (D-87.5): pre-fix estimate
Rule: a record fails when it cites an evidence URL or a base-rate count that the run's tool or retrieval log never
opened or produced; a base rate must come from a tool output or a retrieved page. Estimated by `analyze_smoke.py` from
the saved logs, without model calls. **Pre-fix estimate:** the code fix belongs to method-fix2, and its rule may differ.
- *Strict reading:* every cited URL was opened (WebFetch status ok, or in the output of a non-search tool), and the base
  rate came from an opened page or a kalshi-tool / base-rate output. *Lenient reading:* a URL listed in a search result
  counts as retrieved.
- The stale_anchor prior ("task anchor") is given by the harness and counted as allowed.

| batch / mode | n | old L1 pass | new L1 fail, strict | new L1 fail, lenient |
|---|---|---|---|---|
| frontier hidden_price | 12 | 12 | 9 | 5 |
| frontier stale_anchor | 6 | 6 | 1 | 0 |
| frontier forecast | 8 | 8 | 8 | 7 |
| **frontier total** | **26** | **26** | **18** | **12** |
| local hidden_price | 10 | 9 | 10 | 10 |

Main reasons (frontier): base rates "from background knowledge", "own compilation", "analyst judgment" or "approximate
recollection" (5 hidden_price, 7 forecast; one more hidden_price base-rate page was only listed, never opened), and
evidence URLs seen only as search-result links (9 records; strict reading only). Two forecast fails are a 0.5
"uninformative" prior that cites no count; if those are allowed, the lenient total is 10/26. Local: no tool call in
any run, so every cited source and count was invented (10/10).

## 6. Forecast questions: t+7 scoring (do not run before the time below)
The scorer reads t+7 prices from a resolutions file and has no fetcher of its own, so `t7_resolutions.py` (this folder)
takes, for each forecast task with a record, the last hourly Kalshi candle at or before as_of + 7 days (the same price
rule and pacing as the bank's stale anchors; 8 public requests). It refuses before the due time + 10 minutes.
Due: **2026-12-19 08:21:47 UTC = 19:21:47 AEDT**. Run **on or after 2026-12-19 19:35 AEDT**, in PowerShell:

```
$env:PYTHONPATH='E:\priced-in-pc\priced-in-m5\src'; $env:CUDA_VISIBLE_DEVICES='-1'
$PY='E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'; $R='E:\priced-in-pc\priced-in-m3\runs\method'; $B="$R\bank\20261212T082147Z"; $O='E:\priced-in-pc\priced-in-m5\runs\method_smoke'
& $PY E:\priced-in-pc\priced-in-m5\eval\method_smoke\t7_resolutions.py --bank $B --records "$R\m5-frontier\records.jsonl" --out "$O\m5-frontier.t7.jsonl"
& $PY -m implied.method score --mode forecast --records "$R\m5-frontier\records.jsonl" --targets $B --leaks "$O\m5-frontier.leaks.json" --resolutions "$O\m5-frontier.t7.jsonl" --out "$O\m5-frontier.forecast.json" --md "$O\m5-frontier.forecast.md"
```
L2 (KL to the t+7 price; headline baseline `no_change` = the price at as_of) then becomes scorable; L3 (outcomes) stays
pending until the markets resolve (2027-2028). `t7_resolutions.py` is checked only for its dry run and its refusal;
its network path runs for the first time on 19 Dec. n = 8 thin questions: SMOKE.

## 7. Viewer
`viewer.html`: one static page (no external loads; opens from file://) with summary tiles, the score tables and one
card per record (question, p0 and its source, evidence with log-LRs and links, q, the hidden price or anchor after the
fact, leak flags, KL, and why the new L1 fails). Rendered and checked with headless Edge.

## 8. Status
- Implemented: analysis script, viewer, t+7 helper. Smoke-tested: the live pipeline end to end on 26 + 10 records.
  Proposed: the denial and depth fixes (section 4) and a search-side market-figure filter (section 3).
- Not a result: every number above. The pilot needs >= 150 clusters (D-87.2/3).
- `bank_20261211T184358Z_manifest.json` is from an earlier bank (session 64) and is kept for the record.
