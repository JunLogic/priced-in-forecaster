# The method, in two pages (for a non-coder)

*18 Dec 2026. What the code does today. Numbers are SMOKE (small samples), not results.*

## What it is
A way of making a forecast that someone else can check, line by line. Every forecast is one JSON file (the
"record"). It says where the starting number came from, which pieces of evidence moved it, by how much and why. A
model (Claude now, a local model later) makes only the judgement calls. Code does everything else: finding data,
the arithmetic, the checks and the report.

## The six steps (the "harness")
1. **Question.** The exact resolution rule and deadline. For a Kalshi market, code copies them from the rules text.
   For a free-text question, the model writes them in a fixed form.
2. **Market inputs.** Code finds related live Kalshi markets: other rungs of the same ladder, sibling outcomes, the
   same series, similar titles. It turns their prices into what they imply for this question, for example "the 3.2M
   and 3.4M rungs imply 0.93 at 3.3M". **The question's own market price is hidden by default.** It is shown only at
   the end, as a comparison.
3. **Base rate.** Code counts how often similar questions resolved YES in the past (resolved markets, same category,
   same time to deadline). That count is the starting number p0, with its n.
4. **News.** Dated articles: a web search for Claude, or our frozen GDELT news index for the fair comparisons. Every
   item must be dated before the forecast time.
5. **Judgement (the only model step).** For each evidence item, the model says whether it counts and gives a weight
   (a log likelihood ratio, "log_lr": + pushes towards YES, − towards NO, 0 means no effect) and a one-line reason.
   For market items, code proposes a default weight and the model may change it, with a reason.
6. **Code finishes.** q = the base rate moved by the sum of the weights (in log-odds). Code runs the checks and
   writes the record and an interactive report page.

## The checks every forecast gets (L1, no outcome needed)
- the arithmetic reproduces q exactly;
- every source is dated before the forecast time, and every cited page was actually retrieved in the run;
- the base rate has an n and comes from the base-rate tool, not from the model;
- a big total move (more than 1 in log-odds) needs at least two independent sources;
- related questions are coherent (a ladder must go the right way; exclusive outcomes cannot sum above 1).

## How we score it (with markets, not by people)
- **Hidden price (same day):** the model forecasts a market whose price it cannot see. The score is the distance
  (KL) between its q and the crowd's price. Lower is better. This is the benchmark below.
- **L2 (one week):** on thin markets, does q predict where the price is 7 days later better than "no change"? This
  is the pilot's main number.
- **L3 (months):** Brier and log score once questions resolve.
- People and AI read traces (`trace-review`) to improve the method, never to score it.

## Leakage controls
Market and odds sites are blocked. Every tool result is scanned for prices or odds near the question's words, and
flagged runs are reported apart, not counted. The pilot's confirm questions are sealed: no command opens them before
a named, logged "look". Frontier-model outputs are never used as training targets.

## Where it stands (SMOKE, 18 Dec)
- **Benchmark** (`eval/skill_benchmark/REPORT.md`, 20 hidden-price tasks, n = 20):
  - the market inputs help: the harness with them beat the same harness without them (difference −0.111, 95% CI
    [−0.219, −0.033], closer on 14 of 17 tasks);
  - the skill with market inputs did **not clearly beat** plain Sonnet with web search (−0.107, CI [−0.290, 0.024]);
  - it clearly beat the base rate alone;
  - with the same tools, the local qwen3:30b-a3b model was level with Sonnet (+0.010, CI [−0.018, 0.044]).
  These are small, first numbers.
- **Pilot** (B = Claude Opus vs G0 = local Qwen, equal tools, scored at t+7): built, preregistration READY FOR
  SIGN-OFF, not launched. It waits for a clean independent review and the architecture chat's sign-off.

## What we do not claim
No "beats the market". The benchmark compares against plain forecasting, not against the market price. Nothing here
is a trading strategy.

Commands: `docs/method/HOW_TO_RUN.md`. Details: `HARNESS.md`, `L1.md`, `SCORING.md`, `SEALING.md` in this folder.
