# The big comparison: is the new forecaster better than the old one?

Frozen on 24 December 2026, **before any run**. It replaces `COMPARE_PLAN_DRAFT.md`. The freeze is the commit that last changed `eval/method_v1/compare/frozen.json`. Nothing below changes after the first run.
**Reviewed CLEAR on 6282d55** (`docs/reviews/REVIEW_compare.md`); its points on this text are answered below, before any run. Code, questions and prices did not change.
It may start when four things are true: a fresh reviewer said CLEAR, Thursday's live run has ended (the program checks this itself, see below), nobody else is spending the account's allowance, and **the week has room**: Arjun has used his reset, or the week is at 65% or less.
The run takes about 20 points of the week. The week starts again only on 29 December at 03:00, and the live run of 28 December needs its share.
**Last day:** no question is asked after 27 December, 10:00, because some questions are decided soon after and the prices are of 23 December. What is open then stays open: score with `--stop-here`.

## What is compared
| Arm | What | Calls a question |
|---|---|---|
| old: `S+M` | harness-v0.3 as it shipped, one run | 1 |
| new: `V4+M` | harness-v0.4.10 as `/forecast` ships it: plan, choose, two counts of past cases, three judges, the middle answer | 7, with repairs about 9 |

Both use Sonnet with live web search and the same prices of 23 December 2026, 17:30 UTC. The question's own price is hidden from both. The old version runs in today's code, so it also has the repair of a false alarm in its checks (v0.4.8).
**Three starting points (`V4S+M`) is left out.** It would add 2 to 3 calls a question, about 100 in all, and there are 420.

## The questions
42 Kalshi questions: 14 politics, 14 geopolitics, 14 economics. `eval/method_v1/compare/tasks.json`, SHA-256 `cb099bcf097640b6c3c3cb9705cfcf5c673edd6d4b06c62ac71f0e42a44b1c19`.
- Drawn by `harness-bench draw --topics` with the seed `compare-20261224`: one question a series, never two about one event.
- Left out by code: everything the live experiment has committed, the D-54 list, the track record, the demos, all four earlier banks, every market in the forecast log, and markets worded like the Asia brief or our example questions.
- Left out by hand (`left_out.json`, 62 series, each with its reason): who wins an election, a nomination or a government; central-bank rates; a US-Iran deal; new US territory, because betting sites cover these. Also elections already held, two
  questions settled within a week, one with a broken title, one that repeats another question, and three that code had filed under the wrong topic. The same seed then gave the next question. Titles and rules were read, never a price.
  To draw it again: `left_out.py`, then `harness-bench draw --bank compare-20261224 --snapshot <the frozen one> --seed compare-20261224 --topics politics=14 geopolitics=14 economics=14 --track-batch <batch-20261221> --disjoint-from a5-20261223b
  l-20261224 left-out-compare`. Two draws gave the same SHA-256.
- Seven questions share a theme with another one (chips to China, US tariffs, the December price index). `clusters.json` ties them together, so there are 38 independent groups.

## The run
- **At most 420 calls, enforced by the program.** It counts each call before making it, repairs, second tries and refused calls included. A question starts only if 14 calls are left for each question in progress.
  A5 took about 10 calls a question, so expect **380 to 420 calls and 38 to 42 finished pairs**, in 3 to 4 hours of work. One five-hour allowance covers only about 180 calls, so it needs about three of them: use the loop below.
- **Balance.** Politics, geopolitics and economics take turns, and the old version goes first in every second question. A run that is cut off leaves a mixed set of pairs.
- **It stops by itself** between two questions at 90% of the five-hour or 95% of the weekly allowance, and at once when the account refuses. The same command goes on. Finished answers are never asked again, and the new version keeps its finished steps.
- **The live experiment comes first.** Before each question the program asks the GPU queue's own rule (calendar, scheduled tasks, the end line in `day.log`) whether a live run is due, running or unfinished, and stops if so. If it cannot tell, it stops.
  It also refuses before 19:00 on 24 December. If a run was cut off and wrote no end line, a person has to release that day in the queue first (`gpuq.py release-day`).
- **Technical faults** (no answer came back) get one second try, the same for both versions. Three in a row stop the run: then look at the network and the login first, and never repeat the command blindly. In a simulated outage every second repeat lost four answers for good.
- **An answer that fails its own checks** has a number and stays in. It is not repeated.
- The program refuses if the code, the questions or the prices are not the frozen ones. It never prints a forecast, so nobody sees a partial result.

## The score
Distance to the hidden price: KL first, Brier second, lower is better. New minus old, question by question. 95% interval: whole groups drawn 10,000 times, seed 20261224.

**The leak rule.** After the run one scanner reads what both versions saw. A question with real odds or a published chance beside its key words (`odds_pattern`) in one version is left out of both. That is the main result. Beside it stands the stricter
rule, where any flag leaves a question out, also a number that only happens to be near the price (`near_target`). If the two disagree, the report says so.
The new version throws away a try that saw odds and asks once more; those thrown-away tries are not scanned, because the answer does not rest on them. The old version cannot do that, so expect more loss there.
The new version's own check during the run also reads decimal odds, fractions and bookmakers' names; the scanner afterwards does not. So the old version may keep an answer that saw such odds. That favours the old version. In A5 it was 0 of 17 old
answers. After the run, count it for the old version with `odds_seen.scan` and report the number, as description only.
The new version may also open web pages (40 turns); the old one only searches (20 turns). That is part of what is compared.

**The rule, fixed now** (main result, KL):

| The whole interval is | We say |
|---|---|
| above 0 | **The new version is worse.** It explains better, but its numbers are not the default until the cause is found |
| below 0 | **The new version is nearer to the market price.** One small check; repeat it on new questions before calling it a fact |
| on both sides of 0 | **No clear difference.** Then the upper end says how much worse it could still be, and the lower end how much better. Not "they are equal" |
| fewer than 20 pairs | **Too few pairs to say anything**, whatever the numbers |

KL is worked out after both numbers are cut to 1% to 99%. A question without a number in one version is left out of both. If a later judge of the new version fails twice, the judges that answered count.
The stricter rule may leave fewer than 20 pairs; then it says "too few", which is no contradiction of the main result.
Brier never overrules KL; if it points the other way, both are reported. Only described, never claimed: pairs where both passed their own checks, the first judge alone, and how many answers passed their checks.

**What it can show.** Worked out from the spread in A5 (about 0.13 KL a pair):

| Usable pairs | Half width, KL | Half width, Brier |
|---:|---:|---:|
| 42 | 0.04 | 0.016 |
| 34 (one in five lost to odds) | 0.045 | 0.018 |
| 25 (as many lost as in A5) | 0.05 | 0.021 |

So a gap of 0.06 or more will probably show, one of 0.04 only with luck. It can rule out that the new version is much worse. It cannot prove a small gain.

## The commands (PowerShell, one line each)
Rehearsal with invented answers, no model and no account (done on 24 December: 42 pairs, 397 calls of the stand-in, one kill on the way; 35 minutes; use a new folder):
```
$env:PYTHONPATH='E:\priced-in-pc\priced-in-compare\src'; $env:PYTHONUTF8='1'; & 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' -m implied.method harness-compare run --rehearse 'E:\priced-in-pc\_p95_tmp\compare\rehearsal'
```
**Run to the end** (waits for the allowance and goes on by itself; in a window of its own):
```
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-compare\scripts\method\compare_loop.ps1 -WeekIsFree
```
**One start without the loop**, also to go on after a stop:
```
$env:PYTHONPATH='E:\priced-in-pc\priced-in-compare\src'; $env:PYTHONUTF8='1'; & 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' -m implied.method harness-compare run
```
Nobody opens the result folders before the score: `result.json` and `attempts.jsonl` hold forecasts and hidden prices. The last line says why it stopped: `all done` or `budget` means score it; an allowance or the live run means the same line again later; anything else means look first.

**Score, once:**
```
$env:PYTHONPATH='E:\priced-in-pc\priced-in-compare\src'; $env:PYTHONUTF8='1'; & 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' -m implied.method harness-compare score
```
It refuses while questions are open and calls are left. If the run can never be finished, add `--stop-here "why"`. After a score no question is asked any more. Results: `priced-in-compare\runs\harness\bench\compare-20261224`.

## Limits
SMOKE. The yardstick is a market price, mostly of thin markets, and not the outcome. Only Kalshi, one day, three topics. Web pages are read after the day of the prices, and both versions may only use what is dated before. These questions are used up afterwards. The new version is the middle of three answers and the old one a single answer, so a gain may come only from asking three times: "the first judge alone" shows that.
Whether a question was also drawn for the live run of 24 December can only be checked afterwards. Do it before the score and write it down.

**Do not merge anything into this branch before the comparison is scored.** The frozen code must stay as it is, and the program refuses to run otherwise. Merging this branch into others is fine.
