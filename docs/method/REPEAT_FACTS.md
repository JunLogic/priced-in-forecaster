# The second comparison: the open facts, filled in on 26 December 2026 before any run

The rules are in `REPEAT_PLAN.md` (a word-for-word copy of the architecture chat's file, SHA-256 `94261fef2d840955c634f6a84ffa0cd04c823d7256ca169a4134c0caa5145225`) and, for what it does not name, in `COMPARE_PLAN.md`. This page changes no rule.
The freeze is the commit that last changed `eval/method_v1/compare_repeat/frozen.json`.

| | |
|---|---|
| Prices | snapshot `20261225T193422Z`, taken on Saturday 26 December at 06:34 on this PC, before the draw; 41,696 prices |
| The week at the freeze | **35%** (read at 06:51; five-hour allowance 10%) |
| Questions | **42: 14 politics, 14 geopolitics, 14 economics.** The week allowed 84, but only 14 geopolitics series are left after the rules, and 84 would need 28 |
| `tasks.json` | SHA-256 `1572289eb416242455c757c3afd12f39dd5d44e8b2cf34f3aa29f37ae60f1ed5` |
| Groups | 40 in this run; both runs together 84 questions in 74 groups (`clusters_both.json`) |
| Calls | at most 420 (10 for each question), counted by the program before each call |
| Seeds | draw `compare-repeat-20261226`; bootstrap 20261226, as the first run used the date in its name |

## Left out
- By code, as in the first comparison: everything the live experiment has committed (its pull of 24 December included), the D-54 list, the track record, the demos, the earlier banks, every market in the forecast log, markets worded like our own questions. New: the 42 questions of the first comparison and their series.
- By hand (`left_out.json`, each with its reason; titles, rules and deadlines were read, never a price): the first comparison's 62 series, and 12 more series. By the same rules: who wins an election, a nomination or a government (8), an election already held (1), a central-bank rate (1),
  one filed under the wrong topic (a US court case about an Arkansas law, which code read as geopolitics because of the word "foreign").
  And one that should not have been eligible: `KXNPVICSTATES` runs to 7 November 2028, past the draw's limit of 400 days, but code had read its deadline as 31 December 2027 (found by the reviewer of the first freeze, e1bbb0d; the same seed then gave `KXNYCOPENPRIM-27NOV03`, the other 41 questions stayed).
- 87 single markets whose deadline is less than 7 days after the snapshot. The first plan left out what is settled within a week; with prices of 26 December that is everything that ends on 31 December.
- `KXTARIFFRATEPRC-27JAN01-7.5` is on the edge: its deadline is 7.2 days after the prices, though trading closes after 6.4. It stays, by the same count of days for all questions.
- To draw it again: `python eval/method_v1/compare_repeat/draw.py <snapshot> 14 <a new bank name>`.

## Groups
Two pairs inside this run: two US trade questions (`us-tariffs`) and two South African figures published on the same day. For the joint reading four groups reach across both runs: chips to China, US tariffs, fast-food prices of December, and Israel's next government (the Knesset dissolved; Netanyahu out as leader of the opposition).
They were fixed before this run, but after the first result was known. `git status` must be clean and `eval/method_v1/compare_repeat` unchanged since the freeze when the score is made.

## What changed in the code
Only `compare.py` (the runner) in `src`: name, seed, folder, limits (week 75%, last question before 27 December 10:00), and the repair of the old usage reading. `compare`, `reading`, `score`, `trouble` and everything outside this file are unchanged.
**The repair.** If the allowance looks full but the reading is older than 30 minutes, one question goes through while the other lane waits; its fresh reading then decides. A reset by hand lowers the figure without moving the window's end (seen on 25 December), so a lower reading now replaces one older than 30 minutes.
So that a week that is really full does not cost a question every half hour, this happens at most once in three hours.
Outside `src`: the loop's name and last hour, `draw.py`, and `scripts/method/compare_both.py` for the joint reading with the scorer's own functions.

## For whoever looks after the run
- `"open": 0` in `last_stop.json` means finished, also if the reason beside it is a full allowance. (That file holds counts only.)
- The stops are 90% and 75% plus at most one question every three hours. If the week really reaches 75%, a person ends the loop, because of Monday's live run.
- After a reset by hand it can wait up to about three and a half hours. To go on at once: stop the loop, rename `usage.json`, start the loop again.
- After "three technical faults" look at the network and the login first.

## For the report
The first result was "no clear difference", so the plan's table can only say "not confirmed" or "no clear difference" here. "The result held up" was no longer possible when this run began. Compare the versions of Claude Code and Sonnet of both runs.

## The commands (PowerShell)
Run to the end, in a window of its own:
```
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-compare2\scripts\method\compare_loop.ps1 -WeekIsFree
```
Score, once (`--stop-here "why"` if questions are open and calls are left):
```
$env:PYTHONPATH='E:\priced-in-pc\priced-in-compare2\src'; $env:PYTHONUTF8='1'; Set-Location E:\priced-in-pc\priced-in-compare2; & 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' -m implied.method harness-compare score
```
Then both together:
```
& 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' scripts\method\compare_both.py E:\priced-in-pc\priced-in-compare\runs\harness\bench\compare-20261224\score.json runs\harness\bench\compare-repeat-20261226\score.json eval\method_v1\compare_repeat\both.json
```
Nobody opens `runs\harness\bench\compare-repeat-20261226` before the score, and nothing is merged into this branch before it.
**Known before the run:** the odds check of v0.4.10 reads `%E2%80%93` in a web address as "80%", and it misses a price one sentence after a market's name. No code is changed and no question dropped for that; the report counts how many questions each touches. It also counts the questions that are in the 30B test.
