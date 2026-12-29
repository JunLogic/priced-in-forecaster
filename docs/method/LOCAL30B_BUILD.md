# The January 30B test: how it is built, and what the plan leaves open

Goes with `LOCAL30B_PLAN.md` (frozen 24 December 2026, SHA-256 `f43eba31…33e5`), which wins wherever the two disagree. Built 25 December by session P97 with a stand-in for the model.
**Version 2 (26 December 2026):** `LOCAL30B_PLAN_v2.md` changes seven lines of that plan, and it wins over this text and over version 1. What the code does differently is in the last section; where the text below says 100, 40 of 100 or 90 of 100, read the shares given there.
**Status on 25 December: implemented and tested on made-up questions. The 30B has not been called, nothing is booked, and nothing here is a result.**
A fresh reviewer (an AI) checked it on 25 December, found four real faults, and they were repaired the same evening by session P98 (last section).

## Where things are
| Part of the plan | Code in `src/implied/local30b/` |
|---|---|
| Formula B2, weights unchanged | `formula.py`, `b2.json` (weights), `words.json.gz` (word weights of its rule for related markets) |
| The formula on a question that is open today | `live.py`: frozen history to 30 November plus one snapshot and the results since then |
| Which questions, and the draw | `draw.py` |
| Headlines, 60 days | `news.py` |
| Packets, arm C, checks for a later fact or the hidden price | `packets.py`; `build.py` puts it all together |
| The question to the model, words to numbers, every check, the fallback | `step.py` |
| One call, one second try, resume, "no go, no call" | `run.py` |
| Report, early readout, outcome look, decision table | `report.py`, `score.py` |

Tests: `tests/test_local30b.py`. Formula checks on the real files: `scripts/local30b/freeze_formula.py --check` and `scripts/local30b/check_formula.py`.

## What was checked
- **The live formula gives the stored numbers.** All 460 stored questions were worked out again by the live code, from a saved copy of the loaded database: largest difference 3e-16 (the plan asks for 1e-6). The part that joins the history with today's prices is tested on small made-up files only. The answers were not opened and nothing was scored.
- A headline first seen at the second of the snapshot or later is not found, and if it is put into a packet by hand, the packet and the forecast fail.
- A packet with the question's own market, a twin, betting odds, a published chance or an extra field for the price fails, and the build then writes nothing.
- A broken answer gives the formula's number, counts as a fallback and stays in the score. The sum is worked out again from the stored answer before anything is scored; a changed number is refused.
- Without `LOCAL30B_GO.json` (Arjun's words and the reviewed commit, all 40 characters) no call to the model is possible. The questions must also have been drawn by that commit's code, and the lists that leave questions out are part of the freeze.
- If the model's server goes down, or is up but cannot run the model (a thrown-away question then gets no answer either), nothing is stored for the question at hand and the run stops with code 75; the same command goes on later. A slow or unreadable answer from a server that is up still counts as the model's.
- One hash over all answers is written when the run ends; the score refuses if any answer was changed. "Read once" is a guard against accidents: it holds for the folder, not for a copy of it.

## Commands
In `priced-in-30b`, with `PYTHONPATH=<folder>\src` and the shared Python: `python -m implied.local30b <step> --out <folder>`.

| Step | What it does | Model |
|---|---|---|
| `supply` | Counts only, with another shuffle. Writes no question | no |
| `build` | Draws all that fit (70 to 100), writes packets, hides and hashes the prices. Stops below 70 questions or if under 40% of the packets hold evidence | no |
| `rehearse` | Invented answers, to try the whole path. Only in a folder with "rehearsal" in its name | no |
| `technical` | The three thrown-away questions: does it answer, how long does it take. `run` refuses without them, or if none of them got a readable answer | **only after a go** |
| `run` | Arm B, then arm C; goes on after a stop | **only after a go** |
| `report` | How the model did its work. Opens no price | no |
| `score` | The early readout, once. Opens the prices | no |
| `log-outcomes` | Adds settled answers, prints a count | no |
| `final` | The outcome look, once, from 5 April 2027 | no |

On the day: `build`, commit `questions.json`, `packets.json`, `technical.json` and `manifest.json` (it holds the hash of the hidden prices), then `technical`, then `run` through the GPU queue.
The go file: `{"go": true, "said": "<his words>", "at": "<time>", "commit": "<reviewed commit>"}` in `E:\priced-in-pc\LOCAL30B_GO.json`. Only his own answer goes in there.

## Choices the plan left to the builder
1. **"Never used before"** is by series, as in every earlier bank. The list of earlier banks is searched on the day, so the second comparison and later live runs are left out by themselves.
2. **A price must come from real trading** (1,000 contracts or more), lie from 3% to 97%, and not be quoted by another financial market. These are the rules of the earlier banks. **The 1,000 contracts are the main reason for the shortage** (table below). It is our choice, not the plan's: a price that hardly anybody traded is a poor yardstick.
3. **"Never two about one event"**: the wording rule of the big comparison, or a shared link in the twin list. For the interval, economics questions with the same deadline day are one group, as when the formula was fitted.
4. **Results since 30 November** are read from Kalshi's public list, for the series that may be asked. Otherwise "the last result" of a monthly number would be a month old. Topic averages still end on 30 November.
5. **Arm C**: a question with evidence gets a packet with evidence, one without gets an empty one. An item that would give the recipient away is not allowed; then the next packet in the fixed order is taken.
6. **The first try lets the model think, the second does not.** Both use temperature 0 and the same seed. An answer that can be read but fails a check gets no second try.
7. **"The same strengths in B and C"** compares the total push of the two packets, because they hold different items, and says how many of the equal ones are zero in both.
8. A headline that shows odds, or a number near the hidden price beside the question's key words, is dropped while the packet is made, and so is every headline that names a betting site or odds. The number dropped is reported. This can also remove real evidence on economic numbers.
9. **Demos and logged questions without a market name** are matched by a fixed list in `draw.py` (17 questions, read by eye against all open Kalshi titles on 25 December). A new one that is not on it stops the draw until somebody has looked and added it to `LOCAL30B_NAMELESS.json`, which can only leave more out. **On the day of the draw, read the 17 against the open markets again:** eleven of them have no series yet, and a new market on, say, China's growth target would not be noticed.
10. **The model sees both parts of Kalshi's rules**, the day the question opened, and the event's title before a bare one ("Above $152,000"). The formula goes on reading the short text it was fitted on.

## Supply on 24 December (counts only; the draws are thrown away)
Snapshot `20261224T173003Z`. 603 really traded markets in the window; 374 are not prices of a financial market; 208 were never used before (206 after the repair below); 150 markets in 100 series can go into the formula. After "never two about one event":
**78 to 79 separate questions, 100 are needed** (the shuffle moves it by one): politics 49 to 50, geopolitics 7 to 8, economics 21 to 22. `build` therefore stops, as the plan says.

Evidence is not the problem: 77 of 79 packets hold at least one item (43 only market prices, 33 prices and headlines, 1 only headlines). The gate asks for 40 of 100.

| If one rule were different | Separate questions |
|---|---|
| As the plan says | 78 |
| A series used before is allowed if the event is new | 80 |
| Deadline up to 30 April | 83 |
| Deadline up to 30 June | 125 |
| Prices of financial markets allowed | 135 (78 of them economics) |
| Prices with under 1,000 contracts allowed | 205 |

What changes before 6 January: the second comparison (Prompt 102) takes its questions from the same pool. A trial draw of 84 leaves 54 to 55 here, one of 42 leaves 66 to 67. The live pulls of 28 December, 1 and 5 January take some more. New series arrive: 25 of the 100 are under 13 days old.

A rehearsal with invented answers on 70 real questions ran from the draw to the report. The longest prompt had about 3,700 characters. With both parts of the rules it can reach about 8,000, or some 2,000 tokens; there is room for 16,384.

## What does not fit in the plan as written
Not changed here; each needs Arjun, or a line in a new version of the plan before the freeze.
1. **Fewer than 100 questions** (above).
2. **The formula is used outside the range it was fitted on.** It learned from questions with 1 to 60 days left. On 6 January the window reaches 84 days, and 32 of 78 trial questions close after 7 March, which is over 60 days. They get the group "31 to 60 days" and their real number of days.
3. **Hardly any question has an earlier result:** 1 of 79, against 21% of the questions the formula was fitted on. Series that repeat were mostly used up by earlier banks. The formula then rests on topic averages and related prices, so it is a weaker opponent than in B5, and a win over it says less.
4. **The formula already uses the related prices**, with small weights. In 43 of 79 packets they are the only evidence: there the model gives a second opinion on something the formula has seen, and nothing new is read. Only 34 packets hold a headline. Counting the gate on headlines would be the stricter test; the plan counts both.
5. **Temperature 0 with a model that thinks** can end in a loop (its makers warn of it). Try 1 is therefore cut at 9,000 tokens and try 2 does not think. The three technical questions will show whether that is enough.
6. **"90 of 100 passed all checks"** counts empty packets as passed, because the plan calls them "not a failure". With 2 empty ones that hardly matters now. The report shows both numbers.
7. **At 78 questions** the bar would be 71 passes, and the gain that such a test finds 8 times in 10 grows from about 0.054 to about 0.061. A smaller number needs a new dated plan, before the freeze.
8. **Points 2 and 3 make the formula a weaker opponent**, which favours the model. They must stand beside any "passed". So must the split: a result for the packets with headlines, as a description.

## The review of 25 December and what was repaired
| Fault | Repair |
|---|---|
| A demo without a market name could be drawn (the Reserve Bank's February decision was in the pool) | choice 9; that series is now out. 206 markets instead of 208 are "never used before". Counted again on 25 December with the repaired code (same snapshot): 79 separate questions (politics 50, geopolitics 7, economics 22), 77 with evidence, 33 of them with a headline |
| The model saw only the first half of the rules | choice 10. Typical length 579 characters, longest 3,846; none of the second parts names a chance or a price |
| A dead server would have used up the one run within seconds | stops, stores nothing, goes on later; the same if the server is up but cannot run the model (found in the second look) |
| The freeze left out the draw and three lists | the manifest names the commit that drew; three data files are part of the freeze |

Also repaired: the technical questions are enforced, the price database lies in `HIDDEN`, a changed answer is seen, a missing outcome file no longer uses up the look, a documentation commit between two sessions no longer blocks the run, the live experiment's folder is never read, and missing live pulls stop the draw.
Left as it is: a market price can appear as evidence for another drawn question, so the committed packets may show a price of a question that is itself in the test. The model never sees it with its own question.

## Version 2, 26 December: what the code does differently
| Line of `LOCAL30B_PLAN_v2.md` | In the code |
|---|---|
| All that fit, at least 70 and at most 100 | `LEAST, N = 70, 100`; `draw` stops below 70 and never takes more than 100 |
| No balancing of topics | one seeded order for all topics; before, the topics took turns. The report shows each topic's share |
| Evidence gate 40% of the packets | `GATE = 0.40`, times the number of questions (79 questions: 32 packets) |
| 90% of all questions pass all checks, rounded up | was a share already; tests now fix 71 of 78 and 72 of 79 |
| What must stand beside any result | `score` writes the cautions and the split "with a headline / without" (a description), and the report prints both |

Unchanged: the formula, the packets, the instructions to the model, the checks, the fallback, the bar, the seed. The version name is `local30b-v2`.

## The run of 26 December (`eval/local30b/run-20261226`)
Reviewed CLEAR at `51c919c`; Arjun's go of 00:51 is on file. Drawn once, from the prices of 25 December 14:01 UTC (snapshot `20261225T140155Z`).

| | |
|---|---|
| Questions | 80: politics 49, economics 23, geopolitics 8, in 77 separate groups |
| Packets with evidence | 78 (the gate asked for 32): 48 with market prices only, 30 with a headline, 2 empty |
| Marks to pass | 72 of 80 through all checks |
| More than 60 days left (longer than the formula was fitted for) | 46 of 80 |
| Formula has an earlier result to go by | 2 of 80 |
| Linked by the twin list to an event that is kept out | 21 of 80 (a description; those linked closely enough to be the same question were left out before the draw) |
| Trial on three thrown-away questions | 3 of 3 readable, 3 passed all checks, no second try, 91 to 110 seconds each |

The 17 questions without a market name were read by title against all open markets of that snapshot: no new series asks the same thing. The run has 156 calls (78 packets, twice).
Score it in this very folder on this PC: a fresh checkout changes the line ends of the answer files, and the scorer would then refuse. `HIDDEN/` is not in git; the manifest holds the hash of the prices.
