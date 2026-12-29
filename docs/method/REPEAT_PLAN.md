# The second comparison: does the first result hold on new questions?

**Rules fixed Fri 25 December 2026, 02:54, by the architecture chat, before the first comparison (`compare-20261224`) was finished or scored.** At that time 24 of its 42 questions were still open and nobody had seen a number. It runs whatever the first result says, and is reported whatever it says. A session may fill in the open facts below (questions, hashes, prices); it may not change a rule.

## Same as the first
`priced-in-compare\docs\method\COMPARE_PLAN.md` holds, word for word, for everything not named here: both arms (`S+M` = v0.3, `V4+M` = harness-v0.4.10), Sonnet with web search, the hidden price, the leak rule, the stricter rule beside it, KL first and Brier second, whole groups drawn 10,000 times, the table of what we say, and "fewer than 20 pairs says nothing". No improvement of either version goes in, also not A14.

## Different
| | |
|---|---|
| Name and seed | `compare-repeat-20261226` for the draw and the bootstrap |
| Prices | one new snapshot, taken Saturday 26 December before the draw |
| Questions | politics, geopolitics and economics in equal parts; one per series; every rule for leaving out from the first plan, and also all 42 questions of the first comparison, their series, and everything the live experiment has committed since |
| How many | **84 if the week is at 35% or less at the freeze and enough questions exist; otherwise 42.** Fewer than 42 available: take the largest equal split of at least 30. Fewer than 30, or the week above 55% at the freeze: do not run, and tell Arjun. Decided before the first question, never after a look at a score |
| Calls | at most 10 for each question, counted by the program |
| Weekly stop | **75%**, so that Monday's live run has room. Five-hour stop 90%, as before |
| Last question | asked before **Sunday 27 December, 10:00** |

**Code:** a new branch and folder from the frozen commit of `big-compare`; never a commit in `big-compare` itself. Only the runner may change: name, seed, folder, limits, the loop's last day, and the repair below. Forecaster and scorer stay byte for byte the same, and the reviewer proves that.
**Repair in the runner:** it reads the account's usage only from its own answers. After a reset it therefore kept the old 95% and could never go on. Allow one new question when the last reading is older than 30 minutes, so that it gets a fresh one. Test this.

## The reports
1. **The repeat alone.** This is the result.
2. **Both together**, all usable pairs of both runs, each group kept whole, a series or theme in both runs being one group. Named as a second reading, always with the two separate results beside it.

| First and second | We say |
|---|---|
| both intervals on the same side of 0 | the result held up on new questions |
| one clear, one unclear | not confirmed; show both and the joint interval |
| clear in opposite directions | they contradict each other; no claim |
| both unclear | no clear difference; give the joint interval |

**No third run to settle it.** What it can show, from the spread in A5 (0.13 KL a pair): half of the interval is about 0.04 with 42 usable pairs, 0.03 with 84, and 0.023 with all 126 together. Lost pairs make it wider.
Still SMOKE: the yardstick is a hidden market price of a thin market, not the outcome.
