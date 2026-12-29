# DRAFT: is the new forecaster better than the old one, on enough questions?

**Replaced by `COMPARE_PLAN.md` (24 December 2026, frozen before any run). Kept as the record of how it came about.**

Written by Prompt 94 on 24 December 2026, before any run. **Not frozen.** Arjun allowed up to 420 Sonnet runs for this (`ARJUN_DECISIONS_dec24.md`, section 2). None may start before Thursday's live run has ended.
Whoever runs it: finish the open points, commit, get a fresh reviewer's CLEAR, then run once.

## What A5 taught us (stored files, no new run)
| | A5 |
|---|---|
| Questions run in both arms | 15 |
| Pairs in the main result | 6: in 8 questions the new run carried a flag, in one more it ended with an error. A run that only failed its own checks still counted |
| Why flagged | **5 of the 8 only by `near_target`**: some number on a page was close to the hidden price (a poll, a percentage). 3 by `odds_pattern`: real odds in view |
| Spread of one pair (11 pairs without real odds) | KL about 0.13, Brier about 0.05 (worked back from the 95% intervals) |
| New minus old on those 11 | KL +0.042 [-0.029, +0.121], Brier +0.026 [-0.000, +0.061]: leaning worse |

## The leaks
1. A run is left out for `odds_pattern` only. `near_target` is reported and does not exclude: on a page with many percentages one is always near. Score with `--leave-out odds`. This is fixed here, before any score, because it is a fault of the
   filter and not of a result. The review of A5 said the same (S6).
   It also keeps a page that states the hidden price without any word for odds, so both rules are reported, and if they disagree the text says so (fourth review, B2).
2. Since harness-v0.4.5 every search is scanned while it runs, and a try that saw odds is thrown away and asked once more. A5 ran before that. The old arm (v0.3) has no such scan, so expect more loss there: scan
   both arms afterwards with the same scanner, and leave a question out of both.
3. Not chosen: questions that betting sites cover for sure (national elections, sports, central-bank rates). Say in the draw which series were left out for it.

## How many questions
A new-version forecast costs 7 calls (plan, choose, two counts, three judges) plus about 1.5 for repairs, and the old one costs 1. So 420 calls pay for about **42 questions**.
| Usable pairs | 95% interval, half width (KL) | (Brier) |
|---:|---:|---:|
| 42 | 0.039 | 0.016 |
| 34 (one in five lost) | 0.043 | 0.017 |
| 25 (as many lost as in A5) | 0.050 | 0.020 |

So it can show a difference the size of the one A5 hinted at (KL 0.04) only with luck, and one of 0.06 fairly surely. That is worth doing: it can rule out that the new version is clearly worse. It cannot prove a small gain.
**Runs that failed their own checks** have a number and stay in the score, as in A5 (same rule for both versions), but a user would see a warning. Why they failed in A5:
- *Old, 3 of 4:* a page dated on the snapshot's own day. The check reads "22 December" as the end of that day, so it is "after" a snapshot taken that afternoon. Harmless.
  *The 4th* (Huang) was a false alarm: the hidden market's code name is also the beginning of its sister market's. Repaired in harness-v0.4.8, for both versions.
- *New, 2 of 3:* the final check did not know a start halfway between two counts. Repaired since (harness-v0.4.5). *The 3rd* (Huang) was the same false alarm.

So the one error is repaired. If one question in five is still lost to real odds, 42 questions give about 34 pairs.

## The arms
- **Old:** `S+M`, harness-v0.3, one run.
- **New:** harness-v0.4.8 or later as `/forecast` ships it, middle of three judges.
- **Three starting points (`--starts three`), if the calls allow:** where a plain count was found the first judge starts there in both modes, so two more judge runs a question give both middles. That is 10.5 calls a question, or about 36 questions
  for 420 calls. It only says something where a count was found. The arm is `V4S+M` in `bench.py`; it runs after `V4+M` and takes over its finished steps, but only if both arms use exactly the same version (B1).

## The score, to be frozen
Distance to the hidden price, KL first, Brier second, lower is better; whole series drawn 10,000 times.
1. **New minus old (main).** "Worse" if the whole KL interval is above 0, "better" if it is below, else "no clear difference, and a gap larger than X is ruled out", with X the far end of the interval.
2. Three starting points minus one, described and not claimed unless its whole interval is on one side.
3. Valid runs in each arm. An invalid run is not repeated and not replaced.
No question is added after a look at any score. Label: SMOKE. The yardstick is a price, not the outcome.

## The questions
Fresh snapshot. Left out by code: the live experiment, the D-54 list, the track record, the demos, and all earlier banks, including `a5-20261223b` and `l-20261224`. One question a series, and none twice about one event.
