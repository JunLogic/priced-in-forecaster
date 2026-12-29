# The time machine: how it is built, and how the questions are chosen

23 December 2026. Design note, written and committed **before** any candidate question was listed. Changes after that go in the section "Amendments", with the reason.
Code: `src/implied/method/replay/`. Tests: `tests/method/test_replay.py`. Page: `DEMO\time_machine.html`.

## What it is
We take 6 to 8 questions that were traded on Kalshi in 2026. For every Monday of the year on which a question was open, a small language model on this PC gives a
probability, with only what was known on that Monday. The page draws that line next to the market's own line and shows the ending last.

**It is a replay, not a track record.** Nobody made these forecasts in 2026. We built the forecaster in December 2026, when the answers were already known to the world. A real
track record needs forecasts written down before the answer; that is a different part of this project (the scoreboard).

The forecaster is `qwen3`, run by ollama on this PC. Its weights were published in April 2025, so it cannot remember anything that happened in 2026. No Claude or ChatGPT model
makes a forecast here.

## What the model sees on a date D (Monday, 00:00 UTC)
Everything is **strictly before** D. Every fact carries the time at which it became known, and the program stops if one is not before D.

1. The question, the first 900 characters of its rules (cut at the end of a sentence), the deadline read from the wording, and the fact that it is still open.
2. The condition in plain words, and earlier results of the same series that were settled before D.
3. A starting rate: how often comparable questions that were settled before D ended in YES.
4. Prices of at most 5 **other** questions that were open on D: the newest price before D. Never the question's own price, its event, its series, a twin (the same question in other
   words), or a question that hangs on the same fact. Stricter than the dataset: a question that shares a name (person, place, office) with ours is left out too.
5. At most 8 headlines first seen in the 30 days before D, numbered. One per site, near-copies removed, newest first.

It is told that it is D. It is not told that this is a replay, what it said a week earlier, or what the market says. It answers with the numbers of the headlines that it used,
a direction for each, one or two sentences, and a probability.

The market's own line and the outcomes are written to separate files (`market_line.json`, `outcomes.json`). The program that asks the model never opens them.

## The rule for choosing the questions (fixed before looking)
The code applies this rule in this order. **No step uses the outcome.** Prices are used (steps 5 and 6), because a question that nobody traded or that never moved shows nothing.

1. **Topic:** politics, elections, world affairs or economics, by the exchange's own label.
2. **Not reserved for another study.** Out: the D-54 list (that includes the confirmation cohort), the older TUNE events, every candidate of the live pilot (all pulls), the tuning and
   test events of `outcome-v1`, **and every twin of any of these** (same question, same person or race, same situation; the code of the outcome dataset). Out as well: every event with a
   market that had no final result by 30 November (Kalshi "sealed" in our database). Sports and wordings that speak of a settlement are out. These events are also never shown as a related
   price and never counted in a starting rate.
3. **Deadline** in the wording between 6 April and 30 November 2026.
4. **Length:** the replay dates are the Mondays from 12 January 2026, at least one day after the market opened, to the last Monday before the deadline on which it was still open. At
   least 12 dates, and on at least 90% of them a stored price less than 7 days old.
5. **Trading:** at least 20,000 contracts over those weeks.
6. **It moved:** at least once the price changed by 15 points or more from one Monday to the next. The last two weeks do not count, so a question cannot get in only because it was about to end.
7. **Understandable:** no questions about which words somebody says, how often somebody posts, or poll averages and approval ratings (a word list in the code).
8. **One market per event** by hash among those that pass steps 3 to 7, then **one event per series**, by hash.
9. **There was news:** on at least half of the dates the headline search finds 3 or more relevant headlines.
10. **Slots, filled in hash order:** 2 about China, Taiwan, Australia or trade; 2 other world affairs; 1 economics; 1 US politics; 1 election; 1 from everything that is left. No two that are linked (same
    person, race or situation). An empty slot goes to "everything that is left". Eight questions at most.
11. **Reading check:** a question may be struck out for one of three reasons only, from its wording alone: (a) title and rules do not describe the same thing, or a reader cannot understand it without
    the exchange's site; (b) it is not about public affairs; (c) it is about somebody's death or health. Each one struck out is listed below with its reason, and the next in hash order takes its place.

If fewer than 6 questions pass, the limits are relaxed one after another, in this order, until there are 6: movement 10 points; 5,000 contracts; headlines on a third of the dates; 10 dates.

"By hash" means the order of SHA-256 of `time-machine-v1|<purpose>|<id>`: nobody can steer it.

## Noise
A local model answers differently each time. Each date gets several answers with fixed seeds, and the line is their median. The page shows the spread of the answers as a band. On a few dates per question
we run the whole thing again with other seeds; the usual difference between two such medians is the **run-to-run spread**. A weekly move smaller than that is not a move.

## Which headline moved our line
For the 2 or 3 biggest weekly jumps of each question we ask again **without** the headline that the model named first, with the same seeds, and report how much of the jump disappears. As a control we also
ask again without a headline that it did **not** name. If the control changes as much, the named headline did not matter, and the page says so. What a model says about its own reasons is not evidence; this test is.

## The score
For questions with an official result: the average distance (in points) and the average squared error (Brier) between each line and the outcome, over all dates, one vote per question. The market will
probably win. With at most 8 questions this shows how the method works, not how good it is.

## What could still leak
- **Wording written later.** The titles and rules are stored as the exchange showed them in December 2026. A later rewording would not be noticed.
- **Which questions exist here.** Only questions that stayed open for 12 weeks can get in. A question where the event came early is missing, and one that ended before 30 November had to have an official result. Within
  a replay, the fact that the question is still being asked says "it has not happened yet". That was public on the date.
- **The choice needs movement.** Asking for a move of 15 points picks dramatic stories. Our error and the market's error on them say nothing about ordinary questions.
- **What the model knows.** Everything up to about early 2025, for example who usually wins what. Nothing from 2026. It can also be wrong in an old-fashioned way: it may think that somebody is still in office.
- **We know the endings.** The people and the AI that built this could know some answers. That is why the rule came first, the order is by hash, and the prompt was fixed before the full run.
- **The headline index** dates a story by when it was first seen. A page whose title was rewritten later still has the title stored at that first sighting.

## Amendments
**1. Empty slots go on down the same list of relaxations (23 December, 10:50, after the first run of the rule, before any outcome was read and before any forecast).** The first run gave 6 questions out of 25
candidates (`eval/time_machine/selection_first_run.json`): five about US politics and elections, one about China tariffs, none about economics or world affairs, because their candidates had too few
matching headlines or were reserved. By the rule we would stop at 6. Instead, those six stay, and the *named* slots that are still empty (one more on China, Taiwan, Australia or trade; two on world affairs;
one on economics) are tried again with the relaxed limits, in the order that was fixed above, until there are 8 or the list ends. The reader wants to see more than US politics; that is the only reason.

**2. Related prices: no shared names (23 December, 10:53, after reading the lists of related questions, before any forecast).** The dataset's rules let through questions such as "Will Tulsi Gabbard *announce* her
departure?" and "Will Paxton defeat Talarico?". Their prices carry the market's opinion on our own question. Every question that shares a capitalised name with ours is now left out. This also
removes some harmless ones. The rules text shown grew from 600 to 900 characters, because the cut fell in the middle of a condition.

**What happened when.** The 162 prompts were frozen and pushed (commit 7a375da) before the outcomes were looked at (10:52), and nothing in a prompt was changed after that. The choice
between `qwen3:30b-a3b` and `qwen3:8b`, and the number of answers per date, is made on **speed and readable answers only**, from 3 forecasts, never on which line looks better.

**Speed test (10:55, 3 forecasts each).** `qwen3:30b-a3b`: 28 seconds with loading, then 2 to 3 seconds an answer. `qwen3:8b`: 7 seconds, then about 0.6. Both gave valid, readable answers. The larger model fits in the
time (about 55 minutes for 5 answers a date, the repeat and the headline test), so it is used, with 5 answers a date. This was fixed before the full run.
