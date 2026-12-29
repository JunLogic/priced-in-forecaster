# Asia brief: run log

Rules, fixed on 23 December 2026 before the first forecast:

- Model `qwen3:30b-a3b` on the PC (ollama), harness-v0.4.6 (second run: v0.4.8), live mode, no web search. News comes from our own index of news headlines, up to 22 December 2026.
- Every question is asked with three independent judge runs; the middle answer is the forecast (`--votes 3`). The plan and the choice are made once.
- One price and news snapshot for all: `20261222T173006Z`.
- A finished question is not run again, whatever the number is. A rerun needs a named fault, written here.
- The facts in `facts.json` were found by hand and are only for the reader. The model did not see them: the harness has no input for news that a person supplies.

## Log
### First run, 23 December 2026 (harness-v0.4.6): set aside
All ten finished and all ten records were formally valid. They are kept in `DEMO\asia_brief\_v046_with_copied_numbers`.

### Why the ten are run again: named faults of our code (written on 24 December, before any new run)
1. **Copied numbers.** The answer template of the judge step held example values. In 9 of 10 questions the first item that counted had exactly these: push 0.3, suggested chance 0.5.
2. **Copied choice.** In 5 of 10 the choose step repeats the template's ids (`same_question: c1`, market `c2`, past question `ar1`, mostly with kind `...`), and in one more the market is `c2`. So the "evidence" was
   the second market on the list, whatever it was, and the market shown as "asks the same question" was the first (a visit by Donald Trump for the beef quota).
3. **Reasons against their own number** ("moving the forecast downward" beside a push up), which no check caught.
4. **A main reason against the answer** ("a new named exercise is likely" beside 31%), which no check caught.

harness-v0.4.7 (`5ab8589`) repairs these. It changes no weight, no threshold for a size and no starting point, and it was not tuned on these questions.

### What counts as success, fixed before the run
Checked by code or by reading, for all ten:
- **S1** No first item with push exactly 0.3 and suggested chance exactly 0.5 in more than 1 of 10, and the choose step does not pick by list position (first market "the same question", second used) in more than 1 of 10.
- **S2** No item that counts goes against its own sentence or its own "towards".
- **S3** No main reason says the opposite of its number.
- **S4** Every market that counts has a stated link, and a reader finds the link sensible in every case. A question without any market passes.
- **S5** At least 8 of 10 valid records.

These say whether the *faults* are gone. Whether a forecast is *good enough to show* is a second question, answered by a critical reading of each (weak, mixed or sound, in `review.json`). A number that looks odd is no reason
for another run. Same snapshot, same three judge runs, same model. Whatever comes out stays; a third run needs a new named fault of the code and the lead's yes.

### Version of the second run: harness-v0.4.8 (noted on 24 December, before the first job started)
A review of v0.4.7 (`docs/reviews/REVIEW_harness_v047.md`) found three untrue sentences that a page could show, no leak and no wrong number. v0.4.8 (`0d5a098`) repairs them and was merged here before any second-run forecast.
No question was asked with v0.4.7. All ten questions come from v0.4.8, and the version is in every record. The faults and the success criteria above are unchanged.
Later the same night, still before the first job started, the final v0.4.8 (`61b6511`, prompt judge-v11) was merged: the first one crashed on price ladders whose steps are dates, and eight smaller points were repaired. Both call
themselves harness-v0.4.8, so the commit is what counts: that one is not used either, see the next lines.

Last change before the run: `dab9e77` (still harness-v0.4.8). A third review found that `61b6511` had loosened the check that hides the market with the answer; it is strict again. **All ten questions of the second run come from
the code at `dab9e77`.** Nothing was asked with any earlier v0.4.7 or v0.4.8, and the code does not change again until all ten are done.

## Result of the second run (24 December 2026, 02:50 to 03:48; all ten with the code at `dab9e77`)
| rule | result |
|---|---|
| S1 nothing copied from the template | **met** for numbers and market ids (0 of 10). Not covered by the rule: for AUKUS and Solomon Islands the model still took the first six past questions of the list as "the same kind" |
| S2 no counted item against its own direction | **met** as far as code can see; such items were left out in two questions. By reading, one counted step (Takaichi, 59%) reads a market the wrong way round |
| S3 no main reason against its number | **met** (10 of 10; the two invalid runs show none) |
| S4 every counted market has a sensible link | **NOT met**: failed in Taiwan, South China Sea, Solomon Islands, Xi and Takaichi, beef and partly Blackwell |
| S5 at least 8 valid records | **met, just**: 8 of 10 (beef: one market moved the answer too far; rare earths: prices read the wrong way) |

The named faults are repaired. The forecasts are still not good enough to show: 7 weak, 1 mixed, 2 without a valid number (`review.json`). No third run was made.

Faults seen for the first time (for the owner of the harness; nothing was changed here):
1. A market with `if_yes: less likely` can become the starting point of a part. "Will Takaichi be OUT" (5%) became the chance that she stays. Code can refuse or turn that.
2. The nearest market becomes the starting point on the model's word alone, and the page then says "It asks exactly this": a trade truce for a military exercise, a deal with the European Union for a treaty with Solomon Islands.
   The word check that protects the comparison (`agree.wording_near`) is not used for starting points.
3. The stated link can describe another market than the one chosen ("AI hotline" for the market on China's economic output).
4. "Same kind" questions need no reason, so list position and shared words decide.

## Third run, with Claude Sonnet (written on 25 December 2026, before any call)
**Why.** Arjun said yes on 24 December (`ARJUN_DECISIONS_dec24.md`, section 2). The question this run can answer: *do the reasons hold up when a stronger model that can search the web does the judging, with the same code and the same ten questions?*
It cannot say whether the forecasts are more accurate: no outcome is known, and ten questions would be too few. The questions and their rules are unchanged.

**How.** Model `sonnet` through `claude -p`, harness-v0.4.10 as on branch `everything` (`daef862`), live mode with web search, three judge runs, the middle answer shown. One price snapshot for all: `20261224T173003Z`.
At most 100 calls for the ten. Darwin Port, word for word the old question, is asked again by the same code with at most 12 calls. `scripts/asia_brief/run_sonnet.py`. No opt-in part of the harness is on (`--starts three`, the link repair of `LINK_MARKET.md`).
Between the second run and this one the code changed (v0.4.9, v0.4.10: a market that makes a step less likely is never a starting point; the page says "asks exactly this" only of the question's own market). So a difference to the second run has two causes, the model and the code.

**No reruns.** A finished answer stays, whatever the number is, valid or not. Only a technical fault or a usage limit leads to another try.

**What counts, fixed now.** S2 to S5 from above, read for all ten by a fresh reader who has not seen this project. Each answer gets a grade (weak, mixed, sound). The brief is linked from `START.html` only if all of these hold:
1. at least 8 of 10 records are valid;
2. the reader finds no reason that contradicts its own number;
3. at most 2 of the valid ones are graded weak, and each of those carries its warning on the page.

Darwin Port: a valid new answer takes the place of the old one in `DEMO`, whatever the number is, and the old one moves to `_earlier_runs`.
Known limit, unchanged: in a chain, a later link can start from a market price that ignores the earlier link (A14).

### Darwin Port, result (25 December 2026)
Valid, 9 calls, 510 seconds. **10%** (three answers: 8, 10, 13%). The old one said 10% (8, 10, 14%). It took the old one's place in `DEMO`, as fixed above; the old one is `_earlier_runs/darwin-port-v044`.
The new run does have the report that the old one left out (the government would let the legal case play out first), but it stands only in the "why" of the weakest step (-0.075), while the prime minister's repeated promise counts +0.3.
We say so on the page, on `START.html` and on `what_if.html`. No number was changed by hand.

### The ten, result (25 December 2026)
**10 of 10 valid, 84 calls** (cap 100), model `claude-sonnet-5-6`, harness-v0.4.10, 11:30 to 12:27.
| Question | Answer | Three answers | Second run (small local model) | Grade |
|---|---:|---|---:|---|
| A new named military exercise around Taiwan by the end of June 2027 | 22% | 17%, 22%, 26% | 29% | sound |
| ASEAN and China conclude a South China Sea code of conduct in 2027 | 7% | 6%, 7%, 13% | 3% | sound |
| China sets its 2027 growth target below 5%, with no 5% in it | 42% | 23%, 42%, 64% | 32% | mixed |
| China's top military body is back to seven or more members by the end of 2027 | 14% | 14%, 14%, 20% | 48% | mixed |
| Australia's 2027 beef quota in China is used up by the end of May | 79% | 45%, 79%, 81% | not valid | mixed |
| The first AUKUS undersea drone project delivers something in 2027, as promised | 31% | 28%, 31%, 31% | 40% | sound |
| The Australia-Solomon Islands treaty is in force by the end of June 2027 | 38% | 38%, 38%, 39% | 16% | sound |
| Xi Jinping holds a formal meeting with Japan's prime minister by the end of 2027 | 22% | 16%, 22%, 23% | 6% | sound |
| China's paused rare earth export controls take effect by the end of 2027 | 10% | 9%, 10%, 11% | not valid | sound |
| Washington allows a Blackwell-class Nvidia chip to be sold to China by the end of 2027 | 3% | 2%, 3%, 8% | 17% | sound |

| Rule fixed before the run | Result |
|---|---|
| 1. at least 8 of 10 valid | **met**, 10 of 10 |
| 2. no reason that contradicts its own number | **met, but close.** The reader found no contradiction. For the growth target they noted that the main reason "tilts the other way": it presents a lower target as the likelier outcome, and 42% says the opposite, just. The page says so |
| 3. at most 2 graded weak | **met**, 0 weak (3 mixed, 7 sound) |
| S2 to S4 | no step against its own sentence; every market link sensible, two of them loose (rare earths) |

So the brief is linked from `START.html`. The answer to the question of this run: with a stronger model that searches the web, the reasons mostly hold up. That says nothing about accuracy.

**Faults found**, all on the pages: one fact counted under several names (military commission, beef, Taiwan, Blackwell); past cases counted twice (the state and the Party commission; with ten instead of 19 the start would be 92% and not 95%; the reader suspected it from memory, we checked it in the stored count and added it to their note); a start from the model's memory (Xi and Takaichi).
**Technical faults:**
- The check for betting odds read the code of a dash in a web address (`%E2%80%93`) as "80%" and threw away two good tries (military commission, beef). They were asked again; the flag in those two reports is a false alarm. Repaired afterwards in harness-v0.4.11.
- At 12:22:14 one call of the Blackwell question crashed, because Claude Code's own updater was reinstalling the same version at that second. The question was resumed; its finished steps were kept.
