# The dataset for outcome training: what is in it and how far to trust it

23 December 2026. Written for someone who does not write code. The exact rules are in `DATASET_SPEC.md` and `TRAINING_PLAN.md`.

Status: the dataset is **built and checked**. No model result comes from this report.

## Where it is

| Folder | What it is |
|---|---|
| `E:\priced-in-pc\model_data\outcome-v1` | The dataset **without** headlines. The main training runs use this one. |
| `E:\priced-in-pc\model_data\outcome-v1-news\with_headlines` | The same rows, same answers, **with** headlines added. A later comparison uses this one. |

The answers to the test questions are in a locked sub-folder (`test_LOCKED`). Nobody has looked at them. No number in this report comes
from them.

## What one row is

One row is **one yes/no question, asked on one past date**, with only the information that existed before that date. The model reads the
text and gives a probability. We know the real answer, so we can score it. One question can appear on up to three dates (and a question
family, such as a ladder of inflation levels, through up to two of its levels), so there are more rows than separate events.

Here is one full training row, exactly as the model sees it, with its answer underneath.

```
DATE: 2026-06-16
QUESTION: ADP employment change in Jun 2026? — Above 0
RULES: If the ADP Employment Change in Jun 2026 is above 0, then the market resolves to Yes.
DEADLINE: 2026-06-30 (14 days left)

IN PLAIN WORDS
- This resolves YES if the result is above 0.
- The latest earlier result was 122,000 (known since 2026-06-03), which is 122,000 above that line. It would have resolved YES.
- Of the last 6 results, 6 would have resolved YES.

STARTING RATE
- Questions in this series that were settled before this date: 55% YES (45 questions in 11 events).
- Similar questions (economics, 8 to 30 days left): 47% YES (314 questions in 75 events).

RELATED MARKETS (prices of other questions on this date)
- 75%: ADP employment change in Aug 2026? — Above 0
- 12%: Will ICE announce a change to its official name before Jan 1, 2027? — Before Jan 1, 2027
- Average of 2 related prices: 43%.

HEADLINES (first seen before this date)
- 2026-06-09: ADP National Employment Report Preliminary Estimate for May 23, 2026
- 2026-06-03: US ADP Employment Tops Forecasts With 122k Growth as Hiring Broadens Across Industries
- 2026-06-03: ADP National Employment report May 2026: Private sector adds 122,000 jobs
```

Answer: **YES**. The market's own price that day was 98%. The model never sees that price; it is kept apart as a yardstick.

The example also shows two typical faults: the "related" market about ICE has nothing to do with the question, and two headlines say the
same thing.

Twenty more rows are in [`sample_rows.md`](sample_rows.md) (training rows only, picked by a fixed scramble, not by quality).

## The honest size

Count **events** and **clusters**, not rows. Rows of the same event share one answer. A cluster is a group of events that one real-world
fact decides (for example all races of one election day), so it is the closest thing we have to "independent questions".

| | Training | Tuning | Test |
|---|---:|---:|---:|
| Dates of the questions' deadlines | Sep 2025 to Jun 2026 | Jul to Aug 2026 | Sep to Nov 2026 |
| Events | 875 | 213 | 460 |
| Clusters | 588 | 154 | 309 |
| Rows | 2,716 | 350 | 823 |

By topic, as events (clusters), then rows:

| Topic | Training | Tuning | Test | Rows: training / tuning / test |
|---|---:|---:|---:|---|
| Politics | 263 (230) | 79 (72) | 161 (145) | 712 / 137 / 294 |
| Elections | 174 (68) | 33 (22) | 92 (41) | 679 / 67 / 205 |
| Economics | 96 (43) | 33 (16) | 51 (29) | 401 / 53 / 97 |
| Markets and commodities | 122 (58) | 30 (13) | 69 (24) | 280 / 34 / 72 |
| Companies | 76 (72) | 21 (21) | 46 (44) | 243 / 37 / 91 |
| World affairs | 90 (85) | **0** | **0** | 243 / 0 / 0 |
| Science and technology | 19 (14) | 8 (6) | 18 (17) | 57 / 12 / 36 |
| Weather | 15 (6) | 9 (4) | 23 (9) | 46 / 10 / 28 |
| Other | 20 (20) | 0 | 0 | 55 / 0 / 0 |

- 798 training events come from Kalshi and 77 from Polymarket. Tuning and test are Kalshi only.
- In training, 28% of rows were answered YES. In tuning, 24%.
- A market price for comparison is stored for 2,182 of 2,716 training rows and 259 of 350 tuning rows.
- We had hoped for about 1,300 training, 185 tuning and 643 test events. We got fewer.
- What this size can show: on the test, an improvement of about **0.017** in Brier score over the untrained model (and 0.012 over a
  simple formula) would be found 4 times in 5. Published gains are 0.016 to 0.025, so **a real gain could well be missed**.

## What was dropped, and why

The counts are events. One event is dropped for the first reason that applies.

| Reason | Events dropped |
|---|---:|
| Deadline or opening date does not fit any of the three periods | 14,529 |
| Linked to an event we are not allowed to train on (same wording, person or situation) | 6,089 |
| On the list of events reserved for another study (D-54) | 3,851 |
| A repeating series: only one event a month is kept | 2,392 |
| Not settled yes or no by the period's limit (**1,053 of them in the test, 961 of those elections**) | 1,086 |
| Vague date such as "this week" with no date given | 945 |
| No stated deadline | 467 |
| Market was already closed on the date drawn for it | 250 |
| Used in an earlier round of tuning | 203 |
| Limits on how much one cluster or topic may fill (cluster 132, companies 106, elections 59, markets 31, weather 3) | 331 |
| Candidates of an earlier pilot | 72 |
| Wording already speaks of a settlement | 54 |
| Sports | 39 |
| Other series: more than four a month | 38 |
| Its cluster also appears in a later period | 29 |

## The checks

| Check | What it asks | Result |
|---|---|---|
| L1 to L6 | We plant a fact from the future in a made-up database. Does the row stay the same? | Pass. L1, L2 and L4 to L6 were also run with the time filter off, where the row changes, so the test can fail |
| L3 (headlines) | A headline stating the answer is planted on the question date | Pass. With the time filter switched off the test **fails**: the search's own second guard stops the run. A third guard rejects a late headline at the end |
| R1 | 200 real rows rebuilt from data with everything after the date deleted | Pass: 0 of 200 differ (without headlines) |
| R2 | No forbidden event, or twin of one, anywhere | Pass (after a failed trial, below) |
| R3 | No event or cluster in two periods; every answer known before the next period starts | Pass |
| R4 | Do the words "resolved" or "settled", or the answer's own value, show up in the text? | Read on the final build: all 51 word hits are Kalshi's standard rule sentences. The 213 value hits are candidate names or levels that belong to the question; the 2 that are not in the question are candidates named in headlines from before the vote |
| R5 | The question's own price is not in the text | Pass |
| R6 | Can the row's position, ID, length and days left alone guess the answer? (0.5 is a coin flip; allowed 0.40 to 0.60) | Pass: 0.562 without headlines, 0.557 with (after a failed trial, below) |
| R7 | Building twice gives identical files | Pass |

With headlines, R2, R3, R5 and R6 were run again and pass, and 150 headline searches repeated from scratch gave identical results. R1 was
not run on headlines.

**A trial build failed two checks, and you should know that.**

- **R2 failed:** 5 questions and 2 related markets were near-copies of forbidden events (a faster shortcut had missed them). Changed: the
  rule for "near-copy" was made stricter (similarity 0.55 instead of 0.60, which can only remove more) and two bugs in the builder were
  repaired.
- **R6 failed** with 0.612 against a limit of 0.60. **The limit was not changed, and nothing was changed to get under it.** The later
  build passes because the other repairs changed which rows exist.
- **R6 is a noisy check.** With 350 tuning rows, a plain random number scored 0.58 on its own. A pass or a fail near the limit says
  little.
- After reading trial rows, one more fix was made to deadlines (using the day given in the rules when the title names only a month). The
  builder had seen training and tuning answers by then; none was used to choose the change.

## Headlines: thin and often off the point

The news archive starts in January 2026. Each row may show up to five headlines from the 30 days before its date.

Rows with at least one headline, by the month the question was asked:

| Month | Training | Tuning | Test |
|---|---:|---:|---:|
| Sep to Dec 2025 | 0 of 1,114 (no archive) | | |
| Jan 2026 | 39 of 147 | | |
| Feb | 70 of 195 | | |
| Mar | 66 of 242 | | |
| Apr | 82 of 327 | | |
| May | 116 of 362 | | |
| Jun | 117 of 329 | | |
| Jul | | 54 of 204 | |
| Aug | | 42 of 146 | |
| Sep | | | 106 of 366 |
| Oct | | | 89 of 345 |
| Nov | | | 27 of 112 |
| **All** | **490 of 2,716 (18%); 31% since 6 Jan** | **96 of 350 (27%)** | **222 of 823 (27%)** |

Events with a headline on at least one date: 209 of 875 training, 64 of 213 tuning, 130 of 460 test.

"Has a headline" is the computer's rule, not a judgement of usefulness. I read 30 training and tuning rows that have headlines (without
looking at the answers):

- **16 useful:** at least one headline a careful forecaster would use.
- **5 marginal:** on the subject, little help.
- **9 irrelevant.** Examples: earthquakes of size 3 for a question about a size 7.3 earthquake; bills signed in Missouri, Ukraine and India
  for "how many bills become law in May"; articles about Truth Social for "will Trump post between 4 and 5 in the morning".

So **only about half of the rows with headlines get real help, which is roughly one row in seven of all rows** (an estimate from 30 rows,
read by one reader).

- **Dates:** of 2,724 headlines, none is dated on or after the question date, and none is more than 30 days old.
- **Giving the answer away:** none that I saw states the answer. I also read 27 rows whose headline reports a finished action ("passes",
  "announces"). Some are strong evidence (a state senate passing the tax the question asks about), but that was public on the date, so it
  is fair.
- **Duplicates:** 95 of the 808 rows with headlines (12%) show nearly the same headline twice or more. They were not removed.
- **A trap for training:** every training row before 6 January says "No headline archive exists for this date". A model can learn to read
  that sentence as "this is an older question". Do not expect much from headlines.

## Known weaknesses

1. **Unsettled test questions are left out.** 1,053 test events, mostly elections, had no official yes or no by 30 November. A question
   that ends early usually ends with YES ("it happened"), so keeping only settled questions may favour early YES, most of all near the end
   of November. The dates of the questions were drawn before looking at when markets closed, which limits this but does not remove it.
2. **No world-affairs topic in tuning or test.** World affairs appears as a topic in training only. 10 tuning and 31 test events are
   flagged as being about world affairs, under other topics. Nothing here tells us how good the model is at world affairs.
3. **US-heavy.** Almost all questions come from Kalshi, a US exchange: US politics, US races, US economic numbers. Tuning and test are
   entirely Kalshi.
4. **Some training questions were asked after the event had happened.** For 9 events that I found (mostly the elections of 4 November
   2025) the deadline was taken as 31 December, so 18 rows are dated after the vote. Nothing from the future is shown, but these rows are
   much easier than they look. I did not search for this systematically, so there may be more. All those found are training rows.
5. **Some question texts are wrong or unclear at the source.** One event is titled "Will the US agree to a new Iranian nuclear deal?" while
   its rules are about Burkina Faso joining a West African group (3 training rows). A few others show only a level, such as "Above 5.5%",
   as the question; the rules underneath say what it is about. I found these by reading and by a simple word comparison, not exhaustively.
6. **Topic labels are rough.** A New York mayoral question is filed as world affairs; a question about drone sightings as markets.
7. **Related markets are often weak.** They are picked by shared words only.
8. **Repeating series move together.** This month's and next month's number are treated as separate clusters. Real uncertainty is somewhat
   larger than the cluster count suggests.
9. **Titles and rules are stored as last read.** A later rewording by the exchange would not be noticed.
10. **Training is uneven over time:** December 2025 alone has 192 of the 875 training events.

The rows were **not** changed for points 4 to 7: training on this dataset had already started. A later version could fix them.

## For whoever runs training

- Without headlines: `--data E:\priced-in-pc\model_data\outcome-v1` (version `07ecc5af`).
- Headline comparison: `--data E:\priced-in-pc\model_data\outcome-v1-news\with_headlines --main E:\priced-in-pc\model_data\outcome-v1`
  (headline version `d2245b8b`). The training code's loader opens this folder; tried on 23 December.
- Counts, hashes and settings: `eval/outcome_v1/`.
