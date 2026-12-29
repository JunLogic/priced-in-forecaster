# Update sizes: how far prices move on scheduled releases (method v1, design signal 2)

`python -m implied.method update-sizes --series KXFED [--release cpi|jobs|fomc] [--as-of T]` says how far Kalshi prices moved, in
log-odds, on past days of a US CPI report, a US jobs report or a Fed decision. It is a **scale for `log_lr`**, not a direction and
not a forecast. Status: implemented and tested. Not used in any scored forecast yet; no claim that it improves one.

## Numbers (18 Dec 2026; data 1 Jul 2025 to 30 Nov 2026)

Mean absolute change in log-odds over one day, 95% interval over releases (seeded bootstrap):

| markets | CPI day | jobs day | Fed day | other weekdays |
|---|---|---|---|---|
| Fed funds rate (KXFED) | 0.153 [0.073, 0.272], 15 releases | 0.166 [0.114, 0.223], 14 | 0.245 [0.169, 0.360], 10 | 0.082 |
| all economics and financials series | 0.081 [0.070, 0.095], 16 | 0.083 [0.070, 0.100], 16 | 0.099 [0.088, 0.111], 11 | 0.077 |

Read it like this: Fed funds markets move two to three times as much as usual on jobs and Fed days. On CPI days the interval reaches
the size of an ordinary day, and one release (1.11) lifts the mean: the median release is 0.111. Over all series only Fed days stand out.
A release is worth about 0.15 to 0.25 in log-odds for a Fed market on average, far less than the skill's "strong" 1.1.
(Corrected on 18 Dec: the first version gave each release the same weight but each ordinary event-day too, which made the gap too large:
0.23, 0.19 and 0.31 against 0.08. Found by the review of PR #51.)

## Definitions

- **Before / after**: the daily price at 00:00 New York time on the release day, and the one 24 hours later. `kalshi.db` has daily candles
  only, so the plan's "first price at least 1 h after the release" is not possible: the move holds all news of that day.
- **Markets**: categories economics and financials; a two-sided quote at most 10 cents wide on both days; a price before the move in
  [0.03, 0.97]; still open after the second price. **The market that the release settles is therefore not counted.**
- **Averages**: markets of one event first; then every event-day counts once, on release days and on other days alike. The interval redraws
  whole releases. `median_release` is the median over releases of their own means. A series needs 3 usable release days, else
  the answer is for all series and says so (`matched`, `warnings`).
- **Left out from their ids alone**: the D-54 list and the Kalshi TUNE events. Nothing on or after 1 Dec 2026 (D-49). No outcome is read.
- **As-of rule**: a release counts only when its second price lies on a UTC day before the day of `--as-of`.
- **Release dates**: `signals/release_calendar.json`, 43 rows from the BLS and Federal Reserve calendar pages, one source per row. The October
  2025 reports do not exist on the BLS page. The Fed page gives no time of day; the study does not need one.

## Limits

- One-cent prices make small moves look lumpy near 0.03 and 0.97. `other_days` has the same problem, so compare the two.
- A large move says the release was a surprise, which nobody knows beforehand. The mean is not the size of the next one.
- 10 to 16 releases per type, from 17 months. The intervals are wide and the ladders of one event move together.

## Files

`signals/update_sizes.py` (service), `signals/build_update_sizes.py` (builder, about 10 s), `eval/method_v1/update_sizes/` (`table.json`,
`manifest.json` with the SHA-256s, the funnel and the leak check). In a run both arms get it as the tool `update_sizes` (runner-v0.15,
method-v0.7): the runner sets as_of and leaves out the question's own event.
