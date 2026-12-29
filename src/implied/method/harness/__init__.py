"""The forecast harness (Prompt 73): ONE pipeline for every model. Code does the work, the model does the judgement.

    A. question      ``pack.question_for``      a Kalshi ticker (wording, rules, deadline from the market) or free text
    B. market inputs ``market.market_inputs``   related live markets -> implied numbers, bounds, default log-LRs
    C. base rate     ``pack.base_rate_for``     the base-rate table (``signals.base_rate.query``), filled by code
    D. news          ``pack.news_for``          GKG news-search hits (comparison) or the model's own WebSearch (live)
    E. judgement     ``judge``                  the ONLY model step: which items to use, a log_lr and a reason each
    F. code          ``assemble.finish``        q (``arithmetic``), market-bound checks, L1, record, report

The target market's own price (and its twins') is excluded from every step by default (``snapshot.LiveView`` raises
``LeakError`` on a read); ``--use-target-price`` lets it in for real use. The report shows it at the END as a comparison.

Entry points: ``python -m implied.method forecast|demo-page|demo-index|harness-bench`` (``harness.cli``) and the
``/forecast`` skill (``.claude/skills/forecast/SKILL.md``).
"""

# v0.2: q outside a hard market bound fails without a stated reason (D-92.5). v0.3 (review of PR #45): twins from the whole
# snapshot, bounds from bids and asks with a floor, a model-sized market push is not "code-computed", and a session sees the
# market's price only after a valid record.
HARNESS_VERSION = "harness-v0.3"

# v0.4 (23 Dec 2026, Prompt 90): the forecast that explains itself. The question is broken into parts before any price is seen (``plan``),
# markets are found per part and name (``find``) and chosen without prices, a market that asks the question itself is hidden, each part
# has its own starting point (``reason``) and the model's sentences are checked (``sentences``). It is what /forecast runs. v0.3 stays
# as it was: benchmarks and track records run it (``run_forecast(harness="v0.3")``, its default), and ``--harness v0.3`` does so by hand.
# v0.4.1 (the same day, after its first real runs): past questions that ran for a very different time are called a rough guide, and a count of past
# cases from a page replaces them in a step of its own (``counts``); the market nearest to a part is its starting point; a price may only push towards
# what it suggests; "already in the price" goes by trading, not by Kalshi's ``updated_time``; the model may not say when a price moved.
# v0.4.2 (after reading the first five real reports): beside a start that is a market price, another price only gets its share of the say; the pages behind a count;
# headlines about something else are dropped; an event that would change the forecast has one direction.
# v0.4.3 (the same reading): strong evidence that code has to leave out goes back once; signs of one plan are not independent; a broad rate says why the start differs from it.
# v0.4.4 (with Claude): past cases are counted twice and pooled, the judge is asked three times, and the page shows the middle run and all three answers. One question run
# twice had given 9% and 48%.
# v0.4.5 (after the independent review A6): web searches are scanned for betting odds on the question, and such a try is asked again once; only a market that the price-blind
#   check or the user names counts as "the market's price"; opposite questions are hidden too; the hidden price is not in pack.json before the finish.
# v0.4.6 (after a third review): a market is hidden too when the question holds a negation that code cannot take out safely ("without", "no country", "remain" against "leave");
#   its price is shown only if the question and the market clearly ask in the same direction; more ways to write betting odds are seen, dates and scores are not.
# v0.4.7 (24 Dec 2026, after ten questions with the local model): it had copied the numbers and even the market ids of our answer templates, so no template holds any now;
#   an item whose sentence goes against its number goes back once and then does not count; the main reason is checked against the finished number (``agree``); every chosen
#   market needs a stated link to the question, and one that only the model calls "the same question" is shown as a comparison only if its wording is near.
# v0.4.8 (24 Dec 2026, after the study of why v0.4 does not forecast better, docs/method/A5_WHY.md): a count whose outcomes come from the model's memory gets half of the say;
#   a price ladder without a number of its own shows its other steps; and, only on request (``--starts three``), the three judge runs begin in three places.
# v0.4.9 (24 Dec 2026): two counts that name the same cases by different years (began, ended) are joined without counting anybody twice
# v0.4.10 (24 Dec 2026): a market that makes a step less likely is never its starting point; "exactly this" only of the question's own market
# v0.4.11 (25 Dec 2026): the code of a dash in a web address (%E2%80%93) is not read as "80%" any more: such a search had been thrown away as "saw betting odds"
# v0.4.12 (25 Dec 2026): a market's number is also seen one sentence after the market's name ("A Kalshi-based market asked ... It showed about 47%"), which v0.4.5 to v0.4.11 missed
# v0.4.13 (27 Dec 2026): the subject's own record ("in 5 of the last 11 periods of about 4 months") is a second kind of count, never with more than half of the say; the page
#   names every count that was refused, and why; and the one count of two searches is only halved if the other search really found nothing (docs/method/OWN_RECORD.md).
# v0.4.14 (27 Dec 2026): repairs after the code check of 27 December (``docs/reviews/CODE_CHECK_dec27.md``): the odds scan, silent partial failures, dates as cases. No rule or weight changed.
HARNESS_VERSION_PARTS = "harness-v0.4.14"
