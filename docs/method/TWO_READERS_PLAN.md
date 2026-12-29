# Two readers, two sets of evidence: the plan

Prompt 105, 26 December 2026. Fixed in one commit **before the first model call**. Exploratory: the questions were used before, so this can never confirm anything. The reasoning is in `WHY_THE_GAP.md`, section 4.

**The question.** When a frontier model does better than a small one, is it because it *found* better evidence or because it *read* it better?

## The four cells
| | Evidence P (built by code) | Evidence S (found by Sonnet) |
|---|---|---|
| **Sonnet** reads | one answer a question | one answer a question |
| **qwen3:8b** reads | one answer a question | one answer a question |

- **Questions:** the 41 finished ones of `compare-20261224` (one of the 42 was never finished). Snapshot: 23 December 2026, 17:30 UTC.
- **Evidence P:** at most 5 prices of related markets and 10 headlines of the 60 days before, by the reviewed code of the 30B test (`implied.local30b`). Never the question's own market, its event or a twin.
- **Evidence S:** the facts in the stored answers of Sonnet's judges in that comparison: the sentence, its date and its site, at most 15, one a source. Not its weights, directions, reasons or numbers. A fact dated on the snapshot's day or later is left out, because the runs happened afterwards. Where a judge met betting odds it was asked again; we take its second answer. Some judges still met odds then. Their facts stay in, each checked by itself, because dropping these judges would have emptied three packets; a judge that had seen odds may have picked its facts accordingly.
- **What the dates rest on.** Sonnet reported each date, for a page it opened on 24 or 25 December. All facts that name a day from 22 December on were read by hand before the freeze: each is about 22 December or earlier, a scheduled date, or an older year. A page changed later without saying so cannot be seen.
- **Left out of both:** odds, bookmakers, prediction markets, a published chance, and any number at the hidden price beside the question's words. Counted in `manifest.json`.
- **Both packets also hold** the question, its rules, its dates and the same **starting number**: formula B2 of the 30B test. Where that formula cannot be worked out, it is the topic's rate. So the formula is a function of what every reader sees.
- **Readers:** no tools, the same user message word for word (`INSTRUCTIONS` in `src/implied/two_readers.py`), one answer. `qwen3:8b` as it is in ollama, temperature 0, fixed seed, thinking on. `sonnet` through `claude -p`, as the project's harness runs it: Claude Code adds words of its own, perhaps the real date, and allows up to 4 turns to get the form right. The small model has none of that. Turns are stored.
- **Unusable answer:** no probability from 1 to 99 in the fixed form. Then the starting number counts, and the case is counted openly. It is not asked again. Only a technical fault (no answer came back) gets a second try. After two faults the run stops and stores nothing; if the same question fails that way again in a later start, it counts as unusable. The Sonnet run also stops by itself when the week reaches 34%, and goes on later.

## The score, once, when all four cells are complete
Distance to the hidden price of 23 December: KL(price ‖ forecast), both numbers cut to 1% to 99%, and Brier. Lower is nearer. 95% intervals: whole groups of related questions drawn 10,000 times, seed 20261226. Eight comparisons and no others:
1. and 2. Reader gap on P, and on S: 8B minus Sonnet.
3. and 4. Evidence gap for each reader: P minus S.
5. to 8. Each cell minus the formula.

**How we will read it.** Interval above 0: the first is further from the price. Below 0: nearer. Otherwise **"no clear difference"**, which is not "equal". KL leads; if Brier disagrees, we report both. With eight comparisons, one may look good by luck.
- Reader gap above 0 on both packets: on these questions reading matters, whoever found the evidence.
- Evidence gap above 0 for both readers and no clear reader gap: Sonnet's evidence helps, and no reading gap was shown.
- Anything else: we describe it and claim nothing.

## What about 40 questions cannot show
- In the finished comparison the difference between two forecasts of one question spread by about 0.13 KL (standard deviation). So the half width will be near 0.04, or more because of the groups: only gaps of 0.06 or more will probably show.
- **Nearness to a price is not accuracy.** The markets are thin, and nobody knows the outcomes yet.
- S was chosen and worded by Sonnet. So S already holds some of Sonnet's reading, and Sonnet may read its own words more easily. A gap on S can therefore be partly about style.
- P and S are not nested. The evidence gap of one reader mixes "what is in there" with "how well this reader copes with it".
- Each model also knows things from training, and Sonnet probably more about these very cases. That counts here as reading, although it is really extra evidence.
- The starting number pulls both readers towards the same place, so gaps probably come out smaller than without it. It also uses related prices, so a little of P is in S too. For deadlines more than 60 days away the formula is stretched beyond what it was fitted on.
- One small model and one large one. Nothing about "small models" in general.

## Commands (PowerShell; `PYTHONPATH` = this folder's `src`)
`python -m implied.two_readers ask --reader sonnet` (at most 95 calls), `ask --reader qwen3:8b` (through the GPU queue only), `score` (once). The answers and the hidden prices are in `E:\priced-in-pc\_two_readers`; **nobody opens them before the score.**
