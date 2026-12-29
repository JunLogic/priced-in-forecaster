# Synthetic questions from resolved markets (WS-8c)

`python -m implied.method synthetic` builds extra training questions by fixed templates over pairs of settled Kalshi and Polymarket
markets. No language model writes a question, an answer or a check. Status: implemented and tested. **Nothing has been trained on them.**

| template | question | answer comes from |
|---|---|---|
| `between` | this rung of a ladder happens, a later one does not | the two settlements; price target = difference of the two prices |
| `either` | one of two outcomes of a "only one can win" set happens | the two settlements; price target = sum of the two prices |
| `both` | two events of one category both happen | the two settlements; no price target |

Counts, the share that ended YES, and every filter's count are in `eval/method_v1/synthetic/manifest.json`; 30 questions to read are in
`sample.jsonl` next to it. The full file (about 3 MB) is not in git: run the command, its SHA-256 must be the one in the manifest.

**Leak rules.** TRAIN dates only (as_of 1 Jul 2025 to 24 Aug 2026, settled before 1 Sep 2026). Out by id, before a settlement is read: the
D-54 list, the Kalshi TUNE events, all events of the pilot's candidate files. Which pair and which day: by hash, never by price or
outcome. as_of is at least a day before both markets ended and before any day the wording names. The closing time is not shown.

**Limits.**
- **Clusters are events.** One real fact can sit in several of them (the June 2026 Fed meeting is in 5). Never split train and
  validation by this field: first build `cluster_links` with the twin index (`bank.twins`) over both
  venues, then call `assign_clusters` (without links it still returns 5 clusters for that meeting). Until then the file has no safe split. 1,139 counts event clusters, not separate facts.
- **Exclusions are by event id.** Twins of held-out events from other series can be in the file (review of 18 Dec: copper on
  31 July, GPU prices on 31 July, two resignations, a Trump-Netanyahu meeting; one pilot explore link). **Nothing may be trained on this file until the twin
  rule has run against the D-54, TUNE and pilot events, or the architecture chat accepts this limit.**
- An exporter that reads this file must call `synthetic.verify`: `assert_trainable` alone does not check `resolved_at`.
- The questions are only as varied as the templates. They teach combining probabilities, not research.
- `both` pairs are mostly unrelated events, and most end NO. Their share and the category mix should be balanced before use.
- as_of lies before the ACTUAL end of both markets. For a market that can end early this says "not yet ended", as on any real day.
- A new pilot pull adds candidate events: rebuild before use, because an older market of a new candidate may be in the file.
- The exporter (`export`) does not read this file yet. Doing so is a decision for the training plan.
