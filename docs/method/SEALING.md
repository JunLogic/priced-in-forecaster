# Sealing the pilot's confirm questions (WS-7b, seal-v1)

Status: implemented and tested on synthetic data (tests/method/test_seal.py). No pilot look has been taken.

## Why

The pilot splits its questions into two groups. **Explore** (about 70%) is for building and tuning the method; we may
look at its scores as often as we like. **Confirm** (about 30%) is the honest test: its scores are opened once, at the
end, under a name, and that opening is written down. If we kept peeking at confirm scores while tuning, the final number
would flatter the method. Sealing makes the computer enforce "look once".

## What is sealed

- The split is by **cluster** (a group of closely linked questions). A cluster is explore or confirm according to a
  fixed rule in `src/implied/method/split.py`: a hash of the cluster's name and a fixed seed. The rule, and the list of
  pilot candidate files it applies to (with their fingerprints, SHA-256), are fixed in the committed file
  `src/implied/method/config/seal.json` before any run.
- For confirm clusters, three kinds of content are sealed: the agent's **forecast records**, the **targets** (the
  numbers the forecasts are scored against) and the **resolutions** (how the questions turned out). The question text
  and what the agent sees while forecasting are not sealed: the agent must be able to forecast confirm questions.
- New confirm targets are written to a separate **sealed store** (`runs/method/sealed/`). Submit the explore and confirm
  banks as separate batches. The confirm batch, its tool and status files, aggregate records and forecast chain all stay
  in the sealed store. The run response reports completion counts. Batch status loads go through the same look guard.
- An initialized store can be pinned before its first look by committing the genesis head. This pin requires that the
  initialized store and witness still exist. Commit the current looks head again after the authorized look.

## How the computer recognises sealed content

Not by file name or folder. Every program that reads records, targets or resolutions for scoring or summaries (the
scorer, the L1 `check`, the leak scan, the ablation tool, the H1 calibrator, the bank check) looks at **what is inside**:
each line's question id, market, event and cluster. If any line belongs to a confirm cluster, the read stops with
"SEALED confirm-stream content". So renaming a file, copying it somewhere else, or mixing confirm lines into an explore
file does not get around it.

## How a look works

A look is one named opening of confirm content, for example the final pilot score:

    python -m implied.method --look pilot-final-score score --mode forecast --records ... --targets ...

(or `python -m implied.method look run pilot-final-score -- score ...`). The look lasts for that one command. Each time
that command opens sealed content, one line is added to the **looks log** (`runs/method/sealed/looks.jsonl`) with: the
look's name, who ran it (user and computer), when (UTC), the full command, the code version (git commit and whether there
were uncommitted changes), the files opened with their fingerprints, a fingerprint of the sealed lines opened, and which
confirm clusters they were. The log is a hash chain: each line carries the fingerprint of the one before, so a changed or
removed line is detected.

## What is refused

- A sealed read without `--look <name>`.
- `--look` without a proper name (3 to 64 letters, digits, `.`, `_`, `-`).
- A look whose name was used before.
- A second look at the same confirm clusters under a new name (also with a copied or enlarged file). Only a committed,
  reviewed change of `max_looks_per_unit` in `config/seal.json` (default 1) allows more looks per cluster.
- A candidate file whose recorded split disagrees with the rule, a missing or changed pinned candidate file, or a changed
  split seed: all sealed reads stop.
- **A damaged looks log stops everything.** If the log is deleted, cut short, edited, or out of step with its witness file
  (`LOOKS_HEAD.json`, which remembers the last line), every read of records, targets or resolutions, explore included, and
  every look is refused until the owner deals with it.

## Recovery (owner only)

1. Run `python -m implied.method look verify`: it says what is wrong.
2. If you have a good copy of `looks.jsonl` (a backup), put it back in `runs/method/sealed/`. Run `look verify` again.
3. If there is no good copy, run
   `python -m implied.method look recover --owner --reason "<what happened>"`.
   This starts a new log file next to the old one (nothing is deleted). Its first line records the reason, who, when,
   the old file's fingerprint, and every look it could still read from the old file; those looks still count, so a
   cluster that was opened stays opened. Looks that were completely lost cannot be recovered: say so in the records.
4. To make a deleted store detectable too, commit the log's head after each look: copy `head` from
   `python -m implied.method look status` into `looks_head_pin` in `config/seal.json`. From then on a missing or rebuilt
   log is refused.

## Known limits

- A person or agent who opens the files with a plain text editor or their own script, or edits `seal.py`, is not stopped;
  the guard stops our own tools and accidental use. The looks log shows what our tools opened.
- If the whole sealed store is deleted and no head was pinned, the computer cannot tell; pin the head after each look.
- Confirm questions are recognised from the committed candidate files. A pull's candidate file is written at pull time;
  until it is committed and pinned, deleting it would unseal that pull.
- The runner's shared record chain (`chain/records.jsonl`) still holds the forecast value of confirm records; our scoring
  tools read the chain's resolutions through the guard, but the chain's own tooling does not.
