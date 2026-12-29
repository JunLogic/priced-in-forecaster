# When each training run happens

Goes with `TRAINING_PLAN.md` (amendment 4 has the list of runs and looks). Written 23 December 2026 by the training builder, B4.
**Every speed here was measured on this RTX 3080 through the GPU queue, with made-up prompts of about 640 tokens.** The times for whole runs are calculated from
those speeds. Real prompts have other lengths, so the first real runs correct them.

## Measured speeds

| What | Measured | Plan's estimate |
|---|---:|---:|
| 1.7B answers Yes or No | 0.05 s a question | |
| 4B answers Yes or No | 0.13 s a question | |
| 1.7B writes four reasoned answers | 1.7 s a question | |
| 4B writes four reasoned answers | 3.4 s a question | |
| qwen3:8b in ollama, four reasoned answers | 11.9 s a question | |
| 1.7B outcome training | 0.31 s a row and pass, 4.9 s a step of 16 rows | 0.45 s, prompts half as long |
| 4B outcome training (4-bit) | 0.53 s a row and pass, 8.4 s a step | 0.70 s, prompts half as long |
| GRPO 1.7B, 16 answers a step | 18.6 s (14 to 22 s) | 92 s for 32 answers |
| GRPO 4B, 16 answers a step | 36.9 s (34 to 42 s) | 171 s for 32 answers |

The first GRPO test let PyTorch fill the whole card, and single steps took up to 50 s. PyTorch is now kept to 86% of the card. A stop request is answered after the current step, within the queue's limit of 90 s.

## What fits before Thursday 24 December, 10:15

About 2,716 training rows (two passes, 340 steps), 350 tuning rows, 213 of them official.

| Order | Run | Hours | Total |
|---|---|---:|---:|
| 1 | Rung 1, on the CPU | 0.0 | 0.0 |
| 2 | U2, U4, U1: Yes or No, untrained | 0.3 | 0.3 |
| 3 | U3: 4B reasoned | 0.5 | 0.8 |
| 4 | U5: qwen3:8b reasoned | 1.7 | 2.5 |
| 5 | Rung 3, on the CPU | 0.0 | 2.5 |
| 6 | T1, T2 (1.7B) | 1.0 | 3.6 |
| 7 | T3, T4 (4B) | 1.7 | 5.3 |
| 8 | TX (1.7B) | 0.5 | 5.8 |
| 9 | Two more seeds of the best (time for a 4B) | 1.7 | 7.5 |
| 10 | G1: GRPO 1.7B, one pass | 1.3 | 8.8 |
| 11 | HU, HT: the headline arm (time for a 4B) | 1.0 | 9.9 |
| 12 | HT, two more seeds, if its gate says yes | 1.7 | 11.6 |
| 13 | A: average | 0.0 | 11.6 |
| 14 | T5, T6 (4B) | 1.7 | 13.3 |

The plan expected this list to take more than two days. It fits because training is faster than estimated and the dataset is smaller (875 training events, not 1,221).
What is left before the stop goes to U7 and G2 (4B, about 2.5 hours a seed), if the gates set looks free. Rung 6 is not planned: no look is left for it.

## Corrected by the real runs (23 December, 11:25)

| What | Expected | Measured on the real rows |
|---|---:|---:|
| U2, U4 and U1 together | 0.3 h | 0.1 h |
| U3 | 0.5 h | 0.3 h |
| U5 | 1.7 h | 0.4 h |
| T1 (1.7B outcome training) | 4.9 s a step, 0.5 h | about 2.6 s a step, 0.25 h |

Real prompts are shorter than the made-up ones (about 400 tokens for most, not 640). No memory spilled. If the 4B runs speed up in the same way, the whole list ends on the evening of 23 December and not in the night.

## The rules the queue follows without anyone watching

- The order is the priority in the queue. A job waits for the jobs whose results it needs. Short jobs of other people go in between.
- Every job asks its own gate when it starts. A "no" ends it as `skipped` with the reason, and the next one starts.
- Every score of tuning rows is one line in `model_data\looks.jsonl`. Look 31 is refused, and the looks of more important runs are kept free.
- If the control TX improves on tuning, `STOP_LEAK.json` is written and every later job skips itself.
- A stopped run saves within one step and goes on later from there. It runs a fixed copy of the code (`model_data\code\<commit>`).

## Read the results

    & E:\priced-in-pc\priced-in\.venv\Scripts\python.exe E:\priced-in-pc\priced-in-train\scripts\outcome_model\run.py status --data E:\priced-in-pc\model_data\snapshots\07ecc5af

These are results on **tuning** data. They choose between versions and prove nothing. The test is locked and is looked at once.
