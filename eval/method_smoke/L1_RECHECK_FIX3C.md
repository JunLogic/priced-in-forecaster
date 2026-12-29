# L1 recheck on stored smoke records

**SMOKE.** Rechecked three stored M5 and G0 batches against bank `20261212T082147Z` using `implied.method check` with
`--tasks` and `--runs`. The check consumed task views, forecast records and tool logs. It made no model calls.
The baseline is method-fix3b at `248d7af`, whose recheck reproduced the method-fix3 counts.

| Batch | Records | Comparable L1 before → after | All L1 checks before → after | Snippet-only records / items |
|---|---:|---:|---:|---:|
| M5 frontier, Sonnet | 26 | 13/26 → 13/26 | 5/26 → 5/26 | 9/19 (47%) / 12/51 (24%) |
| G0 without tools | 10 | 0/10 → 0/10 | 0/10 → 0/10 | 0% / 0% |
| G0 with tools | 10 | 1/10 → 1/10 | 0/10 → 0/10 | 0% / 0% |

The comparable column excludes `base_rate_tool` because these runs predate runner-filled base-rate blocks.
The batches used different tools or tasks and predate the equal-tools comparison.
A second pass rebuilt tool-call order from the stored transcripts in memory. It found 19 frontier write markers,
confirmed 5/6 stale-anchor research checks passed, and reproduced the table.

The failing-first regression run at `248d7af` had 15 expected failures and two passing positive controls.
A separate baseline probe confirmed runner finalization dropped the write marker.
The existing snippet-only rule already reported warnings. Its regression test verifies that behavior on both versions.

```powershell
$env:PYTHONPATH='E:\priced-in-pc\priced-in-fix3c\src'
$env:CUDA_VISIBLE_DEVICES='-1'
$bank='E:\priced-in-pc\priced-in-m3\runs\method\bank\20261212T082147Z'
$batch='E:\priced-in-pc\priced-in-m3\runs\method\m5-frontier'
& E:\priced-in-pc\priced-in\.venv\Scripts\python.exe -m implied.method check "$batch\records.jsonl" --tasks $bank --runs $batch
```

For G0 use `priced-in-m3\runs\method\m5-local-smoke10` and `priced-in-g0\runs\method\m5-local-tools10b` as the batch folder.
The check exits 1 when any record fails L1.
