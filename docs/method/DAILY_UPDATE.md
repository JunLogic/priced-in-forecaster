# The daily update loop (WS-4d)

Every day, the same 20 explore questions of one pilot as-of batch get an update: each arm sees its own latest record and today's market
price, changes only what changed, and the change is written to the hash chain. Status: implemented, tested with a stand-in for Python
and with the replayed Kalshi fixture. **Never run live, not registered as a task, no result to report.**

| step | command (from the pilot checkout) | what it does |
|---|---|---|
| 12:00 | `daily.ps1 -Step Pull -FromPlan <day plan> -SignedOff <commit>` | reads Kalshi once, builds `updates\<id>\b` and `\g0`, writes `daily-YYYYMMDD.json` |
| 14:00 | `daily.ps1 -Step Run -FromPlan <day plan>` | news refresh, B then G0, leak scan, L1, chain head (all `pilot_day.ps1`), then `update-log` |

- **Same questions each day:** the first 20 by SHA-256(batch name, task id). No price is looked at when they are chosen.
- **Explore only.** `update-bank` refuses a subset of the sealed stream, and `update-log` refuses confirm records.
- **The score stays the pilot's:** the market price 7 days after the ORIGINAL as_of. After that day the loop says there is nothing to update.
- **Opus cap:** the runs count in the pilot's ledger (40 a day, all batches together; changed only under a lock). The pilot goes first:
  both steps refuse on a day that has an as-of or mid-week plan.
- **What is handed on:** a record is the next day's prior only with a complete leak scan and no flag; else the last clean one is. L1 failures
  are handed on, as the pilot scores them too (the local arm passes L1 rarely). Each arm gets only its own
  runner's records. After `update-log` the new chain head is committed as well.
- **`update-log`** computes the difference from the two records and says whether the model's own `change_log` entry agrees. Running it
  twice adds nothing. If the leak scan flags a record, `pilot_day.ps1` stops first and nothing is logged until someone has looked.
- **It needs a new sign-off.** The pilot's checkout is pinned (9198d06 from 24 Dec) and does not have this script.
