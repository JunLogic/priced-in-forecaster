"""Validate an explore-only (or sealed confirm-only) bank, or aggregate paired L1 reports for two arms.

``preflight BANK AS_OF``         every task is an EXPLORE forecast task at AS_OF; prints the task count.
``preflight-sealed BANK AS_OF``  every task is a CONFIRM forecast task at AS_OF and BANK is inside the sealed store;
                                 prints the task count (task files are agent views, not sealed content).
``runs DIR`` / ``runs-sealed BATCH``  the runs a finished batch used (its counter only; BATCH lies in the sealed store).
``l1 BANK FRONTIER LOCAL OUT``   paired L1 report of two explore batches.
"""

import argparse
import json
from pathlib import Path

from implied.method import l1, seal
from implied.method.runners.prompts import load_tasks
from implied.method.schema import parse_utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('preflight', 'preflight-sealed'):
        p = commands.add_parser(name)
        p.add_argument('bank', type=Path)
        p.add_argument('as_of')
    commands.add_parser('runs').add_argument('batch', type=Path)
    commands.add_parser('runs-sealed').add_argument('batch')
    report = commands.add_parser('l1')
    report.add_argument('bank', type=Path)
    report.add_argument('frontier', type=Path)
    report.add_argument('local', type=Path)
    report.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action in ('preflight', 'preflight-sealed'):
        want_confirm = args.action == 'preflight-sealed'
        if want_confirm and not args.bank.resolve().is_relative_to(seal.sealed_root().resolve()):
            raise SystemExit('a confirm bank must be inside the sealed store')
        # B2-M1: the confirm preflight reads the sealed update bank inside the store, as the batch runner does
        tasks = load_tasks([args.bank], sealed_runner=want_confirm)
        when = parse_utc(args.as_of)
        if not tasks or any(t['mode'] != 'forecast' or parse_utc(t['as_of']) != when or seal.is_confirm(t) != want_confirm
                            for t in tasks):
            raise SystemExit(f"expected only {'confirm' if want_confirm else 'explore'} forecast tasks at the supplied as_of")
        print(len(tasks))
        return 0
    if args.action in ('runs', 'runs-sealed'):
        folder = args.batch if args.action == 'runs' else seal.sealed_root() / 'runs' / args.batch
        print(int(json.loads((folder / 'counter.json').read_text(encoding='utf-8'))['runs_used']))
        return 0
    records = []
    outputs = {}
    for batch in (args.frontier, args.local):
        rows = [row for _, row in l1.iter_jsonl(batch / 'records.jsonl')]
        records.extend(rows)
        outputs.update(l1.outputs_for_batch(batch, rows))
    data = l1.check_records(records, tasks=l1.load_task_index(args.bank), outputs=outputs)
    args.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
