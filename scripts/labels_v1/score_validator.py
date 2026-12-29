"""Score the completed blind validator export; no model calls or database access."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'eval/labels_v1/validator_manifest.json'
MAPPING = {'ANSWER KEY': 'AK', 'INFORMATIVE': 'CLUE', 'NOT USEFUL': 'UNRELATED'}
SEED = 20261204

def interval(k, n):
    if not n: raise ValueError('S1 has no observations')
    return (0.0 if k == 0 else beta.ppf(.025, k, n-k+1), 1.0 if k == n else beta.ppf(.975, k+1, n-k))

def load_export(path, manifest):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = ['pair_id', 'ARJUN_FIRST_LABEL', 'ARJUN_LABEL', 'ARJUN_NOTE']
        if reader.fieldnames != required: raise ValueError(f'Expected CSV columns {required}')
        rows = list(reader)
    expected = {r['pair_id']: r for r in manifest['rows']}
    if len(expected) != len(manifest['rows']): raise ValueError('Duplicate manifest pair')
    result = {}
    for row in rows:
        if None in row: raise ValueError('Malformed CSV row')
        k = row['pair_id'].strip()
        if k not in expected or k in result: raise ValueError(f'Unknown or duplicate pair: {k}')
        for c in ('ARJUN_FIRST_LABEL', 'ARJUN_LABEL'):
            value = (row[c] or '').strip().upper()
            if value not in MAPPING: raise ValueError(f'{k}: invalid or missing {c}: {value!r}')
            row[c] = MAPPING[value]
        result[k] = {**expected[k], **row}
    if set(result) != set(expected): raise ValueError(f'Missing {len(set(expected)-set(result))} expected pairs')
    return list(result.values())

def rate(rows, pred): return sum(pred(r) for r in rows) / len(rows)
def pct(x): return f'{100*x:.1f}%'

def report(rows, m):
    strata = {s: [r for r in rows if r['stratum'] == s] for s in ('S1','S2','S3','S4')}
    if any(not v for v in strata.values()): raise ValueError('A required stratum is empty')
    s1,s2,s3,s4 = (strata[s] for s in ('S1','S2','S3','S4'))
    k = sum(r['ARJUN_LABEL']=='AK' for r in s1); lo,hi = interval(k,len(s1))
    print(f'S1: AK {k}/{len(s1)} = {pct(k/len(s1))}; exact 95% CI [{pct(lo)}, {pct(hi)}]')
    for s, rs in [('S2',s2),('S3',s3),('S4',s4)]:
        print(f'{s}: AK {sum(r["ARJUN_LABEL"]=="AK" for r in rs)}/{len(rs)} = {pct(rate(rs,lambda r:r["ARJUN_LABEL"]=="AK"))}')
        if s in ('S3','S4'):
            comparable = [r for r in rs if r['ARJUN_LABEL'] != 'AK']
            agreement = sum(r['ARJUN_LABEL'] == r['haiku'] for r in comparable)
            print(f'  CLUE vs UNRELATED agreement with Haiku among non-AK: {agreement}/{len(comparable)}' + (f' = {pct(agreement/len(comparable))}' if comparable else ' = n/a'))
            for label in ('CLUE','UNRELATED'):
                group=[r for r in rs if r['haiku']==label]
                if group: print(f'  Haiku {label}: '+', '.join(f'{x} {sum(r["ARJUN_LABEL"]==x for r in group)}/{len(group)}' for x in ('AK','CLUE','UNRELATED')))
    pop = m['population']; both = m['both_ak']
    a = np.array([r['ARJUN_LABEL']=='AK' for r in s1],dtype=float)
    b = np.array([r['ARJUN_LABEL']=='AK' for r in s2],dtype=float)
    c = np.array([r['ARJUN_LABEL']=='AK' for r in s3],dtype=float)
    def estimate(x,y,z):
        miss=x*pop['S1']; denom=miss+y*pop['S2']+z*pop['S3']+both
        return miss/denom if denom else float('nan')
    point=estimate(a.mean(),b.mean(),c.mean()); rng=np.random.default_rng(SEED)
    boot=np.array([estimate(rng.choice(a,len(a)).mean(),rng.choice(b,len(b)).mean(),rng.choice(c,len(c)).mean()) for _ in range(10000)])
    finite=boot[np.isfinite(boot)]
    print('Signal miss-rate estimate (S1 misses only; assumptions in validation documentation): '+(pct(point) if np.isfinite(point) else 'undefined'))
    print('  95% stratified pair-bootstrap CI: '+(f'[{pct(np.quantile(finite,.025))}, {pct(np.quantile(finite,.975))}]' if len(finite) else 'undefined'))
    print(f'First vs final changed: {sum(r["ARJUN_FIRST_LABEL"] != r["ARJUN_LABEL"] for r in rows)}/{len(rows)} = {pct(rate(rows,lambda r:r["ARJUN_FIRST_LABEL"] != r["ARJUN_LABEL"]))}')
    print('DECISION: '+('Run Terra on the 35,886 rest pairs before using them' if lo >= .20 else 'Haiku-only rest labels acceptable; spot-check later'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', nargs='?', type=Path, help='completed export (default: Downloads, then E:\\priced-in-pc)')
    args=p.parse_args()
    candidates=[Path.home()/'Downloads/adjudicate_v1_arjun.csv',Path(r'E:\priced-in-pc\adjudicate_v1_arjun.csv')]
    path=args.csv or next((x for x in candidates if x.is_file()),None)
    if path is None: p.error('Export not found in Downloads or E:\\priced-in-pc; pass its path explicitly')
    try: report(load_export(path,json.loads(MANIFEST.read_text(encoding='utf-8-sig'))),json.loads(MANIFEST.read_text(encoding='utf-8-sig')))
    except (ValueError,OSError,csv.Error) as e: p.error(str(e))
if __name__=='__main__': main()
