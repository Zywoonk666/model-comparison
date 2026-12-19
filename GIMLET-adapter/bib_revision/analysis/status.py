"""Report completion from saved fit results, independent of launcher state."""
import csv
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1]
    done={p.parent.name for p in (root/'results/formal').glob('*/result.json')}
    active={p.parent.name for p in (root/'results/formal').glob('*/config.json')}-done
    counts={}
    index=root/'manifests/runs.csv'
    with index.open() as f: rows=list(csv.DictReader(f))
    for r in rows:
        s=counts.setdefault(r['batch'],Counter())
        if r['reuse']:
            s['alias_ready' if r['reuse'] in done else 'alias_pending']+=1
        else:
            s['fits']+=1
            s['complete' if r['key'] in done else ('partial' if r['key'] in active else 'pending')]+=1
    print(datetime.now(timezone.utc).isoformat(),'UTC')
    for stage,states in counts.items():print(stage,dict(states))
    fixed={p.parent for p in (root/'results/semantics').glob('*/result.json')}
    if fixed:
        print(f'6.5 fixed weights: {len(fixed)}/504 checkpoints')
    print('Partial output directories:',', '.join(sorted(active)))
if __name__=='__main__':main()
