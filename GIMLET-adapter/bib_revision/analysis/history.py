"""Rebuild the validation-selected historical table from the five-seed archive."""
from pathlib import Path
import csv
import json
import math
import re
import statistics
import zipfile
from collections import defaultdict

root = Path(__file__).resolve().parents[1]
archive = root.parent / 'research-results/five-seed-study-archive.zip'
prefix = 'five-seed-study/'
with zipfile.ZipFile(archive) as z:
    def rows(name):
        return list(csv.DictReader(z.read(prefix + name).decode().splitlines()))
    index = rows('raw-result-index.csv')
    selected = defaultdict(list)
    losses = []
    for row in index:
        ds, arm, seed = row['dataset'], row['arm'], int(row['seed'])
        reg = ds in {'esol', 'freesolv'}
        epoch = min((19, 39, 59), key=lambda e: float(row[f'valid_{e}']) * (1 if reg else -1))
        assert int(row['best_epoch']) == epoch
        assert row[f'test_{epoch}'] == row['test_best']
        selected[ds, arm, seed].append(float(row['test_best']))
    for name in {r['log'] for r in index if r['dataset'] == 'tox21'}:
        losses.extend(map(float, re.findall(r'^Epoch: \d+\s+Loss:\s*(\S+)', z.read(prefix+name).decode(), re.M)))
    arms = {'adapter': 'off', 'progressive': 'progressive', 'gem_progressive': 'no_ot'}
    for row in rows('per-seed.csv'):
        for col, arm in arms.items():
            values = selected[row['dataset'].lower(), arm, int(row['seed'])]
            assert len(values) == (12 if row['dataset'].lower() == 'tox21' else 1)
            assert math.isclose(statistics.mean(values), float(row[col]), abs_tol=1e-14)
    means = {arm: statistics.mean(statistics.mean(selected[d, arm, s])
             for d in ('bace','hiv','bbbp','tox21') for s in range(5,10)) for arm in arms.values()}
    delta = statistics.mean(selected['freesolv','no_ot',s][0] - selected['freesolv','progressive',s][0] for s in range(5,10))
    print(json.dumps(dict(task_fits=len(index), candidate_pairs=3*len(index), classification_means=means,
          freesolv_delta_residual_sd=delta, tox21_epochs=len(losses),
          tox21_nonfinite=sum(not math.isfinite(x) for x in losses)),indent=2))
