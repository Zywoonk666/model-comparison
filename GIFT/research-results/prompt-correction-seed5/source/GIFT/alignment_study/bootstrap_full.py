"""Paired test-scaffold bootstrap for a full-support, single-seed BACE or ESOL run."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, help='test_predictions.tsv from summarize.py')
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--replicates', type=int, default=2000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    dataset, seed = manifest['dataset'], manifest['settings']['runseed']
    with args.predictions.open() as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if (r['dataset'], int(r['task']), int(r['seed'])) == (dataset, manifest['task'], seed)]
    expected = [r for r in manifest['splits']['test'] if r['label'] is not None]
    if not expected or [(int(r['id']), float(r['label'])) for r in rows] != [(r['id'], r['label']) for r in expected]:
        raise ValueError('Test IDs and labels must match the manifest')
    y, a, b = np.array([[float(r[k]) for k in ('label','A','B')] for r in rows]).T
    if not np.isfinite([y,a,b]).all():
        raise ValueError('This interval requires numeric predictions on the entire labeled test set')
    clusters = defaultdict(list)
    for i, r in enumerate(expected):
        key = MurckoScaffold.MurckoScaffoldSmiles(smiles=r['smiles'], includeChirality=True)
        clusters[key].append(i)
    groups = list(clusters.values())
    def gain(indices):
        yy, aa, bb = y[indices], a[indices], b[indices]
        if manifest['task_type'] == 'cla':
            if np.unique(yy).size < 2:
                return np.nan
            return roc_auc_score(yy, aa) - roc_auc_score(yy, bb)
        return np.sqrt(np.mean((bb-yy)**2)) - np.sqrt(np.mean((aa-yy)**2))
    rng = np.random.RandomState(2026)
    gains = []
    for _ in range(args.replicates):
        sampled = rng.randint(0,len(groups),size=len(groups))
        gains.append(gain([i for group in sampled for i in groups[group]]))
    finite = np.array(gains)[np.isfinite(gains)]
    output = dict(dataset=dataset, seed=seed, task=manifest['task'], n_test=len(rows),
                  n_scaffolds=len(groups), resampling_seed=2026, replicates=args.replicates,
                  usable=len(finite), gain_A=gain(np.arange(len(rows))),
                  percentile_95=np.quantile(finite,[.025,.975]).tolist())
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
