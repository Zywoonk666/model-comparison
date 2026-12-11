"""Paired test-scaffold intervals for the twelve Tox21 AUCs and their macro mean."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score


def weighted_aucs(scores, labels, scaffold, draws):
    """Compute per-draw AUCs with half credit for tied positive/negative pairs."""
    order = np.argsort(scores)
    groups = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    weights = draws[:, scaffold[order]]
    positives = np.add.reduceat(weights * labels[order], groups, axis=1)
    negatives = np.add.reduceat(weights * (1 - labels[order]), groups, axis=1)
    credit = positives * (np.cumsum(negatives, axis=1) - .5 * negatives)
    pairs = positives.sum(axis=1) * negatives.sum(axis=1)
    return np.divide(credit.sum(axis=1), pairs, out=np.full(len(draws), np.nan), where=pairs > 0)


def load_endpoints(predictions, protocol, seed, few_shot):
    rows = {task: [] for task in range(12)}
    with predictions.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['dataset'] == 'tox21' and int(row['seed']) == seed:
                rows[int(row['task'])].append(row)
    molecules = {}
    endpoints = []
    for task, tests in rows.items():
        path = protocol / 'tox21' / f'task_{task}_seed_{seed}_shot_{few_shot}.json'
        manifest = json.loads(path.read_text())
        expected = [r for r in manifest['splits']['test'] if r['label'] is not None]
        if not expected or [(r['id'], r['label']) for r in expected] != [
                (int(r['id']), float(r['label'])) for r in tests]:
            raise ValueError(f'Test IDs or labels differ for task {task}')
        for r in expected:
            if molecules.setdefault(r['id'], r['smiles']) != r['smiles']:
                raise ValueError(f'Molecule {r["id"]} belongs to multiple structures')
        ids = np.array([r['id'] for r in expected])
        labels = np.array([r['label'] for r in expected])
        if set(labels) != {0, 1}:
            raise ValueError(f'Task {task} requires both binary classes')
        scores = np.array([[float(r[k]) for r in tests] for k in ('A', 'B')])
        if not np.all(np.isfinite(scores)):
            raise ValueError(f'Task {task} has a nonfinite score')
        endpoints.append((ids, labels, scores))
    return molecules, endpoints


def interval(gain, sample):
    finite = sample[np.isfinite(sample)]
    if len(finite) < 2:
        raise ValueError('Too few replicates with both classes')
    return dict(gain_A=float(gain), usable=len(finite),
                percentile_95=np.quantile(finite, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('protocol', type=Path, help='Protocol root containing tox21/')
    parser.add_argument('--seed', type=int, default=6)
    parser.add_argument('--few-shot', type=int, default=128)
    parser.add_argument('--replicates', type=int, default=2000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    molecules, endpoints = load_endpoints(args.predictions, args.protocol, args.seed, args.few_shot)
    names = {i: MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=True)
             for i, s in molecules.items()}
    indices = {name: k for k, name in enumerate(sorted(set(names.values())))}
    cohorts = [(np.array([indices[names[i]] for i in ids]), labels, scores)
               for ids, labels, scores in endpoints]
    n = len(indices)
    gains = np.array([roc_auc_score(y, a) - roc_auc_score(y, b) for _, y, (a, b) in cohorts])
    rng = np.random.default_rng(2026)
    probabilities = np.full(n, 1 / n)
    replicates = np.empty((args.replicates, len(cohorts)))
    for start in range(0, len(replicates), 32):
        batch = replicates[start:start + 32]
        # The same resampling weights apply to both arms and all twelve assays.
        draws = rng.multinomial(n, probabilities, size=len(batch))
        for task, (scaffold, labels, (a, b)) in enumerate(cohorts):
            batch[:, task] = (weighted_aucs(a, labels, scaffold, draws)
                              - weighted_aucs(b, labels, scaffold, draws))
    result = dict(dataset='tox21', seed=args.seed, replicates=args.replicates,
                  resampling_seed=2026, n_test_molecules=len(molecules), n_scaffolds=n,
                  tasks={str(t): interval(gain, replicates[:, t]) for t, gain in enumerate(gains)},
                  macro12=interval(gains.mean(), replicates.mean(axis=1)))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
