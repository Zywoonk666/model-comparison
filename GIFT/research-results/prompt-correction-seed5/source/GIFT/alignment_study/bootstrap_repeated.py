"""Paired score intervals over training seeds and shared held-out molecular scaffolds."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score

from bootstrap_tox21 import weighted_aucs


def read_tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def percentile(samples):
    finite = samples[np.isfinite(samples)]
    return dict(usable=len(finite), percentile_95=np.quantile(finite, [.025, .975]).tolist()) if len(finite) else None


def analyze(dataset, runs, predictions, protocol, repeats):
    scores = {(int(r['seed']), int(r['task'])): r for r in runs}
    tasks = range(12 if dataset == 'tox21' else 1)
    requested = sorted({s for s, _ in scores})
    seeds = [s for s in requested if all((s,t) in scores and scores[s,t]['gain_A'] for t in tasks)]
    result = dict(dataset=dataset, completed_seeds=requested, numeric_paired_seeds=seeds)
    if not seeds:
        return result
    regression = scores[seeds[0],0]['metric'] == 'rmse'
    molecule_smiles = {}
    assays = []
    point = np.zeros(len(seeds))
    for t in tasks:
        path = protocol / dataset / f'task_{t}_seed_6_shot_128.json'
        manifest = json.loads(path.read_text())
        expected = [(r['id'],r['label']) for r in manifest['splits']['test'] if r['label'] is not None]
        for r in manifest['splits']['test']:
            if r['label'] is not None and molecule_smiles.setdefault(r['id'], r['smiles']) != r['smiles']:
                raise ValueError(f'{dataset}: molecule ID has different structures')
        ids, y = map(np.array, zip(*expected))
        arms = []
        for i, seed in enumerate(seeds):
            rows = predictions[dataset,seed,t]
            if [(int(r['id']),float(r['label'])) for r in rows] != expected:
                raise ValueError(f'{dataset} task {t}: test IDs or labels differ across seeds')
            a,b = np.array([[float(r[k]) for r in rows] for k in ('A','B')])
            if not np.all(np.isfinite([a,b])):
                raise ValueError('Only full-coverage paired scores are eligible')
            if regression:
                a,b = (a-y)**2, (b-y)**2
                gain = np.sqrt(b.mean()) - np.sqrt(a.mean())
            else:
                gain = roc_auc_score(y,a) - roc_auc_score(y,b)
            if not math.isclose(gain, float(scores[seed,t]['gain_A']), abs_tol=1e-8):
                raise ValueError(f'{dataset} seed {seed} task {t}: paired gain differs')
            point[i] += gain / len(tasks)
            arms.append((a,b))
        assays.append((ids, y, arms))
    scaffold_names = {i: MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=True)
                      for i,s in molecule_smiles.items()}
    indices = {key:i for i,key in enumerate(sorted(set(scaffold_names.values())))}
    cohorts = [(np.array([indices[scaffold_names[i]] for i in ids]), y, arms) for ids,y,arms in assays]
    n = len(indices)
    rng = np.random.default_rng(2026)
    seed_draws = rng.integers(len(seeds), size=(repeats,len(seeds)))
    scaffold_only = np.empty(repeats)
    joint = np.empty(repeats)
    for start in range(0,repeats,32):
        size = min(32,repeats-start)
        draws = rng.multinomial(n,np.full(n,1/n),size=size)
        differences = np.zeros((size,len(seeds)))
        for group,y,arms in cohorts:
            if regression:
                weights = draws[:,group]
                denom = weights.sum(axis=1)
            for i,(a,b) in enumerate(arms):
                if regression:
                    delta = np.sqrt((weights @ b)/denom) - np.sqrt((weights @ a)/denom)
                else:
                    delta = weighted_aucs(a,y,group,draws) - weighted_aucs(b,y,group,draws)
                differences[:,i] += delta / len(tasks)
        end = start+size
        scaffold_only[start:end] = differences.mean(axis=1)
        joint[start:end] = np.take_along_axis(differences,seed_draws[start:end],axis=1).mean(axis=1)
    result.update(test_molecules=len(molecule_smiles),test_scaffolds=n,
                  per_seed_A_gain=dict(zip(map(str,seeds),point.tolist())),mean_A_gain=float(point.mean()),
                  test_scaffolds_only=percentile(scaffold_only),
                  training_seeds_and_test_scaffolds=percentile(joint) if len(seeds)>1 else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tables',type=Path,help='Verified output directory of summarize.py')
    parser.add_argument('protocol',type=Path,help='Official seed 6 protocol root for held-out molecular structures')
    parser.add_argument('--datasets',nargs='+')
    parser.add_argument('--replicates',type=int,default=2000)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error('At least two bootstrap replicates are required')
    runs = defaultdict(list)
    predictions = defaultdict(list)
    for row in read_tsv(args.tables/'paired_runs.tsv'):
        runs[row['dataset']].append(row)
    for row in read_tsv(args.tables/'test_predictions.tsv'):
        predictions[row['dataset'],int(row['seed']),int(row['task'])].append(row)
    selected = args.datasets or sorted(runs)
    result = dict(resampling_seed=2026,replicates=args.replicates,
                  datasets=[analyze(ds,runs[ds],predictions,args.protocol,args.replicates) for ds in selected])
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
