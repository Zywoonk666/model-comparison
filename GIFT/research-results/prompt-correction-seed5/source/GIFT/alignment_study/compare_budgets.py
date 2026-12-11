"""Score completed small- and full-support GIFT pairs on the identical pilot test molecules."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

from summarize import store


def read_verified(directory):
    runs = {}
    with (directory / 'paired_runs.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            key = (row['dataset'], int(row['seed']), int(row['task']))
            if key in runs:
                raise ValueError('Duplicate paired run: {}'.format(key))
            runs[key] = row
    predictions = defaultdict(dict)
    with (directory / 'test_predictions.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            key = (row['dataset'], int(row['seed']), int(row['task']))
            if row['id'] in predictions[key]:
                raise ValueError('Duplicate test molecule: {}'.format(key))
            predictions[key][row['id']] = row
    if set(runs) != set(predictions):
        raise ValueError('Run and prediction tables differ: {}'.format(directory))
    return runs, predictions


def pair_scores(metric, rows, run):
    y = [float(row['label']) for row in rows]
    scores = []
    for arm in ('A', 'B'):
        values = [float(row[arm]) if row[arm] else math.nan for row in rows]
        if run[arm + '_valid_eligible'] != 'True' or not all(map(math.isfinite, values)):
            score = math.nan
        elif metric == 'roc_auc':
            score = roc_auc_score(y, values) if len(set(y)) == 2 else math.nan
        elif metric == 'rmse':
            score = math.sqrt(statistics.mean((label - prediction)**2 for label, prediction in zip(y, values)))
        else:
            raise ValueError('Unknown metric: ' + metric)
        scores.append(score)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot', type=Path, help='Directory of verified pilot tables')
    parser.add_argument('full', type=Path, help='Directory of verified full-support tables')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    small_runs, small_predictions = read_verified(args.pilot)
    full_runs, full_predictions = read_verified(args.full)
    result = []
    for key in sorted(full_runs):
        dataset, seed, task = key
        small, full = small_predictions[key], full_predictions[key]
        if not small or not small.keys() <= full.keys():
            raise ValueError('Pilot test molecules absent from full split: {}'.format(key))
        if any(float(row['label']) != float(full[i]['label']) for i, row in small.items()):
            raise ValueError('Shared molecule labels differ: {}'.format(key))
        small_run, full_run = small_runs[key], full_runs[key]
        metric = small_run['metric']
        if metric != full_run['metric']:
            raise ValueError('Scoring metrics differ: {}'.format(key))
        row = dict(dataset=dataset, seed=seed, task=task, metric=metric,
                   shared_labeled=len(small), full_labeled=len(full),
                   same_initial_parameters=(small_run['weights_sha256']==full_run['weights_sha256']),
                   same_initial_torch_rng=(small_run['rng_sha256']==full_run['rng_sha256']))
        for field in ('train_rows', 'effective_batch', 'updates_per_epoch'):
            row['pilot_'+field] = small_run[field]
            row['full_'+field] = full_run[field]
        for name, records, run in (
            ('pilot', list(small.values()), small_run),
            ('full_on_pilot', [full[i] for i in small], full_run),
            ('full', list(full.values()), full_run),
        ):
            a, b = pair_scores(metric, records, run)
            row[name+'_A'], row[name+'_B'] = a, b
            row[name+'_gain_A'] = a-b if metric == 'roc_auc' else b-a
            if name != 'full_on_pilot':
                for arm, value in zip(('A','B'), (a,b)):
                    actual = float(run[arm]) if run[arm] else math.nan
                    if not (math.isnan(actual) and math.isnan(value)) and not math.isclose(actual, value, abs_tol=1e-8):
                        raise ValueError('Recomputed score differs: {} {} {}'.format(key, name, arm))
        result.append(row)
    if not result:
        parser.error('No verified full-support pairs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store(args.output, result)


if __name__ == '__main__':
    main()
