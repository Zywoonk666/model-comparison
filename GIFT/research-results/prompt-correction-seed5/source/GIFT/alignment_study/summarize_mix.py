"""Verify the four-arm, validation-selected BBBP follow-up from original logs and predictions."""
import argparse
import csv
import json
from collections import defaultdict
import math
import re
from pathlib import Path

from sklearn.metrics import roc_auc_score

from bootstrap_repeated import analyze
from summarize import checkpoint_scores, load_task, read_leaf, store


MODES = ('sinkhorn', 'broadcast', 'fixed_mix', 'learned_mix')
LABELS = ('A', 'B', 'fixed_mix', 'learned_mix')
PAIR_KEYS = ('protocol_sha256', 'runseed', 'n_train', 'metric', 'few_shot', 'epoch', 'lr',
             'n_train_labeled', 'model_name_or_path', 'prompt', 'initial_rng_sha256',
             '_shared_command', '_device')


def proportions(row, series):
    log = (row['_folder'] / 'bbbp.log').read_text()
    matches = re.findall(r'^Alignment mixture at epoch (\d+): ([\d.eE+-]+) ([\d.eE+-]+)$',
                         log, re.MULTILINE)
    if [int(epoch) for epoch, _, _ in matches] != [item['epoch'] for item in series]:
        raise ValueError('Missing shallow/deep proportions at a validation epoch')
    for item, (_, x, y) in zip(series, matches):
        shallow, deep = float(x), float(y)
        if not all(0 < a < 1 for a in (shallow, deep)):
            raise ValueError('Non-finite or saturated mixing fraction')
        if row['alignment_mode'] == 'fixed_mix' and (shallow, deep) != (.5, .5):
            raise ValueError('The fixed arm changed its proportions')
        item.update(shallow_atom_fraction=shallow, deep_atom_fraction=deep)
        if item['selected_by_validation']:
            for key, val in (('mix_shallow', shallow), ('mix_deep', deep)):
                if not math.isclose(float(row[key]), val, abs_tol=1e-8):
                    raise ValueError('Saved proportions differ from the selected epoch')


def verify_seed(seed, baseline, mix, protocol_root):
    rows = [read_leaf(root / f'seed{seed}' / 'bbbp' / mode, 'bbbp', protocol_root)[0, 0]
            for mode, root in zip(MODES, (baseline, baseline, mix, mix))]
    reference = rows[0]
    manifest = load_task(reference['_manifest'])
    settings = manifest['settings']
    if (manifest['dataset'], settings['runseed'], settings['epochs'], settings['eval_epochs']) != (
            'bbbp', seed, 60, [19, 39, 59]):
        raise ValueError('Unexpected BBBP protocol')
    expected = [(mol['id'], mol['label']) for mol in manifest['splits']['test'] if mol['label'] is not None]
    if len({i for i, _ in expected}) != len(expected):
        raise ValueError('Duplicate test ID')
    samples = [dict(seed=seed, id=i, label=y) for i, y in expected]
    record = dict(seed=seed)
    checkpoints = []
    for mode, label, row in zip(MODES, LABELS, rows):
        if (row['dataset'], row['alignment_mode'], int(row['runseed']), row['validation_eligible'],
                row['protocol_sha256']) != ('bbbp', mode, seed, 'True', manifest['protocol_sha256']):
            raise ValueError(f'Ineligible run or incorrect arm for seed {seed}, {mode}')
        for key in PAIR_KEYS:
            if row[key] != reference[key]:
                raise ValueError(f'Unpaired {key} for seed {seed}, {mode}')
        expected_count = int(reference['trainable_parameters']) + (2 if mode == 'learned_mix' else 0)
        common_hash = row['common_initial_weights_sha256'] if mode.endswith('_mix') else row['initial_weights_sha256']
        if common_hash != reference['initial_weights_sha256'] or int(row['trainable_parameters']) != expected_count:
            raise ValueError(f'Initial shared parameters or trainable count differ for seed {seed}, {mode}')
        if mode != 'learned_mix' and row['initial_weights_sha256'] != common_hash:
            raise ValueError('Unexpected extra parameters')
        series = checkpoint_scores(row, manifest, label)
        for item in series:
            item.update(shallow_atom_fraction=None, deep_atom_fraction=None)
        if mode.endswith('_mix'):
            if [float(row[key]) for key in ('initial_mix_shallow','initial_mix_deep')] != [.5, .5]:
                raise ValueError(f'Initial mixing fractions differ from 0.5 for seed {seed}, {mode}')
            proportions(row, series)
        checkpoints.extend(series)
        with (row['_folder'] / 'bbbp_task0_prompt0_predictions.tsv').open() as f:
            predictions = list(csv.DictReader(f, delimiter='\t'))
        if [(int(p['id']), float(p['label'])) for p in predictions] != expected:
            raise ValueError('Test IDs or labels differ from the source protocol')
        values = [float(p['prediction']) for p in predictions]
        auc = float(roc_auc_score([y for _, y in expected], values))
        if not math.isclose(auc, float(row['test_best']), abs_tol=1e-8):
            raise ValueError('Test AUC differs from the saved predictions')
        for sample, val in zip(samples, values):
            sample[label] = val
        record[label] = auc
        record['best_epoch_' + label] = int(row['best_epoch'])
    record.update(learned_minus_fixed=record['learned_mix'] - record['fixed_mix'],
                  learned_minus_A=record['learned_mix'] - record['A'],
                  learned_minus_B=record['learned_mix'] - record['B'],
                  shallow_atom_fraction=float(rows[-1]['mix_shallow']),
                  deep_atom_fraction=float(rows[-1]['mix_deep']),
                  protocol_sha256=reference['protocol_sha256'],
                  shared_weights_sha256=reference['initial_weights_sha256'],
                  initial_rng_sha256=reference['initial_rng_sha256'])
    return record, samples, checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mix', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--protocol-root', type=Path)
    args = parser.parse_args()
    records, samples, checkpoints = [], [], []
    for seed in args.seeds:
        record, predictions, series = verify_seed(seed, args.baseline, args.mix, args.protocol_root)
        records.append(record)
        samples.extend(predictions)
        checkpoints.extend(series)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('per_seed.tsv', records), ('test_predictions.tsv', samples),
                           ('validation_checkpoints.tsv', checkpoints)):
        store(args.output / filename, rows)
    if 6 in args.seeds:
        manifest = read_leaf(args.baseline / 'seed6/bbbp/sinkhorn', 'bbbp', args.protocol_root)[0, 0]['_manifest']
        paired = [dict(seed=r['seed'], task=0, metric='roc_auc', gain_A=str(r['learned_minus_fixed'])) for r in records]
        predictions = defaultdict(list)
        for r in samples:
            predictions['bbbp', r['seed'], 0].append(dict(id=r['id'], label=r['label'], A=r['learned_mix'], B=r['fixed_mix']))
        interval = analyze('bbbp', paired, predictions, manifest.parents[1], 2000)
        interval.update(arm_A='learned_mix', arm_B='fixed_mix', replicates=2000, resampling_seed=2026)
        (args.output / 'learned_minus_fixed_interval.json').write_text(json.dumps(interval, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
