"""Build paired one-epoch manifests from the existing scaffold splits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comparison_protocol import load_task


def subsample(parent, seed):
    splits = {}
    for split, per_class in [('train', 4), ('valid', 8), ('test', 16)]:
        sample_seed = seed if split == 'train' else 42

        def key(row):
            identifier = (sample_seed, parent['dataset'], parent['task'], split, row['id'])
            return hashlib.sha256(repr(identifier).encode()).digest()

        labeled = (r for r in parent['splits'][split] if r['label'] is not None)
        rows = sorted(labeled, key=key)
        if parent['task_type'] == 'cla':
            negatives = [r for r in rows if r['label'] == 0][:per_class]
            positives = [r for r in rows if r['label'] == 1][:per_class]
            splits[split] = negatives + positives
        else:
            splits[split] = rows[:2*per_class]
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT/'cache/graph2token_protocol')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[6, 7, 8])
    p.add_argument('--full-support', action='store_true',
                   help='Keep the complete original train, validation and test sets for each seed')
    p.add_argument('--accumulation', type=int, default=8,
                   help='Full-support gradient accumulation per effective batch')
    args = p.parse_args()
    for seed in args.seeds:
        parent_seed = seed if args.full_support else 6
        sources = sorted(args.source.glob('*/task_*_seed_{}_shot_128.json'.format(parent_seed)))
        if not sources:
            p.error('Missing 128-shot source manifests for seed {}'.format(parent_seed))
        for f in sources:
            parent = load_task(f)
            settings = dict(parent['settings'], runseed=seed, epochs=1, test_interval=1, eval_epochs=[1])
            if args.full_support:
                if args.accumulation < 1 or settings['batch_size'] % args.accumulation:
                    p.error('Accumulation must divide the effective batch size')
                settings['grad_accum_step'] = args.accumulation
                splits = parent['splits']
                source = 'one_epoch_within_'
            else:
                settings.update(few_shot=4, batch_size=4, grad_accum_step=4)
                splits = subsample(parent, seed)
                source = 'cpu_pilot_within_'
            data = dict(parent, splits=splits, settings=settings, source=source+parent['protocol_sha256'])
            hashed = {k: v for k, v in data.items() if k not in ('source', 'protocol_sha256')}
            data['protocol_sha256'] = hashlib.sha256(json.dumps(hashed, sort_keys=True, allow_nan=False).encode()).hexdigest()
            name = 'task_{}_seed_{}_shot_{}.json'.format(data['task'], seed, settings['few_shot'])
            path = args.output / data['dataset'] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if load_task(path) != data:
                    raise ValueError('Different existing cohort: {}'.format(path))
            else:
                path.write_text(json.dumps(data, indent=2)+'\n')
            load_task(path)


if __name__ == '__main__':
    main()
