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
    p.add_argument('--source', type=Path, required=True, help='Fresh seed-6 output of export_graph2token_data.py')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[6, 7, 8])
    args = p.parse_args()
    prompts = json.loads((ROOT / 'prompts/selected_prompt_downstream_task.json').read_text())
    sources = sorted(args.source.glob('*/task_*_seed_6_shot_128.json'))
    if not sources:
        p.error('Missing seed-6 128-shot source manifests')
    for seed in args.seeds:
        for f in sources:
            parent = load_task(f)
            if parent['prompts'] != prompts[parent['dataset']][str(parent['task'])]:
                p.error('Stale prompt in {}. Export current manifests to a fresh directory.'.format(f))
            settings = dict(parent['settings'], runseed=seed, epochs=1, test_interval=1, eval_epochs=[1],
                            few_shot=4, batch_size=4, grad_accum_step=4)
            data = dict(parent, splits=subsample(parent, seed), settings=settings,
                        source='cpu_pilot_within_' + parent['protocol_sha256'])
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
