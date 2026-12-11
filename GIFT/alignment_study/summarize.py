"""Verify paired cohorts and export per-run and per-task results. Blank scores are undefined."""
import argparse
import csv
import json
import subprocess
import sys
import math
import statistics
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comparison_protocol import load_task


def number(row, key):
    raw = row.get(key, '')
    return float(raw) if raw else math.nan


def store(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('' if isinstance(v, float) and not math.isfinite(v) else v)
                             for k, v in row.items()})


def read_leaf(folder, dataset, protocol_root, tasks=None):
    task_ids = set(tasks) if tasks is not None else set(range(12 if dataset == 'tox21' else 1))
    if (folder/'finished').is_file():
        leaves = [folder]
    elif tasks is not None:
        leaves = [folder / ('task_' + str(i)) for i in sorted(task_ids)]
    else:
        leaves = sorted(folder.glob('task_*'))
    rows = []
    for leaf in leaves:
        if not (leaf/'finished').exists():
            raise ValueError('Incomplete run: {}'.format(leaf))
        subprocess.run(['sha256sum', '--quiet', '-c', 'finished'], cwd=leaf, check=True)
        config = json.loads((leaf/'run_config.json').read_text())
        plans = config['plans']
        plan = next(p for p in plans if p['dataset'] == dataset)
        command = plan['command']
        manifest_dir = Path(command[command.index('--comparison_protocol_dir') + 1])
        if protocol_root:
            manifest_dir = protocol_root / manifest_dir.name
        if '--paired_scoring' not in command or command[command.index('--alignment_mode') + 1] != folder.name:
            raise ValueError('Unexpected model or scoring mode in {}'.format(leaf))
        shared_command = list(command)
        for option in ('--alignment_mode', '--output_result_to_file'):
            shared_command[shared_command.index(option) + 1] = '<arm>'
        with (leaf/(dataset+'.csv')).open() as f:
            for row in csv.DictReader(f):
                if tasks is not None and leaf == folder and int(row['split']) not in task_ids:
                    continue
                if leaf != folder and leaf.name != 'task_' + row['split']:
                    raise ValueError('Result task differs from the run directory: {}'.format(leaf))
                row['_folder'] = leaf
                row['_device'] = config['device']
                row['_shared_command'] = shared_command
                row['_manifest'] = manifest_dir / dataset / ('task_{}_seed_{}_shot_{}.json'.format(
                    row['split'], row['runseed'], row['few_shot']))
                rows.append(row)
    result = {(int(r['split']), int(r['prompt_id'])): r for r in rows}
    expected = {(i, 0) for i in task_ids}
    if set(result) != expected or len(rows) != len(expected):
        raise ValueError('Unexpected task/prompt set: {}'.format(folder))
    return result


def checkpoint_scores(row, manifest, arm):
    """Verify the full training and validation-selection history of a run."""
    settings = manifest['settings']
    text = (row['_folder'] / (manifest['dataset'] + '.log')).read_text()
    marker = 'Shared protocol: ' + manifest['protocol_sha256'] + '\n'
    if text.count(marker) != 1:
        raise ValueError('Missing or ambiguous per-task training log')
    block = text.split(marker)[1].split('Shared protocol: ', 1)[0]
    epoch = None
    trained, scored = [], []
    for line in block.splitlines():
        match = re.match(r'Epoch \[(\d+)/(\d+)\]', line)
        if match:
            epoch = int(match[1])
            if int(match[2]) != settings['epochs']:
                raise ValueError('Wrong epoch budget in training log')
        if line.startswith('Epoch: '):
            trained.append(int(line.split()[-1]))
        if line.startswith('train: '):
            scores = re.search(r"\tval: \{'score': ([^,}]+).*?\ttest: \{'score': ([^,}]+)", line)
            if not scores or epoch is None:
                raise ValueError('Missing checkpoint scores in training log')
            scored.append(dict(dataset=manifest['dataset'], task=manifest['task'], seed=settings['runseed'],
                               arm=arm, epoch=epoch, valid=float(scores[1]), test=float(scores[2])))
    if trained != list(range(1, settings['epochs'] + 1)) or [r['epoch'] for r in scored] != settings['eval_epochs']:
        raise ValueError('Logged training or evaluation epochs differ from the manifest')
    eligible = [r for r in scored if math.isfinite(r['valid'])]
    if manifest['task_type'] == 'cla' and not {0, 1} <= {r['label'] for r in manifest['splits']['valid']}:
        eligible = []
    pick = max if manifest['task_type'] == 'cla' else min
    best = pick(eligible, key=lambda r: r['valid']) if eligible else None
    if (best is not None) != (row['validation_eligible'] == 'True'):
        raise ValueError('Validation eligibility differs from the saved log')
    if best:
        if (best['epoch'] != int(row['best_epoch']) or
                not math.isclose(best['valid'], float(row['valid_best']), abs_tol=1e-8)):
            raise ValueError('Selected epoch differs from the validation optimum')
        saved = number(row, 'test_best')
        if not (math.isnan(saved) and math.isnan(best['test'])) and not math.isclose(saved, best['test'], abs_tol=1e-8):
            raise ValueError('Test score differs at the selected validation epoch')
    for item in scored:
        item['selected_by_validation'] = item is best
    return scored


def verify_test_score(row, predictions):
    """Recompute the selected test score on all labeled molecules."""
    valid = [r for r in predictions if math.isfinite(number(r, 'prediction'))]
    if row['metric'] == 'rmse':
        coverage = len(valid) / len(predictions)
        if not math.isclose(coverage, number(row, 'test_ratio'), abs_tol=1e-8):
            raise ValueError('Numeric coverage differs from test predictions')
    saved = number(row, 'test_best')
    if row['validation_eligible'] != 'True' or len(valid) != len(predictions):
        if not math.isnan(saved):
            raise ValueError('Unexpected full-set score for an ineligible or incomplete run')
        return

    labels = [float(r['label']) for r in valid]
    scores = [float(r['prediction']) for r in valid]
    if row['metric'] == 'rmse':
        actual = math.sqrt(statistics.mean((y - pred) ** 2 for y, pred in zip(labels, scores)))
    else:
        from sklearn.metrics import roc_auc_score
        actual = roc_auc_score(labels, scores)
    if not math.isclose(actual, saved, abs_tol=1e-8):
        raise ValueError('Saved score differs from test predictions')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--datasets', nargs='+', default=['bace', 'esol', 'tox21'])
    p.add_argument('--protocol-root', type=Path, help='Directory containing portable copies of the recorded protocol directories')
    p.add_argument('--tox21-tasks', nargs='+', type=int, choices=range(12),
                   help='Verify selected Tox21 endpoints; the twelve-assay average requires all endpoints')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        p.error('Use distinct seeds and datasets')
    prompts = json.loads((ROOT / 'prompts/selected_prompt_downstream_task.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    task_rows = defaultdict(list)
    raw = []
    samples = []
    checkpoints = []
    for seed in args.seeds:
        for ds in args.datasets:
            folder = args.runs / ('seed'+str(seed)) / ds
            arms = ('sinkhorn','broadcast')
            tasks = args.tox21_tasks if ds == 'tox21' else None
            a, b = [read_leaf(folder/arm, ds, args.protocol_root, tasks) for arm in arms]
            for (task, prompt), left in sorted(a.items()):
                right = b[task, prompt]
                if left['dataset'] != ds or int(left['runseed']) != seed:
                    raise ValueError('Result dataset or seed differs from the requested cohort')
                for key in ('dataset','protocol_sha256','runseed','n_train','metric','few_shot','epoch','lr',
                            'n_train_labeled','trainable_parameters','model_name_or_path','prompt',
                            'initial_weights_sha256','initial_rng_sha256','_shared_command','_device'):
                    if left[key] != right[key]:
                        raise ValueError('Unpaired {} {} seed {} {}'.format(ds, task, seed, key))
                if (left['alignment_mode'],right['alignment_mode']) != arms:
                    raise ValueError('Incorrect arm identity')
                name = '{}_task{}_prompt{}_predictions.tsv'.format(ds, task, prompt)
                predictions = []
                for row in (left, right):
                    with (row['_folder']/name).open() as f:
                        predictions.append(list(csv.DictReader(f, delimiter='\t')))
                keys = [[(r['id'],r['label']) for r in side] for side in predictions]
                if keys[0] != keys[1] or len({r[0] for r in keys[0]}) != len(keys[0]):
                    raise ValueError('Unpaired test examples')
                manifest = load_task(left['_manifest'])
                if manifest['protocol_sha256'] != left['protocol_sha256']:
                    raise ValueError('Result does not match the source manifest')
                if (manifest['prompts'] != prompts[ds][str(task)] or left['prompt'] != manifest['prompts'][prompt]):
                    raise ValueError('Saved prompts differ from the current prompt file')
                metric = 'roc_auc' if manifest['task_type'] == 'cla' else 'rmse'
                if (manifest['dataset'], manifest['task'], manifest['settings']['runseed'], metric) != (
                        ds, task, seed, left['metric']):
                    raise ValueError('Result task, seed or metric differs from the manifest')
                test_rows = [r for r in manifest['splits']['test'] if r['label'] is not None]
                expected = [(r['id'], r['label']) for r in test_rows]
                if [(int(i), float(y)) for i, y in keys[0]] != expected:
                    raise ValueError('Test molecule IDs/labels differ from the source manifest')
                for a_pred, b_pred in zip(*predictions):
                    samples.append(dict(dataset=ds, task=task, seed=seed, id=a_pred['id'],
                                        label=a_pred['label'], A=a_pred['prediction'], B=b_pred['prediction']))
                for row, preds in zip((left, right), predictions):
                    verify_test_score(row, preds)
                for row, arm in zip((left, right), arms):
                    checkpoints.extend(checkpoint_scores(row, manifest, arm))
                av, bv = number(left, 'test_best'), number(right, 'test_best')
                gain = av - bv if metric == 'roc_auc' else bv - av
                result = dict(dataset=ds, task=task, seed=seed, metric=metric,
                              train=int(left['n_train_labeled']), test=len(test_rows),
                              A=av, B=bv, gain_A=gain,
                              A_best_epoch=left['best_epoch'], B_best_epoch=right['best_epoch'],
                              A_valid=number(left, 'valid_best'), B_valid=number(right, 'valid_best'),
                              A_coverage=number(left, 'test_ratio') if metric == 'rmse' else 1.0,
                              B_coverage=number(right, 'test_ratio') if metric == 'rmse' else 1.0,
                              protocol_sha256=left['protocol_sha256'], weights_sha256=left['initial_weights_sha256'],
                              rng_sha256=left['initial_rng_sha256'])
                raw.append(result)
                task_rows[ds, str(task)].append(result)
            if ds == 'tox21' and len(a) == 12:
                by_seed = [r for r in raw if r['dataset'] == ds and r['seed'] == seed]
                macro = {key: statistics.mean(r[key] for r in by_seed) for key in ('A', 'B', 'gain_A')}
                macro['metric'] = 'roc_auc'
                task_rows[ds, 'macro12'].append(macro)
    summary = []
    for (ds,task),rows in task_rows.items():
        paired = [r for r in rows if math.isfinite(r['gain_A'])]
        def mean(k):
            return statistics.mean(r[k] for r in paired) if paired else math.nan
        summary.append(dict(dataset=ds,task=task,metric=rows[0]['metric'],paired_seeds=len(paired),requested_seeds=len(rows),
                            A=mean('A'),B=mean('B'),gain_A=mean('gain_A'),
                            gain_sd=statistics.stdev(r['gain_A'] for r in paired) if len(paired)>1 else math.nan,
                            A_wins=sum(r['gain_A']>0 for r in paired),
                            ties=sum(r['gain_A']==0 for r in paired)))
    store(args.output/'test_predictions.tsv',samples)
    store(args.output/'paired_runs.tsv',raw)
    store(args.output/'task_summary.tsv',summary)
    store(args.output/'validation_checkpoints.tsv',checkpoints)


if __name__ == '__main__':
    main()
