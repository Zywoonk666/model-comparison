"""Replay seed-6 pilot A models, verify the predictions, then inspect their atom-word weights."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_probe(model, tokenizer, manifest, prompt, output_dir):
    import torch
    from unittest.mock import patch
    from alignment_study.benchmark import atom_word_profile, representative_rows, stack
    from dataloaders.graphormer_collator import collator_graph_data

    rows = representative_rows(manifest)
    graph = collator_graph_data([r['smiles'] for r in rows], transform_in_collator=True).to(model.device)
    encoded = tokenizer([prompt]*len(rows), return_tensors='pt').to(model.device)
    original = stack.compute_optimal_transport_plan
    layers = []

    def capture(text, nodes, text_mask, graph_mask):
        plan, cost = original(text, nodes, text_mask=text_mask, graph_mask=graph_mask)
        layers.append(atom_word_profile(plan, text_mask.bool(), graph_mask.bool()))
        return plan, cost

    model.eval()
    with torch.no_grad(), patch.object(stack, 'compute_optimal_transport_plan', capture):
        model.encoder(graph=graph, **encoded, return_dict=True)
    if len(layers) != model.config.num_layers:
        raise ValueError('Did not observe every encoder layer')
    dataset, task, seed = manifest['dataset'], manifest['task'], manifest['settings']['runseed']
    prompt_id = manifest['prompts'].index(prompt)
    evidence = dict(dataset=dataset, task=task, train_seed=seed, prompt_id=prompt_id,
                    molecule_ids=[r['id'] for r in rows],
                    training_protocol_sha256=manifest['protocol_sha256'],
                    mean_pairwise_atom_tv_by_layer=[r['mean_pairwise_atom_tv_by_molecule'] for r in layers],
                    max_node_mass_error=max(r['max_node_mass_error'] for r in layers),
                    max_word_mass_error=max(r['max_word_mass_error'] for r in layers),
                    max_padding_mass=max(r['padding_mass'] for r in layers))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / '{}_task{}_seed{}_prompt{}.json'.format(dataset, task, seed, prompt_id)
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n')


def task_zero(path):
    with path.open() as f:
        matches = [r for r in csv.DictReader(f) if (r['split'],r['prompt_id']) == ('0','0')]
    if len(matches) != 1:
        raise ValueError('Expected one task 0 / prompt 0 result in {}'.format(path))
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, help='Verified pilot output root containing seed6/')
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-root', type=Path, help='Override the data cache recorded in the pilot commands')
    parser.add_argument('--protocol-root', type=Path, help='Portable directory containing the pilot protocol folder')
    args = parser.parse_args()
    results = []
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for ds in ('bace','tox21','esol'):
        leaf = args.runs.resolve()/'seed6'/ds/'sinkhorn'
        if ds == 'tox21' and not (leaf/'finished').is_file():
            leaf = leaf/'task_0'
        if not (leaf/'finished').is_file():
            raise ValueError('Missing completed pilot A run: {}'.format(leaf))
        config = json.loads((leaf/'run_config.json').read_text())
        command = list(next(plan['command'] for plan in config['plans'] if plan['dataset']==ds))
        command[0] = sys.executable
        if args.data_root:
            data_root = str(args.data_root.resolve())
            if '--data_root' in command:
                command[command.index('--data_root') + 1] = data_root
            else:
                command.extend(['--data_root', data_root])
        if args.protocol_root:
            i = command.index('--comparison_protocol_dir') + 1
            command[i] = str(args.protocol_root.resolve()/Path(command[i]).name)
        reference = task_zero(leaf/(ds+'.csv'))
        if (reference['runseed'],reference['epoch'],reference['alignment_mode']) != ('6','1','sinkhorn'):
            raise ValueError('The probe requires a one-epoch pilot A model')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            command[command.index('--output_result_to_file') + 1] = str(work/(ds+'.csv'))
            if '--comparison_tasks' not in command:
                command.extend(['--comparison_tasks','0'])
            command.extend(['--alignment_probe_dir',str(work)])
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            replay = task_zero(work/(ds+'.csv'))
            for key in ('initial_weights_sha256','initial_rng_sha256','protocol_sha256','test_best','valid_best'):
                if replay[key] != reference[key]:
                    raise ValueError('Replay mismatch in {} {}'.format(ds,key))
            name = ds+'_task0_prompt0_predictions.tsv'
            original = (leaf/name).read_bytes()
            if original != (work/name).read_bytes():
                raise ValueError('Replay did not reproduce the test predictions for '+ds)
            probe = json.loads((work/(ds+'_task0_seed6_prompt0.json')).read_text())
            if probe['training_protocol_sha256'] != reference['protocol_sha256']:
                raise ValueError('Diagnostic and reference manifests differ: '+ds)
            probe.update(matched_test_prediction_sha256=hashlib.sha256(original).hexdigest(),
                         initial_weights_sha256=replay['initial_weights_sha256'],
                         test_score=float(replay['test_best']))
            results.append(probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
