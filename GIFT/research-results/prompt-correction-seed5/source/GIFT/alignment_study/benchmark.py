"""Inspect real GIFT alignment inputs, then time both message functions on these fixed tensors."""
import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from rdkit import Chem
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comparison_protocol import load_task
from dataloaders.graphormer_collator import collator_graph_data
from model.GIFT.GIMLETTransformerForConditionalGeneration import GraphT5TransformerForConditionalGeneration

stack = importlib.import_module('model.GIFT.GIMLETEncoderStack')


def representative_rows(manifest):
    rows = sorted(manifest['splits']['test'],
                  key=lambda r: (Chem.MolFromSmiles(r['smiles']).GetNumAtoms(), r['id']))
    return [rows[len(rows)//4], rows[3*len(rows)//4]]


def atom_word_profile(plan, tm, gm):
    mu = tm.float()/tm.sum(1, keepdim=True)
    nu = gm.float()/gm.sum(1, keepdim=True)
    # One conditional distribution over words per atom. Omit virtual token from the TV mean.
    conditional = plan * gm.sum(1)[:, None, None]
    tv = .5*(conditional-mu.unsqueeze(2)).abs().sum(1)
    atom = gm.clone()
    atom[:, 0] = False
    atom_pair_tv = []
    for distribution, mask in zip(conditional.transpose(1, 2), atom):
        real_atoms = distribution[mask]
        if len(real_atoms) >= 2:
            atom_pair_tv.append(float(torch.pdist(real_atoms, p=1).mean() / 2))
    pad = ~(tm.unsqueeze(2) & gm.unsqueeze(1))
    return dict(mean_atom_tv=float(tv[atom].mean()), mean_pairwise_atom_tv_by_molecule=atom_pair_tv,
                max_node_mass_error=float((plan.sum(1)-nu).abs().max()),
                max_word_mass_error=float((plan.sum(2)-mu).abs().max()),
                padding_mass=float(plan[pad].abs().sum()))


def paired_latency(compute, repeats, device):
    times = {'sinkhorn': [], 'broadcast': []}
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    for i in range(repeats+5):
        for mode in (list(times) if i % 2 == 0 else list(reversed(times))):
            start = time.perf_counter_ns()
            compute(mode)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            if i >= 5:
                times[mode].append((time.perf_counter_ns()-start)/1e6)
    return dict(median_ms={k: statistics.median(v) for k, v in times.items()}, samples_ms=times)


def measure(text, graph, tm, gm, repeats):
    def compute(mode):
        if mode == 'broadcast':
            return stack.shared_instruction_message(text, tm, gm)
        plan, _ = stack.compute_optimal_transport_plan(text, graph, text_mask=tm, graph_mask=gm)
        return torch.bmm(plan.transpose(1, 2), text.masked_fill(~tm.unsqueeze(-1), 0))

    latency = paired_latency(compute, repeats, text.device)
    plan, _ = stack.compute_optimal_transport_plan(text, graph, text_mask=tm, graph_mask=gm)
    a, b = compute('sinkhorn'), compute('broadcast')
    atom = gm.clone()
    atom[:, 0] = False
    return dict(**latency, **atom_word_profile(plan, tm, gm),
                rms_deviation_relative_to_shared=float((a-b)[atom].norm()/b[atom].norm()),
                max_total_message_difference=float((a.sum(1)-b.sum(1)).abs().max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='haitengzhao/gimlet')
    p.add_argument('--tokenizer', default='t5-small')
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--time-encoder', action='store_true', help='Also time the six-layer encoder on the same batch')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('At least one timed repeat is required')
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(6)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    config = AutoConfig.from_pretrained(args.model)
    config.graph_args.update(use_projector=True, use_ot_alignment=True, use_progressive_mask=True,
                             use_graph_expert=True, projector_dropout=.5, projector_blocks=2, projector_act='relu')
    model = GraphT5TransformerForConditionalGeneration.from_pretrained(args.model, config=config)
    model.encoder.convert_to_graph_experts()
    model.to(device)
    model.eval()
    output = []
    for ds in ('bace','tox21','esol'):
        m = load_task(ROOT/'cache/graph2token_protocol'/ds/'task_0_seed_6_shot_128.json')
        rows = representative_rows(m)
        graph = collator_graph_data([r['smiles'] for r in rows], transform_in_collator=True).to(device)
        encoded = tokenizer([m['prompts'][0]]*len(rows), return_tensors='pt').to(device)
        layers = []
        original = stack.compute_optimal_transport_plan
        def capture(text, nodes, text_mask, graph_mask):
            layers.append((text.detach(), nodes.detach(), text_mask.bool(), graph_mask.bool()))
            return original(text, nodes, text_mask=text_mask, graph_mask=graph_mask)
        with torch.no_grad():
            model.encoder.alignment_mode = 'sinkhorn'
            with patch.object(stack, 'compute_optimal_transport_plan', capture):
                model.encoder(graph=graph, **encoded, return_dict=True)
            assert len(layers) == model.config.num_layers
            result = [measure(*inputs,args.repeats) for inputs in layers]
            if args.time_encoder:
                def encode(mode):
                    model.encoder.alignment_mode = mode
                    return model.encoder(graph=graph, **encoded, return_dict=True)
                encoder_latency = paired_latency(encode, args.repeats, device)
        med = {arm:sum(row['median_ms'][arm] for row in result) for arm in ('sinkhorn','broadcast')}
        output.append(dict(dataset=ds,task=0,molecule_ids=[r['id'] for r in rows],
                           text_lengths=layers[0][2].sum(1).tolist(),graph_lengths=layers[0][3].sum(1).tolist(),
                           dimension=model.config.d_model,torch_version=torch.__version__,device=str(device),
                           sum_layer_medians_ms=med,savings_pct=100*(1-med['broadcast']/med['sinkhorn']),
                           layers=result))
        if args.time_encoder:
            output[-1]['encoder'] = encoder_latency
        print(ds, med, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
