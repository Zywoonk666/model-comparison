"""Matched adapter ablations. Run each dataset and seed in a fresh process."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True
root=Path('/root/model-comparison')
gift=root/'GIFT'
work=Path(__file__).resolve().parent
arm, dataset, seed_arg = sys.argv[1:]
seed=int(seed_arg)
leaf=work/'raw'/arm/dataset/f'seed{seed}'
leaf.mkdir(parents=True,exist_ok=True)
if (leaf/'results.csv').exists():
    raise RuntimeError('Refusing to append to an existing experiment: '+str(leaf))
repo=root/('GIMLET-original' if arm=='original' else 'GIMLET-adapter')
sys.path.insert(0,str(gift))
from run_gimlet_baseline import prepare
args=SimpleNamespace(repo=repo,variant='gimlet_original' if arm=='original' else 'gimlet_adapter',
    protocol_dir=gift/'cache/graph2token_protocol' if seed==6 else Path('/root/.cache/gift-study/formal-protocol'),
    output_dir=leaf,datasets=[dataset],few_shot=128,runseed=seed,data_root=Path('/root/.cache/gift-study/property_data'),
    model_name_or_path='haitengzhao/gimlet',tokenizer_name='t5-small',adapter_dim=64)
_, plans=prepare(args)
plan,=plans
cmd=plan['command']
cmd[cmd.index('--output_result_to_file')+1]=str(leaf/'results.csv')
cmd.append('--disable_tqdm')
(leaf/'plan.json').write_text(json.dumps(dict(arm=arm,plan=plan),indent=2)+'\n')
os.chdir(repo)
sys.path.remove(str(gift))
sys.path.insert(0,str(repo))
# These optional modules are imported eagerly and are never used for GIMLET.
m=ModuleType('model.MoMu.MoMu_Model')
def unused(*a,**kw):
    raise AssertionError('MoMu should never execute in a GIMLET run')
m.get_MoMu_model=unused
sys.modules[m.__name__]=m
if __import__('importlib').util.find_spec('plotly') is None:
    plotly=ModuleType('plotly')
    plotly.graph_objects=ModuleType('plotly.graph_objects')
    sys.modules['plotly']=plotly
    sys.modules['plotly.graph_objects']=plotly.graph_objects

import model as factory
import numpy as np
import torch
from torch import nn
import basic_pipeline
if __import__('importlib').util.find_spec('datasets') is None:
    remote_dataset=ModuleType('datasets')
    remote_dataset.load_dataset=unused
    sys.modules['datasets']=remote_dataset
native_load=factory.get_model
controlled=arm not in ('original','enc6')
arm_names=('none','enc_last','enc_shared','dec_tied','dec_untied','enc6','original')
assert arm in arm_names

def digest(tensors):
    h=hashlib.sha256()
    for name,t in tensors:
        h.update(name.encode())
        h.update(memoryview(t.detach().cpu().contiguous().numpy()).cast('B'))
    return h.hexdigest()

def log(data):
    with (leaf/'audit.jsonl').open('a') as f:
        f.write(json.dumps(data)+'\n')

def decoder_hook(stack,inputs,output):
    if not getattr(stack,"apply_output_adapter",True):
        return output
    adapter=stack.output_adapter
    if isinstance(output,tuple):
        return (adapter(output[0]),)+output[1:]
    output['last_hidden_state']=adapter(output.last_hidden_state)
    return output

def load(*a,**kw):
    model=native_load(*a,**kw)
    # Record common weights before applying any controlled intervention.
    adapters=getattr(model.encoder,'adapters',[])
    assert len(adapters)==(0 if arm=='original' else 6)
    if len(adapters):
        assert all(torch.count_nonzero(m.up.weight)==0 and torch.count_nonzero(m.up.bias)==0 for m in adapters)
    audit=dict(kind='initial',base_sha=digest((n,t) for n,t in model.named_parameters() if not n.startswith('encoder.adapters.')),
               rng_sha=digest([('cpu',torch.get_rng_state())]),adapter_sha=digest(adapters.named_parameters()) if len(adapters) else None)
    assert model.lm_head.weight is model.shared.weight
    if arm=='enc_last':
        model.encoder.adapters=nn.ModuleList([nn.Identity() for _ in range(5)]+[adapters[-1]])
    elif arm=='enc_shared':
        model.encoder.adapters=nn.ModuleList([adapters[-1]]*6)
    elif arm in ('none','dec_tied','dec_untied'):
        model.encoder.adapters=nn.ModuleList()
        if arm!='none':
            model.decoder.output_adapter=adapters[-1]
            model.decoder.register_forward_hook(decoder_hook)
        if arm=='dec_untied':
            # Same initial T5 head and its usual pre-projection scaling.
            model.lm_head.weight=nn.Parameter(model.lm_head.weight.detach().clone())
    log(audit)
    def record_first(_,unused_args,kwargs,output):
        if not model.training or 'labels' not in kwargs: return
        hook.remove()
        batch=[(k,kwargs[k]) for k in ('input_ids','attention_mask','labels')]
        batch.append(('graph_x',kwargs['graph'].x))
        log(dict(kind='first_batch',batch_sha=digest(batch),
                 logits_sha=digest([('logits',output.logits)]),loss=float(output.loss.detach())))
    hook=model.register_forward_hook(record_first,with_kwargs=True)
    return model

factory.get_model=load
if controlled:
    import model.GIMLET.adapter as adapter_module
    def configure(model):
        model.requires_grad_(False)
        model.encoder.adapters.requires_grad_(True)
        if hasattr(model.decoder,'output_adapter'):
            model.decoder.output_adapter.requires_grad_(True)
        model.lm_head.requires_grad_(True)
        params=[p for p in model.parameters() if p.requires_grad]
        n=sum(p.numel() for p in params)-model.lm_head.weight.numel()
        assert n==dict(none=0,enc_last=67136,enc_shared=67136,dec_tied=67136,dec_untied=67136)[arm]
        assert (model.shared.weight.requires_grad)==(arm!='dec_untied')
        log(dict(kind='tuning',adapter_parameters=n,head_tied=model.shared.weight is model.lm_head.weight,
                 trainable=sum(p.numel() for p in params)))
        return params
    adapter_module.configure_adapter_training=configure

# Paired on/off diagnostics on two prespecified classification tasks.
if arm in ('enc6','dec_untied') and dataset in ('bace','bbbp'):
    evaluate=basic_pipeline.eval_result
    def paired(model, loader, *a):
        start=(torch.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate())
        active=[]
        first=[False]
        modules=list(model.encoder.adapters) if arm=='enc6' else [model.decoder.output_adapter]
        def decoding(_,inputs,kwargs):
            first[0]=kwargs.get('past_key_values') is None
        def last_token(_,inp,relu):
            if arm=='enc6' or first[0]:
                index=-1 if arm=='enc6' else 0
                active.append(relu[:,index].detach().gt(0).float().mean().item())
        hooks=[m.activation.register_forward_hook(last_token) for m in modules]
        if arm!='enc6': hooks.append(model.decoder.register_forward_pre_hook(decoding,with_kwargs=True))
        try:
            on=evaluate(model,loader,*a)
        finally:
            for h in hooks: h.remove()
        after=(np.random.get_state(),random.getstate())
        trained=model.encoder.adapters
        try:
            with torch.random.fork_rng(devices=[0]):
                torch.set_rng_state(start[0]); torch.cuda.set_rng_state(start[1])
                np.random.set_state(start[2]); random.setstate(start[3])
                if arm=='enc6': model.encoder.adapters=nn.ModuleList()
                else: model.decoder.apply_output_adapter=False
                off=evaluate(model,loader,*a)
        finally:
            model.encoder.adapters=trained
            if arm!='enc6': model.decoder.apply_output_adapter=True
            np.random.set_state(after[0]); random.setstate(after[1])
        assert np.array_equal(on[2],off[2])
        delta=on[3].ravel()-off[3].ravel()
        log(dict(kind='eval',n=len(delta),on=on[0]['score'],off=off[0]['score'],
                 shift_mean=float(delta.mean()),shift_sd=float(delta.std()),
                 active_last_token_by_layer=np.asarray(active).reshape(-1,len(modules)).mean(axis=0).tolist()))
        return on
    basic_pipeline.eval_result=paired
sys.argv=cmd[1:]
runpy.run_path(str(repo/'downstream_test.py'),run_name='__main__')
with (leaf/'results.csv').open() as f:
    rows=list(csv.DictReader(f))
assert [int(r['split']) for r in rows]==[m['task'] for m in plan['manifests']]
assert all(r['protocol_sha256']==m['protocol_sha256'] and int(r['epoch'])==60 and int(r['runseed'])==seed
           for r,m in zip(rows,plan['manifests']))
(leaf/'done').write_text('ok\n')
