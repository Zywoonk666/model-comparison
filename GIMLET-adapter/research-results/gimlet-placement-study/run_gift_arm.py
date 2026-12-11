"""Transfer position/depth interventions to GIFT without editing its source."""
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import json
import os
import random
import runpy
import sys

root=Path('/root/model-comparison/GIFT')
work=Path(__file__).resolve().parent
arm,dataset,seed_text=sys.argv[1:]
assert arm in ('gift_dec','gift_dec_slowlr','gift_enc_last','gift_enc6')
at_decoder=arm in ('gift_dec','gift_dec_slowlr')
seed=int(seed_text)
leaf=work/'raw'/arm/dataset/f'seed{seed}'
leaf.mkdir(parents=True,exist_ok=True)
assert not (leaf/'results.csv').exists()
sys.path.insert(0,str(root))
os.chdir(root)
from run_gimlet_baseline import prepare
args=SimpleNamespace(repo=root,variant='gift_adapter',protocol_dir=root/'cache/graph2token_protocol' if seed==6 else Path('/root/.cache/gift-study/formal-protocol'),
    output_dir=leaf,datasets=[dataset],few_shot=128,runseed=seed,data_root=Path('/root/.cache/gift-study/property_data'),
    model_name_or_path='haitengzhao/gimlet',tokenizer_name='t5-small',adapter_dim=64)
_,plans=prepare(args)
plan,=plans
cmd=plan['command']; cmd[cmd.index('--output_result_to_file')+1]=str(leaf/'results.csv')
cmd.append('--disable_tqdm')
(leaf/'plan.json').write_text(json.dumps(dict(arm=arm,plan=plan),indent=2)+'\n')
import torch
from torch import nn
import numpy as np
import basic_pipeline
import model as factory
from model.GIFT.adapter import BottleneckAdapter

def log(row):
    with (leaf/'audit.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
def digest(items):
    h=hashlib.sha256()
    for name,t in items:
        h.update(name.encode()); h.update(memoryview(t.detach().cpu().contiguous().numpy()).cast('B'))
    return h.hexdigest()

class EncoderAdapters(nn.ModuleList):
    enabled=True
    def forward(self,h):
        # GIFT's training code still collects exactly these parameters.
        return h
def apply_after(bank,i):
    def hook(layer, inputs, output):
        if bank.enabled: return (bank[i](output[0]),)+output[1:]
    return hook

original_load=factory.get_model
def load(*a,**kw):
    model=original_load(*a,**kw)
    original=model.decoder_adapter
    assert not model.config.tie_word_embeddings and model.config.rescale_lm_head
    assert not any(p.requires_grad for p in model.decoder.parameters())
    log(dict(kind='initial',base_sha=digest((n,t) for n,t in model.named_parameters() if not n.startswith('decoder_adapter.')),
             rng_sha=digest([('cpu',torch.get_rng_state())]),adapter_sha=digest(original.named_parameters())))
    if not at_decoder:
        layers=list(model.encoder.block)
        if arm=='gift_enc_last': layers=layers[-1:]
        with torch.random.fork_rng(devices=[]):
            bank=EncoderAdapters([BottleneckAdapter(model.model_dim,64).to(original.up.weight) for _ in layers[:-1]]+[original])
        model.decoder_adapter=bank
        for i,layer in enumerate(layers): layer.register_forward_hook(apply_after(bank,i))
    adapter_ids.clear()
    adapter_ids.update(id(p) for p in model.decoder_adapter.parameters())
    count=sum(p.numel() for p in model.decoder_adapter.parameters())
    assert count==(402816 if arm=='gift_enc6' else 67136)
    log(dict(kind='tuning',adapter_parameters=count,head_tied=False))
    return model
adapter_ids=set()
factory.get_model=load
if arm=='gift_dec_slowlr':
    native_init=torch.optim.Adam.__init__
    def adam_init(self,groups,*a,**kw):
        matched=0
        for g in groups:
            ps=list(g['params'])
            g['params']=ps
            if set(map(id,ps))==adapter_ids:
                assert g['lr']==.01
                g['lr']=.001
                matched+=1
        assert matched==1
        log(dict(kind='intervention',adapter_lr=.001,group_lrs=[g['lr'] for g in groups]))
        native_init(self,groups,*a,**kw)
    torch.optim.Adam.__init__=adam_init
evaluate=basic_pipeline.eval_result
def paired(model,loader,*a):
    bank=model.decoder_adapter
    modules=[bank] if at_decoder else list(bank)
    features=[]
    first=[False]
    def decoding(_,inputs,kwargs):
        first[0]=kwargs.get('past_key_values') is None
    def capture(_,inputs,features_out):
        if not at_decoder or first[0]:
            idx=0 if at_decoder else -1
            features.append(features_out[:,idx].detach().gt(0).float().mean().item())
    hooks=[m.activation.register_forward_hook(capture) for m in modules]
    if at_decoder: hooks.append(model.decoder.register_forward_pre_hook(decoding,with_kwargs=True))
    start=(torch.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate())
    try: on=evaluate(model,loader,*a)
    finally:
        for h in hooks: h.remove()
    after=(np.random.get_state(),random.getstate())
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.set_rng_state(start[0]); torch.cuda.set_rng_state(start[1])
            np.random.set_state(start[2]); random.setstate(start[3])
            if at_decoder: model.decoder_adapter=None
            else: bank.enabled=False
            off=evaluate(model,loader,*a)
    finally:
        if at_decoder: model.decoder_adapter=bank
        else: bank.enabled=True
        np.random.set_state(after[0]); random.setstate(after[1])
    assert np.array_equal(on[2],off[2])
    delta=on[3].ravel()-off[3].ravel()
    log(dict(kind='eval',on=on[0]['score'],off=off[0]['score'],n=len(delta),shift_mean=float(delta.mean()),
             shift_sd=float(delta.std()),active_probe_by_layer=np.array(features).reshape(-1,len(modules)).mean(axis=0).tolist()))
    return on
basic_pipeline.eval_result=paired
sys.argv=cmd[1:]
runpy.run_path(str(root/'downstream_test.py'),run_name='__main__')
with (leaf/'results.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==1 and rows[0]['protocol_sha256']==plan['manifests'][0]['protocol_sha256']
assert int(rows[0]['epoch'])==60
(leaf/'done').write_text('ok\n')
