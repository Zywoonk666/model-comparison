"""Run the native GIFT trainer, synchronizing common weights and per-task RNG with full GIFT."""
import hashlib
import json
import os
import pickle
import random
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

gift=Path('/root/model-comparison/GIFT')
work=Path(__file__).resolve().parent
stage,ds,seed_text=sys.argv[1:]; seed=int(seed_text)
stages={'full':(True,True,True),'no_ot':(False,True,True),'no_ot_gem':(False,False,True),'no_ot_gem_relax':(False,False,False)}
ot,gem,relax=stages[stage]
leaf=work/'raw'/stage/ds/f'seed{seed}'
leaf.mkdir(parents=True,exist_ok=True)
assert not (leaf/'result.csv').exists()
sync=work/'init'/ds/f'seed{seed}'; sync.mkdir(parents=True,exist_ok=True)
os.chdir(gift);sys.path.insert(0,str(gift))
from run_gimlet_baseline import prepare
args=SimpleNamespace(repo=gift,variant='gift_adapter',protocol_dir=gift/'cache/graph2token_protocol' if seed==6 else Path('/root/.cache/gift-study/formal-protocol'),
    output_dir=leaf,datasets=[ds],few_shot=128,runseed=seed,data_root=Path('/root/.cache/gift-study/property_data'),model_name_or_path='haitengzhao/gimlet',tokenizer_name='t5-small',adapter_dim=64)
_,[plan]=prepare(args)
cmd=plan['command']
for flag,value in [('use_ot_alignment',ot),('use_graph_expert',gem),('use_progressive_mask',relax),('output_result_to_file',leaf/'result.csv')]:
    cmd[cmd.index('--'+flag)+1]=str(value)
cmd.append('--disable_tqdm')
(leaf/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')

import numpy as np
import torch
import model as factory
from model.GIFT.GIMLETEncoderStack import GIMLETEncoderStack
from model.GIFT.GraphExpertEncoderLayer import GraphExpertEncoderLayer

def audit(item):
    with (leaf/'audit.jsonl').open('a') as f: f.write(json.dumps(item)+'\n')
def digest(items):
    h=hashlib.sha256()
    for name,t in items:
        h.update(name.encode());h.update(memoryview(t.detach().cpu().contiguous().numpy()).cast('B'))
    return h.hexdigest()
def atomic_save(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: pickle.dump(obj,f,protocol=4)
    tmp.replace(path)
def load_ref(p):
    deadline=time.monotonic()+3600
    while not p.is_file():
        if time.monotonic()>deadline: raise TimeoutError(p)
        time.sleep(1)
    with p.open('rb') as f: return pickle.load(f)
def cpu_bytes(): return torch.get_rng_state().numpy().tobytes()
def rng_tensor(data): return torch.from_numpy(np.frombuffer(data,dtype='uint8').copy())
seq=-1
native_adapters=GIMLETEncoderStack.add_adapters
def init_adapters(self,width):
    path=sync/f'{seq}-before-adapters.pkl'
    if stage=='full': atomic_save(path,cpu_bytes())
    else: torch.set_rng_state(rng_tensor(load_ref(path)))
    return native_adapters(self,width)
GIMLETEncoderStack.add_adapters=init_adapters

model_class=factory.GraphT5TransformerForConditionalGeneration
pretrained=model_class.from_pretrained
def load_pretrained(cls,*a,**k):
    model=pretrained(*a,**k)
    audit(dict(kind='pretrained',seq=seq,sha=digest(model.named_parameters())))
    return model
model_class.from_pretrained=classmethod(load_pretrained)
native_load=factory.get_model
def build(*a,**k):
    global seq
    seq+=1
    path=sync/f'{seq}-task-start.pkl'
    if stage=='full':
        atomic_save(path,(cpu_bytes(),torch.cuda.get_rng_state().numpy().tobytes(),np.random.get_state(),random.getstate()))
    else:
        cpu,cuda,np_state,py_state=load_ref(path)
        torch.set_rng_state(rng_tensor(cpu));torch.cuda.set_rng_state(rng_tensor(cuda))
        np.random.set_state(np_state);random.setstate(py_state)
    model=native_load(*a,**k)
    enc=model.encoder
    assert (enc.use_ot_alignment,enc.use_graph_expert,enc.use_progressive_mask)==(ot,gem,relax)
    assert enc.use_projector and enc.graph_encoder.args.maskt2g and len(enc.adapters)==len(enc.block)==6
    assert all(isinstance(b,GraphExpertEncoderLayer)==gem for b in enc.block)
    assert model.lm_head.weight is not model.shared.weight and not any(p.requires_grad for p in model.decoder.parameters())
    audit(dict(kind='init',seq=seq,flags=[ot,gem,relax],backbone=type(enc.block[0]).__name__,
        adapters=digest(enc.adapters.named_parameters()),projector=digest(enc.graph_projector.named_parameters()),
        head=digest(model.lm_head.named_parameters()),cpu_rng=hashlib.sha256(cpu_bytes()).hexdigest(),
        gpu_rng=digest([('rng',torch.cuda.get_rng_state())])))
    if seq:
        g_len=[]
        def batch(m,ins,kw):
            batch_hook.remove(); assert m.training
            graph=kw['graph']; g_len.append(graph.x.shape[1]+1)
            fields=[(n,kw[n]) for n in ('input_ids','attention_mask','labels')]+[('graph',graph.x)]
            audit(dict(kind='first_batch',seq=seq,sha=digest(fields)))
        batch_hook=model.register_forward_pre_hook(batch,with_kwargs=True)
        def observe(i):
            def before_block(m,ins,kw):
                hooks[i].remove()
                bias=kw['position_bias'][0,:,0,g_len[0]]
                blocked=torch.isneginf(bias).all().item()
                assert blocked==(i<4 or not relax),(i,bias)
                assert blocked or torch.isfinite(bias).all()
                audit(dict(kind='mask',seq=seq,layer=i,blocked=blocked))
            return before_block
        hooks=[b.register_forward_pre_hook(observe(i),with_kwargs=True) for i,b in enumerate(enc.block)]
    return model
factory.get_model=build
sys.argv=cmd[1:]
runpy.run_path(str(gift/'downstream_test.py'),run_name='__main__')
assert seq==(12 if ds=='tox21' else 1)
(leaf/'done').write_text('ok\n')
