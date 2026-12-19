"""One paired study fit through the native GIMLET model and graph collator."""
import argparse
import csv
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from transformers import AutoTokenizer
from dataloaders import MoleculeDatasetSplitLabel
from dataloaders.graphormer_collator import collator_graph_data
from dataloaders.graphormer_transform import graphormer_data_transform_tensor
from .metrics import predict_text, regression_row, score
from .tasks import DATA,ROOT,SINGLE,ASSAYS,REG,dataset,instruction
from .training import train_epoch
from .variants import DEFAULT_T, make_model

def read_json(path):
    return json.loads(path.read_text())

def save_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def write_rows(path,rows):
    import gzip
    import io
    # Fixed timestamp also makes the compressed prediction files reproducible.
    with path.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

@lru_cache(maxsize=2)
def data_graph(ds):
    return MoleculeDatasetSplitLabel(str(DATA),ds)

@lru_cache(maxsize=768)
def graph(ds,i):
    row=data_graph(ds)[i]
    x=Data(x=row.x,edge_index=row.edge_index,edge_attr=row.edge_attr)
    return graphormer_data_transform_tensor(x,False,max_hops=5)

@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained('t5-small',local_files_only=True)

class RunData:
    def __init__(self,task,split,seed,budget):
        self.task=task
        self.ds=dataset(task)
        self.regression=task in REG
        m=ROOT/'manifests'
        self.labels={int(k):v for k,v in read_json(m/f'{task}_labels.json').items()}
        key=f'{split}-{seed}-{budget}'
        self.train=read_json(m/f'{task}_support.json')[key]
        pools=read_json(m/f'{self.ds}_splits.json')[str(split)]
        self.valid=[i for i in pools['valid'] if i in self.labels]
        self.test=[i for i in pools['test'] if i in self.labels]
        self.fallback=float(np.mean([self.labels[i] for i in self.train]))
        self.targets={}
        self.source_sha=read_json(m/'data_versions.json')[self.ds]['sha256']
        self.support_sha=hashlib.sha256(json.dumps(self.train).encode()).hexdigest()

    def set_tokens(self):
        tok=tokenizer()
        for i in self.train:
            y=self.labels[i]
            self.targets[i]=tok(str(round(y,2))).input_ids if self.regression else tok(
                'Yes' if y else 'No',add_special_tokens=False).input_ids

    def batch(self,ids,version,training):
        tok=tokenizer()
        prompt=encoded_prompt(self.task,version)
        x=collator_graph_data([graph(self.ds,i) for i in ids],multi_hop_max_dist=5)
        inp=prompt.expand(len(ids),-1)
        b=dict(graph=x.cuda(),input_ids=inp,attention_mask=torch.ones_like(inp))
        if training:
            targets=[self.targets[i] for i in ids]
            padded=[v+[-100]*(max(map(len,targets))-len(v)) for v in targets]
            b['labels']=torch.tensor(padded,device='cuda')
        return b

@lru_cache(maxsize=128)
def encoded_prompt(task,version):
    return tokenizer()(instruction(task,version),return_tensors='pt').input_ids.cuda()

class Batches:
    def __init__(self,data,ids,version,training,size):
        self.data,self.ids,self.version,self.training,self.size=data,ids,version,training,size
    def __len__(self):
        return (len(self.ids)+self.size-1)//self.size
    def __iter__(self):
        for start in range(0,len(self.ids),self.size):
            yield self.data.batch(self.ids[start:start+self.size],self.version,self.training)

@torch.no_grad()
def evaluate(net,data,ids,version):
    net.eval()
    tok=tokenizer()
    ids=sorted(ids,key=lambda i:int(data_graph(data.ds).slices['x'][i+1]-data_graph(data.ds).slices['x'][i]))
    rows=[]
    yn=tok(['Yes','No'],add_special_tokens=False).input_ids
    yes,no=yn[0][0],yn[1][0]
    for start in range(0,len(ids),16):
        chunk=ids[start:start+16]
        b=data.batch(chunk,version,False)
        if data.regression:
            strings=predict_text(net,tok,b)
            rows.extend(regression_row(i,s,data.labels[i],data.fallback) for i,s in zip(chunk,strings))
        else:
            dec=torch.zeros((len(chunk),1),dtype=torch.long,device='cuda')
            logits=net(**b,decoder_input_ids=dec,use_cache=False).logits[:,0,:]
            margins=(logits[:,yes]-logits[:,no]).tolist()
            rows.extend(dict(molecule_id=i,truth=data.labels[i],prediction=m) for i,m in zip(chunk,margins))
    return rows

def checkpoint(net):
    return {n:p.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad}

@torch.no_grad()
def restore(net,state):
    for n,p in net.named_parameters():
        if p.requires_grad:
            p.copy_(state[n])

def record_scores(out,name,rows,reg):
    write_rows(out/(name+'.csv.gz'),rows)
    return score(rows,reg)

def fit(task,arm,split,seed,budget,first,version,epochs,out,test=False,keep=False,smoke=False):
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    data=RunData(task,split,seed,budget)
    if smoke:
        data.train=data.train[:2]+data.train[-2:]
        data.valid=data.valid[:8] if data.regression else [next(i for i in data.valid if data.labels[i]==v) for v in (0,1)]
        data.fallback=float(np.mean([data.labels[i] for i in data.train]))
    config=dict(task=task,arm=arm,split=split,seed=seed,budget=budget,t=first,instruction=version,
        epochs=epochs,smoke=smoke,support_sha=data.support_sha,data_sha=data.source_sha,
        n_train=len(data.train),n_valid=len(data.valid),n_test=len(data.test),train_prompt=instruction(task,version))
    save_json(out/'config.json',config)
    if arm=='H':
        from .forest import fit_forest
        return fit_forest(data,config,out,test,start)
    data.set_tokens()
    torch.backends.cuda.matmul.allow_tf32=True
    net,opt=make_model(arm,first,tokenizer(),seed,'cuda')
    rng=np.random.RandomState(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    best=None; state=None; best_epoch=None; best_rows=None; candidates=[]
    observed={}
    def audit(model):
        if not observed:
            observed['has_nonzero_gradient']=any(p.grad is not None and p.grad.abs().max().item()>0 for p in model.parameters())
            assert observed['has_nonzero_gradient']
    head_before=net.lm_head.weight[0].detach().clone()
    train_start=time.monotonic()
    with (out/'epochs.jsonl').open('w') as log:
        for epoch in range(epochs):
            ids=rng.permutation(data.train).tolist()
            loss,updates=train_epoch(net,Batches(data,ids,version,True,16),opt,8,audit if epoch==0 else None)
            if epoch==0:
                assert not torch.equal(head_before,net.lm_head.weight[0]) and net.lm_head.weight[0].isfinite().all()
            row=dict(epoch=epoch,loss=loss,updates=updates)
            if epoch in (19,39,59) or epoch==epochs-1:
                rows=evaluate(net,data,data.valid,version)
                metrics=record_scores(out,f'valid-{epoch}',rows,data.regression)
                val=-metrics['rmse'] if data.regression else metrics['roc_auc']
                if val is None:
                    raise ValueError('single-class validation, selection undefined')
                candidates.append(dict(epoch=epoch,metrics=metrics))
                if best is None or val>best:
                    best,best_epoch,best_rows,state=val,epoch,rows,checkpoint(net)
                row['validation']=metrics
            log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
    restore(net,state)
    train_seconds=time.monotonic()-train_start
    result=dict(config=config,selected_epoch=best_epoch,validation=candidates,best_validation_score=best,
           peak_cuda_bytes=torch.cuda.max_memory_allocated(),train_validation_seconds=train_seconds,
           parameters=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    if keep:
        # Large reusable checkpoints live in the cache, with a content hash in the result index.
        target=Path(os.environ.get('BIB_CHECKPOINT_DIR',Path.home()/'.cache/gift-bib-revision/checkpoints'))/out.name
        target.mkdir(parents=True,exist_ok=True)
        path=target/'selected.pt'
        torch.save(state,path)
        result.update(checkpoint=str(path),checkpoint_sha256=file_sha(path))
    if test:
        evaluate_test(net,data,out,result,version)
    result['elapsed_seconds']=time.monotonic()-start
    save_json(out/'result.json',result)
    return result

def evaluate_test(net,data,out,result,version):
    versions=[version]
    result['test']={}
    for prompt in versions:
        ts=time.monotonic()
        rows=evaluate(net,data,data.test,prompt)
        result['test'][prompt]=record_scores(out,'test-'+prompt,rows,data.regression)
        result.setdefault('evaluation_seconds',{})[prompt]=time.monotonic()-ts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',required=True,choices=[*SINGLE,*ASSAYS])
    ap.add_argument('--arm',required=True,choices=list('ABCDEFGH'))
    ap.add_argument('--split',type=int,default=101)
    ap.add_argument('--seed',type=int,default=5)
    ap.add_argument('--budget',type=int)
    ap.add_argument('--t',type=int)
    ap.add_argument('--instruction',default='correct')
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--test',action='store_true')
    ap.add_argument('--keep',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    r=fit(a.task,a.arm,a.split,a.seed,a.budget or (128 if a.task in REG else 64),a.t or DEFAULT_T.get(a.arm),
          a.instruction,a.epochs,a.out,a.test,a.keep,a.smoke)
    print(a.out,r['elapsed_seconds'],flush=True)
if __name__=='__main__':
    main()
