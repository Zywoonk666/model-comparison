"""Triggered comparison with a standardized scalar output at decoder position zero."""
import csv
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from ..run import RunData,read_json,save_json,record_scores,tokenizer,checkpoint,restore
from ..tasks import ROOT,REG
from ..training import train_epoch
from ..variants import make_model
from ..prepare import SPLITS,SEEDS
from .check_saved import verify_file,compare
from .tables import interval

class ScalarOutput(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.readout=nn.Linear(base.config.d_model,1,device='cuda')
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
    def forward(self,input_ids,graph,attention_mask,labels=None,use_cache=False):
        enc=self.base.encoder(input_ids=input_ids,graph=graph,attention_mask=attention_mask,return_dict=True)
        dec=self.base.decoder(input_ids=torch.zeros((len(input_ids),1),device=input_ids.device,dtype=torch.long),
                encoder_hidden_states=enc.last_hidden_state,encoder_attention_mask=attention_mask,
                use_cache=False,return_dict=True)
        pred=self.readout(dec.last_hidden_state[:,0,:])
        return SimpleNamespace(prediction=pred,loss=None if labels is None else (pred-labels).square().mean())

class ScalarBatches:
    def __init__(self,data,ids,scale):
        self.data,self.ids,self.scale=data,ids,scale
    def __len__(self):return (len(self.ids)+15)//16
    def __iter__(self):
        for start in range(0,len(self.ids),16):
            ids=self.ids[start:start+16]
            b=self.data.batch(ids,'correct',False)
            y=[(self.data.labels[i]-self.data.fallback)/self.scale for i in ids]
            b['labels']=torch.tensor(y,dtype=torch.float32,device='cuda').reshape(-1,1)
            yield b

@torch.no_grad()
def evaluate(model,data,ids,scale):
    model.eval();rows=[]
    for start in range(0,len(ids),16):
        chunk=ids[start:start+16]
        pred=(model(**data.batch(chunk,'correct',False)).prediction.reshape(-1)*scale+data.fallback).tolist()
        rows.extend(dict(molecule_id=i,truth=data.labels[i],prediction=v,raw=str(v),parsed=v,status='ok',fallback=data.fallback)
                    for i,v in zip(chunk,pred))
    return rows

def fit_scalar(task,arm,split,seed,out):
    start=time.monotonic()
    data=RunData(task,split,seed,128)
    base,opt=make_model(arm,7 if arm=='B' else 5,tokenizer(),seed,'cuda')
    net=ScalarOutput(base);opt.add_param_group(dict(params=net.readout.parameters(),lr=.01))
    scale=float(np.std([data.labels[i] for i in data.train]))
    if scale==0:scale=1.
    out.mkdir(parents=True,exist_ok=True);best=float('inf');state=None;epochs=[]
    rng=np.random.RandomState(seed);torch.manual_seed(seed)
    with (out/'epochs.jsonl').open('w') as log:
        for epoch in range(60):
            ids=rng.permutation(data.train).tolist()
            loss,updates=train_epoch(net,ScalarBatches(data,ids,scale),opt,8)
            log.write(json.dumps(dict(epoch=epoch,loss=loss,updates=updates))+'\n')
            if epoch in (19,39,59):
                m=record_scores(out,f'valid-{epoch}',evaluate(net,data,data.valid,scale),True)
                epochs.append(dict(epoch=epoch,metrics=m))
                if m['rmse']<best:
                    best,best_epoch,state=m['rmse'],epoch,checkpoint(net)
    restore(net,state)
    met=record_scores(out,'test-correct',evaluate(net,data,data.test,scale),True)
    save_json(out/'result.json',dict(task=task,arm=arm,split=split,seed=seed,support_sha=data.support_sha,
              support_mean=data.fallback,support_sd=scale,validation=epochs,selected_epoch=best_epoch,
              test=met,seconds=time.monotonic()-start))
def main():
    torch.backends.cuda.matmul.allow_tf32=True
    df=pd.read_csv(ROOT/'analysis/tables/dataset_runs.csv')
    reg=df[df.task.isin(REG)&df.arm.isin(['B','E'])&(df.budget==128)]
    reasons=[]
    if reg.parse_failures.sum()>0:reasons.append('At least one unparseable output in main-budget B/E regression.')
    for key,g in reg.groupby(['task','arm']):
        bias=g.groupby('split').bias.mean()
        if len(bias)==3 and (all(bias>0) or all(bias<0)):
            reasons.append('Same sign of mean bias across three splits: '+' '.join(key))
    parent=ROOT/'results/scalar';parent.mkdir(exist_ok=True)
    save_json(parent/'trigger.json',dict(reasons=reasons,planned_fits=60 if reasons else 0))
    if not reasons:return
    out=[]
    for task in ('freesolv','esol'):
        for split in SPLITS:
            for seed in SEEDS:
                for arm in 'BE':
                    leaf=parent/f'{task}_{arm}_{split}_{seed}'
                    if not (leaf/'result.json').exists():fit_scalar(task,arm,split,seed,leaf)
                    r=read_json(leaf/'result.json')
                    c=dict(task=task,split=split,seed=seed,budget=128,smoke=False)
                    for value in r['validation']:
                        compare(verify_file(leaf/f"valid-{value['epoch']}.csv.gz",c,'valid'),value['metrics'])
                    compare(verify_file(leaf/'test-correct.csv.gz',c,'test'),r['test'])
                    assert r['selected_epoch']==min(r['validation'],key=lambda v:v['metrics']['rmse'])['epoch']
                    original=reg[(reg.task==task)&(reg.arm==arm)&(reg.split==split)&(reg.seed==seed)].iloc[0]
                    out.append(dict(task=task,arm=arm,split=split,seed=seed,scalar_rmse=r['test']['rmse'],
                                    generative_rmse=original.rmse,scalar_minus_generative=r['test']['rmse']-original.rmse))
    comparison=pd.DataFrame(out);tab=ROOT/'analysis/tables'
    comparison.to_csv(tab/'scalar_head.csv',index=False)
    pairs=[]
    for (task,arm),g in comparison.groupby(['task','arm']):
        a=g.pivot(index='split',columns='seed',values='scalar_minus_generative').loc[list(SPLITS),list(SEEDS)]
        lo,hi=interval(a.values)
        pairs.append(dict(task=task,arm=arm,scalar_rmse=g.scalar_rmse.mean(),generative_rmse=g.generative_rmse.mean(),
                          delta=a.values.mean(),lower95=lo,upper95=hi))
    pd.DataFrame(pairs).to_csv(tab/'scalar_head_contrasts.csv',index=False)
if __name__=='__main__':main()
