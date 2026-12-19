"""Generate deduplicated fits and run one deterministic shard of a batch."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from .tasks import ASSAYS,REG,ROOT,SINGLE,dataset,instruction
from .variants import DEFAULT_T,make_model
from .pilot import name
from .prepare import SEEDS,SPLITS,write_csv
from .run import RunData, read_json,save_json,fit,restore,tokenizer,file_sha,evaluate,evaluate_test,record_scores
import torch

TASKS=['freesolv','esol','bbbp','NR-AR','bace','hiv',*[x for x in ASSAYS if x!='NR-AR']]

def main_budget(task): return 128 if task in REG else 64

def rows():
    versions=read_json(ROOT/'manifests/data_versions.json')
    digest=file_sha(ROOT/'manifests/training-source-fastpaths.json')
    def job(stage,task,arm,split,seed,budget=None,t=None,version='correct',alias=''):
        budget=budget or main_budget(task)
        t=t if t is not None else DEFAULT_T.get(arm)
        key=name(task,arm,split,seed,budget,t,version)
        return dict(batch=stage,task=task,arm=arm,split=split,seed=seed,budget=budget,t=t,instruction=version,
          key=key,reuse=alias,source_sha=digest,data_sha=versions[dataset(task)]['sha256'],
          result=f'results/formal/{alias or key}/result.json')
    for stage,arms in [('6.1','BCDE'),('6.2','AFGH')]:
        for split in SPLITS:
            for seed in SEEDS:
                for task in TASKS:
                    for arm in arms:
                        yield job(stage,task,arm,split,seed)
    # Complete the development split before additional splits.
    for split in SPLITS:
        for seed in SEEDS:
            for task in TASKS:
                for arm,closed in [('C','B'),('E','D')]:
                    for t in (1,3,5,7,2,4,6):
                        alias=''
                        if t in (5,6,7):
                            alias=name(task,arm if t==5 else closed,split,seed,main_budget(task),5 if t==5 else 7)
                        yield job('6.3',task,arm,split,seed,t=t,alias=alias)
    for tier in range(5):
        for split in SPLITS:
            for seed in SEEDS:
                for task in TASKS:
                    q=((16,64,128,32,256) if task in REG else (16,64,128,8,32))[tier]
                    for arm in 'ABCDE':
                        alias=name(task,arm,split,seed,q,DEFAULT_T[arm]) if q==main_budget(task) else ''
                        yield job('6.4',task,arm,split,seed,q,alias=alias)
    for split in SPLITS:
        for seed in SEEDS:
            for task in ASSAYS:
                for arm in 'BE':
                    seen={instruction(task):'correct'}
                    for version in ('neutral','historical_mapping','permutation'):
                        prompt=instruction(task,version)
                        alias=name(task,arm,split,seed,64,DEFAULT_T[arm],seen[prompt]) if prompt in seen else ''
                        seen.setdefault(prompt,version)
                        yield job('6.5',task,arm,split,seed,version=version,alias=alias)

def snapshot():
    paths=['bib_revision/'+n+'.py' for n in ('run','variants','tasks','training','metrics','prepare','forest')]
    paths+=['downstream_test.py','model/__init__.py','model/GIMLET/adapter.py','model/GIMLET/GIMLETEncoderStack.py',
            'model/GIMLET/GIMLETTransformerForConditionalGeneration.py','model/GIMLET/GraphExpertEncoderLayer.py',
            'model/graphormer/modules/graphormer_layers.py','dataloaders/graphormer_collator.py',
            'dataloaders/graphormer_transform.py','dataloaders/algos.pyx','bib_revision/manifests/protocol.md']
    paths.append('dataloaders/algos_limited.pyx')
    return {p:file_sha(ROOT.parent/p) for p in paths}

def manifest():
    dest=ROOT/'manifests'
    sources=snapshot()
    target=dest/'training-source-fastpaths.json'
    if read_json(target)!=sources:
        raise ValueError('training source changed; review run compatibility and version the manifest')
    grid=list(rows())
    original=file_sha(dest/'training-source.json')
    for r in grid:
        dst=ROOT/r['result']
        r['status']='reused' if r['reuse'] and dst.exists() else 'complete' if dst.exists() else 'planned'
        if dst.exists():
            version=dst.parent/'implementation.json'
            r['source_sha']=read_json(version)['source_sha'] if version.exists() else original
    write_csv(dest/'runs.csv',grid)
    print('planned unique fits',Counter(r['batch'] for r in grid if not r['reuse']),'aliases',Counter(r['batch'] for r in grid if r['reuse']),flush=True)

def reuse_pilot(pilot,out,r):
    import ast
    # Pilot was validation-only. Its fit, batching, model, optimizer and decoder must match.
    old=ROOT/'results/pilot/source'
    for f in ('training','variants','metrics','tasks'):
        assert file_sha(old/(f+'.py'))==file_sha(ROOT/(f+'.py'))
    def train_ast(path):
        return [ast.dump(n) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                and n.name not in {'evaluate_test','main'}]
    assert train_ast(old/'run.py')==train_ast(ROOT/'run.py')
    saved=read_json(pilot/'result.json')
    task=r['task']; data=RunData(task,r['split'],r['seed'],r['budget'])
    c=saved['config']
    assert not c['smoke'] and c['epochs']==60 and c['support_sha']==data.support_sha and c['data_sha']==r['data_sha']
    assert all(c[k]==r[k] for k in ('task','arm','split','seed','budget','t','instruction'))
    assert file_sha(Path(saved['checkpoint']))==saved['checkpoint_sha256']
    out.mkdir(parents=True,exist_ok=True)
    for p in [pilot/'config.json',pilot/'epochs.jsonl',*pilot.glob('valid-*.csv.gz')]:
        shutil.copy2(p,out/p.name)
    torch.backends.cuda.matmul.allow_tf32=True
    net,_=make_model(r['arm'],r['t'],tokenizer(),r['seed'],'cuda')
    restore(net,torch.load(saved['checkpoint'],map_location='cpu'))
    # The recovered selected weights must reproduce the recorded validation prediction values.
    actual=evaluate(net,data,data.valid,r['instruction'])
    from .metrics import score
    original=next(v['metrics'] for v in saved['validation'] if v['epoch']==saved['selected_epoch'])
    for k,v in score(actual,data.regression).items():
        assert v==original[k],(k,v,original[k])
    ts=time.monotonic()
    evaluate_test(net,data,out,saved,r['instruction'])
    saved.update(reused_from=str(pilot.relative_to(ROOT)),test_seconds=time.monotonic()-ts)
    save_json(out/'result.json',saved)

def budget_intervention(r):
    # Three paired scaffold splits at a single prespecified training seed.
    return (r['batch']=='6.4' and r['task'] in ASSAYS and r['arm'] in ('B','E')
            and r['budget'] in (8,128) and r['seed']==5 and not r['reuse'])

def run_batch(stage,shard,workers,kind,split=None,seed=None,limit=None):
    if snapshot()!=read_json(ROOT/'manifests/training-source-fastpaths.json'):
        raise ValueError('source differs from frozen run manifest')
    batch=[r for r in rows() if r['batch']==stage and not r['reuse'] and (kind=='all' or (r['arm']=='H')==(kind=='cpu'))]
    if split is not None:
        batch=[r for r in batch if r["split"]==split]
    if seed is not None:
        batch=[r for r in batch if r["seed"]==seed]
    for r in batch[shard::workers][:limit]:
        out=(ROOT/r['result']).parent
        if (out/'result.json').exists():
            continue
        pilot=ROOT/'results/pilot/pilot60'/r['key']
        now=datetime.now(timezone.utc).isoformat()
        print('Start',now,r['key'],flush=True)
        out.mkdir(parents=True,exist_ok=True)
        save_json(out/'implementation.json',dict(source_sha=r['source_sha'],
            snapshot='manifests/training-source-fastpaths.json',graph_check='results/pilot/path-prefix-equivalence.json'))
        if (pilot/'result.json').exists():
            reuse_pilot(pilot,out,r)
        else:
            keep=(r['task'] in ASSAYS and r['arm'] in 'BE' and r['batch']=='6.1') or (
                  r['split']==101 and r['seed']==5 and r['batch']=='6.1' and r['arm'] in 'BE') or budget_intervention(r)
            fit(r['task'],r['arm'],r['split'],r['seed'],r['budget'],r['t'],r['instruction'],60,out,True,keep)
        print('Done',r['key'],flush=True)

def fixed(shard,workers):
    group=[r for r in rows() if (r['batch']=='6.1' and r['task'] in ASSAYS and r['arm'] in 'BE') or budget_intervention(r)]
    for r in group[shard::workers]:
        out=(ROOT/r['result']).parent
        result=read_json(out/'result.json')
        leaf=ROOT/'results/semantics'/r['key']
        if (leaf/'result.json').exists():continue
        leaf.mkdir(parents=True,exist_ok=True)
        data=RunData(r['task'],r['split'],r['seed'],r['budget'])
        assert file_sha(Path(result['checkpoint']))==result['checkpoint_sha256']
        torch.backends.cuda.matmul.allow_tf32=True
        net,_=make_model(r['arm'],r['t'],tokenizer(),r['seed'],'cuda')
        restore(net,torch.load(result['checkpoint'],map_location='cpu'))
        summary={}
        seen={}
        for v in ('correct','paraphrase','neutral','historical_mapping','permutation'):
            text=instruction(r['task'],v)
            if text in seen:
                other=seen[text]
                shutil.copy2(leaf/f'test-{other}.csv.gz',leaf/f'test-{v}.csv.gz')
                summary[v]=summary[other]
            else:
                summary[v]=record_scores(leaf,f'test-{v}',evaluate(net,data,data.test,v),False)
                seen[text]=v
        assert summary['correct']==result['test']['correct']
        save_json(leaf/'result.json',dict(config=result['config'],checkpoint_sha256=result['checkpoint_sha256'],test=summary))
        print('Fixed',r['key'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['manifest','fixed','6.1','6.2','6.3','6.4','6.5'])
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--kind',choices=['all','cpu','gpu'],default='all')
    ap.add_argument('--split',type=int,choices=SPLITS,help='Run only this scaffold split.')
    ap.add_argument('--seed',type=int,choices=SEEDS,help='Run only this support seed.')
    ap.add_argument('--limit',type=int,help='Number of scheduled fit IDs to consider in this shard.')
    a=ap.parse_args()
    if a.stage=='manifest':manifest()
    elif a.stage=='fixed':fixed(a.shard,a.workers)
    else:run_batch(a.stage,a.shard,a.workers,a.kind,a.split,a.seed,a.limit)
