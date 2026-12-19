"""Extrapolate wall-time from actual completed work without reading model scores."""
import csv
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
def group(task):
    return task if task in ('freesolv','esol','bbbp','bace','hiv') else 'tox21'
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fastpaths',action='store_true',help='Use post-equivalence-check timings for neural arms')
    args=ap.parse_args()
    results=[]
    for p in (BASE/'results/formal').glob('*/result.json'):
        r=json.loads(p.read_text()); c=r['config']
        if r.get('reused_from'):continue
        if args.fastpaths and c['arm']!='H' and not (p.parent/'implementation.json').exists():continue
        results.append(dict(arm=c['arm'],task_group=group(c['task']),budget=c['budget'],seconds=r['elapsed_seconds'],
                       trainvalid=r.get('train_validation_seconds',r.get('train_seconds')),
                       test=r.get('evaluation_seconds',{}).get(c['instruction'],0),peak=r.get('peak_cuda_bytes')))
    data=pd.DataFrame(results)
    observed=data.groupby(['task_group','arm','budget'])[['seconds','trainvalid','test','peak']].median()
    observed['n']=data.groupby(['task_group','arm','budget']).size()
    dest=BASE/'results/logs'
    suffix='-fastpaths' if args.fastpaths else ''
    observed.to_csv(dest/f'observed-resources{suffix}.csv')
    index=pd.read_csv(BASE/'manifests/runs.csv',dtype={'batch':str}).fillna('')
    index=index[index.reuse=='']
    # When an arm has no timing yet, use the observed median of a comparable
    # branch; all neural measurements here include contention on the shared GPU.
    proxy={'A':'B','F':'E','G':'B','B':'B','C':'C','D':'D','E':'E','H':'H'}
    records=[]
    for (stage,task,arm,q),g in index.groupby(['batch','task','arm','budget']):
        ds=group(task);main_q=128 if ds in ('freesolv','esol') else 64
        ref=(ds,arm,q)
        if ref not in observed.index:ref=(ds,proxy[arm],main_q)
        if ref not in observed.index:raise ValueError(f'missing timing for {ref}')
        r=observed.loc[ref]
        # Three validation forwards and a test pass are approximately fixed.
        fit=max(0.,r.trainvalid-3*r.test)
        fixed=r.seconds-fit
        seconds=(fixed+fit*(q/main_q))*len(g) if ref[2]!=q else r.seconds*len(g)
        records.append(dict(stage=stage,task=task,arm=arm,budget=q,planned_fits=len(g),median_reference_s=r.seconds,
                         timing_arm=ref[1],timing_budget=ref[2],timed_fits=int(r.n),estimated_process_seconds=seconds))
    df=pd.DataFrame(records)
    df.to_csv(dest/f'resource-estimate{suffix}.csv',index=False)
    a=df[df.arm!='H'].groupby('stage').estimated_process_seconds.sum()/7200
    print('Approximate single-GPU wall hours with two concurrent worker processes')
    print(a.to_string())
    print('Total',a.sum(),'hours, excluding fixed-weight inference and final checks.')
    print('GPU timings reflect current concurrency, graph preprocessing speed and data locality. Model scores were not used.')
if __name__=='__main__':main()
