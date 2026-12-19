"""Run the already implemented fit on a different, frozen set of input IDs.

Execute from GIMLET-adapter using the primary Linux environment. The forest
continues to read the original fingerprint input (canonical molecule index).
"""
import argparse,hashlib,csv,json,time,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from bib_revision import run,prepare,matrix
from bib_revision.tasks import ROOT,REG,ASSAYS,dataset
from bib_revision.analysis import check_saved
from bib_revision.variants import DEFAULT_T

COVER=Path(__file__).resolve().parent/'extra/coverage'
def utc():return datetime.now(timezone.utc).isoformat()
def readjobs():
    with (COVER/'runs.csv').open() as f:return list(csv.DictReader(f))
def verify():
    digests=run.read_json(COVER/'manifest_hashes.json')
    for path,value in digests.items():assert run.file_sha(COVER/path)==value,path
    manifest=ROOT/'manifests/training-source-fastpaths.json'
    assert matrix.snapshot()==run.read_json(manifest)
    jobs=readjobs()
    assert len(jobs)==len(set(j['output'] for j in jobs))==1260
    assert set(r['source_sha'] for r in jobs)=={run.file_sha(manifest)}
    for name,sc in [('empty',''),('benzene','c1ccccc1')]:
        m=COVER/name/'manifests'
        for ds in ['freesolv','esol','tox21']:
            with (ROOT/'manifests'/f'{ds}_molecules.csv').open() as f: molecules=list(csv.DictReader(f))
            expected={int(r['molecule_id']) for r in molecules if r['scaffold']==sc}
            parts=run.read_json(m/f'{ds}_splits.json')
            prev=run.read_json(ROOT/'manifests'/f'{ds}_splits.json')
            for s,p in parts.items():
                assert p['valid']==prev[s]['valid'] and set(p['test'])==expected
                assert set(p['train'])==set(prev[s]['train'])-expected
                assert not expected.intersection(prev[s]['test']+prev[s]['valid'])
            for t in (ASSAYS if ds=='tox21' else [ds]):
                q=128 if t in REG else 64
                labels=run.read_json(m/f'{t}_labels.json')
                assert labels==run.read_json(ROOT/'manifests'/f'{t}_labels.json')
                y={int(i):v for i,v in labels.items()}
                supports=run.read_json(m/f'{t}_support.json')
                for s,part in parts.items():
                    for seed in prepare.SEEDS:
                        a=prepare.support(part['train'],y,t,q,seed)
                        assert len(a)==128 and a==supports[f'{s}-{seed}-{q}']
    print(utc(),'Checked native sampler against 420 locked supports, test exclusion and source snapshot.',flush=True)

def fitjob(j):
    # Only the manifest root changes. The standard preprocessing, optimizer,
    # evaluation code and any graph or fingerprint cache remain unchanged.
    run.ROOT=check_saved.ROOT=COVER/j['group']
    leaf=COVER/j['output']
    if (leaf/'result.json').exists():return
    print(utc(),'Start',j['output'],flush=True)
    t=j['task'];a=j['arm'];q=int(j['budget'])
    s=int(j['split']);seed=int(j['seed'])
    run.fit(t,a,s,seed,q,DEFAULT_T.get(a),'correct',60,leaf,test=True,keep=False,smoke=False)
    rec=run.read_json(leaf/'result.json')
    c=rec['config']
    assert all(str(c[k])==j[k] for k in ['task','arm','budget','seed','split','support_sha','n_train','n_test','n_valid','data_sha'])
    assert c['t']==(int(j['t']) if j['t'] else None)
    for candidate in rec['validation']:
        ep=candidate['epoch']
        path=leaf/('valid.csv.gz' if ep is None else f'valid-{ep}.csv.gz')
        check_saved.compare(check_saved.verify_file(path,c,'valid'),candidate['metrics'])
    check_saved.compare(check_saved.verify_file(leaf/'test-correct.csv.gz',c,'test'),rec['test']['correct'])
    print(utc(),'Verified',j['output'],round(rec['elapsed_seconds'],3),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['verify','gpu','cpu'],required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.kind=='verify':verify();return
    assert matrix.snapshot()==run.read_json(ROOT/'manifests/training-source-fastpaths.json')
    jobs=[j for j in readjobs() if (j['arm']=='H')==(a.kind=='cpu')]
    for job in jobs[a.shard::a.workers][:a.limit]:fitjob(job)
if __name__=='__main__':main()
