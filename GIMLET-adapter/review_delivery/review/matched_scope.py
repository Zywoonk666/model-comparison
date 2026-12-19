"""Supplement a nominally matched control by matching the reachable projection sets.

The primary implementation is imported without editing it. The supplementary
run directory and scope metadata distinguish these fits from F.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, json

HERE = Path(__file__).resolve().parent
OUT = HERE/'extra/matched'
STUDY = Path.cwd()/'bib_revision'
if not STUDY.is_dir():
    STUDY = HERE.parent/'GIMLET-adapter/bib_revision'


def design():
    source = STUDY/'manifests'
    with (source/'runs.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['batch']=='6.2' and r['arm']=='F']
    sha = hashlib.sha256((source/'training-source-fastpaths.json').read_bytes()).hexdigest()
    jobs = []
    for r in rows:
        assert r['t']=='5' and r['instruction']=='correct' and not r['reuse']
        assert r['budget']==('128' if r['task'] in ('esol','freesolv') else '64')
        jobs.append(dict(task=r['task'],arm='F',scope='restricted',split=r['split'],seed=r['seed'],
                    budget=r['budget'],t='5',instruction='correct',reference=r['key'],
                    key=r['key'].replace('_F_', '_F-restricted_'),data_sha=r['data_sha'],source_sha=sha))
    assert len(jobs)==len({r['key'] for r in jobs})==255
    return jobs


def planned():
    with (OUT/'runs.csv').open(newline='') as f:jobs=list(csv.DictReader(f))
    assert jobs==design()
    return jobs


def execute(job):
    from bib_revision import run, variants
    from bib_revision.analysis import check_saved
    from bib_revision.training import train_epoch
    import torch
    folder=OUT/'runs'/job['key']
    if (folder/'result.json').exists() and (folder/'checked.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    print(datetime.now(timezone.utc).isoformat(),'Start',job['key'],flush=True)
    record=dict(scope='F-restricted',base=job['reference'],source_sha=job['source_sha'],
                extension_sha=run.file_sha(Path(__file__)))
    frozen={}; initial={}; probes=[]
    t=job['task']; s=int(job['split']); j=int(job['seed']); q=int(job['budget'])
    probe=t in ('freesolv','NR-AR') and s==101 and j==5

    def factory(arm,first,tokenizer,seed,device):
        assert (arm,first)==('F',5)
        net,opt=variants.make_model(arm,first,tokenizer,seed,device)
        block=net.encoder.block[-1]
        freeze=(block.layer[0].SelfAttention.q,block.layer[1].DenseReluDense)
        excluded={id(p) for m in freeze for p in m.parameters()}
        for name,p in net.named_parameters():
            if id(p) in excluded:
                assert p.requires_grad
                p.requires_grad_(False)
                frozen[name]=p
                initial[name]=p.detach().clone()
        for g in opt.param_groups:g['params']=[p for p in g['params'] if p.requires_grad]
        record.update(frozen={name:p.numel() for name,p in frozen.items()},
                      updated=sum(p.numel() for p in net.parameters() if p.requires_grad),
                      rates=[g['lr'] for g in opt.param_groups])
        assert len(frozen)==3 and sum(record['frozen'].values())==2359296
        assert record['updated']==31780224 and record['rates']==[.01,.0001]
        run.save_json(folder/'implementation.json',record)
        return net,opt

    def epoch(net,batches,opt,accumulation,audit=None):
        if not probe or len(probes)>=3:
            return train_epoch(net,batches,opt,accumulation,audit)
        def inspect(model):
            if audit:audit(model)
            g=variants.gradient_inventory(model)
            probes.append(dict(step=len(probes)+1,nonzero=sum(z['nonzero'] for z in g.values()),
                tensor_active=sum(z['size'] for z in g.values() if z['nonzero'])))
        return train_epoch(net,batches,opt,accumulation,inspect)

    run.make_model=factory
    run.train_epoch=epoch
    try:
        d=run.fit(t,'F',s,j,q,5,'correct',60,folder,test=True)
    finally:
        run.make_model=variants.make_model
        run.train_epoch=train_epoch
    assert all(p.grad is None and torch.equal(p,initial[name]) for name,p in frozen.items())
    assert d['trainable']==record['updated']
    ref=run.read_json(STUDY/'results/formal'/job['reference']/'result.json')
    assert d['config']==ref['config']
    assert len(probes)==(3 if probe else 0)
    if probe:
        for item in d['validation']:
            scores=check_saved.verify_file(folder/('valid-'+str(item['epoch'])+'.csv.gz'),d['config'],'valid')
            check_saved.compare(scores,item['metrics'])
        check_saved.compare(check_saved.verify_file(folder/'test-correct.csv.gz',d['config'],'test'),d['test']['correct'])
    run.save_json(folder/'checked.json',dict(unchanged=True,probes=probes))
    print(datetime.now(timezone.utc).isoformat(),'Done',job['key'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['plan','verify','fit'],required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--limit',type=int)
    opts=p.parse_args()
    if opts.kind=='plan':
        OUT.mkdir(exist_ok=True,parents=True)
        jobs=design()
        with (OUT/'runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=jobs[0]);w.writeheader();w.writerows(jobs)
    jobs=planned()
    print(len(jobs),'planned',hashlib.sha256((OUT/'runs.csv').read_bytes()).hexdigest(),flush=True)
    if opts.kind=='fit':
        from bib_revision import matrix,run
        assert matrix.snapshot()==run.read_json(STUDY/'manifests/training-source-fastpaths.json')
        for job in jobs[opts.shard::opts.workers][:opts.limit]:execute(job)


if __name__=='__main__':main()
