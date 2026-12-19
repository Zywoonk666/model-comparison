"""Additional scalar runs using the original triggered readout, loader and objective.

Generate the manifest offline, then run from the project (PYTHONPATH=.).
The 60 existing B/E results remain in bib_revision/results/scalar.
"""
import argparse, csv, hashlib, itertools, json, time
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
EX=HERE/'extra/readout'
STUDY=Path.cwd()/'bib_revision'
if not STUDY.is_dir():
    STUDY=HERE.parent/'GIMLET-adapter/bib_revision'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp():
    return datetime.now(timezone.utc).isoformat()
def design():
    rows=[]
    head_src=sha(STUDY/'analysis/scalar.py')
    assert head_src==read(STUDY/'manifests/analysis-source.json')['sources']['analysis/scalar.py']
    for n in (128,16,32,64,256):
        for task,split,seed,arm in itertools.product(('freesolv','esol'),(101,202,303),range(5,10),'BCDE' if n==128 else 'BE'):
            t=5 if arm in 'CE' else 7
            name=f'{task}_{arm}_s{split}_r{seed}_n{n}_t{t}_correct'
            src=STUDY/'results/formal'/name
            c=read(src/'config.json')
            assert [c[k] for k in ('task','arm','split','seed','budget','t','epochs','instruction','smoke')]==[
                task,arm,split,seed,n,t,60,'correct',False]
            support=read(STUDY/f'manifests/{task}_support.json')[f'{split}-{seed}-{n}']
            assert hashlib.sha256(json.dumps(support).encode()).hexdigest()==c['support_sha']
            reuse=n==128 and arm in 'BE'
            if reuse:
                old=read(STUDY/f'results/scalar/{task}_{arm}_{split}_{seed}/result.json')
                assert old['support_sha']==c['support_sha']
            rows.append(dict(reference=name,task=task,arm=arm,split=str(split),seed=str(seed),budget=str(n),t=str(t),
                         scope='triggered' if reuse else 'additional',support_sha=c['support_sha'],data_sha=c['data_sha'],
                         scalar_source=head_src))
    assert len({r['reference'] for r in rows})==360 and sum(r['scope']=='triggered' for r in rows)==60
    return rows

def planned():
    with (EX/'runs.csv').open(newline='') as f:
        jobs=list(csv.DictReader(f))
    assert jobs==design()
    return jobs

def run(job):
    import numpy as np
    import torch
    from bib_revision.analysis.scalar import ScalarOutput, ScalarBatches, evaluate
    from bib_revision.analysis.check_saved import verify_file, compare
    from bib_revision.run import RunData, tokenizer, checkpoint, restore, record_scores, save_json
    from bib_revision.training import train_epoch
    from bib_revision.variants import make_model, DEFAULT_T

    assert job['scope']=='additional'
    folder=EX/'runs'/job['reference']
    if (folder/'result.json').exists():
        return
    folder.mkdir(parents=True,exist_ok=True)
    t,a=job['task'],job['arm']
    s,j,n,depth=(int(job[k]) for k in ('split','seed','budget','t'))
    assert DEFAULT_T[a]==depth
    start=time.monotonic()
    config=dict(task=t,arm=a,split=s,seed=j,budget=n,t=depth,epochs=60,smoke=False,
            instruction='correct',support_sha=job['support_sha'],data_sha=job['data_sha'],scalar_source=job['scalar_source'],
            extension_sha=sha(Path(__file__)),start=stamp())
    print(config['start'],'Start',job['reference'],flush=True)
    data=RunData(t,s,j,n)
    assert data.support_sha==config['support_sha'] and data.source_sha==config['data_sha']
    assert len(data.train)==n
    base,opt=make_model(a,depth,tokenizer(),j,'cuda')
    model=ScalarOutput(base)
    opt.add_param_group(dict(params=model.readout.parameters(),lr=.01))
    scale=float(np.std([data.labels[i] for i in data.train]))
    assert scale>0
    best=float('inf')
    candidates=[]
    rng=np.random.RandomState(j)
    torch.manual_seed(j)
    with (folder/'epochs.jsonl').open('w') as log:
        for epoch in range(60):
            ids=rng.permutation(data.train).tolist()
            loss,updates=train_epoch(model,ScalarBatches(data,ids,scale),opt,8)
            size=min(128,n)
            assert updates==[(size,size)]*(n//size)
            log.write(json.dumps(dict(epoch=epoch,loss=loss,updates=updates))+'\n')
            if epoch in (19,39,59):
                m=record_scores(folder,f'valid-{epoch}',evaluate(model,data,data.valid,scale),True)
                candidates.append(dict(epoch=epoch,metrics=m))
                if m['rmse']<best:
                    best,chosen,state=m['rmse'],epoch,checkpoint(model)
    restore(model,state)
    test=record_scores(folder,'test-correct',evaluate(model,data,data.test,scale),True)
    assert min(candidates,key=lambda r:r['metrics']['rmse'])['epoch']==chosen
    for candidate in candidates:
        file=folder/f"valid-{candidate['epoch']}.csv.gz"
        compare(verify_file(file,config,'valid'),candidate['metrics'])
    compare(verify_file(folder/'test-correct.csv.gz',config,'test'),test)
    dur=time.monotonic()-start
    save_json(folder/'result.json',dict(**config,validation=candidates,selected_epoch=chosen,support_mean=data.fallback,
              support_sd=scale,test=test,seconds=dur,finish=stamp()))
    print(stamp(),'Verified',job['reference'],round(dur,3),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['design','verify','fit'],default='verify')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--limit',type=int,default=None)
    a=p.parse_args()
    if a.kind=='design':
        EX.mkdir(parents=True,exist_ok=True)
        rows=design()
        with (EX/'runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    jobs=[r for r in planned() if r['scope']=='additional']
    assert len(jobs)==300
    print(len(jobs),'additional, 60 triggered. Pairing manifest SHA-256',sha(EX/'runs.csv'),flush=True)
    if a.kind=='fit':
        import torch
        torch.backends.cuda.matmul.allow_tf32=True
        for job in jobs[a.shard::a.workers][:a.limit]:
            run(job)
if __name__=='__main__':
    main()
