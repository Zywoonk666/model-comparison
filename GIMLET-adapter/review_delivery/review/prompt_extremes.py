"""Fixed-question refits on the 16- and 256-label Tox21 supports.

Run from the repository used for the completed 6.4 budgets. The training
entry point is unchanged. Every new row links to its saved correct-question fit.
"""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import argparse,csv,json
HERE=Path(__file__).resolve().parent
STUDY=Path.cwd()/'bib_revision'
if not STUDY.is_dir():STUDY=HERE.parent/'GIMLET-adapter/bib_revision'
OUT=HERE/'extra/prompt'
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def design():
    m=STUDY/'manifests'
    rows=read(m/'runs.csv')
    mapping={r['assay']:r for r in read(m/'tox21_reviewed_mapping.csv')}
    assert len(mapping)==12 and set(x['correct'] for x in mapping.values())==set(x['permutation'] for x in mapping.values())
    assert len({x['neutral'] for x in mapping.values()})==1
    current=digest(m/'training-source-fastpaths.json')
    jobs=[]
    for r in rows:
        if r['batch']!='6.4' or r['task'] not in mapping or r['arm'] not in ['B','E'] or r['budget'] not in ['8','128']:continue
        q=mapping[r['task']]
        assert r['instruction']=='correct' and not r['reuse'] and r['key'].endswith('_correct')
        assert r['t']=={'B':'7','E':'5'}[r['arm']] and len({q[k] for k in ['correct','neutral','permutation']})==3
        for version in ['neutral','permutation']:
            jobs.append(dict(task=r['task'],arm=r['arm'],split=r['split'],seed=r['seed'],budget=r['budget'],
                        t=r['t'],instruction=version,reference=r['key'],key=r['key'][:-7]+version,
                        support=str(2*int(r['budget'])),data_sha=r['data_sha'],source_sha=current))
    keys={r['key'] for r in jobs}
    assert len(jobs)==len(keys)==1440 and keys.isdisjoint(r['key'] for r in rows)
    return jobs
def planned():
    p=OUT/'runs.csv'
    rows=read(p)
    assert rows==design()
    return rows
def execute(j):
    from bib_revision import run
    from bib_revision.analysis import check_saved
    folder=OUT/'runs'/j['key']
    if (folder/'checked.json').is_file() and (folder/'result.json').is_file():return
    v=j['instruction']
    name=j['key']
    print(datetime.now(timezone.utc).isoformat(),'Start',name,flush=True)
    ref=run.read_json(STUDY/'results/formal'/j['reference']/'config.json')
    assert ref['instruction']=='correct' and ref['n_train']==int(j['support'])
    folder.mkdir(parents=True,exist_ok=True)
    run.save_json(folder/'implementation.json',dict(source_sha=j['source_sha'],base=j['reference'],extension_sha=digest(Path(__file__))))
    result=run.fit(j['task'],j['arm'],int(j['split']),int(j['seed']),int(j['budget']),int(j['t']),v,60,folder,test=True)
    cfg=result['config']
    assert {k for k in set(cfg)|set(ref) if cfg.get(k)!=ref.get(k)}=={'train_prompt','instruction'}
    assert len(result['validation'])==3
    for x in result['validation']:
        check_saved.compare(check_saved.verify_file(folder/('valid-%d.csv.gz'%x['epoch']),cfg,'valid'),x['metrics'])
    check_saved.compare(check_saved.verify_file(folder/('test-'+v+'.csv.gz'),cfg,'test'),result['test'][v])
    run.save_json(folder/'checked.json',dict(reference=j['reference'],version=v,n=cfg['n_test'],support_sha=cfg['support_sha']))
    print(datetime.now(timezone.utc).isoformat(),'Done',name,flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',required=True,choices=['plan','verify','fit'])
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--limit',type=int)
    opt=ap.parse_args()
    if opt.kind=='plan':
        OUT.mkdir(exist_ok=True,parents=True)
        rows=design()
        with (OUT/'runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    rows=planned()
    print(len(rows),'planned',digest(OUT/'runs.csv'),flush=True)
    if opt.kind=='fit':
        from bib_revision import run,matrix
        assert matrix.snapshot()==run.read_json(STUDY/'manifests/training-source-fastpaths.json')
        for job in rows[opt.shard::opt.workers][:opt.limit]:execute(job)
if __name__=='__main__':main()
