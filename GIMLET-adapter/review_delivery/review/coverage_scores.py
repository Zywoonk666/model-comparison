"""Read raw outsize-group predictions, compare against independent labels and rank scores.
Each stress test has a single fixed test population. Its three partition summaries
reflect only differences between training and validation pools.
"""
from collections import defaultdict,Counter
from statistics import fmean
import csv,gzip,json,math
import numpy as np
from audit_inputs import OUT,M,ASSAYS,REG,SEEDS,SPLITS,load,sha,close,read_csv,write_csv,dump
from coverage_design import COVER,TASKS,GROUPS,digest,support
from paired import summary,mat,augment,OPEN
from rebuild import pools,parse,classification,regression,compare,unit_tests

def file_scores(path,t,y,expected,mu):
    with gzip.open(path,'rt',newline='') as f:rows=list(csv.DictReader(f))
    ids=[int(r['molecule_id']) for r in rows]
    assert len(rows)==len(set(ids)) and set(ids)==set(expected)
    assert all(float(r['truth'])==y[i] for i,r in zip(ids,rows))
    p=[float(r['prediction']) for r in rows]
    assert all(map(math.isfinite,p))
    truth=[y[i] for i in ids]
    if t not in REG:return classification(truth,p)
    invalid=0
    for v,r in zip(p,rows):
        pred=parse(r['raw'])
        assert close(mu,r['fallback'])
        if pred is None:
            assert r['status']=='invalid' and r['parsed']=='' and close(v,mu)
            invalid+=1
        else:assert r['status']=='ok' and pred==v==float(r['parsed'])
    return regression(truth,p,invalid)
def one(job,cohort,stat):
    t=job['task'];a=job['arm'];s=int(job['split']);j=int(job['seed']);q=int(job['budget']);g=job['group']
    folder=COVER/job['output'];rec=load(folder/'result.json'); c=rec['config']
    assert c==load(folder/'config.json')
    assert all(str(c[k])==job[k] for k in ('task','arm','split','seed','budget','instruction','support_sha','data_sha','n_train','n_valid','n_test'))
    assert c['t']==(OPEN[a] or None)
    y,parts,_=pools(t)
    test=cohort[g,'tox21' if t in ASSAYS else t]&set(y)
    assert test<=parts[s,'train']
    valid=parts[s,'valid'];train=parts[s,'train']-test
    ids=support(train,y,t,j)
    assert digest(ids)==c['support_sha'] and len(ids)==128 and set(ids).isdisjoint(test|valid|parts[s,'test'])
    mu=fmean(y[i] for i in ids)
    if a!='H':
        logs=(folder/'epochs.jsonl').read_text().splitlines()
        assert len(logs)==60
        for k,line in enumerate(logs):
            z=json.loads(line)
            assert z['epoch']==k and math.isfinite(z['loss']) and z['loss']>=0
            assert len(z['updates'])==1 and z['updates'][0][0]==128 and z['updates'][0][1]>=128
        stat['epochs']+=60
    candidates=rec['validation'];v=[]
    assert [r['epoch'] for r in candidates]==([19,39,59] if a!='H' else [None])
    for r in candidates:
        ep=r['epoch']
        p=folder/(f'valid-{ep}.csv.gz' if ep is not None else 'valid.csv.gz')
        met=file_scores(p,t,y,valid,mu)
        compare(met,r['metrics'],p)
        stat['candidate_outputs']+=met['n'];stat['invalid_validation']+=met.get('parse_failures',0)
        v.append((-met['rmse'] if t in REG else met['roc_auc'],ep))
    score,first=max(v,key=lambda z:z[0])
    assert close(score,rec['best_validation_score'])
    if first!=rec['selected_epoch']:
        assert close(score,next(x for x,ep in v if ep==rec['selected_epoch']))
        stat['numerical_ties']+=1
    p=folder/'test-correct.csv.gz'
    met=file_scores(p,t,y,test,mu);compare(met,rec['test']['correct'],p)
    stat['test_outputs']+=met['n'];stat['invalid_test']+=met.get('parse_failures',0)
    key=(g,t,a,s,j)
    stat['fits']+=1;stat['cpu' if a=='H' else 'gpu']+=1
    return dict(group=g,task=t,arm=a,split=s,seed=j,id=job['id'],output=job['output'],
                validation=score,epoch=rec['selected_epoch'],seconds=rec['elapsed_seconds'],**met)
def summarize(rows):
    cells=defaultdict(list)
    for r in rows:cells[r['group'],r['task'],r['arm']].append(r)
    means=[];effects=[];paired=[]
    for g in GROUPS:
        for metric in ('rmse','mae','bias','r2','residual_sd','roc_auc','average_precision'):
            reg=metric not in ('roc_auc','average_precision')
            tasks=REG if reg else ASSAYS
            values={a:augment({t:mat(cells[g,t,a],metric) for t in tasks}) for a in 'BEH'}
            for t in values['B']:
                for a in 'BEH':
                    x=summary(values[a][t]);x['mean']=x.pop('delta')
                    means.append(dict(group=g,task=t,arm=a,metric=metric,**x))
                for a,b in [('E','B'),('H','B'),('H','E')]:
                    gain=(values[a][t]-values[b][t])*(-1 if metric in ('rmse','mae','residual_sd') else 1)
                    score=('negative ' if metric in ('rmse','mae','residual_sd') else '')+metric
                    label=dict(group=g,task=t,contrast=a+'-'+b,score=score)
                    effects.append(dict(**label,**summary(gain)))
                    for ii,s in enumerate(SPLITS):
                        for jj,j in enumerate(SEEDS):paired.append(dict(**label,split=s,seed=j,delta=gain[ii,jj]))
    for name,items in [('coverage_runs',rows),('coverage_means',means),('coverage_contrasts',effects),('coverage_paired',paired)]:
        write_csv(OUT/f'{name}.csv',items)
    for r in effects:
        if r['task'] in (*REG,'Tox21') and r['score'] in ('negative rmse','roc_auc') and r['contrast']=='E-B':
            print(r['group'],r['task'],r['score'],'%+.5f [%+.5f,%+.5f]'%(r['delta'],r['lower95'],r['upper95']))
def main():
    unit_tests()
    for p,h in load(COVER/'manifest_hashes.json').items():assert sha(COVER/p)==h
    grid=read_csv(COVER/'runs.csv')
    members={str(p.parent.relative_to(COVER)) for p in COVER.glob('*/runs/*/result.json')}
    assert len(members)==len(grid)==1260 and {r['output'] for r in grid}==members
    cohort={(k,d):{int(r['molecule_id']) for r in read_csv(M/f'{d}_molecules.csv') if r['scaffold']==sc}
        for k,sc in GROUPS.items() for d in ('freesolv','esol','tox21')}
    stats=Counter();rows=[one(job,cohort,stats) for job in grid]
    summarize(rows)
    assert stats['gpu']==840 and stats['cpu']==420
    dump(OUT/'coverage_audit.json',dict(**stats,total_worker_hours=sum(r['seconds'] for r in rows)/3600))
    print(dict(stats))
if __name__=='__main__':main()
