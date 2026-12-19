"""Rebuild group tables and paired statistics from per-molecule predictions."""
import argparse
import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from .check_saved import verify_file,compare
from ..tasks import ASSAYS,REG,ROOT
from ..run import read_json
from ..prepare import SEEDS,SPLITS

def reconstruct(output,fit_ids=None):
    completed=[]; costs=[]; validation=[]; training=[]
    for p in sorted((ROOT/'results/formal').glob('*/result.json')):
        if fit_ids is not None and p.parent.name not in fit_ids:
            continue
        r=read_json(p);c=r['config']
        if c['arm']!='H':
            losses=[];updates=0;tokens=0
            with (p.parent/'epochs.jsonl').open() as log:
                for epoch,line in enumerate(log):
                    row=json.loads(line)
                    assert row['epoch']==epoch and np.isfinite(row['loss'])
                    steps=row['updates']
                    assert len(steps)==(c['n_train']+127)//128
                    assert sum(n for n,_ in steps)==c['n_train'] and all(0<n<=128 and k>0 for n,k in steps)
                    losses.append(row['loss']);updates+=len(steps);tokens+=sum(k for _,k in steps)
            assert len(losses)==c['epochs']==60
            training.append(dict(id=p.parent.name,arm=c['arm'],task=c['task'],epochs=len(losses),
                                 min_loss=min(losses),max_loss=max(losses),updates=updates,supervised_tokens=tokens))
        scores=[]
        for candidate in r['validation']:
            epoch=candidate['epoch']
            name='valid.csv.gz' if epoch is None else f'valid-{epoch}.csv.gz'
            verified=verify_file(p.parent/name,c,'valid')
            compare(verified,candidate['metrics'])
            selection=-verified['rmse'] if c['task'] in REG else verified['roc_auc']
            scores.append((selection,epoch))
            validation.append(dict(id=p.parent.name,epoch=epoch,selection_score=selection,**verified))
        selected=max(scores,key=lambda pair:pair[0])
        assert selected[1]==r['selected_epoch'] and abs(selected[0]-r['best_validation_score'])<1e-10
        for cond,met in r['test'].items():
            derived=verify_file(p.parent/f'test-{cond}.csv.gz',c,'test')
            compare(derived,met)
            completed.append({**{k:c[k] for k in ('task','arm','seed','split','budget','t','instruction')},
                 'condition':cond,'id':p.parent.name,'selected_epoch':r['selected_epoch'],
                 'valid_score':r['best_validation_score'],**derived})
        costs.append(dict(id=p.parent.name,task=c['task'],arm=c['arm'],seed=c['seed'],split=c['split'],budget=c['budget'],
                    seconds=r['elapsed_seconds'],train_validation_seconds=r.get('train_validation_seconds',r.get('train_seconds')),
                    inference_seconds=r.get('evaluation_seconds',{}).get(c['instruction']),
                    peak_gpu_bytes=r.get('peak_cuda_bytes'),params=r.get('parameters'),trainable=r.get('trainable'),
                    checkpoint=r.get('checkpoint'),reused_from=r.get('reused_from')))
    if not completed:
        raise ValueError('no formal results')
    pd.DataFrame(validation).to_csv(output/'validation_scores.csv',index=False)
    pd.DataFrame(training).to_csv(output/'epoch_integrity.csv',index=False)
    df=pd.DataFrame(completed)
    df.to_csv(output/'run_metrics.csv',index=False)
    pd.DataFrame(costs).to_csv(output/'efficiency.csv',index=False)
    return df

def macros(frame):
    keys=['arm','split','seed','budget','t','instruction','condition']
    frame=frame.copy()
    frame['t']=frame.t.fillna(0)
    groups=[]
    for key,rows in frame[frame.task.isin(ASSAYS)].groupby(keys):
        if set(rows.task)==set(ASSAYS) and len(rows)==12:
            groups.append(dict(zip(keys,key),task='Tox21',roc_auc=rows.roc_auc.mean(),
                               average_precision=rows.average_precision.mean(),
                               prevalence=rows.prevalence.mean(),assays=12))
    tox=pd.DataFrame(groups)
    frame=pd.concat([frame,tox],ignore_index=True)
    means=[]
    for key,rows in frame[frame.task.isin(['Tox21','bace','bbbp','hiv'])].groupby(keys):
        if len(rows)==4 and rows.task.nunique()==4:
            means.append(dict(zip(keys,key),task='Classification mean',roc_auc=rows.roc_auc.mean()))
    return pd.concat([frame,pd.DataFrame(means)],ignore_index=True)

CONTRASTS={'E-B':{'E':1,'B':-1},'C-B':{'C':1,'B':-1},'E-D':{'E':1,'D':-1},
           'D-B':{'D':1,'B':-1},'E-C':{'E':1,'C':-1},'E-F':{'E':1,'F':-1},
           'interaction':{'E':1,'D':-1,'C':-1,'B':1}}

def interval(matrix):
    rng=np.random.default_rng(20261212)
    s=rng.integers(0,len(matrix),(10000,len(matrix)))
    seeds=rng.integers(0,matrix.shape[1],size=(*s.shape,matrix.shape[1]))
    draw=matrix[s[:,:,None],seeds].mean(axis=(1,2))
    return tuple(np.quantile(draw,[.025,.975]))

def budget_contrasts(regular,dest):
    effects=[]
    for (task,budget),group in regular.groupby(['task','budget']):
        scores=group.pivot(index=['split','seed'],columns='arm',values='score')
        for name,weights in CONTRASTS.items():
            if not set(weights)<=set(scores):continue
            values=sum(w*scores[arm] for arm,w in weights.items())
            a=values.unstack().reindex(index=SPLITS,columns=SEEDS)
            n=int(a.count().sum())
            lo,hi=interval(a.values) if n==15 else (np.nan,np.nan)
            effects.append(dict(task=task,budget=budget,support_labels=budget if task in REG else 2*budget,
                                contrast=name,pairs=n,missing_pairs=15-n,delta=values.mean(),sd=values.std(),
                                lower95=lo,upper95=hi,**{f'split_{s}':a.loc[s].mean() for s in SPLITS}))
    pd.DataFrame(effects).to_csv(dest/'budget_contrasts.csv',index=False)

def analyze(df,dest):
    frame=macros(df)
    default={'A':7,'B':7,'C':5,'D':7,'E':5,'F':5,'G':7,'H':0}
    regular=frame[(frame.instruction=='correct')&(frame.condition=='correct')&
                  (frame.t==frame.arm.map(default))].copy()
    regular['score']=regular.roc_auc.where(~regular.task.isin(REG),-regular['rmse'] if 'rmse' in regular else np.nan)
    regular.to_csv(dest/'dataset_runs.csv',index=False)
    budget_contrasts(regular,dest)
    main=regular[regular.budget==np.where(regular.task.isin(REG),128,64)]
    metrics=[k for k in ['roc_auc','average_precision','rmse','mae','r2','bias','residual_sd','failure_rate','prevalence'] if k in main]
    main.groupby(['task','arm'])[metrics].agg(['count','mean','std']).to_csv(dest/'main.csv')
    contrasts=[]; per_split=[]; leave_out=[]; pairs=[]
    for task,rows in main.groupby('task'):
        scores=rows.pivot(index=['split','seed'],columns='arm',values='score')
        for contrast,weights in CONTRASTS.items():
            if not set(weights)<=set(scores):
                continue
            d=sum(w*scores[arm] for arm,w in weights.items()).dropna()
            for (split,seed),v in d.items():
                pairs.append(dict(task=task,contrast=contrast,split=split,seed=seed,delta=v))
            if len(d)==0: continue
            for split,ds in d.groupby(level='split'):
                per_split.append(dict(task=task,contrast=contrast,split=split,n=len(ds),delta=ds.mean()))
            matrix=d.unstack().reindex(index=SPLITS,columns=SEEDS)
            low,high=(np.nan,np.nan) if matrix.isna().any().any() else interval(matrix.values)
            contrasts.append(dict(task=task,contrast=contrast,pairs=len(d),missing_pairs=15-len(d),
                  score_units='negative RMSE' if task in REG else 'ROC-AUC',delta=d.mean(),sd=d.std(),
                  lower95=low,upper95=high))
            for s in SEEDS:
                v=d[d.index.get_level_values('seed')!=s]
                leave_out.append(dict(task=task,contrast=contrast,omitted=s,pairs=len(v),delta=v.mean()))
    for name,tab in [('paired',pairs),('contrasts',contrasts),('split_directions',per_split),('seed_sensitivity',leave_out)]:
        pd.DataFrame(tab).to_csv(dest/(name+'.csv'),index=False)
    return regular

def validation_depth_scores(group):
    table=group.pivot(index='t',columns='seed',values='valid_score').reindex(index=[1,2,3,4,5,7],columns=SEEDS)
    return None if table.isna().any().any() else table.mean(axis=1)

def selected_layers(df,dest):
    rows=df[(df.instruction=='correct')&(df.condition=='correct')&df.arm.isin(['B','C','D','E'])].copy()
    rows=rows[rows.budget==np.where(rows.task.isin(REG),128,64)]
    rows['gem']=rows.arm.isin(['D','E'])
    keys=['task','split','gem']
    picks=[]
    for key,g in rows.groupby(keys):
        means=validation_depth_scores(g)
        if means is None:continue
        winner=int(means.idxmax())
        ties=int((means==means.max()).sum())
        gap=float(means.nlargest(2).iloc[0]-means.nlargest(2).iloc[1])
        # Access frozen test results only for the procedure already chosen by validation.
        for _,r in g[g.t==winner].iterrows():
            picks.append(dict(zip(keys,key),seed=r.seed,t=winner,tied_winners=ties,validation_gap=gap,valid_score=r.valid_score,
                         test_score=-r.rmse if r.task in REG else r.roc_auc,id=r.id))
    chosen=pd.DataFrame(picks)
    chosen.to_csv(dest/'validation_selected_layers.csv',index=False)
    if chosen.empty:
        return
    stability=[]
    split_choices=chosen.drop_duplicates(['task','split','gem'])
    for (task,gem),g in split_choices.groupby(['task','gem']):
        if set(g.split)!=set(SPLITS):continue
        repeated=g.t.nunique()==1 and (g.tied_winners==1).all()
        stability.append(dict(task=task,gem=gem,replicated_unique_winner=bool(repeated),
                              depth=int(g.t.iloc[0]) if repeated else None,
                              min_validation_margin=g.validation_gap.min(),
                              split_choices=' '.join(str(int(t)) for t in g.sort_values('split').t)))
    pd.DataFrame(stability).to_csv(dest/'replicated_layer_choices.csv',index=False)
    keys=['task','split','gem','seed']
    fixed=rows[rows.t.isin([1,3,5,7])].copy()
    fixed['fixed_score']=np.where(fixed.task.isin(REG),-fixed.rmse,fixed.roc_auc)
    fixed=fixed.rename(columns={'t':'fixed_t'})
    matched=chosen.merge(fixed[keys+['fixed_t','fixed_score']],on=keys,validate='one_to_many')
    matched['delta']=matched.test_score-matched.fixed_score
    unit=['split','seed','gem','fixed_t']
    def aggregate(frame,tasks,name):
        group=frame[frame.task.isin(tasks)].groupby(unit).delta
        complete=group.mean()[group.count()==len(tasks)].reset_index()
        complete['task']=name
        return complete
    paired=matched[keys+['fixed_t','delta']].copy()
    paired=pd.concat([paired,aggregate(paired,ASSAYS,'Tox21')],ignore_index=True)
    paired=pd.concat([paired,aggregate(paired,['Tox21','bbbp','bace','hiv'],'Classification mean')],ignore_index=True)
    paired.to_csv(dest/'selected_vs_fixed_runs.csv',index=False)
    effects=[]
    for (task,gem,t),g in paired.groupby(['task','gem','fixed_t']):
        a=g.pivot(index='split',columns='seed',values='delta').reindex(index=SPLITS,columns=SEEDS)
        lo,hi=interval(a.values) if not a.isna().any().any() else (np.nan,np.nan)
        effects.append(dict(task=task,gem=gem,fixed_t=t,pairs=len(g),delta=g.delta.mean(),
                            lower95=lo,upper95=hi))
    pd.DataFrame(effects).to_csv(dest/'selected_vs_fixed.csv',index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'analysis/tables')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    df=reconstruct(args.output);analyze(df,args.output);selected_layers(df,args.output)
    print('Reconstructed',len(df),'run/condition rows')
if __name__=='__main__':main()
