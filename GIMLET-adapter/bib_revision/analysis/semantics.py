"""Reconstruct fixed-weight and retrained prompt contrasts from matched predictions."""
import numpy as np
import pandas as pd
from .tables import interval
from .check_saved import verify_file,compare
from ..tasks import ASSAYS,ROOT,OLD_TOPICS
from ..run import read_json
from ..prepare import SPLITS,SEEDS
def main(fixed_only=False):
    dest=ROOT/('results/stages/6.5-fixed' if fixed_only else 'analysis/tables')
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in sorted((ROOT/'results/semantics').glob('*/result.json')):
        r=read_json(p);c=r['config']
        correct=r['test']['correct']['roc_auc']
        for version,m in r['test'].items():
            compare(verify_file(p.parent/f'test-{version}.csv.gz',c,'test'),m)
            rows.append(dict(mode='fixed weights',arm=c['arm'],task=c['task'],budget=c['budget'],split=c['split'],seed=c['seed'],
                        version=version,auc=m['roc_auc'],reference=correct,delta=m['roc_auc']-correct,ap=m['average_precision']))
    if fixed_only:
        assert len(rows)==504*5
    else:
        fits=pd.read_csv(dest/'run_metrics.csv').set_index('id')
        grid=pd.read_csv(ROOT/'manifests/runs.csv',dtype={'batch':str}).fillna('')
        for _,j in grid[grid.batch=='6.5'].iterrows():
            key=j.reuse or j.key
            if key not in fits.index:continue
            ref=fits[(fits.task==j.task)&(fits.arm==j.arm)&(fits.split==j.split)&(fits.seed==j.seed)&
                     (fits.budget==64)&(fits.instruction=='correct')&(fits.t==j.t)]
            if len(ref)!=1:continue
            v=fits.loc[key]
            rows.append(dict(mode='separate training',arm=j.arm,task=j.task,budget=j.budget,split=j.split,seed=j.seed,
                        version=j.instruction,auc=v.roc_auc,reference=ref.roc_auc.iloc[0],delta=v.roc_auc-ref.roc_auc.iloc[0],ap=v.average_precision))
    if not rows:
        print('No completed semantic interventions');return
    df=pd.DataFrame(rows)
    grouped=[]
    for (mode,arm,budget,sp,seed,v),g in df.groupby(['mode','arm','budget','split','seed','version']):
        groups=[('macro12',set(ASSAYS)),('nuclear7',{t for t in ASSAYS if t.startswith('NR-')}),('stress5',{t for t in ASSAYS if t.startswith('SR-')})]
        if v=='historical_mapping':groups.append(('changed8',set(OLD_TOPICS)))
        for label,tasks in groups:
            block=g[g.task.isin(tasks)]
            if set(block.task)!=tasks:continue
            grouped.append(dict(mode=mode,arm=arm,task=label,budget=budget,split=sp,seed=seed,version=v,auc=block.auc.mean(),
                           reference=block.reference.mean(),delta=block.delta.mean(),ap=block.ap.mean()))
    df=pd.concat([df,pd.DataFrame(grouped)],ignore_index=True)
    df.to_csv(dest/'instruction_runs.csv',index=False)
    out=[]
    for key,g in df.groupby(['mode','arm','task','budget','version']):
        one_seed=key[0]=='fixed weights' and key[3] in (8,128)
        expected=[5] if one_seed else SEEDS
        a=g.pivot(index='split',columns='seed',values='delta').reindex(index=SPLITS,columns=expected)
        ci=interval(a.values) if not a.isna().any().any() else (np.nan,np.nan)
        out.append(dict(zip(['mode','arm','task','budget','version'],key),n_pairs=len(g),mean_auc=g.auc.mean(),
                        delta_from_correct=g.delta.mean(),sd=g.delta.std(),lower95=ci[0],upper95=ci[1],
                        interval_design='split only, conditional on seed 5' if one_seed else 'hierarchical splits and seeds'))
    pd.DataFrame(out).to_csv(dest/'instruction_contrasts.csv',index=False)
    arm_contrasts=[]
    for (mode,task,budget_size,version),group in df.groupby(['mode','task','budget','version']):
        scores=group.pivot(index=['split','seed'],columns='arm',values='delta')
        pair=(scores.E-scores.B).unstack().reindex(index=SPLITS)
        expected=[5] if mode=='fixed weights' and budget_size in (8,128) else SEEDS
        pair=pair.reindex(columns=expected)
        lo,hi=interval(pair.values) if pair.notna().all().all() else (np.nan,np.nan)
        arm_contrasts.append(dict(mode=mode,task=task,budget=budget_size,version=version,
                             delta=pair.stack().mean(),lower95=lo,upper95=hi,pairs=pair.count().sum()))
    pd.DataFrame(arm_contrasts).to_csv(dest/'instruction_arm_interactions.csv',index=False)
    budget=[]
    matched=df[(df['mode']=='fixed weights')&(df.seed==5)]
    for key,g in matched.groupby(['arm','task','version']):
        pivot=g.pivot(index='split',columns='budget',values='delta').reindex(index=SPLITS,columns=[8,64,128])
        for q in (8,128):
            d=(pivot[q]-pivot[64]).dropna()
            if len(d)!=len(SPLITS):continue
            lo,hi=interval(d.values.reshape(-1,1))
            budget.append(dict(zip(['arm','task','version'],key),budget=q,reference_budget=64,seed=5,
                               split_101=d.loc[101],split_202=d.loc[202],split_303=d.loc[303],
                               delta=d.mean(),lower95=lo,upper95=hi))
    pd.DataFrame(budget).to_csv(dest/'instruction_budget_changes.csv',index=False)
    if fixed_only:
        from ..run import save_json
        from datetime import datetime,timezone
        save_json(dest/'verification.json',dict(checkpoints=504,molecule_prediction_files=2520,
                  completed_utc=datetime.now(timezone.utc).isoformat()))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixed-only',action='store_true')
    main(parser.parse_args().fixed_only)
