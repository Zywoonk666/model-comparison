"""Test-only sensitivity on public-pretraining nonoverlaps for the main comparison."""
import gzip,csv
from functools import lru_cache
import pandas as pd
import numpy as np
from ..tasks import ROOT,REG,ASSAYS,dataset
from ..prepare import SPLITS,SEEDS
from .tables import interval
from ..metrics import score
from ..run import read_json

@lru_cache(maxsize=6)
def masks(ds):
    return pd.read_csv(ROOT/'manifests'/f'{ds}_pretraining.csv').set_index('molecule_id')

def main():
    records=[]
    for p in sorted((ROOT/'results/formal').glob('*/result.json')):
        c=read_json(p)['config'];t=c['task']; ds=dataset(t)
        if c['instruction']!='correct' or c['arm'] not in ('B','C','D','E','F'):continue
        if c['budget']!=(128 if t in REG else 64) or c['t']!=(7 if c['arm'] in ('B','D') else 5):continue
        mask=masks(ds)
        with gzip.open(p.parent/'test-correct.csv.gz','rt') as f:rows=list(csv.DictReader(f))
        for col in ('pretrain_molecule','pretrain_scaffold'):
            keep=set(mask.index[~mask[col]])
            subset=[r for r in rows if int(r['molecule_id']) in keep]
            metrics=score(subset,t in REG) if subset else {}
            records.append(dict(id=p.parent.name,task=t,arm=c['arm'],split=c['split'],seed=c['seed'],exclude=col,
                                retained=len(subset),full=len(rows),**metrics))
    table=ROOT/'analysis/tables'
    frame=pd.DataFrame(records)
    frame.to_csv(table/'upstream_sensitivity.csv',index=False)
    frame['score']=np.where(frame.task.isin(REG),-frame.rmse,frame.roc_auc)
    idx=['exclude','task','split','seed']
    scores=frame.pivot(index=idx,columns='arm',values='score')
    cells=(scores.E-scores.B).rename('delta').reset_index()
    def macro(rows,tasks,label):
        g=rows[rows.task.isin(tasks)].groupby(['exclude','split','seed']).delta
        values=g.mean().where(g.count()==len(tasks)).reset_index()
        values['task']=label
        return values
    cells=pd.concat([cells,macro(cells,ASSAYS,'Tox21')],ignore_index=True)
    cells=pd.concat([cells,macro(cells,['Tox21','hiv','bace','bbbp'],'Classification mean')],ignore_index=True)
    out=[]
    for (exclude,task),g in cells.groupby(['exclude','task']):
        a=g.pivot(index='split',columns='seed',values='delta').reindex(index=SPLITS,columns=SEEDS)
        ci=interval(a.values) if not a.isna().any().any() else (np.nan,np.nan)
        out.append(dict(exclude=exclude,task=task,contrast='E-B',delta=g.delta.mean(),lower95=ci[0],
                        upper95=ci[1],valid_pairs=g.delta.count(),missing_pairs=15-g.delta.count()))
    pd.DataFrame(out).to_csv(table/'upstream_sensitivity_paired.csv',index=False)
if __name__=='__main__':main()
