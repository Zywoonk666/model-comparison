import csv,gzip
from functools import lru_cache
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen,Descriptors,Lipinski,rdMolDescriptors
from ..tasks import ROOT,ASSAYS
from ..metrics import score
from ..run import read_json
from .tables import interval
from ..prepare import SPLITS,SEEDS

def descriptors(ds):
    frame=pd.read_csv(ROOT/'manifests'/f'{ds}_molecules.csv',keep_default_na=False)
    data={}
    for _,r in frame.iterrows():
        m=Chem.MolFromSmiles(r.canonical)
        if ds=='freesolv':
            values={'heavy_atoms':(m.GetNumHeavyAtoms(),[11,21]),'TPSA':(Descriptors.TPSA(m),[25,60]),
                    'HBD':(Lipinski.NumHDonors(m),[1]),'HBA':(Lipinski.NumHAcceptors(m),[1,2])}
        else:
            values={'logP':(Crippen.MolLogP(m),[1,3]),'aromatic_rings':(rdMolDescriptors.CalcNumAromaticRings(m),[1,2]),
                    'MW':(Descriptors.MolWt(m),[200,350])}
        data[int(r.molecule_id)]={k:int(np.digitize(x,cuts)) for k,(x,cuts) in values.items()}
    return data

def main():
    out=[];failures=[];examples=[]
    for ds in ('freesolv','esol'):
        attrs=descriptors(ds)
        for arm,t in [('B',7),('E',5)]:
            for p in (ROOT/'results/formal').glob(f'{ds}_{arm}_*_n128_t{t}_correct/result.json'):
                r=read_json(p);c=r['config']
                with gzip.open(p.parent/'test-correct.csv.gz','rt') as f:rows=list(csv.DictReader(f))
                for row in rows:
                    if row['status']=='invalid':
                        failures.append(dict(id=p.parent.name,**row))
                worst=max(rows,key=lambda r:abs(float(r['prediction'])-float(r['truth'])))
                examples.append(dict(id=p.parent.name,task=ds,arm=arm,split=c['split'],seed=c['seed'],
                                     selection='maximum absolute error',**worst))
                for prop in next(iter(attrs.values())):
                    for group in sorted({v[prop] for v in attrs.values()}):
                        subset=[r for r in rows if attrs[int(r['molecule_id'])][prop]==group]
                        met=score(subset,True) if subset else {'n':0}
                        out.append(dict(task=ds,arm=arm,split=c['split'],seed=c['seed'],property=prop,group=group,**met))
    df=pd.DataFrame(out);dest=ROOT/'analysis/tables'
    df.to_csv(dest/'property_group_runs.csv',index=False)
    pd.DataFrame(failures,columns=['id','molecule_id','raw','parsed','truth','status','fallback','prediction']).to_csv(dest/'failed_decodes.csv',index=False)
    stats=[]
    for key,g in df.groupby(['task','arm','property','group']):
        for col in ('rmse','mae','bias'):
            vals=g.pivot(index='split',columns='seed',values=col).reindex(index=SPLITS,columns=SEEDS)
            ci=interval(vals.values) if not vals.isna().any().any() else (np.nan,np.nan)
            stats.append(dict(zip(['task','arm','property','group'],key),metric=col,mean=g[col].mean(),lower95=ci[0],upper95=ci[1],
                              contributing_fits=g[col].count(),min_test_n=int(g.n.min()),max_test_n=int(g.n.max())))
    summary=pd.DataFrame(stats)
    summary.to_csv(dest/'property_groups.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'heavy_atoms':['<11','11–20','≥21'],'TPSA':['<25','25–59','≥60'],
           'HBD':['0','≥1'],'HBA':['0','1','≥2'],'logP':['<1','1–<3','≥3'],
           'aromatic_rings':['0','1','≥2'],'MW':['<200','200–<350','≥350']}
    fig,axes=plt.subplots(1,2,figsize=(9,4.1))
    for ax,ds in zip(axes,('freesolv','esol')):
        block=summary[(summary.task==ds)&(summary.metric=='bias')]
        pairs=list(block[['property','group']].drop_duplicates().itertuples(index=False,name=None))
        for offset,arm,color in [(-.12,'B','#245ca0'),(.12,'E','#9c386d')]:
            points=block[block.arm==arm].set_index(['property','group']).loc[pairs]
            y=np.arange(len(pairs))+offset
            ax.hlines(y,points.lower95,points.upper95,color=color,linewidth=1)
            ax.scatter(points['mean'],y,s=14,color=color,label=arm)
        labels=[p.replace('_',' ')+' '+names[p][n] for p,n in pairs]
        ax.set(yticks=np.arange(len(pairs)),yticklabels=labels,title=ds.upper() if ds=='esol' else 'FreeSolv',
               xlabel='Mean signed error ('+('kcal/mol)' if ds=='freesolv' else 'log solubility)'))
        ax.invert_yaxis();ax.axvline(0,color='0.55',linewidth=.8);ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'paper/figures/property_errors.pdf');plt.close(fig)
    panels=[]
    for task in ASSAYS:
        panel='nuclear receptor' if task.startswith('NR-') else 'stress response'
        for arm,t in [('B',7),('E',5)]:
            for p in (ROOT/'results/formal').glob(f'{task}_{arm}_*_n64_t{t}_correct/result.json'):
                c=read_json(p)['config']
                with gzip.open(p.parent/'test-correct.csv.gz','rt') as f:rows=list(csv.DictReader(f))
                met=score(rows,False)
                errors=[r for r in rows if (float(r['prediction'])>0) != bool(int(float(r['truth'])))]
                false_pos=sum(float(r['truth'])==0 for r in errors)
                panels.append(dict(task=task,panel=panel,arm=arm,split=c['split'],seed=c['seed'],
                              false_positive=false_pos,false_negative=len(errors)-false_pos,**met))
                if errors:
                    worst=max(errors,key=lambda r:abs(float(r['prediction'])))
                    examples.append(dict(id=p.parent.name,task=task,arm=arm,split=c['split'],seed=c['seed'],
                                         selection='largest wrong-side Yes minus No margin',**worst))
    panel_df=pd.DataFrame(panels)
    panel_df.to_csv(dest/'tox_panel_assay_runs.csv',index=False)
    keys=['panel','arm','split','seed']
    panel_means=panel_df.groupby(keys).agg(assays=('task','nunique'),roc_auc=('roc_auc','mean'),
                   average_precision=('average_precision','mean'),positives=('positives','sum'),
                   labels=('n','sum'),false_positive=('false_positive','sum'),false_negative=('false_negative','sum')).reset_index()
    assert (panel_means.assays==np.where(panel_means.panel=='nuclear receptor',7,5)).all()
    panel_means.to_csv(dest/'tox_panel_runs.csv',index=False)
    summary=[]
    for (panel,arm),g in panel_means.groupby(['panel','arm']):
        for metric in ('roc_auc','average_precision'):
            a=g.pivot(index='split',columns='seed',values=metric).loc[list(SPLITS),list(SEEDS)]
            lo,hi=interval(a.values)
            summary.append(dict(panel=panel,arm=arm,metric=metric,mean=a.values.mean(),lower95=lo,upper95=hi,
                                min_labels=int(g.labels.min()),max_labels=int(g.labels.max())))
    pd.DataFrame(summary).to_csv(dest/'tox_panel_summary.csv',index=False)
    pd.DataFrame(examples).to_csv(dest/'error_examples.csv',index=False)
if __name__=='__main__':main()
