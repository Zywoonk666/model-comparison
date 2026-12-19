"""Publication figures from completed, molecule-verified paired cells only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .tables import macros,interval
from ..tasks import ROOT,REG
from ..prepare import SEEDS,SPLITS
D=['bace','hiv','bbbp','Tox21','esol','freesolv']
NAMES=['BACE','HIV','BBBP','Tox21','ESOL','FreeSolv']
def cube(g,column):
    return g.pivot(index='split',columns='seed',values=column).reindex(index=SPLITS,columns=SEEDS)
def plotting_data(raw):
    df=macros(raw)
    df=df[(df.instruction=='correct')&(df.condition=='correct')&df.task.isin(D)].copy()
    df['n']=np.where(df.task.isin(REG),df.budget,2*df.budget)
    df['score']=np.where(df.task.isin(REG),-df.rmse,df.roc_auc)
    return df

def layer_plots(df,base,figdir):
    masks=df[df.arm.isin(['B','C','D','E'])&(df.n==128)].copy()
    masks['gem']=masks.arm.isin(['D','E'])
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    records=[]
    for expert,ax in enumerate(axes):
        vals=np.full((6,7),np.nan)
        for row,task in enumerate(D):
            part=masks[(masks.gem==bool(expert))&(masks.task==task)]
            reference=cube(part[part.t==7],'score')
            for t in (1,2,3,4,5,7):
                d=cube(part[part.t==t],'score')-reference
                if not d.isna().any().any():
                    vals[row,t-1]=d.values.mean()
                    bounds=interval(d.values)
                    records.append(dict(task=task,gem=expert,t=t,delta=vals[row,t-1],lower95=bounds[0],upper95=bounds[1]))
        if not np.isfinite(vals[:,[0,1,2,3,4,6]]).all():
            raise ValueError('incomplete formal layer grid')
        scale=np.maximum(abs(np.nan_to_num(vals)).max(axis=1),1e-12)
        ax.imshow(vals/scale[:,None],vmin=-1,vmax=1,cmap='RdBu',aspect='auto')
        for i in range(6):
            for j in range(7):
                v=vals[i,j]
                ax.text(j,i,'≡7' if j==5 else f'{v:+.3f}',ha='center',va='center',fontsize=8,
                        color='white' if abs(v/scale[i])>.62 else 'black')
        ax.set(xticks=range(7),xticklabels=range(1,8),yticks=range(6),yticklabels=NAMES,
               title='Graph expert' if expert else 'Shared projections',xlabel='First open layer')
    fig.tight_layout();fig.savefig(figdir/'layers.pdf',bbox_inches='tight');plt.close(fig)
    pd.DataFrame(records).to_csv(base/'layer_effects.csv',index=False)

def budget_plots(df,base,figdir):
    arms=['A','B','C','D','E']; colors=['#525252','#245ca0','#41997c','#b47723','#9c386d']
    fig,axes=plt.subplots(2,3,figsize=(10.5,5.9))
    rows=[]
    for ds,title,ax in zip(D,NAMES,axes.flat):
        for arm,color in zip(arms,colors):
            g=df[(df.task==ds)&(df.arm==arm)&(df.t==(5 if arm in 'CE' else 7))]
            means=[];low=[];high=[]
            for n in (16,32,64,128,256):
                a=cube(g[g.n==n],'rmse' if ds in REG else 'roc_auc')
                if a.isna().any().any():raise ValueError('incomplete budget grid')
                mu=a.values.mean();l,h=interval(a.values)
                means.append(mu);low.append(l);high.append(h)
                rows.append(dict(task=ds,arm=arm,labels=n,metric='RMSE' if ds in REG else 'ROC-AUC',
                                 mean=mu,lower95=l,upper95=h))
            x=np.arange(5)
            ax.plot(x,means,marker='o',markersize=3,color=color,label=arm,linewidth=1.4)
            ax.fill_between(x,low,high,alpha=.08,color=color)
        ax.set(xticks=x,xticklabels=[16,32,64,128,256],title=title,
               ylabel=('RMSE (kcal/mol)' if ds=='freesolv' else 'RMSE (log solubility)') if ds in REG else 'ROC-AUC')
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    for ax in axes[1]:ax.set_xlabel('Labeled support molecules')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5)
    fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(figdir/'budgets.pdf',bbox_inches='tight');plt.close(fig)
    pd.DataFrame(rows).to_csv(base/'budget_summary.csv',index=False)

def main():
    base=ROOT/'analysis/tables';figdir=ROOT/'paper/figures'
    df=plotting_data(pd.read_csv(base/'run_metrics.csv'))
    layer_plots(df,base,figdir)
    budget_plots(df,base,figdir)

if __name__=='__main__':main()
