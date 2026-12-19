"""Compare graph states under instruction replacement at fixed selected weights."""
import csv
import numpy as np
import torch
from torch.nn.functional import cosine_similarity
from ..tasks import ROOT,ASSAYS
from ..run import RunData,read_json,restore,tokenizer,encoded_prompt
from ..variants import make_model
from ..pilot import name

@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32=True
    all_rows=[];interventions=[]
    for task in ASSAYS:
        data=RunData(task,101,5,64)
        width=max(encoded_prompt(task,v).shape[1] for v in ('correct','permutation'))
        for arm,t in [('B',7),('E',5)]:
            run=name(task,arm,101,5,64,t)
            r=read_json(ROOT/'results/formal'/run/'result.json')
            net,_=make_model(arm,t,tokenizer(),5,'cuda')
            restore(net,torch.load(r['checkpoint'],map_location='cpu'));net.eval()
            # Use the development validation molecules; retain all IDs in the output.
            results={v:[] for v in ('correct','permutation','close5')}
            yes,no=[a[0] for a in tokenizer()(['Yes','No'],add_special_tokens=False).input_ids]
            for start in range(0,len(data.valid),16):
                ids=data.valid[start:start+16]
                cache=[]
                for condition in ('correct','permutation','close5'):
                    prompt='correct' if condition=='close5' else condition
                    b=data.batch(ids,prompt,False)
                    padding=(0,width-b['input_ids'].shape[1])
                    b['input_ids']=torch.nn.functional.pad(b['input_ids'],padding,value=tokenizer().pad_token_id)
                    b['attention_mask']=torch.nn.functional.pad(b['attention_mask'],padding,value=0)
                    g=b['graph'].x.shape[1]+1
                    valid=b['graph'].x[:,:,0].ne(0)
                    states=[]
                    def capture(m,x,y):
                        states.append(y[:,1:g].detach())
                    hooks=[m.register_forward_hook(capture) for m in net.encoder.adapters]
                    net.encoder.open_layers=[6] if condition=='close5' and arm=='E' else list(range(t,7))
                    dec=torch.zeros((len(ids),1),device='cuda',dtype=torch.long)
                    logits=net(**b,decoder_input_ids=dec,use_cache=False).logits[:,0]
                    for h in hooks:h.remove()
                    pred=(logits[:,yes]-logits[:,no]).tolist()
                    results[condition].extend(dict(molecule_id=i,truth=data.labels[i],prediction=v) for i,v in zip(ids,pred))
                    if condition=='correct':
                        cache=states
                    elif condition=='permutation':
                        for layer,(a,z) in enumerate(zip(cache,states),1):
                            distance=(1-cosine_similarity(a,z,dim=-1)).clamp_min(0)
                            means=(distance*valid).sum(1)/valid.sum(1)
                            delta=(a-z).abs().amax(-1).masked_fill(~valid,0).amax(1)
                            all_rows.extend(dict(task=task,arm=arm,molecule_id=i,layer=layer,cosine_distance=v,max_abs=w)
                                            for i,v,w in zip(ids,means.tolist(),delta.tolist()))
                del cache
            from ..metrics import score
            base=score(results['correct'],False)
            for cond in ('permutation','close5'):
                met=score(results[cond],False)
                interventions.append(dict(task=task,arm=arm,condition=cond,n=len(data.valid),auc=met['roc_auc'],
                    auc_delta=met['roc_auc']-base['roc_auc'],mean_abs_margin_change=np.mean([
                    abs(a['prediction']-b['prediction']) for a,b in zip(results[cond],results['correct'])])))
    import pandas as pd
    tab=pd.DataFrame(all_rows);dest=ROOT/'analysis/tables'
    tab.to_csv(dest/'representation_molecules.csv.gz',index=False)
    summary=tab.groupby(['task','arm','layer']).agg(mean_distance=('cosine_distance','mean'),max_abs=('max_abs','max'),n=('molecule_id','count'))
    summary.to_csv(dest/'representation_layers.csv');pd.DataFrame(interventions).to_csv(dest/'path_interventions.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.2,3.0))
    for arm,color in [('B','#245ca0'),('E','#9c386d')]:
        g=summary.reset_index();g=g[g.arm==arm].groupby('layer').mean(numeric_only=True)
        ax.plot(g.index,g.mean_distance,marker='o',label=arm,color=color)
    ax.set(xlabel='Encoder layer',ylabel='Mean graph-node cosine distance',xticks=range(1,7))
    ax.legend();fig.tight_layout();fig.savefig(ROOT/'paper/figures/representation.pdf');plt.close(fig)
if __name__=='__main__':main()
