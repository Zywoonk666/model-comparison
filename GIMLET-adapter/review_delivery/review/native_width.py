"""Full validation probe with native versus matched tensor widths.

Use the checkpoint and ID order of the full layer probe. Also reproduce the
size-sorted validation pass used for model selection. Never select here.
"""
from pathlib import Path
from datetime import datetime,timezone
import csv,gzip,json,sys,time
import torch
from remote_extras import ASSAYS,RunData,tokenizer,fitted,ROOT,file_sha,write
from bib_revision import run
from bib_revision.variants import DEFAULT_T

OUT=Path(__file__).resolve().parent/'extra/width'
def save(path,rows):
    with gzip.open(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@torch.no_grad()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=True
    launch=datetime.now(timezone.utc).isoformat()
    tk=tokenizer()
    yes,no=[v[0] for v in tk(['Yes','No'],add_special_tokens=False).input_ids]
    summary=[];margins=[];layers=[]
    for task in ASSAYS:
        data=RunData(task,101,5,64)
        for arm in 'BE':
            net,r=fitted(task,arm)
            key=f'{task}_{arm}_s101_r5_n64_t{DEFAULT_T[arm]}_correct'
            p=ROOT/'results/formal'/key/('valid-%d.csv.gz'%r['selected_epoch'])
            with gzip.open(p,'rt') as f:old={int(x['molecule_id']):float(x['prediction']) for x in csv.DictReader(f)}
            sorted_scores={int(x['molecule_id']):float(x['prediction']) for x in run.evaluate(net,data,data.valid,'correct')}
            assert set(old)==set(sorted_scores)==set(data.valid)
            delta=max(abs(old[i]-sorted_scores[i]) for i in data.valid)
            summary.append(dict(task=task,arm=arm,key=key,weight_sha=r['checkpoint_sha256'],
                                n=len(old),epoch=r['selected_epoch'],sorted_max_abs_change=delta))
            for j in range(0,len(data.valid),16):
                ids=data.valid[j:j+16]
                batches={v:data.batch(ids,v,False) for v in ('correct','permutation')}
                width=max(b['input_ids'].shape[1] for b in batches.values())
                g=batches['correct']['graph'].x.shape[1]+1
                valid=batches['correct']['graph'].x[:,:,0].ne(0)
                dec=torch.zeros((len(ids),1),dtype=torch.long,device='cuda')
                opened=[5,6] if arm=='E' else []
                def forward(prompt,access,mode):
                    b=dict(batches[prompt])
                    if mode=='matched':
                        diff=width-b['input_ids'].shape[1]
                        b['input_ids']=torch.nn.functional.pad(b['input_ids'],(0,diff),value=tk.pad_token_id)
                        b['attention_mask']=torch.nn.functional.pad(b['attention_mask'],(0,diff),value=0)
                    states=[]
                    def capture(m,x,y):states.append(y[:,1:g].detach())
                    net.encoder.open_layers=access
                    hooks=[m.register_forward_hook(capture) for m in net.encoder.adapters]
                    logits=net(**b,decoder_input_ids=dec,use_cache=False).logits[:,0]
                    for h in hooks:h.remove()
                    assert len(states)==6
                    return states,(logits[:,yes]-logits[:,no]).tolist(),b['input_ids'].size(1)
                for mode in ['native','matched']:
                    a,x,cw=forward('correct',opened,mode)
                    b,y,pw=forward('permutation',opened,mode)
                    if arm=='B':z=x
                    else:_,z,_=forward('correct',[6],mode)
                    for k,i in enumerate(ids):
                        margins.append(dict(task=task,arm=arm,mode=mode,molecule_id=i,correct_width=cw,permuted_width=pw,
                            observed=data.labels[i],correct=x[k],permutation=y[k],close5=z[k],
                            sorted_correct=sorted_scores[i],original_validation=old[i]))
                    for layer,(u,v) in enumerate(zip(a,b),1):
                        d=(1-torch.nn.functional.cosine_similarity(u.double(),v.double(),dim=-1)).clamp_min(0)
                        per=((d*valid).sum(1)/valid.sum(1)).tolist()
                        maxdiff=(u-v).abs().amax(-1).masked_fill(~valid,0).amax(1).tolist()
                        for k,i in enumerate(ids):
                            layers.append(dict(task=task,arm=arm,mode=mode,molecule_id=i,layer=layer,
                                               cosine_distance=per[k],max_abs=maxdiff[k]))
                    del a,b
            print(key,len(data.valid),'largest difference at original order',delta,flush=True)
            del net
    save(OUT/'margins.csv.gz',margins);save(OUT/'layers.csv.gz',layers)
    assert len(summary)==24 and len(margins)==2*sum(x['n'] for x in summary) and len(layers)==6*len(margins)
    write(OUT/'execution.json',dict(start=launch,finish=datetime.now(timezone.utc).isoformat(),python=sys.version.split()[0],
                   torch=torch.__version__,source_sha256=file_sha(Path(__file__)),checkpoints=summary,
                   margins=len(margins),layer_rows=len(layers)))
    print('Complete paired input-width probes',len(summary),len(margins),len(layers),flush=True)
if __name__=='__main__':main()
