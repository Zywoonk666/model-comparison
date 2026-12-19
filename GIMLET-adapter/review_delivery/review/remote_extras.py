"""Post-protocol checks for the original Linux/CUDA runtime.

Run from GIMLET-adapter with PYTHONPATH=.  No files in a formal run are edited.
The held-out ESOL case is a reproducibility target, never a selection criterion.
"""
import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, tempfile, time
from pathlib import Path
from datetime import datetime,timezone

import torch
import numpy as np
from bib_revision.run import RunData,Batches,read_json,restore,tokenizer,file_sha
from bib_revision.variants import DEFAULT_T,make_model,gradient_inventory
from bib_revision.tasks import ROOT,ASSAYS,instruction
from bib_revision.training import train_epoch
from bib_revision.metrics import predict_text
from bib_revision.analysis.check_saved import verify_file,compare

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def timestamp():return datetime.now(timezone.utc).isoformat()
def raw(path):
    with gzip.open(path,'rt') as f:return list(csv.DictReader(f))
def fitted(task,arm):
    depth=DEFAULT_T[arm];q=128 if task=='freesolv' else 64
    orig=ROOT/'results/formal'/f'{task}_{arm}_s101_r5_n{q}_t{depth}_correct'
    rec=read_json(orig/'result.json')
    ck=Path(rec['checkpoint'])
    assert file_sha(ck)==rec['checkpoint_sha256']
    net,_=make_model(arm,depth,tokenizer(),5,'cuda')
    restore(net,torch.load(ck,map_location='cpu'));net.eval()
    return net,rec

def esol_replay(dest):
    target=dest/'esol_reproduction.json'
    if target.exists():return
    orig=ROOT/'results/formal/esol_B_s303_r9_n128_t7_correct'
    reference=read_json(orig/'result.json')
    new=Path(tempfile.mkdtemp(prefix='esol-B-303-9-',dir=str(dest)))
    cmd=[sys.executable,'downstream_test.py','--bib-study','--task','esol','--arm','B',
         '--split','303','--seed','9','--budget','128','--epochs','60','--test','--out',str(new)]
    start=timestamp()
    with (new/'command.log').open('w') as f:
        subprocess.run(cmd,cwd=ROOT.parent,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=read_json(new/'result.json')
    assert r['config']==reference['config']
    items=[]
    for ep in [19,39,59,None]:
        name=f'valid-{ep}.csv.gz' if ep is not None else 'test-correct.csv.gz'
        rebuilt=verify_file(new/name,r['config'],'valid' if ep is not None else 'test')
        compare(rebuilt,r['test']['correct'] if ep is None else next(z['metrics'] for z in r['validation'] if z['epoch']==ep))
        a,b=raw(orig/name),raw(new/name)
        assert [x['molecule_id'] for x in a]==[x['molecule_id'] for x in b]
        items.append(dict(file=name,rows=len(a),exact_rows=a==b,compressed_bytes_identical=file_sha(orig/name)==file_sha(new/name),
                    max_abs_change=max(abs(float(x['prediction'])-float(y['prediction'])) for x,y in zip(a,b)),
                    ids_predicting_47_56=[x['molecule_id'] for x in b if x['raw']=='47.56'],**rebuilt))
    write(target,dict(start=start,finish=timestamp(),command=cmd,output=new.name,
          selected=r['selected_epoch'],original_selected=reference['selected_epoch'],comparisons=items))
    print('ESOL replay',r['selected_epoch'],items[-1],flush=True)

def gradients(dest):
    path=dest/'three_update_gradients.csv'
    if path.exists():return
    detail=[];results=[]
    for task in ['freesolv','NR-AR']:
        data=RunData(task,101,5,128 if task=='freesolv' else 64);data.set_tokens()
        for arm,t in DEFAULT_T.items():
            model,opt=make_model(arm,t,tokenizer(),5,'cuda')
            assert model.shared.weight is model.lm_head.weight
            rng=np.random.RandomState(5);torch.manual_seed(5)
            for step in (1,2,3):
                ids=rng.permutation(data.train).tolist()
                inventory={}
                def audit(m):inventory.update(gradient_inventory(m))
                loss,updates=train_epoch(model,Batches(data,ids,'correct',True,16),opt,8,audit)
                assert len(updates)==1 and updates[0][0]==128
                for n,v in inventory.items():detail.append(dict(task=task,arm=arm,step=step,name=n,**v))
                if arm in 'DE':
                    last={n:v['nonzero'] for n,v in inventory.items() if 'encoder.block.5.' in n}
                    for name,active in [('attention.q_graph',False),('attention.k_graph',True),('attention.v_graph',True),('ffn.graph_ffn',False)]:
                        nums=[v for k,v in last.items() if name in k]
                        assert nums and all((v>0)==active for v in nums), (task,arm,name,nums)
                results.append(dict(task=task,arm=arm,step=step,split=101,seed=5,n_train=128,
                                 tokens=updates[0][1],loss=loss,trainable=sum(v['size'] for v in inventory.values()),
                                 tensor_active=sum(v['size'] for v in inventory.values() if v['nonzero']),
                                 nonzero=sum(v['nonzero'] for v in inventory.values())))
            del model,opt
    table(dest/'per_tensor_gradients.csv',detail)
    table(path,results)
    print('Probed',len(results),'optimizer updates in fresh 3-step diagnostics',flush=True)

@torch.no_grad()
def pad_probe(dest):
    path=dest/'length_matched_graph.csv'
    if path.exists():return
    rows=[];outputs=[]
    tk=tokenizer();yes,no=[v[0] for v in tk(['Yes','No'],add_special_tokens=False).input_ids]
    common=[]
    for task in ASSAYS:
        for v in ('correct','paraphrase','neutral','historical_mapping','permutation'):
            toks=tk(instruction(task,v)).input_ids
            common.append(dict(task=task,version=v,length=len(toks),token_ids=' '.join(map(str,toks))))
    table(dest/'instruction_token_lengths.csv',common)
    for task in ASSAYS:
        data=RunData(task,101,5,64)
        ids=data.valid[:16]
        assert len(ids)==16
        raw_batches={v:data.batch(ids,v,False) for v in ('correct','permutation')}
        width=max(b['input_ids'].shape[1] for b in raw_batches.values())
        for b in raw_batches.values():
            zeros=width-b['input_ids'].shape[1]
            b['input_ids']=torch.nn.functional.pad(b['input_ids'],(0,zeros),value=tk.pad_token_id)
            b['attention_mask']=torch.nn.functional.pad(b['attention_mask'],(0,zeros),value=0)
        dec=torch.zeros((len(ids),1),dtype=torch.long,device='cuda')
        g=raw_batches['correct']['graph'].x.shape[1]+1
        valid=raw_batches['correct']['graph'].x[:,:,0].ne(0)
        for arm in 'BE':
            net,r=fitted(task,arm)
            def forward(prompt,opened):
                states=[]
                def grab(m,x,y):states.append(y[:,1:g].clone())
                hooks=[m.register_forward_hook(grab) for m in net.encoder.adapters]
                net.encoder.open_layers=opened
                out=net(**raw_batches[prompt],decoder_input_ids=dec,use_cache=False)
                for h in hooks:h.remove()
                assert len(states)==6
                return states,out.logits[:,0],out.encoder_last_hidden_state
            opened=[5,6] if arm=='E' else []
            a,x,ha=forward('correct',opened)
            b,y,hb=forward('permutation',opened)
            _,z,hz=forward('correct',[5] if arm=='E' else [6])
            _,w,hw=forward('correct',[])
            valid_idx=raw_batches['correct']['attention_mask'].bool()
            for layer,(u,v) in enumerate(zip(a,b),1):
                dist=(1-torch.nn.functional.cosine_similarity(u.double(),v.double(),dim=-1)).clamp_min(0)
                mean=((dist*valid).sum(1)/valid.sum(1)).mean().item()
                d=(u-v).abs().amax(-1).masked_fill(~valid,0)
                rows.append(dict(task=task,arm=arm,split=101,seed=5,n=16,layer=layer,padded_tokens=width,
                                  mean_distance=mean,max_abs=d.max().item(),checkpoint_sha256=r['checkpoint_sha256']))
            def margin(v):return v[:,yes]-v[:,no]
            for j,k in enumerate(ids):
                outputs.append(dict(task=task,arm=arm,molecule_id=k,pad_width=width,
                         correct=margin(x)[j].item(),permuted=margin(y)[j].item(),closed=margin(w)[j].item(),
                         toggle6=margin(z)[j].item(),max_logit_change_toggle6=(x[j]-z[j]).abs().max().item(),
                         max_text_change_toggle6=(ha[j,valid_idx[j]]-hz[j,valid_idx[j]]).abs().max().item()))
            del net
    table(dest/'length_matched_margins.csv',outputs);table(path,rows)
    print('Common-padding internal checks',len(rows),'layers',len(outputs),'checkpoint-molecule pairs',flush=True)

@torch.no_grad()
def decode_timing(dest):
    path=dest/'generation_timing.csv'
    if path.exists():return
    data=RunData('freesolv',101,5,128);ids=data.valid[:16]
    b=data.batch(ids,'correct',False)
    records=[]
    for arm in 'BE':
        net,r=fitted('freesolv',arm)
        for _ in range(5):predict_text(net,tokenizer(),b)
        torch.cuda.synchronize()
        for j in range(20):
            start=time.perf_counter()
            texts=predict_text(net,tokenizer(),b)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            records.append(dict(arm=arm,trial=j+1,device=torch.cuda.get_device_name(),n=len(ids),
                                milliseconds=elapsed*1000,decoded_characters=sum(len(x) for x in texts),
                                checkpoint_sha256=r['checkpoint_sha256']))
        del net
    table(path,records)
    print('Greedy generation timed for two retained FreeSolv checkpoints',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--steps',nargs='+',default=['replay','gradients','common_padding','timing'])
    a=p.parse_args()
    d=a.out.resolve();d.mkdir(exist_ok=True,parents=True)
    torch.backends.cuda.matmul.allow_tf32=True
    record={'started_utc':timestamp(),'python':platform.python_version(),'torch':str(torch.__version__),
            'device':torch.cuda.get_device_name(),'source_sha256':file_sha(Path(__file__)),'steps':a.steps}
    for name in a.steps:
        {'replay':esol_replay,'gradients':gradients,'common_padding':pad_probe,'timing':decode_timing}[name](d)
        record[name+'_utc']=timestamp()
        write(d/'execution.json',record)
if __name__=='__main__':main()
