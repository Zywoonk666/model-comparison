"""Fixed-batch inference timing on an idle GPU after fitting is complete."""
import csv,time
import torch
from ..run import RunData,tokenizer
from ..tasks import ROOT
from ..variants import DEFAULT_T,make_model
def main():
    data=RunData('bbbp',101,5,64)
    ids=data.valid[:16]
    b=data.batch(ids,'correct',False)
    decoder=torch.zeros((len(ids),1),device='cuda',dtype=torch.long)
    rows=[]
    torch.backends.cuda.matmul.allow_tf32=True
    for arm,t in DEFAULT_T.items():
        net,_=make_model(arm,t,tokenizer(),5,'cuda')
        net.eval()
        with torch.no_grad():
            def run():net(**b,decoder_input_ids=decoder,use_cache=False)
            for i in range(10):run()
            torch.cuda.synchronize();ts=time.perf_counter()
            for i in range(50):run()
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-ts
        rows.append(dict(arm=arm,device=torch.cuda.get_device_name(),precision='FP32 TF32 enabled',
                         task='bbbp',batch_size=len(ids),sequence_length=b['input_ids'].shape[1],
                         warmups=10,timed_forwards=50,mean_ms=elapsed*20,examples_per_second=50*len(ids)/elapsed))
        del net
    from sklearn.ensemble import RandomForestClassifier
    from ..forest import fingerprints
    inputs=fingerprints(data.ds)
    forest=RandomForestClassifier(n_estimators=256,random_state=5,n_jobs=2)
    forest.fit(inputs[data.train],[data.labels[i] for i in data.train])
    batch=inputs[ids]
    for i in range(10):forest.predict_proba(batch)
    ts=time.perf_counter()
    for i in range(50):forest.predict_proba(batch)
    elapsed=time.perf_counter()-ts
    rows.append(dict(arm='H',device='CPU, two sklearn jobs',precision='scikit-learn default',
                     task='bbbp',batch_size=len(ids),sequence_length=None,warmups=10,timed_forwards=50,
                     mean_ms=elapsed*20,examples_per_second=50*len(ids)/elapsed))
    dest=ROOT/'analysis/tables'
    dest.mkdir(exist_ok=True)
    with (dest/'fixed_batch_timing.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
