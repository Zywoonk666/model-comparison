"""Select by validation in each log, then join task CSVs on the shared manifest."""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev

repo=Path('/root/model-comparison')
gift=repo/'GIFT'
work=Path(__file__).resolve().parent
archive=work.parent/'gimlet-placement-study'
sys.path[:0]=[str(archive),str(gift)]
import verify
from comparison_protocol import load_task
dsnames={'bace':'BACE','bbbp':'BBBP','hiv':'HIV','tox21':'Tox21','esol':'ESOL','freesolv':'FreeSolv'}
focus=('bace','bbbp','freesolv')
rerun={'hiv','tox21','esol'}
def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def checksums(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run_rows(base,arm,d,seed):
    verify.work=base
    v=verify.verify(arm,d,seed)
    leaf=base/'raw'/arm/d/f'seed{seed}'
    raw=read(leaf/'results.csv')
    if arm=='enc6':
        assert (leaf/'train.log').read_text().count('Adapter tuning: bottleneck=64, adapter parameters=402816, total trainable=16838016')==len(raw)
    return v,raw

def get_data(partial=False):
    results={}
    checks=[]
    for seed in (6,7,8):
        for d in (dsnames if seed==6 else focus):
            use_rerun=seed==6 and d in rerun
            if use_rerun and not (work/'raw/enc6'/d/'seed6/done').exists():
                if partial: continue
                raise ValueError(d+' incomplete')
            _,orig=run_rows(archive,'original',d,seed)
            baseline=gift/(f'cache/bace_seed{seed}_ot_gem_mask' if d=='bace' else f'cache/gift_5datasets_seeds5-9/{d}/seed{seed}')
            old_gift=gift/'cache/baselines/gift_adapter/shot128_seed6'/f'{d}.csv' if seed==6 else (
                archive/f'raw/gift_dec/bace/seed{seed}/results.csv' if d=='bace' else Path(f'/root/.cache/gift-six-encoder-run/controls/seed{seed}/{d}/{d}.csv'))
            new_gift=gift/f'cache/baselines/gift_adapter_encoder/shot128_seed{seed}/{d}.csv'
            archived,arch_rows=run_rows(archive,'enc6',d,seed)
            actual,adapter=run_rows(work,'enc6',d,seed) if use_rerun else (archived,arch_rows)
            if use_rerun:
                old=archive/f'raw/enc6/{d}/seed6'
                new=work/f'raw/enc6/{d}/seed6'
                compare_params=['dataset','settings','manifests']
                plans=[json.loads((p/'plan.json').read_text())['plan'] for p in (old,new)]
                assert all(plans[0][k]==plans[1][k] for k in compare_params)
                c1,c2=[p['command'].copy() for p in plans]
                for cmd in (c1,c2): cmd[cmd.index('--output_result_to_file')+1]='OUT'
                assert c1==c2
                aud=[[json.loads(l) for l in (p/'audit.jsonl').read_text().splitlines()] for p in (old,new)]
                for tag in ('initial','first_batch'):
                    old_info=[r for r in aud[0] if r['kind']==tag]
                    new_info=[r for r in aud[1] if r['kind']==tag]
                    if old_info: assert old_info==new_info,(d,tag)
                checks.append(dict(ds=d, tasks=len(adapter), max_test_diff=max(abs(float(a['test_best'])-float(b['test_best'])) for a,b in zip(arch_rows,adapter)),
                                   max_valid_diff=max(abs(float(a['valid_best'])-float(b['valid_best'])) for a,b in zip(arch_rows,adapter)),
                                   same_epochs=all(a['best_epoch']==b['best_epoch'] for a,b in zip(arch_rows,adapter)),
                                   equal_csv=checksums(old/'results.csv')==checksums(new/'results.csv'),
                                   nans=[(t['task'],t['nonfinite_loss']) for t in actual['tasks'] if t['nonfinite_loss']],
                                   coverage=actual['tasks'][0]['test_coverage']))
            columns=[orig,adapter,read(baseline/'result.csv'),read(old_gift),read(new_gift)]
            ids=list(range(12 if d=='tox21' else 1))
            assert all([int(r['split']) for r in column]==ids for column in columns)
            for i in ids:
                local_protocol=(gift/'cache/graph2token_protocol' if seed==6 else Path('/root/.cache/gift-study/formal-protocol'))
                mf=Path(d)/f'task_{i}_seed_{seed}_shot_128.json'
                m=load_task(local_protocol/mf);historical=load_task(baseline/'splits'/mf)
                assert all(m[k]==historical[k] for k in ('dataset','task','splits','prompts','settings'))
                for j,col in enumerate(columns):
                    r=col[i]
                    assert r['dataset']==d and int(r['runseed'])==seed and r['prompt']==m['prompts'][0]
                    assert int(r['epoch'])==60 and float(r['lr'])==.01 and math.isfinite(float(r['test_best']))
                    if j!=2:
                        assert r['protocol_sha256']==m['protocol_sha256'] and int(r['few_shot'])==128
                        assert r['metric']==('residual_std_ddof1' if d in ('freesolv','esol') else 'roc_auc')
                assert orig[i]['model_variant']=='linear' and adapter[i]['model_variant']=='adapter'
                assert columns[-1][i]['adapter_placement']=='after_each_encoder_block'
            results[d,seed]=[mean(float(r['test_best']) for r in c) for c in columns]
    return results,checks
if __name__=='__main__':
    out,checks=get_data('--partial' in sys.argv)
    for key,item in out.items(): print(key,*[round(v,7) for v in item])
    for check in checks: print(check)
    if '--full' in sys.argv:
        assert len(out)==12 and {q['ds'] for q in checks}==rerun and sum(q['tasks'] for q in checks)==14
        with (work/'comparison.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['dataset','runseed','metric','n_tasks','GIMLET_original','GIMLET_adapter','GIFT_no_adapter','GIFT_decoder_adapter','GIFT_encoder_adapters'])
            for (d,seed),values in out.items():
                w.writerow([dsnames[d],seed,('residual_std_ddof1' if d in ('freesolv','esol') else 'roc_auc'),12 if d=='tox21' else 1,*values])
        (work/'verified.json').write_text(json.dumps({'results':{f'{d}/{seed}':v for (d,seed),v in out.items()},'rerun':checks},indent=2)+'\n')
