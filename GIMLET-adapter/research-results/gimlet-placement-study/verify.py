"""Check the original protocol and independently reselect each epoch from its log."""
import csv
import json
import math
import re
import sys
from itertools import product
from pathlib import Path
from statistics import mean

work=Path(__file__).resolve().parent
gift=Path('/root/model-comparison/GIFT')
sys.path.insert(0,str(gift))
from comparison_protocol import load_task
ds_all=['bace','bbbp','hiv','tox21','esol','freesolv']
ds_focus=['bace','bbbp']
arms=['original','none','dec_untied','dec_tied','enc_last','enc_shared','enc6']
seeds=[6,7,8]
expected=set(product(arms,ds_focus,seeds)) | set(product(['original','enc6'],ds_all,[6])) | set(product(['gift_dec','gift_dec_slowlr','gift_enc_last','gift_enc6'],['bace'],seeds))
expected |= set(product(['original','enc6','dec_tied','enc_last'],['freesolv'],seeds))
def read_csv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def metric_set(s): return {k:float(v) for k,v in re.findall(r"'([^']+)':\s*([^,}\s]+)",s)}
def verify(arm,ds,seed):
    p=work/'raw'/arm/ds/f'seed{seed}'
    assert (p/'done').exists()
    info=json.loads((p/'plan.json').read_text()); assert info['arm']==arm
    plan=info['plan']; st=plan['settings']; cmd=plan['command']
    assert (st['runseed'],st['seed'],st['few_shot'],st['epochs'],st['batch_size'],st['grad_accum_step'],st['lr'],st['eval_epochs'])==(seed,42,128,60,128,8,.01,[19,39,59])
    assert st['split']=='scaffold' and '--paired_scoring' not in cmd
    text=(p/'train.log').read_text()
    logs=re.split(r'^label split:\s*(\d+)\s*$',text,flags=re.M)
    tasks=list(range(12 if ds=='tox21' else 1))
    assert [int(k) for k in logs[1::2]]==tasks
    rows=read_csv(p/'results.csv')
    assert [int(r['split']) for r in rows]==tasks
    tmp=[]
    for k,r,log,m in zip(tasks,rows,logs[2::2],plan['manifests']):
        assert (r['dataset'],int(r['runseed']),int(r['epoch']),int(r['few_shot']),float(r['lr']))==(ds,seed,60,128,.01)
        manifest=load_task(Path(cmd[cmd.index('--comparison_protocol_dir')+1])/ds/f'task_{k}_seed_{seed}_shot_128.json')
        assert m['task']==k and r['protocol_sha256']==m['protocol_sha256']==manifest['protocol_sha256']
        assert manifest['prompts']==[r['prompt']] and manifest['settings']==st
        assert len(manifest['splits']['train'])==int(r['n_train'])
        losses=re.findall(r'^Epoch: (\d+)\nLoss: (\S+)',log,re.M)
        assert [int(t) for t,v in losses]==list(range(1,61))
        scores=[(metric_set(x),metric_set(y)) for x,y in re.findall(r'^train: [^\n]*?\tval: (.*?)\ttest: (.+)$',log,re.M)]
        assert len(scores)==3 and all(math.isfinite(item['score']) for pair in scores for item in pair)
        choose=max if manifest['task_type']=='cla' else min
        i=choose(range(3),key=lambda j:scores[j][0]['score'])
        assert i==int(r['best_val_idx']) and st['eval_epochs'][i]==int(r['best_epoch'])
        v,t=scores[i]; assert math.isclose(v['score'],float(r['valid_best']),abs_tol=1e-12) and math.isclose(t['score'],float(r['test_best']),abs_tol=1e-12)
        if 'ratio' in t: assert 0<t['ratio']<=1
        tmp.append(dict(task=k,valid=v['score'],test=t['score'],test_at59=scores[-1][1]['score'],valid_at59=scores[-1][0]['score'],epoch=st['eval_epochs'][i],test_coverage=t.get('ratio'),
                        nonfinite_loss=sum(not math.isfinite(float(l)) for _,l in losses),protocol=r['protocol_sha256']))
    audit=list(map(json.loads,(p/'audit.jsonl').read_text().splitlines()))
    init=[x for x in audit if x['kind']=='initial']
    assert len(init)==len(tasks)+1
    first=[x for x in audit if x['kind']=='first_batch']
    ev=[x for x in audit if x['kind']=='eval']
    chosen_probe=None
    if ev:
        assert len(tasks)==1 and len(ev)==6
        ix=st['eval_epochs'].index(tmp[0]['epoch'])
        chosen_probe=ev[2*ix+1]
        assert math.isclose(chosen_probe['on'],tmp[0]['test'],abs_tol=1e-12)
    return dict(arm=arm,dataset=ds,seed=seed,mean_test=mean(x['test'] for x in tmp),
                mean_validation=mean(x['valid'] for x in tmp),mean_test_at59=mean(x['test_at59'] for x in tmp),tasks=tmp,probe=chosen_probe,
                initial=init[-1],first_batch=first[-1] if first else None)
def main():
    runs={}
    for arm,ds,sd in sorted(expected):
        if (work/'raw'/arm/ds/f'seed{sd}'/'done').exists():
            runs[(arm,ds,sd)]=verify(arm,ds,sd)
    for ds,sd in product(ds_focus+['freesolv'],seeds):
        native=[r for (a,d,s),r in runs.items() if a in arms and d==ds and s==sd]
        common=[r for r in native if r['arm']!='original']
        for field,subset in [('base_sha',native),('rng_sha',common),('adapter_sha',common)]:
            assert len({r['initial'][field] for r in subset})<=1, (ds,sd,field)
        for field in ['batch_sha','logits_sha']:
            assert len({r['first_batch'][field] for r in common if r['first_batch']})<=1,(ds,sd,field)
    for sd in seeds:
        group=[r for (a,d,s),r in runs.items() if a.startswith('gift_') and s==sd]
        for key in ('base_sha','rng_sha','adapter_sha'):
            assert len({r['initial'][key] for r in group})<=1,(sd,key)
    print('Verified',len(runs),'/',len(expected),'dataset runs,',sum(len(v['tasks']) for v in runs.values()),'task fits.')
    for ds in ds_all:
        cols=['original','enc6']+(['dec_tied','enc_last','enc_shared','dec_untied','none'] if ds in ds_focus else [])
        print(ds, ' '.join(f"{a}={runs[a,ds,6]['mean_test']:.4f}" for a in cols if (a,ds,6) in runs))
    if '--full' in sys.argv:
        assert set(runs)==expected, expected-set(runs)
        (work/'verified.json').write_text(json.dumps(list(runs.values()),indent=2,allow_nan=False)+'\n')
    return runs
if __name__=='__main__': main()
