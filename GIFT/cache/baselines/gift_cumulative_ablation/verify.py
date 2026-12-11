"""Independently validate real runs, pairing and per-property checkpoint selection."""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean,stdev

work=Path(__file__).resolve().parent
gift=Path('/root/model-comparison/GIFT');sys.path.insert(0,str(gift))
from comparison_protocol import load_task
stages={'full':(True,True,True),'no_ot':(False,True,True),'no_ot_gem':(False,False,True),'no_ot_gem_relax':(False,False,False)}
names={'bace':'BACE','bbbp':'BBBP','hiv':'HIV','tox21':'Tox21','esol':'ESOL','freesolv':'FreeSolv'}
pairs=[(d,6) for d in names]+[('bbbp',7),('bbbp',8)]
def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def metrics(s): return {k:float(v) for k,v in re.findall(r"'([^']+)':\s*([^,}\s]+)",s)}
def close(a,b): return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12)
def verify(arm,d,seed):
    l=work/'raw'/arm/d/f'seed{seed}'
    audit=[json.loads(x) for x in (l/'audit.jsonl').read_text().splitlines()]
    a={(r['kind'],r['seq']):r for r in audit if r['kind']!='mask'}
    masks={(r['seq'],r['layer']):r['blocked'] for r in audit if r['kind']=='mask'}
    ref=[json.loads(x) for x in (work/'raw/full'/d/f'seed{seed}/audit.jsonl').read_text().splitlines()]
    ra={(r['kind'],r['seq']):r for r in ref if r['kind']!='mask'}
    stage=stages[arm]; ot,gem,relax=stage
    n=12 if d=='tox21' else 1
    cfg=json.loads((l/'plan.json').read_text());cmd=cfg['command'];st=cfg['settings']
    val=lambda k:cmd[cmd.index('--'+k)+1]
    for key,v in zip(('use_ot_alignment','use_graph_expert','use_progressive_mask'),stage):
        assert val(key)==str(v)
    assert val('few_shot_fashion')=='adapter' and val('use_projector')=='True' and val('model_name_or_path')=='haitengzhao/gimlet' and val('adapter_dim')=='64'
    assert (st['runseed'],st['seed'],st['few_shot'],st['epochs'],st['batch_size'],st['grad_accum_step'],st['lr'],st['weight_decay'],st['eval_epochs'],st['split'],st['optimizer'])==(seed,42,128,60,128,8,.01,0.,[19,39,59],'scaffold','Adam')
    assert '--paired_scoring' not in cmd and '--comparison_tasks' not in cmd
    for j in range(n+1):
        assert a['pretrained',j]['sha']==ra['pretrained',j]['sha']
        x=a['init',j];ref_init=ra['init',j]
        assert tuple(x['flags'])==stage and x['backbone']==('GraphExpertEncoderLayer' if gem else 'T5Block')
        assert all(x[k]==ref_init[k] for k in ('adapters','projector','head','cpu_rng','gpu_rng'))
        if j:
            assert a['first_batch',j]['sha']==ra['first_batch',j]['sha']
            assert [masks[j,i] for i in range(6)]==[True]*4+[not relax]*2
    data=read(l/'result.csv')
    log=(l/'train.log').read_text()
    parts=re.split(r'^label split:\s*(\d+)\s*$',log,flags=re.M)
    assert [int(v) for v in parts[1::2]]==list(range(n))
    assert [int(r['split']) for r in data]==list(range(n))
    gdir=gift.parent/'GIMLET-adapter/research-results/gimlet-seed6-retest/raw/enc6' if seed==6 and d in ('hiv','tox21','esol') else gift.parent/'GIMLET-adapter/research-results/gimlet-placement-study/raw/enc6'
    gr=read(gdir/d/f'seed{seed}/results.csv')
    previous=read(gift/f'cache/baselines/gift_adapter_encoder/shot128_seed{seed}/{d}.csv')
    out=[]
    for i,(r,segment,g,prev) in enumerate(zip(data,parts[2::2],gr,previous)):
        assert 'Encoder adapters: layers=6, width=64, parameters=402816' in segment
        assert f'Innovation tuning parameters: head=16435200, projector=1052672, graph_expert={17301504 if gem else 0}, graph_expert_lr=0.0001' in segment
        assert f'Trainable parameters: {35192192 if gem else 17890688}' in segment
        m=load_task(Path(val('comparison_protocol_dir'))/d/f'task_{i}_seed_{seed}_shot_128.json')
        assert r['protocol_sha256']==g['protocol_sha256']==prev['protocol_sha256']==m['protocol_sha256']==cfg['manifests'][i]['protocol_sha256']
        assert m['settings']==st and m['prompts']==[r['prompt']]==[g['prompt']]
        assert len(m['splits']['train'])==int(r['n_train'])
        assert (r['dataset'],int(r['runseed']),int(r['epoch']),float(r['lr']),r['metric'],r['model_variant'],r['adapter_placement'],int(r['adapter_layers']),int(r['adapter_dim']),r['alignment_mode'])==(d,seed,60,.01,g['metric'],'gift_adapter','after_each_encoder_block',6,64,'sinkhorn' if ot else 'off')
        losses=re.findall(r'^Epoch: (\d+)\nLoss: (\S+)',segment,re.M)
        assert [int(e) for e,v in losses]==list(range(1,61))
        shots=[(metrics(v),metrics(t)) for v,t in re.findall(r'^train: [^\n]*?\tval: (.*?)\ttest: (.+)$',segment,re.M)]
        assert len(shots)==3 and all(math.isfinite(met['score']) for pair in shots for met in pair)
        choose=max if m['task_type']=='cla' else min
        idx=choose(range(3),key=lambda j:shots[j][0]['score'])
        valid,test=shots[idx]
        assert int(r['best_val_idx'])==idx and int(r['best_epoch'])==st['eval_epochs'][idx]
        assert close(r['test_best'],test['score']) and close(r['valid_best'],valid['score'])
        if 'ratio' in test: assert 0<test['ratio']<=1
        out.append(dict(task=i,epoch=st['eval_epochs'][idx],valid=valid['score'],test=test['score'],gimlet=float(g['test_best']),
            historical_full=float(prev['test_best']),historical_epoch=int(prev['best_epoch']),coverage=test.get('ratio'),rmse=test.get('rmse_standard'),
            nonfinite=[int(e) for e,v in losses if not math.isfinite(float(v))]))
    assert len(out)==n
    return out

def main():
    all_runs={}
    for d,s in pairs:
        for arm in stages:
            leaf=work/'raw'/arm/d/f'seed{s}'
            if (leaf/'done').is_file(): all_runs[arm,d,s]=verify(arm,d,s)
    print('Verified',len(all_runs),'/ 32 runs,',sum(len(t) for t in all_runs.values()),'/ 76 fits')
    for d,s in pairs:
        vs=[all_runs.get((arm,d,s)) for arm in stages]
        if any(vs):
            print(d,s,*[f'{mean(t["test"] for t in v):.6f}' if v else '...' for v in vs],f'GIMLET {mean(t["gimlet"] for t in next(v for v in vs if v)):.6f}')
    if '--full' not in sys.argv: return
    assert len(all_runs)==32 and sum(map(len,all_runs.values()))==76
    for name,sha in json.loads((work/'source.sha256.json').read_text()).items(): assert hashlib.sha256((gift/name).read_bytes()).hexdigest()==sha
    p=Path('/root/.cache/gift-study/gimlet/pytorch_model.bin')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    assert h.hexdigest()==(work/'checkpoint.sha256').read_text().split()[0]
    (work/'verified.json').write_text(json.dumps([dict(stage=a,dataset=d,seed=s,tasks=ts) for (a,d,s),ts in all_runs.items()],indent=2,allow_nan=False)+'\n')
    for (a,d,s),ts in all_runs.items():
        for v in ts:
            if v['nonfinite'] or (v['coverage'] is not None and v['coverage']<1):
                print('Diagnostic',a,d,s,v['task'],v['nonfinite'],v['coverage'])
    full=[t for (a,d,s),ts in all_runs.items() if a=='full' for t in ts]
    print('Full arm vs prior run: max test difference',max(abs(t['test']-t['historical_full']) for t in full),'checkpoint changes',sum(t['epoch']!=t['historical_epoch'] for t in full))
if __name__=='__main__':main()
