import csv
import json
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

directory=Path(__file__).resolve().parent
root=Path('/root/model-comparison/GIFT')
out=root/'cache/baselines/gift_adapter/shot128_seed6'
os.chdir(root)
sys.path.insert(0, str(root))
import basic_pipeline

original_eval = basic_pipeline.eval_result
config=json.loads((out/'run_config.json').read_text())
plan=next(p for p in config['plans'] if p['dataset']=='bace')
cmd=plan['command'].copy()
cmd[cmd.index('--output_result_to_file')+1]=str(directory/'unused.csv')
sys.argv=cmd[1:]
with (out/'bace.csv').open() as stream:
    published,=csv.DictReader(stream)
assert published['best_epoch']=='19'
manifest=json.loads((root/'cache/graph2token_protocol/bace/task_0_seed_6_shot_128.json').read_text())
assert published['protocol_sha256']==plan['manifests'][0]['protocol_sha256']==manifest['protocol_sha256']
validation=[]

class ProbeFinished(Exception):
    pass

def check(model, loader, *args):
    if not validation:
        on=original_eval(model,loader,*args)
        assert len(on[2])==len(manifest['splits']['valid'])
        validation.append(on[0]['score'])
        return on
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
    def restore_rng():
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        torch.cuda.set_rng_state(state[3])
    adapter=model.decoder_adapter
    is_first_step=[]
    active=[]
    def mark_step(*args, **kwargs):
        is_first_step[:] = [kwargs.get('past_key_values') is None]
        return decoder_forward(*args, **kwargs)
    def capture(_, inp, relu):
        if is_first_step == [True]:
            active.append(relu[:,0].detach().cpu())
    decoder_forward=model.decoder.forward
    model.decoder.forward=mark_step
    hook=adapter.activation.register_forward_hook(capture)
    try:
        on=original_eval(model,loader,*args)
    finally:
        hook.remove()
        model.decoder.forward=decoder_forward
    features=torch.cat(active,dim=0)
    assert features.shape==(len(on[2]),64)
    nonzero=(features>0)
    yes,no=args[0][1][0],args[0][0][0]
    projection=(model.lm_head.weight[yes]-model.lm_head.weight[no]) * (model.model_dim**-0.5)
    bias_margin=float(torch.dot(projection,adapter.up.bias).detach())
    print('Bottleneck probe',json.dumps(dict(samples=len(on[2]),features=64,
          active_elements=int(nonzero.sum()),active_features=int(nonzero.any(dim=0).sum()),
          min_active_per_sample=int(nonzero.sum(dim=1).min()),max_active_per_sample=int(nonzero.sum(dim=1).max()),
          bias_only_margin=bias_margin)),flush=True)
    try:
        model.decoder_adapter=None
        restore_rng()
        off=original_eval(model,loader,*args)
    finally:
        model.decoder_adapter=adapter
    restore_rng()
    repeat=original_eval(model,loader,*args)
    assert np.array_equal(on[3],repeat[3]) and np.array_equal(on[2],off[2])
    assert np.array_equal(on[2].ravel(),[r['label'] for r in manifest['splits']['test']])
    a=on[3].ravel()
    b=off[3].ravel()
    result=dict(dataset='BACE',seed=6,epoch=19,n_test=len(a),archived_validation_auc=float(published['valid_best']),
                replay_validation_auc=validation[0],archived_test_auc=float(published['test_best']),
                replay_test_auc_adapter_on=on[0]['score'],replay_test_auc_adapter_off=off[0]['score'],
                changed_yes_no_logit_margins=int(np.count_nonzero(a!=b)),
                changed_zero_threshold_decisions=int(np.count_nonzero((a>0)!=(b>0))),
                mean_abs_margin_change=float(np.abs(a-b).mean()),
                trained_up_weight_frobenius_norm=float(adapter.up.weight.detach().norm()),
                restored_adapter_predictions_match=True)
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    with (directory/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('molecule_id','label','margin_on','margin_off'))
        w.writerows((r['id'],r['label'],float(x),float(y)) for r,x,y in zip(manifest['splits']['test'],a,b))
    print(json.dumps(result),flush=True)
    raise ProbeFinished

basic_pipeline.eval_result=check
try:
    runpy.run_path(str(root/'downstream_test.py'),run_name='__main__')
except ProbeFinished:
    pass
assert (directory/'result.json').is_file()
