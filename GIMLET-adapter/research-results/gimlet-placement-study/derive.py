import csv
import json
from pathlib import Path
from statistics import mean,stdev
from itertools import product

work=Path(__file__).resolve().parent
gift=Path('/root/model-comparison/GIFT')
data=json.loads((work/'verified.json').read_text())
R={(v['arm'],v['dataset'],v['seed']):v for v in data}
arms=['original','none','dec_untied','dec_tied','enc_last','enc_shared','enc6']
seeds=(6,7,8)
def fmt(vals): return f'{mean(vals):.4f} ± {stdev(vals):.4f}'
print('SEED 6, endpoints GIMLET original / GIMLET enc6 / GIFT dec')
with (gift/'cache/baselines/gift_adapter/shot128_seed6/dataset_summary.csv').open() as f:
    for row in csv.DictReader(f):
        ds=row['dataset']; o,e=R['original',ds,6],R['enc6',ds,6]
        print(ds,*(round(x,5) for x in (o['mean_test'],e['mean_test'],float(row['adapter_test']),e['mean_test']-o['mean_test'])),
              'coverage',o['tasks'][0]['test_coverage'],e['tasks'][0]['test_coverage'])
print('ARMS, BACE & BBBP test mean ± SD')
for a in arms:
    print(a,*[fmt([R[a,d,s]['mean_test'] for s in seeds]) for d in ('bace','bbbp')])
print('ABLATED PAIRS BACE, BBBP: signed mean, individual seeds, validation diff')
for a,b in [('enc6','original'),('enc6','none'),('enc_last','dec_tied'),('enc_shared','enc_last'),('enc6','enc_shared'),('dec_tied','dec_untied'),('enc6','dec_tied')]:
    for d in ('bace','bbbp'):
        q=[R[a,d,s]['mean_test']-R[b,d,s]['mean_test'] for s in seeds]; v=[R[a,d,s]['mean_validation']-R[b,d,s]['mean_validation'] for s in seeds]
        print(a,b,d,round(mean(q),5),[round(x,5) for x in q],'val',round(mean(v),5))
print('DIAGNOSTICS, TEST AT VALIDATION-SELECTED CHECKPOINT')
for a in ['enc6','dec_untied','gift_dec','gift_dec_slowlr','gift_enc_last','gift_enc6']:
    for d in (['bace'] if a.startswith('gift_') else ['bace','bbbp']):
        r=[R[a,d,s] for s in seeds]; p=[x['probe'] for x in r]
        print(a,d,fmt([x['mean_test'] for x in r]), 'scores',[round(x['mean_test'],5) for x in r],'on-off',[round(x['on']-x['off'],5) for x in p],'shift SD',[round(x['shift_sd'],6) for x in p], 'activation',[round(mean(x.get('active_probe_by_layer',x.get('active_last_token_by_layer'))),4) for x in p])
print('GIFT original BACE',fmt([float(next(csv.DictReader((gift/f'cache/bace_seed{s}_ot_gem_mask/result.csv').open()))['test_best']) for s in seeds]))
print('nonfinite losses GIMLET suite')
for a in ('original','enc6'):
    print(a,sum(t['nonfinite_loss'] for (arm,ds,s),r in R.items() if arm==a and s==6 for t in r['tasks']))
