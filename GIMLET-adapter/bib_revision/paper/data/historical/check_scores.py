"""Reproduce descriptive sensitivity checks from the four-decimal tables.
Run with Python 3 (standard library only). No training or raw log access.
"""
import csv
from decimal import Decimal as D
from pathlib import Path
from statistics import mean, stdev

def read(name):
    with (Path(__file__).resolve().parent/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

rows = read("per-seed.csv")
props = read("tox21-properties.csv")
cols = ['adapter', 'adapter_progressive', 'adapter_gem_progressive']
assert len(rows) == 30 and len(props) == 180
assert len({(r['dataset'], r['seed']) for r in rows}) == 30
assert len({(r['configuration'],r['seed'],r['property_id']) for r in props})==180
print("The four-decimal inputs can yield small differences from unrounded study summaries.")
for name in dict.fromkeys(r['dataset'] for r in rows):
    subset = [r for r in rows if r['dataset']==name]
    assert sorted(int(r['seed']) for r in subset) == [5,6,7,8,9]
    print(name)
    for c in cols:
        v = [D(r[c]) for r in subset]
        print(f"  {c}: {mean(v):.6f} (sample SD {stdev(v):.6f})")
    for i,c in enumerate(['delta_mask','delta_gem']):
        v = [D(r[c]) for r in subset]
        assert all(abs(D(r[cols[i+1]])-D(r[cols[i]])-D(r[c]))<=D('0.0001') for r in subset)
        loo = [mean(v[:j]+v[j+1:]) for j in range(5)]
        print(f"  {c}: {mean(v):+.6f}, "
              f"range [{min(v):+.4f}, {max(v):+.4f}], "
              f"leave-one-seed-out [{min(loo):+.6f}, {max(loo):+.6f}]")
for r in rows:
    if r['dataset']!='Tox21':
        continue
    for c in cols:
        selected = [p for p in props if p['configuration']==c and p['seed']==r['seed']]
        assert sorted(int(p['property_id']) for p in selected)==list(range(12))
        assert all(p['selected_epoch'] in ['19','39','59'] for p in selected)
        assert abs(mean(D(p['test_roc_auc']) for p in selected)-D(r[c])) < D('0.0001')
print("Tox21, mean change after adding GEM to the progressive configuration")
for j in range(12):
    subset = [p for p in props if int(p['property_id'])==j]
    v = [mean(D(p['test_roc_auc']) for p in subset if p['configuration']==c) for c in cols]
    print(f"  {subset[0]['raw_assay']}: {v[2]-v[1]:+.5f}")

# Baseline studies contribute reported summary values, not paired runs.
from decimal import ROUND_HALF_UP

few = read('few-shot.csv')
external = read('full-data-references.csv')
assert len(few)==26 and len(external)==33
assert all(r["seeds"]=="5" for r in few)
assert len({(r["dataset"],r["model"]) for r in few})==26
assert len({(r["dataset"],r["model"]) for r in external})==33
metrics={r['model']:r['reported_metric'] for r in few if r['dataset']=='ESOL'}
assert metrics=={'KVPLM':'RMSE','GIMLET':'RMSE','GIFT':'Residual SD'}
by_model = {m:{r['dataset']:D(r['mean']) for r in few if r['model']==m and r['reported_metric']=='ROC-AUC'} for m in ['KVPLM','MoMu','GIMLET','GIFT']}
tasks=['BACE','HIV','BBBP','Tox21']
for model,v in by_model.items():
    assert abs(mean(v[d] for d in tasks)-v['Average'])<=D('0.0005')
    if model!='GIFT':
        print(f"GIFT minus {model}, difference of reported averages: {by_model['GIFT']['Average']-v['Average']:+.3f}")
diff=[by_model['GIFT'][d]-by_model['GIMLET'][d] for d in tasks+['Average']]
assert diff==list(map(D,['0.014','-0.036','0.056','-0.007','0.007']))
print('GIFT minus GIMLET, unpaired classification means')
for d,x in zip(tasks+['Average'],diff):
    print(f"{d}: {x:+.3f}")
for r in few:
    if r['model']!='GIFT' or r['dataset']=='Average':
        continue
    v=[D(i['adapter_gem_progressive']) for i in rows if i['dataset']==r['dataset']]
    assert len(v)==5 and abs(mean(v)-D(r['mean']))<=D('0.00055')
    assert abs(stdev(v)-D(r['sd']))<=D('0.00056')
print("Regression comparisons use the matched configurations only.")
print("Published four-task means from rounded per-dataset scores")
for model in dict.fromkeys(r['model'] for r in external):
    v={r['dataset']:D(r['mean']) for r in external if r['model']==model and r['metric']=='ROC-AUC'}
    if set(v)=={'BACE','HIV','BBBP','Tox21'}:
        print(model,mean(v.values()).quantize(D('0.001'),rounding=ROUND_HALF_UP))
    else:
        assert model=='MolCA (1D + 2D)' and 'HIV' not in v
        print(model,"four-task mean unavailable")

# Verify every summary against its available source at the reported precision.
ab = read('ablation.csv')
assays = read('tox21-summary.csv')
sens = read('sensitivity.csv')
keys = dict(zip(['Adapter','Adapter + Mask','GIFT'],cols))
assert len(ab)==len({(r['dataset'], r['variant']) for r in ab})==18
assert len(assays)==len({(r['configuration'],r['property_id']) for r in assays})==36
assert len(sens)==len({(r['dataset'],r['omitted_seed']) for r in sens})==30
for r in ab:
    v=[D(t[keys[r['variant']]]) for t in rows if t['dataset']==r['dataset']]
    assert len(v)==5 and abs(mean(v)-D(r['mean']))<=D('0.00055')
    assert abs(stdev(v)-D(r['sample_sd']))<=D('0.00056')
    if r['variant']=='GIFT':
        report=next(x for x in few if x['model']=='GIFT' and x['dataset']==r['dataset'])
        assert (report['mean'], report['sd'])==(r['mean'],r['sample_sd'])
for r in assays:
    a=[q for q in props if q['property_id']==r['property_id'] and q['configuration']==r['configuration']]
    assert all(q['raw_assay']==r['raw_assay'] and q['instruction_topic']==r['instruction_topic'] for q in a)
    v=[D(q['test_roc_auc']) for q in a]
    assert len(v)==5
    assert mean(v).quantize(D('0.001'),rounding=ROUND_HALF_UP)==D(r['mean_auc'])
    assert stdev(v).quantize(D('0.001'),rounding=ROUND_HALF_UP)==D(r['sample_sd'])
for r in sens:
    for c in ('delta_mask','delta_gem'):
        v=[D(a[c]) for a in rows if a['dataset']==r['dataset'] and a['seed']!=r['omitted_seed']]
        assert len(v)==4 and mean(v)==D(r['mean_'+c])
print('Verified all 18 ablation summaries, 36 assay summaries and 30 sensitivity records.')
