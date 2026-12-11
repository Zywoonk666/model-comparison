import csv
import re
from pathlib import Path
from statistics import mean,stdev
from collections import defaultdict
repo=Path('/root/model-comparison')
out=repo/'GIFT/research-results'
f=Path(__file__).resolve().parent.parent/'GIFT-GIMLET-comparison.csv'
with f.open(newline='') as s: raw=list(csv.DictReader(s))
d={(r['dataset'],int(r['runseed'])):r for r in raw}
expected={(n,6) for n in ['BACE','BBBP','HIV','Tox21','ESOL','FreeSolv']}|{(n,s) for n in ('BACE','BBBP','FreeSolv') for s in (7,8)}
assert set(d)==expected and len(raw)==12
md=out/'GIFT-encoder-adapter.md';body=md.read_text()
lines=[[v.strip().strip('*') for v in l.strip('|').split('|')] for l in body.splitlines() if any(l.startswith('| '+a+' |') for a,s in expected if s==6)]
assert len(lines)==9
names=['GIMLET_original','GIMLET_adapter','GIFT_no_adapter','GIFT_decoder_adapter','GIFT_encoder_adapters']
for line in lines[:6]:
    name=line[0];r=d[name,6]
    assert line[2:7]==[f'{float(r[n]):.4f}' for n in names]
    assert line[7:]==[f'{float(r[names[-1]])-float(r[n]):+.4f}' for n in names[2:4]]
    assert int(r['n_tasks'])==(12 if name=='Tox21' else 1)
for line in lines[6:]:
    name=line[0]; ns=zip(*[[float(d[name,s][k]) for k in names] for s in (6,7,8)])
    orig,a,base,dec,gift=ns
    vals=lambda v: ' / '.join(f'{x:.4f}' for x in v)
    fmt=lambda v: f'{mean(v):.4f} ± {stdev(v):.4f}'
    assert line[1:]==[f'{mean(orig):.4f}',vals(a),fmt(a),f'{mean(base):.4f}',f'{mean(dec):.4f}',vals(gift),fmt(gift)]
for link in re.findall(r'\]\(([^)]+)\)',body):
    p=Path(link)
    assert (p if p.is_absolute() else md.parent/p).exists(),link
print('Verified 12 comparison CSV rows, both report tables and source links.')
