import csv
import json
from pathlib import Path
from statistics import mean,stdev
from itertools import product

work=Path(__file__).resolve().parent
arms=('original','none','dec_untied','dec_tied','enc_last','enc_shared','enc6')
pairs=(('enc6','original'),('enc6','none'),('enc_last','dec_tied'),('enc_shared','enc_last'),('enc6','enc_shared'),('dec_tied','dec_untied'),('enc6','dec_tied'))
runs={}
for p in (work/'raw').glob('*/*/seed*/done'):
    arm,ds,ss=p.parent.relative_to(work/'raw').parts
    with (p.parent/'results.csv').open() as f: r=list(csv.DictReader(f))
    runs[arm,ds,int(ss[4:])]=dict(valid=mean(float(x['valid_best']) for x in r),test=mean(float(x['test_best']) for x in r))
def stats(values):
    if not values: return '-'
    return f'{mean(values):.4f}' +(f' ({stdev(values):.4f})' if len(values)>1 else '')
if __name__=='__main__':
    for ds in ('bace','bbbp'):
        print(ds,'test (sample SD)')
        for arm in arms:
            q=[runs[arm,ds,s]['test'] for s in (6,7,8) if (arm,ds,s) in runs]
            print(arm,stats(q),[round(a,4) for a in q])
        print('paired differences')
        for a,b in pairs:
            q=[runs[a,ds,s]['test']-runs[b,ds,s]['test'] for s in (6,7,8) if (a,ds,s) in runs and (b,ds,s) in runs]
            print(a,b,stats(q),[round(x,4) for x in q])
