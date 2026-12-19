"""Verify pilot outcomes and record measured costs before opening test sets."""
from collections import defaultdict
import csv,json
from pathlib import Path
import math, statistics
from .tasks import ROOT,REG
from .analysis.check_saved import verify_file,compare
def main():
    data=[];out=ROOT/'results/pilot'
    for folder,expected in [('smoke',12),('pilot60',16)]:
        paths=sorted((out/folder).glob('*/result.json'))
        assert len(paths)==expected,(folder,len(paths))
        for p in paths:
            r=json.loads(p.read_text());c=r['config'];assert 'test' not in r
            for v in r['validation']:
                e=v['epoch']; pred=p.parent/('valid.csv.gz' if e is None else f'valid-{e}.csv.gz')
                compare(verify_file(pred,c,'valid'),v['metrics'])
            if folder=='pilot60':
                eps=[json.loads(line) for line in (p.parent/'epochs.jsonl').read_text().splitlines()]
                assert len(eps)==60 and all(math.isfinite(e['loss']) and e['updates'][0][0]==128 for e in eps)
                assert [v['epoch'] for v in r['validation']]==[19,39,59]
                data.append(dict(task=c['task'],arm=c['arm'],seconds=r['elapsed_seconds'],gpu_bytes=r['peak_cuda_bytes'],
                      checkpoint_bytes=Path(r['checkpoint']).stat().st_size))
    with (out/'cost.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('12 short fits, 16 full fits, 960 finite epochs, all validation scores rebuilt independently.')
    for x in ['seconds','gpu_bytes','checkpoint_bytes']:
        print(x,min(r[x] for r in data),max(r[x] for r in data))
    print('6.1 single-GPU proxy hours from 16 pilots:',1020*statistics.mean(r['seconds'] for r in data)/3600,
          '(excluding extra test evaluations; BACE/HIV and other assays unmeasured)')
if __name__=='__main__':main()
