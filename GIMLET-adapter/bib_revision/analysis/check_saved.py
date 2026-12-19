"""Independent score rebuild, including numeric parsing, fallback and label-ID join."""
import csv
import gzip
import json
import math
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from ..tasks import ROOT,REG,dataset
from ..metrics import parse_number

@lru_cache(maxsize=64)
def manifest(path):
    return json.loads(path.read_text())

@lru_cache(maxsize=17)
def truth_lookup(task):
    return {int(k): v for k, v in manifest(ROOT/'manifests'/f'{task}_labels.json').items()}

def verify_file(path,config,part):
    task=config['task']
    m=ROOT/'manifests'
    labels=truth_lookup(task)
    with gzip.open(path,'rt') as f:
        rows=list(csv.DictReader(f))
    ids=[int(r['molecule_id']) for r in rows]
    if len(set(ids))!=len(ids):
        raise ValueError(f'duplicate molecule in {path}')
    if not config['smoke']:
        pool=manifest(m/f'{dataset(task)}_splits.json')[str(config['split'])][part]
        assert set(ids)==set(pool).intersection(labels)
    actual=np.array([labels[i] for i in ids])
    np.testing.assert_array_equal(actual,[float(r['truth']) for r in rows])
    pred=np.array([float(r['prediction']) for r in rows])
    if task not in REG:
        return dict(n=len(ids),prevalence=float(actual.mean()),positives=int(sum(actual)),
                    roc_auc=float(roc_auc_score(actual,pred)),average_precision=float(average_precision_score(actual,pred)))
    key='{split}-{seed}-{budget}'.format(**config)
    support=manifest(m/f'{task}_support.json')[key]
    if config['smoke']:
        support=support[:2]+support[-2:]
    fallback=float(np.mean([labels[i] for i in support]))
    failures=0
    for row in rows:
        x=parse_number(row['raw'])
        failures+=x is None
        assert row['status']==('invalid' if x is None else 'ok')
        assert float(row['prediction'])==(fallback if x is None else x)
        assert row['parsed']=='' if x is None else float(row['parsed'])==x
    errors=pred-actual
    rss=float(sum(errors**2)); tss=float(sum((actual-actual.mean())**2))
    return dict(n=len(ids),rmse=math.sqrt(rss/len(ids)),mae=float(np.mean(abs(errors))),bias=float(errors.mean()),
                residual_sd=float(np.std(errors,ddof=1)) if len(ids)>1 else None,r2=1-rss/tss if tss else None,
                parse_failures=failures,failure_rate=failures/len(ids))

def compare(actual,record):
    for k,v in actual.items():
        if v is None:
            assert record[k] is None
        else:
            assert math.isclose(record[k],v,rel_tol=1e-10,abs_tol=1e-12),(k,v,record[k])

if __name__=='__main__':
    import sys
    for path in map(Path,sys.argv[1:]):
        r=json.loads((path/'result.json').read_text())
        for v in r['validation']:
            ep=v['epoch']
            f=path/('valid.csv.gz' if ep is None else f'valid-{ep}.csv.gz')
            compare(verify_file(f,r['config'],'valid'),v['metrics'])
        for cond,met in r.get('test',{}).items():
            compare(verify_file(path/f'test-{cond}.csv.gz',r['config'],'test'),met)
        print('Verified',path)
