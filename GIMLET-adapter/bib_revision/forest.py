"""ECFP4 and random forest fit on exactly the neural model's support IDs."""
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from .tasks import ROOT
import csv

@lru_cache(maxsize=6)
def fingerprints(ds):
    with (ROOT/'manifests'/f'{ds}_molecules.csv').open() as f: rows=list(csv.DictReader(f))
    array=np.zeros((max(int(r['molecule_id']) for r in rows)+1,2048),dtype=np.uint8)
    for r in rows:
        fp=AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(r['canonical']),2,nBits=2048)
        DataStructs.ConvertToNumpyArray(fp,array[int(r['molecule_id'])])
    return array

def fit_forest(data,config,out,test,start):
    from .run import record_scores,save_json
    x=fingerprints(data.ds)
    model=(RandomForestRegressor if data.regression else RandomForestClassifier)(n_estimators=256,random_state=config['seed'],n_jobs=2)
    ts=time.monotonic()
    model.fit(x[data.train],[data.labels[i] for i in data.train])
    r=dict(config=config,train_seconds=time.monotonic()-ts,selected_epoch=None)
    for part,ids in [('valid',data.valid)]+([('test',data.test)] if test else []):
        pred=model.predict(x[ids]) if data.regression else model.predict_proba(x[ids])[:,1]
        rows=[dict(molecule_id=i,truth=data.labels[i],prediction=float(v),status='ok',raw=str(v),parsed=float(v),fallback=data.fallback)
              for i,v in zip(ids,pred)]
        met=record_scores(out,('valid' if part=='valid' else 'test-correct'),rows,data.regression)
        if part=='valid':
            r.update(validation=[dict(epoch=None,metrics=met)],best_validation_score=-met['rmse'] if data.regression else met['roc_auc'])
        else:
            r['test']={'correct':met}
    r['elapsed_seconds']=time.monotonic()-start
    save_json(out/'result.json',r)
    return r
