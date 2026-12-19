"""Run the normal entry point in a clean directory and check predictions."""
import csv,gzip,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from ..tasks import ROOT
from .check_saved import compare,verify_file

def main():
    evidence=[]
    for task,arm,budget,t in [('freesolv','B',128,7),('bbbp','H',64,None),('NR-AR','B',64,7)]:
        original=ROOT/'results/formal'/f'{task}_{arm}_s101_r5_n{budget}_t{t}_correct'
        reference=json.loads((original/'result.json').read_text())
        parent=ROOT/'results/reproduction'
        parent.mkdir(exist_ok=True)
        # Preserve the previous audit if the acceptance is repeated.
        clean=Path(tempfile.mkdtemp(prefix=task+'-',dir=parent))
        cmd=[sys.executable,'downstream_test.py','--bib-study','--task',task,'--arm',arm,'--split','101','--seed','5',
             '--budget',str(budget),'--epochs','60','--test','--out',str(clean)]
        with (clean/'command.log').open('w') as f:
            subprocess.run(cmd,cwd=ROOT.parent,check=True,stdout=f,stderr=subprocess.STDOUT)
        r=json.loads((clean/'result.json').read_text())
        assert r['selected_epoch']==reference['selected_epoch']
        score=verify_file(clean/'test-correct.csv.gz',r['config'],'test')
        compare(score,r['test']['correct'])
        with gzip.open(clean/'test-correct.csv.gz','rt') as f, gzip.open(original/'test-correct.csv.gz','rt') as g:
            a=list(csv.DictReader(f));b=list(csv.DictReader(g))
        assert [x['molecule_id'] for x in a]==[x['molecule_id'] for x in b]
        da=np.array([float(x['prediction']) for x in a]);db=np.array([float(x['prediction']) for x in b])
        delta=float(np.max(abs(da-db)))
        evidence.append(dict(task=task,arm=arm,output=str(clean.relative_to(ROOT)),command=cmd,
            exact_rows=(a==b),max_abs_prediction_difference=delta,reference=str(original.relative_to(ROOT)),
            epoch=r['selected_epoch'],metrics=score))
        (parent/'verification.json').write_text(json.dumps(evidence,indent=2))
        np.testing.assert_allclose(da,db,rtol=1e-5,atol=1e-5)
if __name__=='__main__':main()
