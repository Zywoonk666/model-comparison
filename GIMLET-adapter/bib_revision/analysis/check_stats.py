"""Check validation-only selection with a test ordering that contradicts validation."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from .tables import selected_layers, interval
from ..tasks import ASSAYS, SINGLE, REG
from ..prepare import SEEDS, SPLITS

def main():
    rows=[]
    for split in SPLITS:
        for seed in SEEDS:
            for task in [*SINGLE,*ASSAYS]:
                for gem in (False,True):
                    for t in (1,2,3,4,5,7):
                        arm=(('D' if gem else 'B') if t==7 else ('E' if gem else 'C'))
                        rows.append(dict(task=task,arm=arm,split=split,seed=seed,gem=gem,t=t,
                                  id=f'{task}-{arm}-{split}-{seed}-{t}',instruction='correct',condition='correct',
                                  budget=128 if task in REG else 64,valid_score=float(t==3),rmse=1.-.1*t,roc_auc=.1*t))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        selected_layers(pd.DataFrame(rows),p)
        picks=pd.read_csv(p/'validation_selected_layers.csv')
        assert len(picks)==17*3*5*2 and (picks.t==3).all()
        diff=pd.read_csv(p/'selected_vs_fixed.csv')
        fifth=diff[diff.fixed_t==5]
        assert set(fifth.task)==set([*SINGLE,*ASSAYS,'Tox21','Classification mean'])
        assert (fifth.pairs==15).all()
        np.testing.assert_allclose(fifth[['delta','lower95','upper95']],-.2,atol=1e-12)
    assert interval(np.ones((3,5)))==(1.,1.)
    print('Constructed disagreement between validation and test. All 102 procedures chose validation depth 3; independent test deltas and 12-assay/four-dataset macro differences agree with the analytic value.')
if __name__=='__main__':main()
