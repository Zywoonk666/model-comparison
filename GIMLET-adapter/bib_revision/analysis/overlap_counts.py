"""Count evaluable labels under molecule or scaffold exclusions before scoring predictions."""
import pandas as pd
from ..tasks import ROOT,SINGLE,ASSAYS,REG,dataset
from ..prepare import SPLITS
from ..run import read_json
def main():
    m=ROOT/'manifests'
    rows=[]
    for task in [*SINGLE,*ASSAYS]:
        ds=dataset(task);labels={int(k):v for k,v in read_json(m/f'{task}_labels.json').items()}
        splits=read_json(m/f'{ds}_splits.json')
        upstream=pd.read_csv(m/f'{ds}_pretraining.csv').set_index('molecule_id')
        for s in SPLITS:
            ids=set(splits[str(s)]['test'])&set(labels)
            for col in ['pretrain_molecule','pretrain_scaffold']:
                keep=sorted(ids&set(upstream.index[~upstream[col]]))
                pos=None if task in REG else sum(labels[i]==1 for i in keep)
                neg=None if task in REG else len(keep)-pos
                possible=bool(keep) if task in REG else bool(pos and neg)
                rows.append(dict(task=task,split=s,exclude=col,eligible_test=len(ids),retained=len(keep),
                                 positives=pos,negatives=neg,metric_defined=possible))
    rows=pd.DataFrame(rows)
    rows.to_csv(m/'upstream_heldout_counts.csv',index=False)
    print(rows.groupby(['exclude','metric_defined']).size())
if __name__=='__main__':main()
