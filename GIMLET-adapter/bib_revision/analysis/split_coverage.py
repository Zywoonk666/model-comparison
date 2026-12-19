"""Describe repeated test molecules and scaffolds forced into the training pools."""
from itertools import combinations
import pandas as pd
from ..tasks import ROOT,SINGLE
from ..prepare import SPLITS
from ..run import read_json

def main():
    folder=ROOT/'manifests';records=[];total=[]
    for ds in [*SINGLE,'tox21']:
        data=pd.read_csv(folder/f'{ds}_molecules.csv',keep_default_na=False).set_index('molecule_id')
        parts=read_json(folder/f'{ds}_splits.json')
        test={s:set(parts[str(s)]['test']) for s in SPLITS}
        empty=set(data.index[data.scaffold==''])
        scaffold={s:set(data.loc[sorted(v),'scaffold']) for s,v in test.items()}
        for a,b in combinations(SPLITS,2):
            records.append(dict(dataset=ds,split_a=a,split_b=b,shared_test_molecules=len(test[a]&test[b]),
                          shared_test_scaffolds=len(scaffold[a]&scaffold[b]),union_test_molecules=len(test[a]|test[b]),
                          union_test_scaffolds=len(scaffold[a]|scaffold[b])))
        union=set.union(*test.values())
        total.append(dict(dataset=ds,unique_molecules=len(data),distinct_test_molecules=len(union),
                        unique_scaffolds=data.scaffold.nunique(),distinct_test_scaffolds=len(set.union(*scaffold.values())),
                        empty_scaffold_molecules=len(empty),ever_tested_empty_scaffold=len(empty&union),
                        largest_scaffold_molecules=int(data.scaffold.value_counts().max())))
    pd.DataFrame(records).to_csv(folder/'between_split_test_overlap.csv',index=False)
    pd.DataFrame(total).to_csv(folder/'test_coverage.csv',index=False)
if __name__=='__main__':main()
