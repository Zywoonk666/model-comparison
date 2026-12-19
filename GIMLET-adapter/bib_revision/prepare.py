"""Construct named endpoint manifests from the original raw and PyG data."""
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from dataloaders import MoleculeDatasetSplitLabel
from .tasks import ASSAYS,DATA,REG,ROOT,SINGLE

SPLITS=(101,202,303)
SEEDS=(5,6,7,8,9)
OUT=ROOT/'manifests'
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def partition(scaffolds, seed):
    groups=defaultdict(list)
    for i,scaffold in scaffolds.items():
        groups[scaffold].append(i)
    limit=round(len(scaffolds)*0.1)
    pools={'train':[],'valid':[],'test':[]}
    for s in np.random.RandomState(seed).permutation(sorted(groups)):
        group=groups[s]
        dest=next((p for p in ('valid','test') if len(pools[p])+len(group)<=limit),'train')
        pools[dest].extend(group)
    for a,b in combinations(pools,2):
        assert not {scaffolds[i] for i in pools[a]}.intersection(scaffolds[i] for i in pools[b])
    return {k:sorted(v) for k,v in pools.items()}

def support(pool, labels, task, budget, seed):
    rng=np.random.RandomState(seed)
    valid=[i for i in pool if i in labels]
    if task in REG:
        return rng.permutation(valid)[:budget].tolist()
    classes=[rng.permutation([i for i in valid if labels[i]==v]) for v in (0,1)]
    k=min(budget,*map(len,classes))
    return np.concatenate([arr[:k] for arr in classes]).tolist()

def main():
    counts=[]; version={}; structures={}; scaffolds={}; all_sets={}; duplicate_stats=[]
    for ds in [*SINGLE,'tox21']:
        graph=MoleculeDatasetSplitLabel(str(DATA),ds)
        p=next((DATA/ds/'raw').glob('*.csv'))
        frame=pd.read_csv(p)
        targets=list(ASSAYS) if ds=='tox21' else [ds]
        columns=[SINGLE.get(t,t) for t in targets]
        smi='mol' if ds=='bace' else 'smiles'
        # Join raw and processed rows by SMILES occurrence and verify labels in the original ordering.
        by_smiles=defaultdict(list)
        for j,s in enumerate(frame[smi]):
            by_smiles[s.strip()].append(j)
        occurrences=defaultdict(int); ids=[]
        for s in graph.data.smiles:
            key=s.strip(); ids.append(by_smiles[key][occurrences[key]]); occurrences[key]+=1
        values=frame[columns].values[ids]
        np.testing.assert_allclose(values,graph.data.y.numpy(),rtol=1e-6,atol=1e-7,equal_nan=True)
        merged=defaultdict(list); scaff={}; mol_rows=[]; labels={t:{} for t in targets}
        for i,s in enumerate(graph.data.smiles):
            mol=Chem.MolFromSmiles(s)
            canonical=Chem.MolToSmiles(mol)
            if canonical not in merged:
                scaff[i]=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
            merged[canonical].append(i)
        for canonical,members in merged.items():
            i=members[0]
            mol_rows.append(dict(molecule_id=i,canonical=canonical,scaffold=scaff[i],
                                 raw_rows=' '.join(str(ids[j]) for j in members)))
            for k,t in enumerate(targets):
                observed=set(values[members,k]); observed={v for v in observed if np.isfinite(v)}
                if len(observed)==1:
                    labels[t][i]=float(observed.pop())
                elif len(observed)>1:
                    duplicate_stats.append(dict(dataset=ds,task=t,molecule_id=i,labels=sorted(map(float,observed))))
        write_csv(OUT/f'{ds}_molecules.csv',mol_rows)
        structures[ds]=set(merged); scaffolds[ds]=set(scaff.values())
        version[ds]=dict(raw=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),raw_rows=len(frame),
                         processed=len(ids),unique_structures=len(merged),unprocessed_rows=sorted(set(range(len(frame)))-set(ids)))
        parts={s:partition(scaff,s) for s in SPLITS}
        assert len({tuple(v['valid']) for v in parts.values()})==3
        (OUT/f'{ds}_splits.json').write_text(json.dumps(parts))
        for t in targets:
            budgets=(16,32,64,128,256) if t in REG else (8,16,32,64,128)
            task_runs={}
            for s,pools in parts.items():
                labeled={k:[i for i in pool if i in labels[t]] for k,pool in pools.items()}
                for seed in SEEDS:
                    previous=set()
                    for budget in budgets:
                        train=support(pools['train'],labels[t],t,budget,seed)
                        assert previous.issubset(train) and len(train)==len(set(train))
                        previous=set(train)
                        task_runs[f'{s}-{seed}-{budget}']=train
                        row=dict(task=t,split=s,seed=seed,budget=budget,n_train=len(train))
                        for part,selected in [('train',train),('valid',labeled['valid']),('test',labeled['test'])]:
                            row[f'n_{part}']=len(selected)
                            if t not in REG:
                                row[f'pos_{part}']=sum(labels[t][i]==1 for i in selected)
                                row[f'neg_{part}']=len(selected)-row[f'pos_{part}']
                        counts.append(row)
            (OUT/f'{t}_support.json').write_text(json.dumps(task_runs))
            (OUT/f'{t}_labels.json').write_text(json.dumps(labels[t],allow_nan=False))
            all_sets[t]=(pools['train'],labels[t],support(pools['train'],labels[t],t,64,7))
        print(ds,version[ds],flush=True)
    for t,(pool,labels,expected) in reversed(list(all_sets.items())):
        assert support(pool,labels,t,64,7)==expected
    pd.DataFrame(counts).to_csv(OUT/'counts.csv',index=False)
    (OUT/'data_versions.json').write_text(json.dumps(version,indent=2))
    (OUT/'conflicting_duplicates.json').write_text(json.dumps(duplicate_stats,indent=2))
    write_csv(OUT/'dataset_overlap.csv',[dict(a=a,b=b,molecules=len(structures[a]&structures[b]),
              scaffolds=len(scaffolds[a]&scaffolds[b])) for a,b in combinations(structures,2)])
if __name__=='__main__':
    main()
