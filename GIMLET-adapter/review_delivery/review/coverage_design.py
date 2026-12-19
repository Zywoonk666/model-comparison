"""Create two diagnostic test sets without modifying the primary manifests.

Only observed endpoint labels are used for selecting support. The original
validation IDs stay fixed. All original test IDs are outside the new runs.
"""
import json,hashlib,shutil
from collections import Counter,defaultdict
import numpy as np
from audit_inputs import ASSAYS,REG,M,BASE,OUT,SPLITS,SEEDS,read_csv,write_csv,load,sha,dump,labels
from rebuild import pools
COVER=BASE/'review/extra/coverage'
GROUPS={'empty':'','benzene':'c1ccccc1'}
TASKS=[*REG,*ASSAYS]
def digest(seq):return hashlib.sha256(json.dumps(seq).encode()).hexdigest()
def support(ids,y,t,seed):
    ordered=sorted(set(ids).intersection(y))
    rng=np.random.RandomState(seed)
    strata=[ordered] if t in REG else [[i for i in ordered if y[i]==c] for c in (0,1)]
    k=128//len(strata)
    assert min(map(len,strata))>=k
    return [int(i) for group in strata for i in rng.permutation(group)[:k]]
def main():
    v=load(M/'data_versions.json');counts=[];plans=[];known=set()
    for t in TASKS:
        y,idx,frozen=pools(t)
        for s in SPLITS:
            for j in SEEDS:
                q=128 if t in REG else 64
                ids=frozen[f'{s}-{j}-{q}']
                assert support(idx[s,'train'],y,t,j)==ids
                known.add((t,s,j,digest(ids)))
    executed=set()
    for name,g in GROUPS.items():
        m=COVER/name/'manifests'
        m.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(M/'data_versions.json',m/'data_versions.json')
        for ds in ('freesolv','esol','tox21'):
            molecules=read_csv(M/f'{ds}_molecules.csv')
            groups={int(r['molecule_id']):r['scaffold'] for r in molecules}
            test=sorted(i for i,sc in groups.items() if sc==g)
            orig=load(M/f'{ds}_splits.json')
            folders={}
            assert len(test)>round(.1*len(groups))
            for s in SPLITS:
                o=orig[str(s)]
                assert set(test)<=set(o['train'])
                train=sorted(set(o['train'])-set(test))
                parts={'train':train,'valid':o['valid'],'test':test}
                all_parts=[*parts.values(),o['test']]
                assert set.union(*(set(row) for row in all_parts))==set(groups)
                assert sum(map(len,all_parts))==len(groups)
                for a,x in enumerate(all_parts):
                    for comp in all_parts[a+1:]:
                        assert {groups[i] for i in x}.isdisjoint(groups[i] for i in comp)
                folders[str(s)]=parts
            dump(m/f'{ds}_splits.json',folders)
            for t in (ASSAYS if ds=='tox21' else [ds]):
                shutil.copyfile(M/f'{t}_labels.json',m/f'{t}_labels.json')
                y=labels(t);q=128 if t in REG else 64
                supp={}
                for s in SPLITS:
                    part=folders[str(s)]
                    ns={k:[i for i in xs if i in y] for k,xs in part.items()}
                    u={k:Counter(y[i] for i in xs) for k,xs in ns.items()}
                    if t not in REG:assert all(set(c)=={0.,1.} for c in u.values())
                    counts.append(dict(group=name,task=t,split=s,available_train=len(ns['train']),n_valid=len(ns['valid']),
                            n_test=len(ns['test']),**({} if t in REG else {f'positive_{k}':y[1] for k,y in u.items()})))
                    for j in SEEDS:
                        subset=support(part['train'],y,t,j)
                        assert len(set(subset))==128 and set(subset)<=set(ns['train'])
                        if t not in REG:assert Counter(y[i] for i in subset)=={0.:64,1.:64}
                        supp[f'{s}-{j}-{q}']=subset
                        unique=(t,s,j,digest(subset))
                        assert unique not in known|executed,'duplicate support requires review'
                        executed.add(unique)
                        for a,t0 in [('B',7),('E',5),('H',None)]:
                            run=f'{t}_{a}_s{s}_r{j}_n{q}_t{t0}_correct'
                            plans.append(dict(group=name,task=t,arm=a,t=t0,split=s,seed=j,budget=q,
                                  n_train=len(subset),n_valid=len(ns['valid']),n_test=len(ns['test']),
                                  instruction='correct',id=run,support_sha=digest(subset),data_sha=v[ds]['sha256'],
                                  source_sha=sha(M/'training-source-fastpaths.json'),output=f'{name}/runs/{run}'))
                dump(m/f'{t}_support.json',supp)
    assert len(plans)==1260 and len({r['output'] for r in plans})==len(plans)
    plans.sort(key=lambda r:(r['group']!='empty',r['split'],r['seed'],TASKS.index(r['task']),r['arm']))
    write_csv(COVER/'runs.csv',plans);write_csv(COVER/'counts.csv',counts)
    dump(COVER/'manifest_hashes.json',{str(p.relative_to(COVER)):sha(p) for p in
        sorted([COVER/'runs.csv',COVER/'counts.csv',*COVER.glob('*/manifests/*.json')])})
    print(len(plans),'fits,',len(executed),'new paired supports. No reuse of main training IDs as complete sets.')
    print('Smallest regression training pool',min(r['available_train'] for r in counts if r['task'] in REG))
    print('Smallest class available to train',min(min(r['positive_train'],r['available_train']-r['positive_train']) for r in counts if r['task'] not in REG))
    print('Smallest class in held-out assays',min(min(r['positive_test'],r['n_test']-r['positive_test']) for r in counts if r['task'] not in REG))
    print('SHA256',sha(COVER/'manifest_hashes.json'))
if __name__=='__main__':main()
