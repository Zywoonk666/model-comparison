from .tasks import ROOT,REG
from .variants import DEFAULT_T
from .run import fit,read_json
from pathlib import Path
import sys

def name(task,arm,split,seed,budget,t,version='correct'):
    return f'{task}_{arm}_s{split}_r{seed}_n{budget}_t{t}_{version}'

def main():
    stage=sys.argv[1]
    if stage=='smoke':
        jobs=[(task,arm) for task in ('freesolv','bbbp','NR-AR') for arm in 'BE']
        jobs += [('freesolv',arm) for arm in 'ACDFGH']
    elif stage=='pilot60':
        jobs=[(task,arm) for task in ('freesolv','esol','bbbp','NR-AR') for arm in 'BCDE']
    else:
        raise ValueError(stage)
    for task,arm in jobs:
        t=DEFAULT_T.get(arm); budget=128 if task in REG else 64
        leaf=ROOT/'results/pilot'/stage/name(task,arm,101,5,budget,t)
        if (leaf/'result.json').exists(): continue
        r=fit(task,arm,101,5,budget,t,'correct',1 if stage=='smoke' else 60,leaf,
              keep=stage=='pilot60',smoke=stage=='smoke')
        print('Finished',leaf.name,r['elapsed_seconds'],flush=True)
if __name__=='__main__': main()
