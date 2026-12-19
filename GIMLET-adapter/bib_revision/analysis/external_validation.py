"""Conditional, matched-budget validation on experimental logD at pH 7.4."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from .. import run,forest
from ..tasks import ROOT,DATA,REG,SINGLE_PROMPTS
from ..prepare import SPLITS,SEEDS,partition,support
from ..run import file_sha,save_json,read_json
from ..metrics import score
from . import check_saved
from .tables import interval
from .upstream import CACHE

EXT=ROOT/'results/external-lipophilicity'
URL='https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv'
RAW_SHA='aed41590cb30609d51d8e08ad3ff06495a76e80e211358801f596b10da69bacd'
PROMPT='Predict the experimental octanol/water distribution coefficient (log D) of this molecule at pH 7.4. Return a number.'

def setup():
    from dataloaders import MoleculeDatasetSplitLabel
    m=EXT/'manifests';m.mkdir(parents=True,exist_ok=True)
    raw_file=DATA/'lipo/raw/Lipophilicity.csv'
    if not raw_file.exists():
        import requests
        response=requests.get('https://s3.us-west-1.amazonaws.com/deepchemdata/datasets/Lipophilicity.csv',timeout=60)
        response.raise_for_status()
        raw_file.parent.mkdir(parents=True,exist_ok=True);raw_file.write_bytes(response.content)
    assert file_sha(raw_file)==RAW_SHA
    graph=MoleculeDatasetSplitLabel(str(DATA),'lipo')
    raw=pd.read_csv(graph.raw_paths[0])
    ids=defaultdict(list)
    for j,s in enumerate(raw.smiles):ids[s.strip()].append(j)
    seen=defaultdict(int);by_structure=defaultdict(list)
    for i,s in enumerate(graph.data.smiles):
        j=ids[s.strip()][seen[s.strip()]];seen[s.strip()]+=1
        np.testing.assert_allclose(raw.exp.iloc[j],graph.data.y[i].item(),rtol=1e-6,atol=1e-7)
        canonical=Chem.MolToSmiles(Chem.MolFromSmiles(s))
        by_structure[canonical].append((i,j))
    molecules=[];scaffolds={};labels={}
    for canonical,members in by_structure.items():
        i=members[0][0];source=[row for _,row in members]
        values=raw.exp.iloc[source].dropna().unique()
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(smiles=canonical,includeChirality=False)
        scaffolds[i]=scaffold
        if len(values)==1:labels[i]=float(values[0])
        molecules.append(dict(molecule_id=i,canonical=canonical,scaffold=scaffold,
                              raw_rows=' '.join(map(str,source)),conflicting_labels=len(values)>1))
    molecules=pd.DataFrame(molecules)
    molecules.to_csv(m/'lipo_molecules.csv',index=False)
    splits={s:partition(scaffolds,s) for s in SPLITS}
    supports={f'{s}-{seed}-128':support(pools['train'],labels,'lipo',128,seed)
              for s,pools in splits.items() for seed in SEEDS}
    assert all(len(ids)==128 for ids in supports.values())
    save_json(m/'lipo_labels.json',labels);save_json(m/'lipo_splits.json',splits)
    save_json(m/'lipo_support.json',supports)
    save_json(m/'data_versions.json',{'lipo':dict(sha256=file_sha(Path(graph.raw_paths[0])),source=URL,
              raw_n=len(raw),unique_n=len(molecules),measured_n=len(labels),prompt=PROMPT,
              processed_sha256=file_sha(Path(graph.processed_paths[0])))})
    return molecules

def overlap(molecules):
    import pyarrow.parquet as pq
    cache=EXT/'manifests/pretraining_overlap.csv'
    if cache.is_file():return pd.read_csv(cache).set_index('molecule_id')
    raw=set()
    for p in sorted(CACHE.glob('chembl_pretraining-*.parquet')):
        for b in pq.ParquetFile(p).iter_batches(columns=['graph']):raw.update(b.column(0).to_pylist())
    assert len(raw)==read_json(ROOT/'manifests/upstream.json')['raw_smiles']
    targets=set(molecules.canonical);scaffolds=set(molecules.scaffold)
    matched=set();scaf=set()
    for s in raw:
        mol=Chem.MolFromSmiles(s)
        if mol is None:continue
        canonical=Chem.MolToSmiles(mol);sc=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if canonical in targets:matched.add(canonical)
        if sc in scaffolds:scaf.add(sc)
    result=molecules[['molecule_id']].copy()
    result['molecule_match']=molecules.canonical.isin(matched)
    result['scaffold_match']=molecules.scaffold.isin(scaf)
    result.to_csv(cache,index=False)
    return result.set_index('molecule_id')

def main(prepare_only=False):
    EXT.mkdir(parents=True,exist_ok=True)
    REG['lipo']='exp';SINGLE_PROMPTS['lipo']=PROMPT
    if prepare_only:
        setup()
        return
    contrasts=pd.read_csv(ROOT/'analysis/tables/contrasts.csv')
    splits=pd.read_csv(ROOT/'analysis/tables/split_directions.csv')
    evidence=[]
    for task in ('freesolv','esol'):
        c=contrasts[(contrasts.task==task)&(contrasts.contrast=='E-B')].iloc[0]
        d=splits[(splits.task==task)&(splits.contrast=='E-B')]
        if c.lower95>0 and len(d)==3 and (d.delta>0).all():evidence.append(task)
    save_json(EXT/'trigger.json',dict(regressions_meeting_condition=evidence,planned_fits=45 if evidence else 0))
    if not evidence:return
    # Register the new endpoint only in this standalone process and isolate all
    # external manifests and runs from the 17-endpoint primary experiment.
    run.ROOT=forest.ROOT=check_saved.ROOT=EXT
    molecules=setup();known=overlap(molecules)
    records=[]
    for s in SPLITS:
        for seed in SEEDS:
            for arm,t in [('B',7),('E',5),('H',None)]:
                leaf=EXT/f'lipo_{arm}_s{s}_r{seed}'
                if not (leaf/'result.json').is_file():
                    run.fit('lipo',arm,s,seed,128,t,'correct',60,leaf,test=True)
                r=read_json(leaf/'result.json');c=r['config']
                for v in r['validation']:
                    name='valid.csv.gz' if v['epoch'] is None else f"valid-{v['epoch']}.csv.gz"
                    check_saved.compare(check_saved.verify_file(leaf/name,c,'valid'),v['metrics'])
                check_saved.compare(check_saved.verify_file(leaf/'test-correct.csv.gz',c,'test'),r['test']['correct'])
                with gzip.open(leaf/'test-correct.csv.gz','rt') as f:rows=list(csv.DictReader(f))
                for rule in ('all','molecule_match','scaffold_match'):
                    keep=rows if rule=='all' else [v for v in rows if not known.at[int(v['molecule_id']),rule]]
                    records.append(dict(arm=arm,split=s,seed=seed,exclusion=rule,n_test=len(rows),
                                        **(score(keep,True) if keep else dict(n=0,rmse=np.nan))))
    df=pd.DataFrame(records)
    dst=ROOT/'analysis/tables'
    df.to_csv(dst/'external_lipo_runs.csv',index=False)
    contrasts=[]
    for rule,g in df.groupby('exclusion'):
        scores=g.pivot(index=['split','seed'],columns='arm',values='rmse')
        for name in ['B','H']:
            d=(scores.E-scores[name]).unstack().loc[list(SPLITS),list(SEEDS)]
            ci=interval(d.values) if not d.isna().any().any() else (np.nan,np.nan)
            contrasts.append(dict(exclusion=rule,contrast='E-'+name,units='raw logD RMSE',delta=np.nanmean(d.values),
                                  pairs=d.count().sum(),lower95=ci[0],upper95=ci[1]))
    pd.DataFrame(contrasts).to_csv(dst/'external_lipo_contrasts.csv',index=False)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare-only',action='store_true')
    main(ap.parse_args().prepare_only)
