"""Compare the authors' public ChEMBL pretraining split to revision molecules."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from collections import Counter
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from ..tasks import ROOT,SINGLE
BASE='https://huggingface.co/datasets/haitengzhao/molecule_property_instruction'
CACHE=Path.home()/'.cache/gift-bib-revision/upstream'

def fetch(entry):
    path=CACHE/Path(entry['path']).name
    if not path.exists():
        temp=path.with_suffix('.part')
        subprocess.run(['curl','-fsSL','--retry','3','--connect-timeout','15','--speed-limit','1000','--speed-time','60','--continue-at','-',
                        f"{BASE}/resolve/aad5c75/{entry['path']}?download=true",'-o',str(temp)],check=True)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=entry['lfs']['oid']:
            raise ValueError('upstream shard digest mismatch')
        temp.replace(path)
    return path

def main():
    import pyarrow.parquet as pq
    CACHE.mkdir(parents=True,exist_ok=True)
    index=CACHE/'tree.json'
    if not index.exists():
        subprocess.run(['curl','-fsSL','https://huggingface.co/api/datasets/haitengzhao/molecule_property_instruction/tree/aad5c75/data','-o',str(index)],check=True)
    entries=[e for e in json.loads(index.read_text()) if '/chembl_pretraining-' in e['path']]
    assert len(entries)==25
    raw=set(); tasks=Counter(); rows=0
    with ThreadPoolExecutor(max_workers=3) as executor:
        for path in executor.map(fetch,entries):
            pf=pq.ParquetFile(path)
            for batch in pf.iter_batches(columns=['graph','dataset_name','task_index'],batch_size=32768):
                graph,ds,idx=(batch.column(i).to_pylist() for i in range(3))
                raw.update(graph);tasks.update(zip(ds,idx));rows+=len(graph)
            print(path.name,rows,len(raw),flush=True)
    target={}; scaf=set(); mols=set()
    for name in [*SINGLE,'tox21']:
        frame=pd.read_csv(ROOT/'manifests'/f'{name}_molecules.csv',keep_default_na=False)
        target[name]=frame
        scaf.update(frame.scaffold);mols.update(frame.canonical)
    matched=set();matched_scaff=set();invalid=0
    for smiles in sorted(raw):
        mol=Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid+=1; continue
        can=Chem.MolToSmiles(mol);sc=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if can in mols:matched.add(can)
        if sc in scaf:matched_scaff.add(sc)
    ordered=sorted(tasks,key=lambda item:tuple('' if v is None else str(v) for v in item))
    summary=dict(revision='aad5c75',source=BASE,rows=rows,raw_smiles=len(raw),invalid=invalid,tasks=ordered,
                 task_rows=[dict(dataset=d,task_index=i,n=tasks[(d,i)]) for d,i in ordered],
                 shard_sha256={e['path']:e['lfs']['oid'] for e in entries},overlap={})
    dest=ROOT/'manifests'
    for name,df in target.items():
        df['pretrain_molecule']=df.canonical.isin(matched)
        df['pretrain_scaffold']=df.scaffold.isin(matched_scaff)
        df[['molecule_id','pretrain_molecule','pretrain_scaffold']].to_csv(dest/f'{name}_pretraining.csv',index=False)
        summary['overlap'][name]=dict(n=len(df),molecule=int(df.pretrain_molecule.sum()),scaffold=int(df.pretrain_scaffold.sum()))
    (dest/'upstream.json').write_text(json.dumps(summary,indent=2))
    print(summary['overlap'])
if __name__=='__main__': main()
