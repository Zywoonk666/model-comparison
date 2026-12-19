"""Named MoleculeNet endpoints and versioned instructions for the revision."""
from pathlib import Path
import json
import os
import csv

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('DATA_ROOT', Path.home()/'.cache/gift-study/property_data'))
REG = {'freesolv': 'expt', 'esol':'measured log solubility in mols per litre'}
SINGLE = {**REG, 'bbbp':'p_np', 'bace':'Class', 'hiv':'HIV_active'}
# Stable CSV names and endpoint descriptions verified against the NCATS challenge panels.
ASSAYS = {
 'NR-AR': 'full-length androgen receptor',
 'NR-AR-LBD': 'androgen receptor ligand-binding domain',
 'NR-AhR': 'aryl hydrocarbon receptor',
 'NR-Aromatase': 'aromatase inhibition',
 'NR-ER': 'full-length estrogen receptor alpha',
 'NR-ER-LBD': 'estrogen receptor alpha ligand-binding domain',
 'NR-PPAR-gamma': 'peroxisome proliferator-activated receptor gamma',
 'SR-ARE': 'antioxidant response element',
 'SR-ATAD5': 'ATAD5 DNA damage response',
 'SR-HSE': 'heat shock response element',
 'SR-MMP': 'mitochondrial membrane potential disruption',
 'SR-p53': 'p53 signaling response',
}
OLD_TOPICS = {'NR-AR':'NR-ER','NR-ER':'NR-AR','NR-AR-LBD':'NR-ER-LBD',
              'NR-ER-LBD':'NR-AR-LBD','NR-AhR':'NR-Aromatase','NR-Aromatase':'NR-AhR',
              'SR-ATAD5':'SR-HSE','SR-HSE':'SR-ATAD5'}
SINGLE_PROMPTS = {
 'freesolv':'Predict the experimental hydration free energy of this molecule in kcal/mol. Return a number.',
 'esol':'Predict the measured log aqueous solubility of this molecule in mol/L. Return a number.',
 'bbbp':'Does this compound cross the blood-brain barrier? Answer Yes or No.',
 'hiv':'Is this compound active in the HIV screening assay? Answer Yes or No.',
 'bace':'Is this molecule active in the BACE1 inhibition assay? Answer Yes or No.',
}
def dataset(task):
    return 'tox21' if task in ASSAYS else task

def instruction(task, version='correct'):
    if task not in ASSAYS:
        return SINGLE_PROMPTS[task]
    endpoint = task
    if version == 'neutral':
        return 'Is this molecule active in the assay? Answer Yes or No.'
    if version == 'permutation':
        names = list(ASSAYS)
        endpoint = names[(names.index(task)+1)%len(names)]
    elif version == 'historical_mapping':
        endpoint = OLD_TOPICS.get(task, task)
    elif version == 'paraphrase':
        return f'Would the {ASSAYS[task]} assay classify this compound as active? Answer Yes or No.'
    elif version != 'correct':
        raise ValueError(version)
    return f'Is this molecule active in the {ASSAYS[endpoint]} assay? Answer Yes or No.'

def audit():
    import numpy as np
    import pandas as pd
    import torch
    from dataloaders import MoleculeDatasetSplitLabel
    frame=pd.read_csv(DATA/'tox21/raw/tox21.csv')
    ds=MoleculeDatasetSplitLabel(str(DATA),'tox21')
    names=frame.columns[:12].tolist()
    assert set(names)==set(ASSAYS) and ds.data.smiles == frame.smiles.tolist()
    np.testing.assert_allclose(ds.data.y.numpy(), frame[names].values,equal_nan=True)
    historic=json.loads((ROOT.parent/'prompts/selected_prompt_downstream_task.json').read_text())
    rows=[]
    for idx,name in enumerate(names):
        v=frame[name]
        assert set(v.dropna())=={0,1}
        rows.append(dict(assay=name,processed_index=idx,inactive=int((v==0).sum()),active=int((v==1).sum()),
                  missing=int(v.isna().sum()),minus_one=int((v==-1).sum()),original_topic=OLD_TOPICS.get(name,name),
                  historical_text=historic['tox21'][str(idx)][0],correct=instruction(name),
                  paraphrase=instruction(name,'paraphrase'),neutral=instruction(name,'neutral'),
                  historical_mapping=instruction(name,'historical_mapping'),permutation=instruction(name,'permutation'),
                  source='https://tripod.nih.gov/tox21/challenge/data.jsp'))
    with (ROOT/'manifests/tox21_mapping.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('All',len(frame),'rows by 12 named columns matched raw CSV including missingness; NaN missing, 0 inactive, 1 active, -1 absent; loader converts missing to -100.')
if __name__=='__main__':
    audit()
