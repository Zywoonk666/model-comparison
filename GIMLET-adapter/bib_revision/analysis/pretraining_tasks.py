"""Cross-reference NCATS AIDs and catalogue broader topic matches in the public GIMLET prompts."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import requests
from ..tasks import ROOT
from ..run import read_json,save_json,file_sha
from .upstream import CACHE

NCATS='https://tripod.nih.gov/tox21/challenge/data.jsp'
AIDS={'NR-AR':743040,'NR-AhR':743122,'NR-AR-LBD':743053,'NR-ER':743079,'NR-ER-LBD':743077,
      'NR-Aromatase':743139,'NR-PPAR-gamma':743140,'SR-ARE':743219,'SR-ATAD5':720516,
      'SR-HSE':743228,'SR-MMP':720637,'SR-p53':720552}
TOPICS={'bace':r'\bBACE[- ]?1?\b|beta.secretase','bbbp':r'blood.brain barrier|brain penetration',
        'hiv':r'\bHIV\b|human immunodeficiency virus','esol':r'aqueous solubility|water solubility',
        'freesolv':r'hydration free energ|free energ.{0,12}hydrat',
        'NR-AR':r'androgen receptor','NR-AR-LBD':r'androgen receptor',
        'NR-ER':r'estrogen receptor','NR-ER-LBD':r'estrogen receptor','NR-AhR':r'aryl hydrocarbon receptor',
        'NR-Aromatase':r'aromatase','NR-PPAR-gamma':r'PPAR[- ]?(?:gamma|g)\b|peroxisome proliferator.activated receptor.{0,5}gamma',
        'SR-ARE':r'antioxidant response element|\bNRF2\b','SR-ATAD5':r'\bATAD5\b',
        'SR-HSE':r'heat shock (?:element|response|factor)','SR-MMP':r'mitochondrial membrane potential','SR-p53':r'\bp53\b'}
def cached(name,url,params):
    p=CACHE/name
    if not p.exists():
        r=requests.get(url,params=params,timeout=45);r.raise_for_status();p.write_bytes(r.content)
    return read_json(p)

def descriptor_tasks(reference):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    names=defaultdict(set)
    for task,texts in reference.items():
        for t in texts:names[t.strip()].add(task)
    counts=Counter()
    for path in sorted(CACHE.glob('chembl_pretraining-*.parquet')):
        p=pq.ParquetFile(path)
        field=p.schema.names.index('task_index')
        groups=[i for i in range(p.num_row_groups)
                if p.metadata.row_group(i).column(field).statistics.null_count]
        for b in p.iter_batches(columns=['task_index','text'],row_groups=groups,batch_size=8192):
            prompts=pc.filter(b.column(1),pc.is_null(b.column(0)))
            if not len(prompts):continue
            for entry in pc.value_counts(pc.list_element(prompts,0)).to_pylist():
                counts[entry['values']]+=entry['counts']
    by_task=Counter()
    with (ROOT/'manifests/upstream_descriptor_prompts.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['first_prompt','source_property','rows']);w.writeheader()
        for prompt,n in sorted(counts.items(),key=lambda pair:-pair[1]):
            assigned=' | '.join(sorted(names[prompt.strip()])) or 'unmatched'
            by_task[assigned]+=n
            w.writerow(dict(first_prompt=prompt,source_property=assigned,rows=n))
    return dict(by_task)

def main():
    sources=cached('chembl-sources.json','https://www.ebi.ac.uk/chembl/api/data/source.json',
                   {'limit':1000,'only':'src_id,src_description,src_short_name'})
    pubchem={s['src_id'] for s in sources['sources'] if s['src_short_name']=='PUBCHEM_BIOASSAY'}
    rows=cached('tox21-chembl-crosswalk.json','https://www.ebi.ac.uk/chembl/api/data/assay.json',
                {'src_assay_id__in':','.join(map(str,AIDS.values())),'limit':1000,
                 'only':'assay_chembl_id,src_assay_id,src_id,description,assay_type'})
    assert rows['page_meta']['next'] is None and len(pubchem)==1
    assay_ids={aid:{r['assay_chembl_id'] for r in rows['assays'] if r['src_id'] in pubchem and
               r['src_assay_id']==str(aid)} for aid in AIDS.values()}
    published={i for ds,i in read_json(ROOT/'manifests/upstream.json')['tasks'] if ds=='chembl_pretraining' and i is not None}
    path=ROOT.parent/'prompts/prompt_pretrain.json'
    reference=read_json(path);prompts=reference['chembl']
    records=[];summary=[]
    for task,pattern in TOPICS.items():
        matches=[]
        for idx in sorted(published.intersection(prompts)):
            text=' '.join(prompts[idx])
            hit=re.search(pattern,text,re.I)
            if hit:
                matches.append(idx)
                records.append(dict(task=task,upstream_assay=idx,term=hit.group(),
                                    evidence='topic text only',prompt=prompts[idx][0]))
        aid=AIDS.get(task)
        exact=assay_ids.get(aid,set())
        summary.append(dict(task=task,ncats_pubchem_aid=aid,pubchem_source_chembl_ids=sorted(exact),
                            upstream_ids_with_source_match=sorted(exact&published),topic_matches=len(matches)))
    with (ROOT/'manifests/upstream_topic_candidates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['task','upstream_assay','term','evidence','prompt']);w.writeheader();w.writerows(records)
    augmented_path=ROOT.parent/'prompts/augmented_prompt_pretrain.json'
    descriptions={k:list(v) for k,v in reference['chembl_property'].items()}
    for key,groups in read_json(augmented_path)['chembl_property'].items():
        for variants in groups.values():
            descriptions[key].extend(variants)
    descriptor_counts=descriptor_tasks(descriptions)
    expected=sum(r['n'] for r in read_json(ROOT/'manifests/upstream.json')['task_rows'] if r['task_index'] is None)
    assert sum(descriptor_counts.values())==expected
    save_json(ROOT/'manifests/upstream_task_audit.json',dict(ncats=NCATS,chembl_source_api='https://www.ebi.ac.uk/chembl/api/data/source.json',
              chembl_assay_api='https://www.ebi.ac.uk/chembl/api/data/assay.json',source_ids=sorted(pubchem),
              prompt_sha256=file_sha(path),augmented_prompt_sha256=file_sha(augmented_path),
              public_tasks=len(published),tasks_with_reference_text=len(published.intersection(prompts)),
              other_source_id_collisions=len([r for r in rows['assays'] if r['src_id'] not in pubchem]),endpoints=summary,
              null_index_rows=expected,first_prompt_descriptor_counts=descriptor_counts,
              interpretation='A numeric source ID alone is insufficient. Lexical candidates identify related assay topics; protocol and label identity remain unresolved without direct records.'))
if __name__=='__main__':main()
