"""Compare displayed TeX cells, original CSVs and the full-precision run index."""
import csv,io,re,statistics,zipfile
from pathlib import Path
from decimal import Decimal as D
root=Path(__file__).resolve().parents[2]
with zipfile.ZipFile(root/'GIFT-BiB-Standard-LaTeX.zip') as paper, zipfile.ZipFile(root/'research-results/five-seed-study-archive.zip') as archive:
    def records(z,name):return list(csv.DictReader(io.StringIO(z.read(name).decode())))
    hist=records(archive,'five-seed-study/raw-result-index.csv')
    per=records(paper,'data/per-seed.csv')
    props=records(paper,'data/tox21-properties.csv')
    order=['BACE','HIV','BBBP','Tox21','ESOL','FreeSolv']
    arms={'adapter':'off','adapter_progressive':'progressive','adapter_gem_progressive':'no_ot'}
    tex=paper.read('sections/scores.tex').decode()
    idx=0
    for arm,old in arms.items():
        for seed in range(5,10):
            vals=[D(v) for v in re.findall(r'\$([\d.]+)\$',tex.splitlines()[idx])]
            if not vals:
                idx+=1;vals=[D(v) for v in re.findall(r'\$([\d.]+)\$',tex.splitlines()[idx])]
            assert len(vals)==6
            for ds,display in zip(order,vals):
                printed=next(r for r in per if r['dataset']==ds and r['seed']==str(seed))
                full=statistics.mean(float(r['test_best']) for r in hist if r['dataset']==ds.lower() and r['seed']==str(seed) and r['arm']==old)
                assert display==D(printed[arm]) and abs(float(display)-full)<=0.00005+1e-15
            idx+=1
    for row in props:
        r=next(r for r in hist if r['dataset']=='tox21' and r['seed']==row['seed'] and r['task']==row['property_id'] and r['arm']==arms[row['configuration']])
        assert r['best_epoch']==row['selected_epoch'] and abs(float(row['test_roc_auc'])-float(r['test_best']))<=0.000050000001
    summary=records(paper,'data/tox21-summary.csv')
    tex=paper.read('sections/assays.tex').decode().splitlines()
    for i,line in enumerate(tex):
        vals=re.findall(r'\\(?:our|best)score\{([\d.]+)\}\{([\d.]+)\}',line)
        assert len(vals)==3
        for arm,(mu,sd) in zip(arms,vals):
            row=next(r for r in summary if r['property_id']==str(i) and r['configuration']==arm)
            assert (mu,sd)==(row['mean_auc'],row['sample_sd'])
    diffs=[(D(r[b])-D(r[a]))-D(r[c]) for r in per for a,b,c in
           [('adapter','adapter_progressive','delta_mask'),('adapter_progressive','adapter_gem_progressive','delta_gem')]]
    print('S1 90 TeX scores verified; S2 36 TeX mean/SD pairs and all 180 selected assay epochs and scores verified.')
    print('Nonzero differences from independent rounding',sum(x!=0 for x in diffs),'of',len(diffs),'maximum',max(map(abs,diffs)))
    # The historical topic is sometimes less specific than a modern endpoint, especially for LBD.
    endpoint_map={r['raw_assay']:r['instruction_topic'] for r in props}
    source=root/'bib_revision/manifests/tox21_mapping.csv'
    if source.exists():
        with source.open() as f: mapping=list(csv.DictReader(f))
        for r in mapping:
            r['matched_style_swap_endpoint']=r.pop('original_topic')
            r['verbatim_historical_topic']=endpoint_map[r['assay']]
        with source.with_name('tox21_reviewed_mapping.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=mapping[0]);w.writeheader();w.writerows(mapping)

# Verify the delivered PDF independently of the LaTeX files in the source ZIP.
import hashlib
import subprocess
pdf=root/'GIFT-BiB-Standard.pdf'
page=subprocess.check_output(['pdftotext','-f','8','-l','8','-layout',str(pdf),'-'],text=True)
s1=page.split('Table S1.',1)[1].split('Within each dataset',1)[0]
actual=[]
for line in s1.splitlines():
    values=re.findall(r'\b\d+\.\d{4}\b',line)
    if len(values)==6:actual.extend(map(D,values))
expected=[D(next(r[arm] for r in per if r['dataset']==ds and r['seed']==str(seed)))
          for arm in arms for seed in range(5,10) for ds in order]
assert len(actual)==len(expected)==90 and actual==expected
s2=page.split('Table S2.',1)[1].split('Values are means',1)[0]
numeric=re.findall(r'(\d+\.\d{3})\s*±\s*(\d+\.\d{3})',s2)
expected=[(r['mean_auc'],r['sample_sd'])
          for key in range(12) for arm in arms for r in summary
          if r['property_id']==str(key) and r['configuration']==arm]
assert len(expected)==len(numeric)==36 and expected==numeric
print('Delivered PDF page 8 matches all 90 test scores and 36 assay mean/SD pairs. PDF SHA256',hashlib.sha256(pdf.read_bytes()).hexdigest())
