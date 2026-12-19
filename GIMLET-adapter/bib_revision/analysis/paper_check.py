"""Check numerical cells in the rendered article against the molecule-level summaries."""
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from ..run import save_json,file_sha
from ..tasks import ROOT,REG

def check_pdf_table(text,caption,ncols,expected):
    normalized=' '.join(text.split()).replace('−','-')
    section=normalized.split(caption,1)[1]
    cell=r'([+-]?\d+\.\d{3})\s*±\s*(\d+\.\d{3})'
    row=re.compile(r'\b([A-H])\s+((?:(?:'+cell.replace('(','(?:')+r')\s*){'+str(ncols)+r'})(?!\s*[-+]?\d+\.\d{3}\s*±)')
    counter=0
    for match in row.finditer(section):
        arm=match.group(1)
        if arm!=list('ABCDEFGH')[counter]:continue
        numbers=re.findall(cell,match.group(2))
        assert numbers==expected[arm],(caption,arm,numbers,expected[arm])
        counter+=1
        if counter==8:break
    if counter!=8:raise ValueError(f'could verify only {counter} rendered rows for {caption}')
    return ncols*8

def verify_main_cells(tables):
    paper=ROOT/'paper'
    frame=pd.read_csv(tables/'dataset_runs.csv')
    frame=frame[frame.budget==np.where(frame.task.isin(REG),128,64)]
    rendered=(paper/'rendered.txt').read_text()
    assert '??' not in rendered
    checked={}
    for caption,fields in [
        ('Classification on held-out scaffold groups at 128 support labels.',[(t,'roc_auc') for t in ('bace','hiv','bbbp','Tox21','Classification mean')]),
        ('Absolute test error on the two regression tasks at 128 support molecules.',[(t,m) for t in ('freesolv','esol') for m in ('rmse','mae')])]:
        expected={}
        for arm in 'ABCDEFGH':
            cells=[]
            for t,m in fields:
                vals=frame[(frame.arm==arm)&(frame.task==t)][m]
                assert len(vals)==15
                cells.append((f'{vals.mean():.3f}',f'{vals.std():.3f}'))
            expected[arm]=cells
        checked[caption]=check_pdf_table(rendered,caption,len(fields),expected)
    return checked

def verify_ablation_cells(tables):
    estimates=pd.read_csv(tables/'contrasts.csv').set_index(['contrast','task'])
    text=(ROOT/'paper/rendered.txt').read_text().split('Paired effects of opening layers',1)[1]
    section=text.split('Positive values favour',1)[0].replace('−','-')
    verified=0
    for contrast in ('E-B','C-B','E-D','D-B','E-C','E-F','interaction'):
        line=next(line for line in section.splitlines() if line.strip().startswith(contrast+' '))
        values=re.findall(r'[+-]\d+\.\d{4}',line)
        expected=[]
        for task in ('Classification mean','freesolv','esol'):
            row=estimates.loc[(contrast,task)]
            expected.extend(f'{row[k]:+.4f}' for k in ('delta','lower95','upper95'))
        assert values==expected,(contrast,values,expected)
        verified+=3
    return verified

def main():
    paper=ROOT/'paper';tables=ROOT/'analysis/tables'
    checked=verify_main_cells(tables)
    normalized=' '.join((paper/'rendered.txt').read_text().split()).replace('−','-')
    for tag in ['Classification on held-out scaffold groups','Absolute test error','Paired effects of opening layers',
                'Sensitivity of Tox21 predictions','Average precision by assay','Model size and computational cost',
                'Regression diagnostics','Published full-data references']:
        assert tag in normalized,tag
    counts={}
    for name,n in [('budget_summary.csv',150),('layer_effects.csv',72),('validation_selected_layers.csv',510)]:
        counts[name]=len(pd.read_csv(tables/name));assert counts[name]==n
    bbox=subprocess.check_output(['pdftotext','-bbox-layout',str(paper/'main.pdf'),'-'])
    xml=ET.fromstring(bbox)
    pages=xml.findall('.//{*}page')
    outside=[]
    for i,page in enumerate(pages,1):
        w,h=float(page.attrib['width']),float(page.attrib['height'])
        for word in page.findall('.//{*}word'):
            x0,x1,y0,y1=(float(word.attrib[k]) for k in ('xMin','xMax','yMin','yMax'))
            if min(x0,y0)<-1 or x1>w+1 or y1>h+1:outside.append((i,word.text))
    assert not outside,outside[:10]
    (ROOT/'results/reproduction').mkdir(exist_ok=True)
    save_json(ROOT/'results/reproduction/paper-verification.json',
              dict(pdf_sha256=file_sha(paper/'main.pdf'),pages=len(pages),table_mean_sd_cells=checked,
                   paired_interval_cells=verify_ablation_cells(tables),numeric_figure_export_rows=counts,words_outside_page=outside))
    print('Verified rendered primary classification and regression cells, figure export dimensions and page bounds.')
if __name__=='__main__':main()
