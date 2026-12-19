"""Smoke-test the portable study tree, including a complete Tox21 macro-average.

The index is computed on a code-only staging tree. On the original server the
same bytes can be read from the project, without uploading the whole archive.
Neither staging nor fitting modifies a formal run.
"""
from pathlib import Path
import sys,os,json,gzip,csv,tempfile,hashlib,shutil,subprocess,argparse
from datetime import datetime,timezone
from statistics import fmean
import prepare_replay as prep

HERE=Path(__file__).resolve().parent
INDEX=HERE/'cold-inputs.json'
def now():return datetime.now(timezone.utc).isoformat()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def rows(p):
    with gzip.open(p,'rt',newline='') as g:return list(csv.DictReader(g))
def fingerprint(folder):
    return {str(x.relative_to(folder)):dict(sha256=prep.digest(x),link=os.readlink(x) if x.is_symlink() else '')
         for x in sorted(folder.rglob('*')) if x.is_file() and '__pycache__' not in x.parts}
def index(folder):
    assert not list(folder.rglob('result.json')) and not list(folder.rglob('*.pt'))
    out=fingerprint(folder)
    assert len([v for v in out.values() if v['link']])==2
    write(INDEX,out)
    print('Staging index',len(out),prep.digest(INDEX))
def make_tree(staged,project,raw):
    files=read(INDEX)
    missing=[]
    for path,spec in files.items():
        rel=Path(path)
        assert not rel.is_absolute() and '..' not in rel.parts
        dst=staged/rel
        dst.parent.mkdir(exist_ok=True,parents=True)
        if path=='GIMLET-adapter/PROGRESS.md':
            dst.write_text('# Fresh replay\n')
        elif spec['link']:
            assert not os.path.isabs(spec['link'])
            assert staged in (dst.parent/spec['link']).resolve().parents
            dst.symlink_to(spec['link'])
        else:
            base={'review':HERE,'property_data':raw,'GIMLET-adapter':project,'GIFT':project.parent/'GIFT'}[rel.parts[0]]
            src=base.joinpath(*rel.parts[1:])
            if not src.is_file() or prep.digest(src)!=spec['sha256']:
                missing.append(path)
            else:shutil.copy2(src,dst)
    if missing:raise ValueError(('source mismatch',missing))
    p=staged/'GIMLET-adapter'
    for rel in ['analysis/tables','results/logs','results/historical','paper/data','paper/figures']:
        (p/'bib_revision'/rel).mkdir(parents=True,exist_ok=True)
    assert fingerprint(staged)==files
    assert not any((p/'bib_revision/results').rglob('result.json')) and not list((staged/'property_data').rglob('*.pt'))
    return p

def execute(project,raw,base,dest):
    assert dest!=project and not (dest/'complete.json').exists()
    dest.mkdir(exist_ok=True,parents=True)
    start=now()
    with tempfile.TemporaryDirectory(prefix='gift-replay-',dir=dest) as d:
        fresh=Path(d).resolve()
        p=make_tree(fresh,project,raw)
        package=read(INDEX);source=prep.digest(INDEX)
        print('Fresh input file hashes and symlinks matched',len(package),source,flush=True)
        rev=p/'bib_revision';mf=rev/'manifests'
        prep.MAN=mf
        prep.assets(p,base,False)
        def design(f):
            return f.name in ('data_versions.json','counts.csv','conflicting_duplicates.json',
                               'dataset_overlap.csv','tox21_reviewed_mapping.csv') or f.stem.endswith(
                ('_molecules','_support','_splits','_labels'))
        targets={f.name:prep.digest(f) for f in mf.glob('*') if design(f)}
        assert len(targets)==51 and not (mf/'runs.csv').exists()
        for f in [*targets,'tox21_mapping.csv']:(mf/f).unlink()
        assert not any(design(f) for f in mf.glob('*'))
        live=project/'bib_revision'
        env=dict(os.environ,DATA_ROOT=str(fresh/'property_data'),PYTHONPATH=str(p),BIB_CHECKPOINT_DIR=str(fresh/'tmp-checkpoints'),
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OUTDATED_IGNORE='1',TRANSFORMERS_OFFLINE='1',
            HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        def run(*args,output=None):
            print(now(),'Running',*args,flush=True)
            if output:
                with output.open('w') as fp:subprocess.run([sys.executable,*args],cwd=p,env=env,check=True,stdout=fp)
            else:subprocess.run([sys.executable,*args],cwd=p,env=env,check=True)
        run('bib_revision/analysis/history.py',output=rev/'results/historical/audit.json')
        assert read(rev/'results/historical/audit.json')==read(live/'results/historical/audit.json')
        run('-m','pytest','-q','tests')
        for name in ['preflight','check_regression','tasks']:
            run('-m','bib_revision.'+name)
        run('bib_revision/analysis/standard_tables.py')
        for name in ['check_training','prepare','check_paths','analysis.dropout_audit','analysis.check_stats']:
            run('-m','bib_revision.'+name)
        run('-m','bib_revision.matrix','manifest')
        stage_files=[f for f in sorted(mf.glob('*')) if design(f)]
        checks={f.name:prep.digest(f)==targets[f.name]==prep.digest(live/'manifests'/f.name) for f in stage_files}
        assert len(checks)==51 and all(checks.values()),checks
        with (mf/'runs.csv').open() as f:
            grid=list(csv.DictReader(f))
        assert len(grid)==13065
        assert not any((rev/'results').rglob('result.json'))
        raw_graphs=len(list((fresh/'property_data').glob('*/processed/rich_data_ogb_encoding.pt')))
        assert raw_graphs==6
        write(dest/'setup.json',dict(start=start,finished_setup=now(),input_files=len(package),input_index=source,
               clean_outputs=0,caches_created=raw_graphs,regenerated=checks,manifest_rows=len(grid),python=sys.version.split()[0],
               runner=prep.digest(Path(__file__)),source_builder=prep.digest(HERE/'prepare_replay.py')))
        with (mf/'tox21_reviewed_mapping.csv').open() as f:assays=[r['assay'] for r in csv.DictReader(f)]
        assert len(assays)==12
        report=[];tox=[]
        for t in ['freesolv','bbbp',*assays]:
            q=128 if t=='freesolv' else 64
            name=f'{t}_E_s101_r5_n{q}_t5_correct'
            out=dest/'runs'/name
            original=live/'results/formal'/name
            if not (out/'result.json').is_file():
                run('downstream_test.py','--bib-study','--task',t,'--arm','E','--budget',str(q),'--seed','5','--split','101',
                     '--epochs','60','--test','--out',str(out))
            a=read(original/'result.json');b=read(out/'result.json')
            assert a['config']==b['config']
            if t in assays:tox.append(b['test']['correct']['roc_auc'])
            for f in ['valid-19.csv.gz','valid-39.csv.gz','valid-59.csv.gz','test-correct.csv.gz']:
                x=rows(original/f);y=rows(out/f)
                assert [(r['molecule_id'],r['truth']) for r in x]==[(r['molecule_id'],r['truth']) for r in y]
                delta=max(abs(float(i['prediction'])-float(j['prediction'])) for i,j in zip(x,y))
                report.append(dict(run=name,file=f,n=len(x),exact=(x==y),epoch_match=a['selected_epoch']==b['selected_epoch'],
                        max_abs_diff=delta,compressed_identical=prep.digest(original/f)==prep.digest(out/f)))
            print('Checked',name,report[-1],flush=True)
        assert len(report)==56 and len(tox)==12
        write(dest/'complete.json',dict(start=start,finish=now(),files=report,macro12=fmean(tox),fits=14,
                exact=sum(q['exact'] for q in report),max_abs_change=max(q['max_abs_diff'] for q in report)))
        print('Complete fresh replays',len(report),sum(q['exact'] for q in report),'exact, macro-AUC',fmean(tox),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--index',type=Path)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--check-live',action='store_true')
    ap.add_argument('--base',type=Path,default=Path.home()/'.cache/gift-study')
    ap.add_argument('--out',type=Path,default=HERE/'extra/cold')
    args=ap.parse_args()
    if args.index:index(args.index.resolve())
    elif args.check or args.check_live:
        with tempfile.TemporaryDirectory(prefix='check-gift-index-') as tmp:
            p=make_tree(Path(tmp).resolve(),Path.cwd() if args.check_live else HERE.parent/'GIMLET-adapter',
                        Path(os.environ['DATA_ROOT']) if args.check_live else HERE.parent/'property_data')
            assert len(list((p/'bib_revision/manifests').glob('*_molecules.csv')))==6
            if args.check_live:
                prep.MAN=p/'bib_revision/manifests'
                prep.assets(p,args.base.resolve(),False)
            print('Matched portable source set',len(read(INDEX)),prep.digest(INDEX))
    else:execute(Path.cwd(),Path(os.environ['DATA_ROOT']),args.base.resolve(),args.out.resolve())
