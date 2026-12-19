"""Create a clean, portable training tree. Python 3.9+ standard library only.

This copies source files, raw CSVs and the frozen design. It deliberately leaves
out evolved weights, validation/test predictions, status files and stage markers.
Use --base with a previously populated asset directory or --download on first use.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE / 'GIMLET-adapter'
REV = PROJECT / 'bib_revision'
MAN = REV / 'manifests'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def assets(dest, base, download):
    pins = json.loads((MAN/'assets.json').read_text())
    for repo in ['haitengzhao/gimlet', 't5-small']:
        spec = pins[repo]
        folder = dest / repo
        folder.mkdir(parents=True, exist_ok=True)
        for f, target in spec['files'].items():
            name = folder / f
            if not name.exists():
                if base:
                    path = (base / repo.split('/')[-1] / f).resolve(strict=True)
                    assert digest(path) == target, str(path)
                    name.symlink_to(path)
                elif download:
                    url = 'https://huggingface.co/{}/resolve/{}/{}'.format(repo,spec['cache_revision'],f)
                    tmp = name.with_suffix(name.suffix+'.part')
                    subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--connect-timeout', '20',
                        '--continue-at', '-', '--output', str(tmp), url], check=True)
                    assert digest(tmp) == target, str(tmp)
                    tmp.replace(name)
            assert digest(name) == target, name
            print(repo, f, target)


def build(dest):
    dest.mkdir(parents=True)
    project = dest / 'GIMLET-adapter'
    rev = project / 'bib_revision'
    def copy(src):
        target = dest / src.relative_to(BASE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src,target,follow_symlinks=False)
    for name in ['GIFT','property_data','GIMLET-adapter/model','GIMLET-adapter/dataloaders',
                 'GIMLET-adapter/tests','GIMLET-adapter/prompts','GIMLET-adapter/research-results',
                 'GIMLET-adapter/bib_revision/results/pilot/source']:
        root = BASE/name
        for src in root.rglob('*'):
            if src.is_file() and '__pycache__' not in src.parts and src.name!='.DS_Store' and src.suffix not in ['.pyc','.pt']:
                if name=='property_data' and (src.parent.name!='raw' or src.suffix!='.csv'): continue
                copy(src)
    for root in (PROJECT, REV, REV/'analysis'):
        for f in root.iterdir():
            if f.is_file() and (f.suffix in ['.py','.sh'] or f.name in
                    ['GIFT-BiB-Standard.pdf','GIFT-BiB-Standard-LaTeX.zip','LICENSE','README.md','README_ADAPTER.md']):
                copy(f)
    # Keep the original pipeline's journal template and historical controls.
    for f in (REV/'paper').rglob('*'):
        if f.is_file() and (f.suffix in ['.tex','.bib','.cls','.md','.py'] or 'historical' in f.parts): copy(f)
    for f in MAN.iterdir():
        if f.is_file() and f.name not in ['analysis-source.json','runs.csv','checkpoints.csv']: copy(f)
    for f in ['check_rebuild_graphs.py','coverage_train.py','run_coverage.sh','remote_extras.py','matched_scope.py','run_matched.sh','extra/matched/runs.csv',
              'readout_train.py','run_readout.sh','extra/readout/runs.csv','native_width.py',
              'prompt_extremes.py','run_prompts.sh','extra/prompt/runs.csv']:
        copy(BASE/'review'/f)
    for f in (BASE/'review/extra/coverage').rglob('*'):
        if f.is_file() and ('manifests' in f.parts or f.name in ['counts.csv','runs.csv','manifest_hashes.json']):
            copy(f)
    for rel in ['analysis/tables','results/logs','results/historical','paper/data','paper/figures']:
        (rev/rel).mkdir(parents=True,exist_ok=True)
    (project/'PROGRESS.md').write_text('# Fresh replay\n')
    sources = json.loads((MAN/'training-source-fastpaths.json').read_text())
    for f, h in sources.items():
        assert digest(project/f) == h, f
    versions = json.loads((MAN/'data_versions.json').read_text())
    for ds, entry in versions.items():
        assert digest(dest/'property_data'/ds/'raw'/entry['raw']) == entry['sha256']
    assert not any((rev/'results').rglob('result.json'))
    print('Staged',len(sources),'verified training files and',len(versions),'raw tables. Zero completed runs.')


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('new_directory',type=Path)
    option = arg.add_mutually_exclusive_group(required=True)
    option.add_argument('--base',type=Path,help='A directory containing gimlet/ and t5-small/ for symlinking')
    option.add_argument('--download',action='store_true',help='Get the two pinned public releases into this new tree')
    option.add_argument('--code-only',action='store_true',help='Do not link or download weights')
    arg.add_argument('--assets-only',action='store_true',help='Finish asset setup inside a staged replay')
    args=arg.parse_args()
    dest=args.new_directory.resolve()
    if not args.assets_only:
        build(dest)
    else:
        assert (dest/'GIMLET-adapter/bib_revision/run.py').is_file()
    if not args.code_only:
        assets(dest/'GIMLET-adapter',args.base,args.download)
    print(dest)


if __name__ == '__main__':
    main()
