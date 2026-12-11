import os, subprocess, time
from pathlib import Path
w=Path(__file__).resolve().parent; raw=w/'raw'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OUTDATED_IGNORE='1',PYTHONDONTWRITEBYTECODE='1')
stages=('full','no_ot','no_ot_gem','no_ot_gem_relax')
sets=[('tox21',6),('bbbp',6),('hiv',6),('esol',6),('freesolv',6),('bace',6),('bbbp',7),('bbbp',8)]
todo=[(s,d,z) for d,z in sets for s in stages]
live={}; failures=[]
while todo or live:
    for job,p in list(live.items()):
        if p.poll() is not None:
            del live[job];print('FINISHED',job,p.returncode,flush=True)
            if p.returncode: failures.append(job)
    if failures: break
    slots=4-len(live)
    free_ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
    for job in list(todo):
        if not slots or free_ram<3400000: break
        s,d,z=job; leaf=raw/s/d/f'seed{z}'
        if (leaf/'done').exists(): todo.remove(job);continue
        if s!='full':
            if not (w/'init'/d/f'seed{z}'/'1-before-adapters.pkl').exists(): continue
            # Stagger the sequential Tox21 lanes to avoid waiting on the reference
            # while independent single-property jobs are ready to use the GPU.
            if d=='tox21' and not (w/'init'/d/f'seed{z}'/f'{1+2*stages.index(s)}-task-start.pkl').exists():continue
        if d=='hiv' and any(k[1]=='hiv' for k in live): continue
        leaf.mkdir(parents=True,exist_ok=True); print('START',job,flush=True)
        with (leaf/'train.log').open('w') as fp:
            live[job]=subprocess.Popen(['/root/.cache/gift-study/venv/bin/python','-u',str(w/'train_stage.py'),s,d,str(z)],stdout=fp,stderr=subprocess.STDOUT,env=env)
        todo.remove(job)
        time.sleep(3)
        break
    time.sleep(2)
if failures:
    # Let already-started workers finish independently; their outputs can be resumed.
    for p in live.values():p.wait()
    raise SystemExit(str(failures))
