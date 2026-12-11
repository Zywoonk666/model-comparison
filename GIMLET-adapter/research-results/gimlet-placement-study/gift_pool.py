import os
from pathlib import Path
import subprocess
import time
work=Path(__file__).resolve().parent
env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OUTDATED_IGNORE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
# Wait until the other pool has issued its last job. Then share at most four slots.
while not (work/'raw/original/bbbp/seed8/plan.json').exists() and subprocess.call(['systemctl','is-active','--quiet','gimlet-ablate-pool'])==0:
    time.sleep(20)
todo=[]
for s in (6,7,8):
    todo.extend((a,'bace',s) for a in ('gift_enc_last','gift_enc6','gift_dec','gift_dec_slowlr'))
    todo.extend((a,'freesolv',s) for a in ('original','enc6','dec_tied','enc_last'))
pending=[]
errors=[]
while todo or pending:
    for item in pending.copy():
        a,ds,s,p=item
        if p.poll() is not None:
            if p.returncode: errors.append((a,ds,s))
            pending.remove(item)
    external=len([line for line in subprocess.check_output(['ps','-eo','args='],text=True).splitlines() if '/root/.cache/gift-study/venv/bin/python -u run_arm.py ' in line and line.startswith('/root/.cache/gift-study/venv/bin/python')])
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024
    if todo and external+len(pending)<4 and available>3500:
        a,ds,s=todo.pop(0)
        d=work/'raw'/a/ds/f'seed{s}'
        if (d/'done').exists(): continue
        d.mkdir(parents=True,exist_ok=True)
        with (d/'train.log').open('w') as f:
            p=subprocess.Popen(['/root/.cache/gift-study/venv/bin/python','-u',str(work/('run_gift_arm.py' if a.startswith('gift_') else 'run_arm.py')),a,ds,str(s)],stdout=f,stderr=subprocess.STDOUT,env=env)
        pending.append((a,ds,s,p))
        print('Starting',a,ds,s,flush=True)
        time.sleep(5)
    else: time.sleep(10)
if errors: raise RuntimeError(errors)
