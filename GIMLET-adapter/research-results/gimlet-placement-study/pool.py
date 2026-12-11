"""Fill available slots as the three immediately launched native lanes finish."""
from pathlib import Path
import subprocess
import time

work=Path(__file__).resolve().parent
fixed={'original/bace/6','original/bbbp/6','enc6/bace/6','enc6/bbbp/6'}
fixed.update(f'{a}/bace/6' for a in ('dec_tied','enc_last','enc_shared','dec_untied','none'))
queue=[]
for seed in (6,7,8):
    for arm in ('enc6','dec_tied','enc_last','enc_shared','none','dec_untied','original'):
        for ds in ('bace','bbbp'):
            job=f'{arm}/{ds}/{seed}'
            if job not in fixed: queue.append(job)
pending={}
errors=[]
while queue or pending:
    for name,proc in list(pending.items()):
        rc=proc.poll()
        if rc is not None:
            print('Completed' if not rc else 'FAILED',name,rc,flush=True)
            if rc: errors.append(name)
            del pending[name]
    external=sum(subprocess.call(['systemctl','is-active','--quiet','gimlet-ablate-'+n])==0
                 for n in ('native-original','native-adapter','location'))
    mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))/1024
    if queue and external+len(pending)<4 and mem>3500:
        name=queue.pop(0)
        print('Starting',name,flush=True)
        pending[name]=subprocess.Popen([str(work/'lane.sh'),name])
        time.sleep(5)
    else: time.sleep(10)
if errors: raise RuntimeError(errors)
