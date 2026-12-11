import csv
import re
import subprocess
from pathlib import Path
work=Path(__file__).resolve().parent
runs=sorted((work/'raw').glob('*/*/seed*'))
done=[p for p in runs if (p/'done').exists()]
print('complete',len(done),'out of',len(runs),'started')
for p in runs:
    if p in done: continue
    text=(p/'train.log').read_text(errors='replace') if (p/'train.log').exists() else ''
    block=re.split(r'^label split:\s*(\d+)\s*$',text,flags=re.M)
    epochs=re.findall(r'^Epoch: (\d+)',block[-1],re.M)
    print(p.relative_to(work/'raw'), 'task',block[-2] if len(block)>1 else '?', 'epoch',epochs[-1] if epochs else 'loading','ERROR' if 'Traceback' in text else '')
failed=subprocess.run(['systemctl','list-units','--failed','--no-legend','gimlet-ablate-*'],capture_output=True,text=True)
if failed.stdout: print(failed.stdout)
