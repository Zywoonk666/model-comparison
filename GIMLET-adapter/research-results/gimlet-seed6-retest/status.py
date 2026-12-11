from pathlib import Path
import re
work=Path(__file__).resolve().parent
for leaf in sorted((work/'raw/enc6').glob('*/seed6')):
    log=(leaf/'train.log').read_text()
    parts=re.split(r'^label split:\s*(\d+)\s*$',log,flags=re.M)
    ep=re.findall(r'^Epoch: (\d+)$',parts[-1],re.M)
    print(leaf.parent.name, 'finished' if (leaf/'done').exists() else 'running', 'task',parts[-2] if len(parts)>1 else '-', 'epoch', ep[-1] if ep else 'loading')
