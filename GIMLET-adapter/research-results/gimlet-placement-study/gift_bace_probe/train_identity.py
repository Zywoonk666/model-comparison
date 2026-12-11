"""Matched BACE control. Keep the same head, initialization and training RNG."""
import json
import os
import runpy
import sys
from pathlib import Path

directory=Path(__file__).resolve().parent
root=Path('/root/model-comparison/GIFT')
os.chdir(root)
sys.path.insert(0,str(root))
from model.GIFT.adapter import BottleneckAdapter

plan=next(p for p in json.loads((root/'cache/baselines/gift_adapter/shot128_seed6/run_config.json').read_text())['plans'] if p['dataset']=='bace')
cmd=plan['command'].copy()
cmd[cmd.index('--output_result_to_file')+1]=str(directory/'identity_control.csv')
sys.argv=cmd[1:]
# The adapter's initialization still consumes the same RNG. Its parameters
# are disconnected from the loss and Adam skips them throughout training.
BottleneckAdapter.forward=lambda self, hidden_states: hidden_states
runpy.run_path(str(root/'downstream_test.py'),run_name='__main__')
