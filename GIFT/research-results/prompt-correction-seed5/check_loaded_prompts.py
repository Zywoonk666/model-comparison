"""Observe the original entry point after prompt tokenization in a separate process."""
import csv
import json
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parent.parent
src = root / "source/GIFT"
old_run = repo / "cache/gift_5datasets_seeds5-9/tox21/seed5"
cfg = json.loads((old_run / "config.json").read_text())
os.chdir(src)
sys.path.insert(0, str(src))
sys.argv = cfg["command"][2:].copy()
for flag, name in [("--export_few_shot_dir", "splits"), ("--output_result_to_file", "result.csv")]:
    sys.argv[sys.argv.index(flag)+1] = str(root/"tox21"/name)
entry = Path(sys.argv[0]).resolve()
line = next(i for i,s in enumerate(entry.read_text().splitlines(),1) if s.strip()=="label_ignore = [-100]")
target_file = src / "prompts/selected_prompt_downstream_task.json"
expected = json.loads((repo / "prompts" / target_file.name).read_text())["tox21"]
with (Path(cfg["parsed_args_after_batch_adjustment"]["data_root"])/"tox21/raw/tox21.csv").open() as f:
    columns = next(csv.reader(f))[:12]
markers = ["full-length androgen receptor", "androgen receptor ligand-binding domain",
           "aryl hydrocarbon receptor", "aromatase", "full-length estrogen receptor",
           "estrogen receptor alpha ligand-binding domain", "ppar-gamma", "antioxidant response element",
           "atad5", "heat shock response", "mitochondrial membrane potential", "p53"]

class Checked(Exception):
    pass

def watch(frame,event,arg):
    if event == "line" and frame.f_lineno == line:
        state = frame.f_globals
        prompts = state["prompt"]
        assert state["args"].dataset=="tox21" and state["args"].prompt_file==target_file.name
        assert prompts==expected and len(prompts)==len(columns)==12
        with (root/"tox21_loaded_prompts.tsv").open("w",newline="") as f:
            writer=csv.writer(f,delimiter="\t")
            writer.writerow(["task","label_column","loaded_prompt","input_ids"])
            for i,(label,marker) in enumerate(zip(columns,markers)):
                (prompt,) = prompts[str(i)]
                ids, = state["input_ids"][str(i)]
                assert marker in prompt.lower() and ids==state["tokenizer"](prompt)["input_ids"], (i,label,prompt)
                writer.writerow([i,label,prompt,json.dumps(ids)])
        print("Verified all 12 actual prompt strings and token sequences against the corrected file and physical CSV column order.")
        raise Checked
    return watch

def trace(frame,event,arg):
    if frame.f_code.co_filename==sys.argv[0] and frame.f_code.co_name=="<module>":
        return watch

sys.settrace(trace)
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except Checked:
    pass
else:
    raise RuntimeError("Prompt read was not observed")
finally:
    sys.settrace(None)
