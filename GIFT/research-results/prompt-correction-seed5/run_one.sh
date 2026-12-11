#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
dataset=${1:?dataset}
seed=5
out="$root/$dataset"
mkdir -p "$out"
cd "$root/source/GIFT"
python=/root/.cache/gift-study/venv/bin/python
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
export CUDA_VISIBLE_DEVICES=0
args=(
  --dataset "$dataset" --runseed "$seed" --split scaffold
  --data_root /root/.cache/gift-study/property_data
  --transformer_backbone gimlet --model_name_or_path haitengzhao/gimlet --tokenizer_name t5-small
  --use_ot_alignment True --alignment_mode sinkhorn
  --use_graph_expert True --use_progressive_mask True
  --use_projector True --projector_dropout 0.5 --projector_blocks 2 --projector_act relu
  --few_shot 128 --few_shot_fashion innovation --batch_size 128 --grad_accum_step 8
  --lr 1e-2 --epochs 60 --test_interval 20 --transform_in_collator --no_eval_train
  --export_few_shot_dir "$out/splits" --output_result_to_file "$out/result.csv"
  --not_retest_tasks_in_result_file --disable_tqdm
)
# The preflight uses its own process so it cannot consume training RNG state.
"$python" - "$out" "$dataset" "$seed" "${args[@]}" <<'PY'
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys

out = Path(sys.argv[1])
expected_dataset, expected_seed = sys.argv[2], int(sys.argv[3])
sys.argv = ["downstream_test.py", *sys.argv[4:]]
ns = runpy.run_path("downstream_test.py", run_name="gift_preflight")
args, graph_args, torch = ns["args"], ns["graph_args"], ns["torch"]
assert not Path(args.output_result_to_file).exists(), "Use a fresh output directory for a new training run."
tokenizer = ns["AutoTokenizer"].from_pretrained(args.tokenizer_name, use_fast=True)
model = ns["get_model"](args, graph_args, tokenizer)
enc = model.encoder
from model.GIFT.GIMLETEncoderStack import compute_optimal_transport_plan
from model.GIFT.GraphExpertEncoderLayer import GraphExpertEncoderLayer

assert torch.cuda.is_available() and not args.no_cuda
assert (args.dataset, args.runseed, args.split, args.seed) == (expected_dataset, expected_seed, "scaffold", 42)
assert (args.few_shot, args.epochs, args.test_interval, args.batch_size_ori,
        args.batch_size, args.grad_accum_step, args.lr) == (128, 60, 20, 128, 16, 8, 0.01)
assert args.transform_in_collator and not args.rich_features and not args.eval_train
assert not (args.paired_scoring or args.comparison_protocol_dir or args.alignment_probe_dir)
assert enc.use_ot_alignment and enc.alignment_mode == "sinkhorn" and enc.alignment_mix_logits is None
assert enc.use_graph_expert and all(isinstance(layer, GraphExpertEncoderLayer) for layer in enc.block)
assert enc.use_progressive_mask and enc.graph_encoder.args.maskt2g
assert enc.use_projector and len(enc.graph_projector.layers) == 2
assert all(b.act.__class__.__name__ == "ReLU" and b.dropout.p == 0.5 for b in enc.graph_projector.layers)
assert len(enc.block) == 6
ratios = [ns["get_linear_mask_ratio"](e, args.epochs) for e in range(1, args.epochs + 1)]
assert all(p == 1.0 for p in ratios)
ot = inspect.signature(compute_optimal_transport_plan).parameters
assert (ot["epsilon"].default, ot["n_iters"].default) == (0.1, 100)

from transformers.utils import cached_file
from comparison_protocol import settings_from_args
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

raw_names = {"bace":"bace.csv", "hiv":"HIV.csv", "bbbp":"BBBP.csv", "tox21":"tox21.csv",
             "esol":"delaney-processed.csv", "freesolv":"SAMPL.csv"}
raw_name = raw_names[args.dataset]
files = [Path(cached_file(args.model_name_or_path, "pytorch_model.bin")),
         Path(args.data_root) / args.dataset / "raw" / raw_name,
         Path(args.data_root) / args.dataset / "processed/rich_data_ogb_encoding.pt",
         Path("prompts") / args.prompt_file]
for filename in ("run_experiments.sh", "downstream_test.py", "basic_pipeline.py", "model/__init__.py",
                 "model/GIFT/GIMLETEncoderStack.py", "model/GIFT/GraphExpertEncoderLayer.py"):
    files.append(Path(filename))
hashes = {str(path): sha256(path) for path in files}
reference = json.loads(Path("alignment_study/results/runtime.json").read_text())["assets"]
assert hashes[str(files[0])] == reference["gimlet/pytorch_model.bin"]
if args.dataset == "tox21":
    import gzip
    archive = Path("/root/.cache/gift-study/raw/tox21.csv.gz")
    assert sha256(archive) == reference["raw/tox21.csv.gz"]
    assert hashlib.sha256(gzip.decompress(archive.read_bytes())).hexdigest() == hashes[str(files[1])]
else:
    assert hashes[str(files[1])] == reference["raw/" + raw_name]
config = {
    "command": [sys.executable, "-u", *sys.argv],
    "working_directory": os.getcwd(),
    "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "sha256": hashes,
    "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(args.device), "transformers": ns["transformers"].__version__,
    "parsed_args_after_batch_adjustment": vars(args), "model_config": model.config.to_dict(),
    "effective_graph_args": vars(enc.graph_encoder.args), "training": settings_from_args(args),
    "selection_metric": "residual_std_ddof1" if ns["task_type"](args.dataset) == "reg" else "ROC-AUC", "modules": {
        "use_ot_alignment": enc.use_ot_alignment, "alignment_mode": enc.alignment_mode,
        "epsilon": ot["epsilon"].default, "n_iters": ot["n_iters"].default,
        "use_graph_expert": enc.use_graph_expert, "expert_layers": len(enc.block),
        "graph_expert_lr": args.lr * args.graph_expert_lr_scale,
        "use_progressive_mask": enc.use_progressive_mask, "maskt2g": enc.graph_encoder.args.maskt2g,
        "masked_layers_1_based": list(range(1, int(len(enc.block) * 0.8) + 1)),
        "mask_ratio_first_epoch": ratios[0], "mask_ratio_last_epoch": ratios[-1],
        "use_projector": enc.use_projector, "projector_blocks": len(enc.graph_projector.layers),
        "projector_act": args.projector_act, "projector_dropout": enc.projector_dropout,
        "alignment_mix_logits_present": enc.alignment_mix_logits is not None,
    },
}
repo = out.parent.parent.parent
old_dir = repo / "cache/bace_seed5_ot_gem_mask" if args.dataset == "bace" else repo / "cache/gift_5datasets_seeds5-9" / args.dataset / "seed5"
baseline = json.loads((old_dir / "config.json").read_text())
for key in ("modules", "effective_graph_args", "model_config", "training", "python", "torch", "cuda", "transformers", "device"):
    assert json.loads(json.dumps(config[key])) == baseline[key], key
outputs = {"export_few_shot_dir", "output_result_to_file"}
for key, value in vars(args).items():
    if key not in outputs:
        assert value == baseline["parsed_args_after_batch_adjustment"][key], key
def normalized_command(command):
    return [v if i == 0 or command[i-1].lstrip("-") not in outputs else "<output>" for i,v in enumerate(command)]
assert normalized_command(config["command"]) == normalized_command(baseline["command"])
assert set(hashes) == set(baseline["sha256"])
for filename, value in hashes.items():
    if filename == "prompts/" + args.prompt_file:
        saved = (out.parent / "prompt_sha256.txt").read_text().splitlines()
        assert baseline["sha256"][filename] == saved[0].split()[0] and value == saved[2].split()[0]
    else:
        assert value == baseline["sha256"][filename],filename
config["baseline_config"] = str(old_dir / "config.json")
config["environment"] = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OUTDATED_IGNORE")}
(out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
print("Verified", args.dataset, "runseed", args.runseed, "scaffold / original evaluation / 60 epochs")
print(json.dumps(config["modules"], ensure_ascii=False))
PY
"$python" -u downstream_test.py "${args[@]}" > "$out/train.log" 2>&1
