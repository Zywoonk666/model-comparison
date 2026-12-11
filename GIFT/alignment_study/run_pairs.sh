#!/usr/bin/env bash
# Each leaf holds the score, test predictions, exact command and completion checksums.
set -euo pipefail
gift_dir="$(cd "$(dirname "$0")/.." && pwd)"
: "${RESULTS:?set RESULTS to an output directory}"
: "${PROTOCOL_DIR:?set PROTOCOL_DIR to the paired manifest directory}"
mkdir -p "$RESULTS"
RESULTS="$(realpath "$RESULTS")"
PROTOCOL_DIR="$(realpath "$PROTOCOL_DIR")"
exec 9>"$RESULTS/.queue.lock"
flock -n 9 || { echo "Another paired run is using $RESULTS" >&2; exit 1; }
read -ra seeds <<< "${SEEDS:-6}"
read -ra datasets <<< "${DATASETS:-bace esol tox21}"
for seed in "${seeds[@]}"; do
  for dataset in "${datasets[@]}"; do
    tasks=(all)
    if [[ "$dataset" == tox21 && "${SEPARATE_TOX21:-0}" == 1 ]]; then tasks=({0..11}); fi
    for task in "${tasks[@]}"; do
      for arm in sinkhorn broadcast; do
        relative="seed$seed/$dataset/$arm"
        args=()
        if [[ "$task" != all ]]; then
          relative+="/task_$task"
          args=(--comparison_tasks "$task")
        fi
        out="$RESULTS/$relative"
        if [[ -f "$out/finished" ]]; then
          (cd "$out" && sha256sum -c --quiet finished)
          # Rebuild the requested plan before reusing results from an earlier invocation.
          (cd "$gift_dir" && "${PYTHON:-python}" - "$out" "$PROTOCOL_DIR" "$dataset" "$seed" "${FEW_SHOT:-128}" "$task" "$arm" <<'PY'
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from run_gimlet_baseline import prepare

out, protocol, dataset, seed, shot, task, arm = sys.argv[1:]
args = Namespace(repo=Path.cwd(), variant='gift', output_dir=Path(out), protocol_dir=Path(protocol),
                 datasets=[dataset], runseed=int(seed), few_shot=int(shot), alignment_mode=arm,
                 comparison_tasks=None if task == 'all' else [int(task)], paired_scoring=True,
                 data_root=Path(os.environ['DATA_ROOT']) if os.environ.get('DATA_ROOT') else None,
                 model_name_or_path=os.environ.get('MODEL_NAME_OR_PATH', 'haitengzhao/gimlet'),
                 tokenizer_name=os.environ.get('TOKENIZER_NAME', 't5-small'))
_, plans = prepare(args)
saved = json.loads((Path(out) / 'run_config.json').read_text())
if saved['plans'] != plans or saved['device'] != os.environ.get('DEVICE', '0'):
    sys.exit('Existing run uses different inputs or settings. Choose a new RESULTS directory: ' + out)
PY
          )
          continue
        fi
        if [[ -d "$out" ]]; then
          archived="$RESULTS/interrupted/$relative-$(date +%s%N)"
          mkdir -p "$(dirname "$archived")"
          mv "$out" "$archived"
        fi
        bash "$gift_dir/run_gift_comparison.sh" --datasets "$dataset" --runseed "$seed" \
          --few_shot "${FEW_SHOT:-128}" --alignment_mode "$arm" --paired_scoring \
          --protocol_dir "$PROTOCOL_DIR" --output_dir "$out" "${args[@]}"
        (cd "$out" && sha256sum "$dataset.csv" "$dataset.log" *_predictions.tsv run_config.json > finished.tmp &&
          sync -f . && mv finished.tmp finished && sync -f .)
      done
    done
  done
done
