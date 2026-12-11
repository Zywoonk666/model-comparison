#!/usr/bin/env bash
# Each leaf holds the score, test predictions, exact command and completion checksums.
set -euo pipefail
gift_dir="$(cd "$(dirname "$0")/.." && pwd)"
: "${RESULTS:?set RESULTS to an output directory}"
: "${PROTOCOL_DIR:?set PROTOCOL_DIR to the paired manifest directory}"
mkdir -p "$RESULTS"
exec 9>"$RESULTS/.queue.lock"
flock -n 9 || { echo "Another paired run is using $RESULTS" >&2; exit 1; }
read -ra seeds <<< "${SEEDS:-6}"
read -ra datasets <<< "${DATASETS:-bace esol tox21}"
arms=(sinkhorn broadcast)
if [[ "${LAYER_MIX:-0}" == 1 ]]; then arms=(fixed_mix learned_mix); fi
for seed in "${seeds[@]}"; do
  for dataset in "${datasets[@]}"; do
    tasks=(all)
    if [[ "$dataset" == tox21 && "${SEPARATE_TOX21:-0}" == 1 ]]; then tasks=({0..11}); fi
    for task in "${tasks[@]}"; do
      for arm in "${arms[@]}"; do
        relative="seed$seed/$dataset/$arm"
        args=()
        if [[ "$task" != all ]]; then
          relative+="/task_$task"
          args=(--comparison_tasks "$task")
        fi
        out="$RESULTS/$relative"
        if [[ -f "$out/finished" ]]; then
          (cd "$out" && if [[ -s finished ]]; then sha256sum -c --quiet finished; fi)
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
        (cd "$out" && sha256sum "$dataset.csv" *_predictions.tsv run_config.json > finished.tmp &&
          sync -f . && mv finished.tmp finished && sync -f .)
      done
    done
  done
done
