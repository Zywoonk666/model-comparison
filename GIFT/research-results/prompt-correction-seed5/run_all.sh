#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
/root/.cache/gift-study/venv/bin/python check_loaded_prompts.py > prompt_preflight.log 2>&1
run_series() {
  local ds rc
  for ds in "$@"; do
    mkdir -p "$ds"
    date -u +%FT%TZ > "$ds/started_utc"
    if bash run_one.sh "$ds" > "$ds/preflight.log" 2>&1; then rc=0; else rc=$?; fi
    echo "$rc" > "$ds/exit_code"
    date -u +%FT%TZ > "$ds/finished_utc"
    echo "$ds exit $rc"
    if [[ "$rc" != 0 ]]; then return "$rc"; fi
  done
}
run_series tox21 & p1=$!
run_series bace esol freesolv & p2=$!
run_series hiv bbbp & p3=$!
rc=0
for p in "$p1" "$p2" "$p3"; do wait "$p" || rc=1; done
exit "$rc"
