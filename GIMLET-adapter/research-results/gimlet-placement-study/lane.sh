#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for job in "$@"; do
  IFS=/ read -r arm dataset seed <<<"$job"
  leaf="raw/$arm/$dataset/seed$seed"
  if [[ -f "$leaf/done" ]]; then continue; fi
  mkdir -p "$leaf"
  echo "Starting $job"
  /root/.cache/gift-study/venv/bin/python -u run_arm.py "$arm" "$dataset" "$seed" > "$leaf/train.log" 2>&1
  echo "Completed $job"
done

# Run the first transfer checks within already reserved slots.
if [[ $# == 1 ]]; then
  case "$1" in
    none/bace/7) bridge=gift_enc_last ;;
    none/bbbp/7) bridge=gift_enc6 ;;
    dec_untied/bace/7) bridge=gift_dec ;;
    dec_untied/bbbp/7) bridge=gift_dec_slowlr ;;
    *) exit 0 ;;
  esac
  leaf="raw/$bridge/bace/seed6"
  if [[ ! -e "$leaf/done" ]]; then
    mkdir -p "$leaf"
    echo "Starting transfer $bridge"
    /root/.cache/gift-study/venv/bin/python -u run_gift_arm.py "$bridge" bace 6 > "$leaf/train.log" 2>&1
    echo "Completed transfer $bridge"
  fi
fi
