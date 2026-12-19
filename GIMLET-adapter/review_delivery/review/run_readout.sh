#!/usr/bin/env bash
# Additional only. The triggered 60 scalar fits must already be available.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py=${BIB_PYTHON:-/root/.cache/gift-study/venv/bin/python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
logs="$here/extra/readout/logs"
mkdir -p "$logs"
date -u
"$py" "$here/readout_train.py" --kind verify
"$py" -u "$here/readout_train.py" --kind fit --limit 1 >>"$logs/first.log" 2>&1
workers=${BIB_WORKERS:-3}
ids=()
for ((k=0;k<workers;k++));do
    "$py" -u "$here/readout_train.py" --kind fit --workers "$workers" --shard "$k" >>"$logs/gpu-$k.log" 2>&1 &
    ids+=("$!")
done
status=0
for id in "${ids[@]}";do wait "$id" || status=1; done
date -u
if ((status));then echo 'Check per-worker logs';exit 1;fi
n=$(find "$here/extra/readout/runs" -name result.json | wc -l)
test "$n" -eq 300
echo "Complete $n additional scalar runs"

