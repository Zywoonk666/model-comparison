#!/usr/bin/env bash
# From the GIMLET-adapter working directory, after the primary studies finish.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py=${BIB_PYTHON:-/root/.cache/gift-study/venv/bin/python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
logs="$here/extra/coverage/logs"
mkdir -p "$logs"
date -u
"$py" -u "$here/coverage_train.py" --kind verify
# The first two jobs are full-sized end-to-end checks on the first locked support.
"$py" -u "$here/coverage_train.py" --kind gpu --limit 2 >> "$logs/first-pair.log" 2>&1
workers=${BIB_WORKERS:-3}
"$py" -u "$here/coverage_train.py" --kind cpu >> "$logs/cpu.log" 2>&1 &
ids=("$!")
for ((k=0;k<workers;k++));do
    "$py" -u "$here/coverage_train.py" --kind gpu --workers "$workers" --shard "$k" >> "$logs/gpu-$k.log" 2>&1 &
    ids+=("$!")
done
status=0
for pid in "${ids[@]}";do
    wait "$pid" || status=1
done
date -u
if ((status));then echo 'See logs for interrupted jobs';exit 1;fi
n=$(find "$here/extra/coverage/empty/runs" "$here/extra/coverage/benzene/runs" -name result.json | wc -l)
test "$n" -eq 1260
echo "Complete $n separate coverage fits"

