#!/usr/bin/env bash
# Optional last sensitivity study. Run from GIMLET-adapter only after the main fits.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py=${BIB_PYTHON:-/root/.cache/gift-study/venv/bin/python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1
logs="$here/extra/matched/logs"
mkdir -p "$logs"
date -u
"$py" -u "$here/matched_scope.py" --kind verify
"$py" -u "$here/matched_scope.py" --kind fit --limit 1 >>"$logs/first.log" 2>&1
workers=${BIB_WORKERS:-3}
ids=()
for ((k=0;k<workers;k++));do
    "$py" -u "$here/matched_scope.py" --kind fit --workers "$workers" --shard "$k" >>"$logs/gpu-$k.log" 2>&1 &
    ids+=("$!")
done
status=0
for id in "${ids[@]}";do wait "$id" || status=1; done
date -u
if ((status));then echo 'Check per-worker logs';exit 1;fi
n=$(find "$here/extra/matched/runs" -name checked.json|wc -l)
test "$n" -eq 255
echo "Complete $n restricted shared fits"
