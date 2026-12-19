#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${BIB_PYTHON:-/root/.cache/gift-study/venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OUTDATED_IGNORE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
logs=bib_revision/results/logs
"$py" -m bib_revision.analysis.split_coverage
"$py" -m bib_revision.analysis.tables > "$logs/reconstruction.log"
"$py" -m bib_revision.analysis.semantics
"$py" -m bib_revision.analysis.property_errors
"$py" -m bib_revision.analysis.representations
"$py" -m bib_revision.analysis.benchmark
"$py" -m bib_revision.analysis.scalar
"$py" -m bib_revision.analysis.external_validation
if [[ -f bib_revision/manifests/upstream.json ]]; then
    "$py" -m bib_revision.analysis.overlap_counts
    "$py" -m bib_revision.analysis.overlap_sensitivity
fi
"$py" -m bib_revision.analysis.plots
printf '\n%s UTC · 第 7 步：已从所有正式预测重建指标、配对区间和逐划分统计。见 bib_revision/analysis/tables。\n' "$(date -u +'%F %T')" >> PROGRESS.md
"$py" -m bib_revision.analysis.publish
"$py" -m bib_revision.analysis.supplement
bash bib_revision/analysis/texcheck.sh > "$logs/final-tex.log"
"$py" -m bib_revision.analysis.paper_check >> "$logs/final-tex.log"
printf '\n%s UTC · 第 8 步：英文修订稿编译已通过，见 bib_revision/paper/main.pdf。\n' "$(date -u +'%F %T')" >> PROGRESS.md
"$py" -m bib_revision.analysis.reproduce_one
"$py" -m bib_revision.analysis.delivery
"$py" -m bib_revision.analysis.records formal
printf '\n%s UTC · 第 9 步：已核对干净复跑、单分子和宏平均复算以及运行清单，见 bib_revision/REPORT_zh.md。\n' "$(date -u +'%F %T')" >> PROGRESS.md
