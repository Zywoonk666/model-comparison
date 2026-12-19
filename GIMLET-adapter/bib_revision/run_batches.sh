#!/usr/bin/env bash
# Run from any directory. Repeated invocations reuse completed run IDs.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${BIB_PYTHON:-/root/.cache/gift-study/venv/bin/python}
workers=${BIB_WORKERS:-3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDATED_IGNORE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
logs=bib_revision/results/logs
stages=bib_revision/results/stages
mkdir -p "$logs"
progress() {
    printf '\n%s UTC · %s\n' "$(date -u +'%F %T')" "$*" >> PROGRESS.md
}
parallel_stage() {
    local stage="$1" kind="$2" ids=() status=0
    shift 2
    for ((w=0; w<workers; w++)); do
        "$py" -u -m bib_revision.matrix "$stage" --kind "$kind" --workers "$workers" --shard "$w" "$@" >> "$logs/$stage-$kind-$w.log" 2>&1 &
        ids+=("$!")
    done
    for pid in "${ids[@]}"; do
        wait "$pid" || status=1
    done
    return "$status"
}

"$py" -m bib_revision.pilot smoke >> bib_revision/results/pilot/smoke.log 2>&1
"$py" -m bib_revision.pilot pilot60 >> bib_revision/results/pilot/pilot60.log 2>&1
"$py" -m bib_revision.check_pilots > bib_revision/results/pilot/acceptance.log
"$py" -m bib_revision.matrix manifest > "$logs/matrix.log"
if grep -Fq '第 5 步验收通过' PROGRESS.md; then
    progress "恢复正式运行，已完成的运行标识直接复用。GPU worker 数 $workers。"
else
    progress "第 5 步验收通过，12 个短跑和 16 个 60 轮试跑已从落盘验证预测复算。耗时、峰值显存和 checkpoint 字节数见 bib_revision/results/pilot/cost.csv。开始 6.1，GPU worker 数 $workers；CPU 空闲线程并行 H。命令 bash bib_revision/run_batches.sh。"
fi
"$py" -u -m bib_revision.matrix 6.2 --kind cpu >> "$logs/6.2-cpu.log" 2>&1 &
forest_pid=$!
if [[ ! -f "$stages/6.1/verification.json" ]]; then
    parallel_stage 6.1 gpu
    "$py" -m bib_revision.matrix manifest >> "$logs/matrix.log"
    "$py" -m bib_revision.analysis.stage 6.1 > "$logs/6.1-analysis.log"
    progress '6.1 主消融完成。1,020 项拟合已从逐分子预测重建，配对表与交互效应在 bib_revision/results/stages/6.1。开始 6.2 神经基线。'
fi
if [[ ! -f "$stages/6.2/verification.json" ]]; then
    parallel_stage 6.2 gpu
    wait "$forest_pid"
    "$py" -m bib_revision.matrix manifest >> "$logs/matrix.log"
    "$py" -m bib_revision.analysis.stage 6.2 > "$logs/6.2-analysis.log"
    progress '6.2 A/F/G/H 基线完成。八组匹配的分类、回归、效率与 E−F 配对表在 bib_revision/results/stages/6.2。开始 6.3 开放层扫描。'
fi
if [[ ! -f "$stages/6.3/verification.json" ]]; then
    if [[ ! -f "$stages/6.3-dev/verification.json" ]]; then
        parallel_stage 6.3 gpu --split 101
        "$py" -m bib_revision.analysis.stage 6.3-dev > "$logs/6.3-dev-analysis.log"
        progress '6.3 开发划分已核对 1,020 份选中轮次的逐分子验证输出，34 个任务与专家条件覆盖全部七种层级设置。开始其余预定划分。'
    fi
    parallel_stage 6.3 gpu --split 202
    parallel_stage 6.3 gpu --split 303
    "$py" -m bib_revision.matrix manifest >> "$logs/matrix.log"
    "$py" -m bib_revision.analysis.stage 6.3 > "$logs/6.3-analysis.log"
    progress '6.3 层级训练完成。两种专家条件的热力图、102 个验证选层结果及相应测试差值在 bib_revision/results/stages/6.3。开始 6.4 标签预算曲线。'
fi
if [[ ! -f "$stages/6.4/verification.json" ]]; then
    parallel_stage 6.4 gpu
    "$py" -m bib_revision.matrix manifest >> "$logs/matrix.log"
    "$py" -m bib_revision.analysis.stage 6.4 > "$logs/6.4-analysis.log"
    progress '6.4 预算曲线训练完成。六数据集、五档预算和五个变体的曲线与 95% 区间在 bib_revision/results/stages/6.4。开始 6.5 固定权重指令干预，再独立重训。'
fi
parallel_stage fixed gpu
if [[ ! -f "$stages/6.5-fixed/verification.json" ]]; then
    "$py" -m bib_revision.analysis.semantics --fixed-only > "$logs/6.5-fixed-analysis.log"
    progress '6.5 固定权重的 2,520 份逐分子指令预测已重建，开始独立指令重训。'
fi
parallel_stage 6.5 gpu
"$py" -m bib_revision.matrix manifest >> "$logs/matrix.log"
progress '6.5 指令实验完成。正式训练全部完成，进入统计复核。'
bash bib_revision/analysis/finalize.sh >> "$logs/finalize.log" 2>&1
