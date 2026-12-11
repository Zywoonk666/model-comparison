# 原子专属词权重能否提高 GIFT 的预测准确度？

**A（sinkhorn）** 在每个编码层为不同原子计算不同的词权重。**B（broadcast）** 把该层有效词向量的均值除以有效图位置数，再发给每个位置。两组使用相同的文字总权重。若有 M 个有效词、N 个有效图位置（含虚拟节点），每个位置的总权重为 1/N，每个词的目标总权重为 1/M。填充位置的权重为零。每对模型共享数据划分、提示词、初始化、训练预算和验证选模规则。

## 准备数据和权重

在 GIFT 根目录运行。新机器可用仓库的 `conda env create -f environment.yml` 和 `conda activate env_gift` 安装环境。小规模实跑使用 Python 3.9.7、PyTorch 2.0.0+cu117、PyG 1.7.2（torch-scatter 2.1.2+pt20cpu、torch-sparse 0.6.18+pt20cpu）、Transformers 4.28.1、huggingface-hub 0.16.4、tokenizers 0.13.3、RDKit 2023.9.6、OGB 1.3.6、NumPy 1.20.3、pandas 1.3.4、scikit-learn 0.24.2、Cython 0.29.24。

```bash
export STUDY="$PWD/cache/alignment_ab" DATASETS='bace esol' SEEDS=6
export DATA_ROOT="${DATA_ROOT:-$STUDY/data}" HF_HOME="${HF_HOME:-$STUDY/huggingface}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python alignment_study/prepare_assets.py --data-root "$DATA_ROOT" --datasets $DATASETS
for seed in $SEEDS; do
  python export_graph2token_data.py --datasets $DATASETS --runseed "$seed" \
    --data_root "$DATA_ROOT" --output_dir "$STUDY/protocol"
done
```

准备脚本下载并校验 MoleculeNet 原始 CSV、固定版本的 GIMLET 权重和 T5 分词器。已有相同文件时，可预设 `DATA_ROOT` 和 `HF_HOME` 复用缓存。导出器从 `prompts/selected_prompt_downstream_task.json` 读取提示词，记录 scaffold 划分、分子 ID、标签和训练设置。提示词改动后，换一个新的 `STUDY` 目录重新导出。完整实验可在准备前设 `DATASETS='bace esol tox21 bbbp freesolv hiv'`、`SEEDS='6 7 8 9 10'`。

## 运行 A/B

小规模验证从种子 6 的清单中确定性抽取每任务最多 8 个训练、16 个验证、32 个测试分子。训练 1 轮，有效 batch 为 4。

```bash
export DEVICE=-1 FEW_SHOT=4 PROTOCOL_DIR="$STUDY/pilot" RESULTS="$STUDY/runs_cpu"
python alignment_study/make_pilot.py --source "$STUDY/protocol" --output "$PROTOCOL_DIR" --seeds $SEEDS
bash alignment_study/run_pairs.sh
python alignment_study/summarize.py "$RESULTS" "$STUDY/summary_cpu" --datasets $DATASETS --seeds $SEEDS
```

完整实验直接使用导出的 128-shot 清单。两组均训练 60 轮，每个微批 16 个分子，累积 8 次得到有效 batch 128，在第 19、39、59 轮验证。Tox21 的每个任务独立启动。

```bash
export DEVICE=0 FEW_SHOT=128 SEPARATE_TOX21=1 PROTOCOL_DIR="$STUDY/protocol" RESULTS="$STUDY/runs_full"
bash alignment_study/run_pairs.sh
python alignment_study/summarize.py "$RESULTS" "$STUDY/summary_full" --datasets $DATASETS --seeds $SEEDS
```

## 读结果

- `paired_runs.tsv` 每行是同一任务、同一种子在同一测试集上的 A/B 成绩。分类按验证 ROC-AUC 最大选轮次，回归按验证 RMSE 最小选轮次，并列取最早一轮。`gain_A` 为分类 A−B、回归 B−A，正值表示 A 更好。
- `task_summary.tsv` 按任务给出有效配对种子数、平均成绩、平均配对差、差值标准差及胜次。回归要求所有有标签的测试分子都能解码为有限数值。缺失时完整 RMSE 和配对差留空，逐次表保留覆盖率。Tox21 的 `macro12` 等权平均全部 12 项。
- `test_predictions.tsv` 可逐分子核对预测，`validation_checkpoints.tsv` 记录各轮验证成绩和选中轮次。汇总时会核对清单、提示词、训练参数、初始化权重和随机状态的指纹，并从保存的预测重算测试成绩。
