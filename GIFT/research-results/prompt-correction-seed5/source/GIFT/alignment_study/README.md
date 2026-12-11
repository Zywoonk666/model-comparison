# GIFT 原子与说明词的配对实验

实验改变每层开始时加到图上的文字消息。分子、提示词、预训练模型、图专家、后续注意力、解码器、优化器和每个有效图位置收到的总权重，在 A、B 两组配对。原始仓库提交为 `cfdf7a0`，A 复用了 `555210c` 的填充修复和测试。附件是 8 页 PDF，没有嵌入文件。

## 模型与已有证据

1. 分子通过原子嵌入、图结构偏置和 projector 进入编码器。仓库会给分子加一个有效的虚拟图节点。任务说明用 T5 分词，保留 EOS。两侧的 padding 都排除。
2. 在每个编码层，A 用余弦距离、正则系数 0.1 和 100 轮 Sinkhorn 迭代求当前词与图位置的运输矩阵，再把加权词向量加到图表示上。代码在六层中重复此步。浅层从图直接读取文本的注意力前四层受限，后两层放开。B 也保留这一后续注意力，所以实验只检验新增的 OT 消息。图、文本分别有 Q/K/V 和前馈网络。
3. 令有效文本长度为 M，有效图长度为 N（含虚拟节点）。A 的每个图位置总权重为 1/N，每个词总权重约为 1/M。B 对每个有效的词和图位置配对赋 1/(MN)，可直接把本层有效词向量均值除以 N 后广播。同一分子、同一层的原子收到完全相同的摘要。深层词向量已受图文注意力影响，摘要会随分子和层改变。在同一组词向量上，若边缘约束精确成立，把该层所有图位置收到的消息相加，两种方法得到同一个文本均值。分开运行的两套模型在后续层可以产生不同词向量。两者的差异在于各个位置得到哪些信息。Sinkhorn 实现保留上游对迭代缩放因子的停止梯度处理。
4. 附件表 4 的分类平均 AUC 从完整模型的 0.701 降到去 OT 的 0.694。回归表列平均从 1.732 变到 1.830。去 OT 的分支删除了整条加法路径。历史分支的 `full / no_ot / no_graph_expert / no_progressive_mask / fixed_epoch_mask` 以及 GIMLET 的文字提示消融也没有提供 B 这样的对照。
5. GIMLET 研究了任务说明与图的统一编码。ORMA 用 OT 做文字与分子的检索，Atomas 研究多层次片段对齐。它们提供了局部对齐的研究背景，这次配对关心的是同一性质预测器内的增量效果。[GIMLET](https://papers.neurips.cc/paper_files/paper/2023/hash/129033c7c08be683059559e8d6bfd460-Abstract-Conference.html) · [ORMA](https://arxiv.org/abs/2411.11875) · [Atomas](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0b06c8673ebb453e5e468f7743d8f54e-Abstract-Conference.html) · [Sinkhorn 方法](https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html)

Wiegreffe 与 Pinter 在文本分类中用均匀权重作对照，并用不同随机种子估计波动。本实验把类似问题放到分子图上，额外固定每个图位置和每个词的总权重。[Wiegreffe 与 Pinter，EMNLP 2019](https://aclanthology.org/D19-1002/)

## 评分与数据

分类按第一步 Yes 与 No 的对数分数之差计算 ROC-AUC。Tox21 每个检测任务独立微调，12 个 AUC 等权平均。配对回归用固定的最大解码长度 16，从去掉特殊词后的完整输出解析数值，并与清单中的原始标签比较。训练目标继续使用仓库原有的两位小数格式。在验证集选择最低标准 RMSE 的轮次。同一轮分子全部有有限预测，才报告完整测试集的 RMSE。另存可解析部分的 RMSE、残差样本标准差和覆盖率。原始评分用标签长度限制生成，并按解析出的残差样本标准差选模。该分数会忽略整体偏移，和标准 RMSE 可能相差很大。

仓库现成的 128-shot 清单使用 scaffold 80/10/10 划分，再按 `int(label)` 分桶抽样。例如 BACE 训练 256 个分子，ESOL 为 774 个，FreeSolv 为 513 个。Tox21 后一个任务的支持集从前一个任务的抽样池继续缩小，缺标签项亦可能占位。所有配对都共享同一清单，保留其来源和校验和。原训练循环只在累积满指定微批次数时执行优化器更新。一轮实验结尾不足一组的梯度不会更新参数。例如 ESOL 的 774 条都参与前向和反向，最后 6 条排在未更新的尾批，实际有 768 条进入这一轮的 6 次 Adam 更新。逐次表记录每轮更新次数和第一轮进入更新的分子数。

小预算实验在这些已有划分内抽子集。每个二分类任务使用 4 阳性及 4 阴性训练、8+8 验证、16+16 测试。回归分别使用 8、16、32 个分子。按分子 ID 的确定性散列抽取。评估分子跨种子固定，训练样本和初始化随机种子随运行改变。使用完整六层预训练模型、仓库的 innovation 微调组和 Adam，1 轮、有效 batch 4、每任务 2 次更新。头和 projector 学习率 0.01，图专家 0.0001，共 34,789,376 个可训练参数。预训练骨干来源为 `haitengzhao/gimlet`，权重 SHA-256 为 `d7e081be25379599645d22843caee9d717bdd2c762f7b604218278c61547ab68`。

## 运行

本服务器已备好权重、分词器和数据。在同一台服务器复跑时，先激活实际用过的环境。结果根目录可自行指定。

```bash
cd /root/model-comparison/GIFT
source /root/.cache/gift-study/venv/bin/activate
export DATA_ROOT=/root/.cache/gift-study/property_data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DEVICE=-1
```

新机器可按仓库的 `environment.yml` 建立环境，再运行下面的准备命令。本服务器可跳到“小预算实验”。此次 CPU 执行使用 Python 3.9.7、PyTorch 2.0.0+cu117（CPU）、Transformers 4.28.1、PyG 1.7.2、RDKit 2023.9.6、OGB 1.3.6。CPU 线程数固定为 1。各依赖版本和数据校验和见 `results/runtime.json`。

```bash
cd /root/model-comparison/GIFT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME="${HF_HOME:-$PWD/cache/huggingface}"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python - <<'PY'
from huggingface_hub import snapshot_download
for name, rev, files in [
    ("haitengzhao/gimlet", "dda4130774cc2ed02daf8cf65383d55241a22b22",
     ["config.json","generation_config.json","pytorch_model.bin"]),
    ("t5-small", "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
     ["config.json","spiece.model","tokenizer.json","tokenizer_config.json"]),
]:
    from pathlib import Path
    snapshot = Path(snapshot_download(name, revision=rev, allow_patterns=files))
    ref = snapshot.parents[1] / "refs/main"
    ref.parent.mkdir(exist_ok=True)
    ref.write_text(rev)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DATA_ROOT="${DATA_ROOT:-$PWD/cache/paired_property_data}"
python - <<'PY'
import gzip
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

assets = json.loads(Path('alignment_study/results/runtime.json').read_text())['assets']
for dataset, name in [('bace', 'bace.csv'), ('esol', 'delaney-processed.csv'),
                      ('tox21', 'tox21.csv.gz'), ('bbbp', 'BBBP.csv'),
                      ('freesolv', 'SAMPL.csv'), ('hiv', 'HIV.csv')]:
    raw = Path(os.environ['DATA_ROOT']) / dataset / 'raw'
    target = raw / name.replace('.gz', '')
    if target.exists():
        continue
    raw.mkdir(parents=True, exist_ok=True)
    with urlopen('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/' + name) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != assets['raw/' + name]:
        raise ValueError('Raw data checksum mismatch: ' + name)
    target.write_bytes(gzip.decompress(data) if name.endswith('.gz') else data)
PY
```

### 小预算实验

在 GIFT 目录运行。每个支持集和每份测试预测都按分子 ID 保存。

```bash
python -m pytest -q tests
python alignment_study/make_pilot.py --output cache/atom_pilot_protocol --seeds 6 7 8
PROTOCOL_DIR="$PWD/cache/atom_pilot_protocol" RESULTS="$PWD/cache/atom_pilot" \
  SEEDS='6 7 8' DATASETS='bace esol tox21 bbbp freesolv hiv' FEW_SHOT=4 \
  bash alignment_study/run_pairs.sh
python alignment_study/summarize.py cache/atom_pilot cache/atom_tables --seeds 6 7 8
python alignment_study/benchmark.py --output cache/atom_tables/alignment_timing.json
```

### 仓库默认 60 轮的 GPU 实验

小预算和完整支持集的一轮实验使用 CPU。默认 60 轮对照使用 RTX 4090、每微批 16 个分子、梯度累积 8 次、有效 batch 128。按原代码的 `(epoch + 1) % 20` 规则，在第 19、39、59 轮评分，并按验证集选轮次。五个种子取 6 至 10，Tox21 每个检测项目均从独立进程启动。本次多个种子可共享一张卡。下面的命令按顺序运行相同配对。

```bash
(
  export DEVICE=0 SEPARATE_TOX21=1 FEW_SHOT=128
  export DATASETS='bace esol tox21 bbbp freesolv hiv'
  export RESULTS="$PWD/cache/atom_128x60"
  PROTOCOL_DIR="$PWD/cache/graph2token_protocol" SEEDS=6 bash alignment_study/run_pairs.sh
  for seed in 7 8 9 10; do
    python export_graph2token_data.py --few_shot 128 --runseed "$seed" \
      --data_root "$DATA_ROOT" --output_dir cache/formal_protocol
  done
  PROTOCOL_DIR="$PWD/cache/formal_protocol" SEEDS='7 8 9 10' bash alignment_study/run_pairs.sh
  python alignment_study/summarize.py "$RESULTS" cache/formal60_verified --seeds 6 7 8 9 10
)
```

对于多轮作业，汇总程序还会从每个训练日志读取实际训练轮数、验证和测试得分，按验证集重新选轮次，并检查其与保存的测试预测一致。逐次表的 `last_A`、`last_B` 和 `last_gain_A` 同时保存最后一次共同验证轮次的测试分数及配对差，供固定轮次复核。五种子间的波动包含支持集抽样和参数初始化变化。

原始 Tox21 前 12 列就是物理标签顺序。按分子 ID 逐行核对清单与原始 CSV 的 SMILES 和标签，检测说明的靶点名称有 8 项与标签列不同，任务 6、7、10、11 对应。此次两组均按上游原提示运行。在此版本的 Tox21 上，文字对应哪项实验会影响对机制的解释。[Tox21 原始数据](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz)

```bash
curl -fL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz -o /tmp/tox21.csv.gz
python alignment_study/audit_tox21.py /tmp/tox21.csv.gz --protocol-dir cache/graph2token_protocol cache/formal_protocol \
  --seeds 6 7 8 9 10
```

每个分类属性原本就独立微调。资源紧张时可在完整支持集上设 `SEPARATE_TOX21=1`，依次完成同一属性的 A 和 B，再运行下一项。每项都从相同的运行种子单独启动。这样与顺序遍历 12 项时的初始随机数状态可能不同，汇总时请使用独立的结果目录。每对实际使用的初始参数、PyTorch 随机数状态、测试分子及评分都能从输出核对。

`alignment_study/benchmark.py` 从三项任务的 seed 6 测试集中各选择两个分子，对应原子数排序的四分之一和四分之三处，使用已载入 GIMLET 权重、尚未做下游微调的 GIFT 捕获六层输入。A、B 在同一组张量上交替计时，热身 5 次，再测 30 次。报告各层中位数之和。对每个真实原子，把它收到的词权重归一为概率，计算与均匀分布的总变差距离，也计算同一分子内两两真实原子之间的平均总变差距离。另存每个边缘权重的最大误差和填充质量。训练和验证加测试的耗时直接来自每个模型作业，另列在逐次结果中。

运行完整 Tox21 支持集时，所有标签都缺失的微批次对梯度贡献为零。两组都保留该批次的前向计算、随机数消耗及梯度累积位置。


完整支持集的一轮配对实验可按以下命令复跑。ESOL 使用微批 16、累积 8，BACE 与 Tox21 使用微批 4、累积 32。三项的有效 batch 都是 128。BACE 使用微批 16 的容量测试中单进程交换内存超过 2 GiB。两组在每个数据集内使用相同微批。独立进程选取 Tox21 的每个检测项目，支持按项目恢复。

```bash
for seed in 7 8; do
  python export_graph2token_data.py --datasets bace esol --few_shot 128 --runseed "$seed" \
    --data_root "$DATA_ROOT" --output_dir cache/graph2token_protocol
done
python alignment_study/make_pilot.py --full-support --seeds 6 7 8 \
  --output cache/paired_full_micro16
python alignment_study/make_pilot.py --full-support --seeds 6 7 8 --accumulation 32 \
  --output cache/paired_full_micro4
export RESULTS="$PWD/cache/paired_full_results" FEW_SHOT=128
SEEDS='6 7 8' DATASETS=esol PROTOCOL_DIR="$PWD/cache/paired_full_micro16" bash alignment_study/run_pairs.sh
SEEDS='6 7 8' DATASETS=bace PROTOCOL_DIR="$PWD/cache/paired_full_micro4" bash alignment_study/run_pairs.sh
SEEDS=6 DATASETS=tox21 SEPARATE_TOX21=1 PROTOCOL_DIR="$PWD/cache/paired_full_micro4" bash alignment_study/run_pairs.sh
python alignment_study/summarize.py "$RESULTS" cache/full_seed6 --datasets bace esol tox21 --seeds 6
python alignment_study/summarize.py "$RESULTS" cache/full_repeats --datasets bace esol --seeds 6 7 8
python alignment_study/bootstrap_full.py cache/full_seed6/test_predictions.tsv \
  cache/paired_full_micro16/esol/task_0_seed_6_shot_128.json --output cache/full_seed6/esol_interval.json
python alignment_study/bootstrap_full.py cache/full_seed6/test_predictions.tsv \
  cache/paired_full_micro4/bace/task_0_seed_6_shot_128.json --output cache/full_seed6/bace_interval.json
python alignment_study/bootstrap_tox21.py cache/full_seed6/test_predictions.tsv \
  cache/paired_full_micro4 --output cache/full_seed6/tox21_interval.json
```

脚本以同一测试样本的 A/B 预测复核 AUC 与 RMSE。可选的区间按测试集 Murcko 骨架成对重抽 2,000 次，以两端百分位数给出 95% 区间。该区间只度量当前已训练模型的测试集抽样波动。跨训练种子的差异另见逐次表。

Tox21 在至少有一个有效检测标签的测试分子中，按骨架重抽样。每次抽样对 12 项检测和两组模型使用同一组骨架权重，保留同一分子出现在多个检测中的相关性。输出文件列出各项 AUC 差和 12 项等权均值的区间，只有全部检测在该次抽样中都有正、负样本才计算其均值。

两种训练预算的测试样本有交集。以下命令先检查每个小预算测试 ID 及其标签能在完整测试表中找到，再用同一批分子给两对模型评分。最后一列对完整支持集模型使用完整测试集。表中按任务、种子保存三组 A/B 及其配对差。Tox21 的完整支持集按项目推进时，汇总命令可用 `--tox21-tasks 0 1` 明确列出已完成的检测项目，收齐 12 项后再计算宏平均。

```bash
python alignment_study/compare_budgets.py cache/atom_tables cache/full_seed6 \
  cache/full_seed6/shared_test_budget_comparison.tsv
```

设一句说明有 M 个有效词向量、图有 N 个有效位置，每个向量有 D 维。A 构造 M×N 的两两代价，点积开销约为 M×N×D，每轮 Sinkhorn 还需遍历这张矩阵。B 用约 M×D 次加法对有效词求和，再广播到 N 个位置。两组后续的图文注意力、图专家和解码计算相同。

要检查微调后预测器的文字分配，可重放小预算种子 6 的 A。脚本逐字节核对每个优先任务的 32 条测试预测，并核对初始参数、随机数和清单指纹。它直接读取本次训练所得模型在两个测试分子上的六层运输矩阵。Tox21 取第 0 个检测项目。诊断记录原子之间的词分配总变差距离，虚拟图节点不计入原子两两距离。

```bash
python alignment_study/probe_finetuned.py cache/atom_pilot cache/atom_tables/finetuned_atom_dispersion.json
```

在空闲 GPU 上，可把文字消息和整个六层编码器的前向用时分别测出。输入采用同一对分子、同一组权重与提示。脚本在每次测量后同步 CUDA，两种方式交替先运行，每种热身 5 次、计时 30 次。整个编码器计时包括普通图文注意力，图预处理及输出解码另计。

```bash
CUDA_VISIBLE_DEVICES=0 python alignment_study/benchmark.py --device cuda --time-encoder --repeats 30 \
  --output cache/atom_tables/alignment_timing_gpu.json
python alignment_study/bootstrap_repeated.py cache/formal60_verified cache/graph2token_protocol \
  --output cache/formal60_verified/paired_intervals.json
python alignment_study/plot_seed_differences.py cache/formal60_verified/paired_intervals.json \
  cache/formal60_verified/seed_differences.png
```

图使用 Noto Sans CJK SC，可用 `--font` 指向本机的中文字体文件。多种子的区间同时重抽训练种子和测试集 Murcko 骨架。一次抽出的骨架权重对所有训练种子、检测项目和两组模型都相同，保留成对比较及跨检测的相关性。Tox21 在每次重抽样后重新计算 12 个 AUC 并等权平均。文件还给出固定训练种子时仅重抽测试骨架的区间。

### BBBP 的浅层、深层混合

使用原 60 轮 BBBP 清单与相同初始化。前四层共享一个原子特异消息比例，后两层共享另一个比例，分界与 GIFT 放宽掩码的位置一致。对照组的两个比例均固定为 0.5。学习组选用 sigmoid，从同样的 0.5 起步，多训练两个标量，Adam 学习率为 0.01。两组都计算两种消息，加权平均后每个有效位置的总权重仍为 1/N。先执行上面的默认 60 轮 GPU 实验生成 A、B 和清单，再运行以下命令。

```bash
(
  export DEVICE=0 LAYER_MIX=1 FEW_SHOT=128 DATASETS=bbbp
  export RESULTS="$PWD/cache/layer_mix"
  PROTOCOL_DIR="$PWD/cache/graph2token_protocol" SEEDS=6 bash alignment_study/run_pairs.sh
  PROTOCOL_DIR="$PWD/cache/formal_protocol" SEEDS='7 8 9 10' bash alignment_study/run_pairs.sh
  python alignment_study/summarize_mix.py "$RESULTS" cache/atom_128x60 cache/layer_mix_verified --seeds 6 7 8 9 10
)
```
