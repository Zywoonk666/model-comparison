# GIFT 六层 encoder adapter 实验与 GIMLET 对比

**在三种 GIFT 配置的三种子复测中，FreeSolv 的六层版平均残差标准差最低（2.4316），三个种子中有两个优于两组对照。BACE 的六层版平均 AUC 介于两组对照之间，BBBP 则低于两组对照。** HIV、Tox21、ESOL 仅测种子 6。

每个图文 encoder block 的输出都经过一个独立的残差 adapter，然后再拆分为图节点和文本 token。六层共 402,816 个 adapter 参数，瓶颈宽度 64。实验沿用上一版的训练设置，冻结 decoder，更新独立预测头、图投影和图专家。两个 GIFT adapter 版本的差别包括放置位置和 adapter 数量。

## 六数据集测试结果（种子 6）

各列均取验证集选轮对应的测试分数，粗体标出每行最优值。最后两列为 GIFT 六层版相对两种 GIFT 对照的差值。

| 数据集 | 指标 | GIMLET 原版 | GIMLET + adapter | GIFT 无 adapter | GIFT 旧 decoder adapter | GIFT 六层 encoder adapter | 六层减无 adapter | 六层减旧版 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BACE | AUC ↑ | 0.7515 | **0.8287** | 0.7666 | 0.7689 | 0.7872 | +0.0205 | +0.0183 |
| BBBP | AUC ↑ | 0.6421 | **0.6977** | 0.6677 | 0.6601 | 0.6630 | -0.0047 | +0.0029 |
| HIV | AUC ↑ | **0.7196** | 0.6988 | 0.6896 | 0.6894 | 0.6838 | -0.0058 | -0.0056 |
| Tox21 | 宏平均 AUC ↑ | 0.6481 | **0.6512** | 0.6455 | 0.6322 | 0.6182 | -0.0272 | -0.0139 |
| ESOL | 残差标准差 ↓ | 1.1499 | **1.0328** | 1.1197 | 1.0462 | 1.0948 | -0.0249 | +0.0486 |
| FreeSolv | 残差标准差 ↓ | 3.7027 | 2.4556 | 2.5224 | 2.5953 | **2.2438** | -0.2786 | -0.3515 |

GIMLET + adapter 的 HIV、Tox21、ESOL 已用种子 6 独立复跑，合计 14 个属性、每项 60 轮。14 项的验证集选轮、验证分数和测试分数均与原始 CSV 完全一致。BACE、BBBP、FreeSolv 的 GIMLET 分数直接读取已有种子 6 的 CSV。复跑训练中，Tox21 属性 2 有 1 轮损失为 NaN，其三次评估的验证和测试分数均为有限值。

## BACE、BBBP、FreeSolv 三种子对比

种子顺序为 6、7、8，均值后的 ± 为三个种子的样本标准差。CSV 保留所有模型的逐种子分数。

| 数据集 | GIMLET 原版均值 | GIMLET + adapter 种子 6 / 7 / 8 | GIMLET + adapter 均值 ± 标准差 | GIFT 无 adapter 均值 | GIFT 旧 decoder 均值 | GIFT 六层种子 6 / 7 / 8 | GIFT 六层均值 ± 标准差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BACE | 0.7360 | 0.8287 / 0.6837 / 0.7877 | 0.7667 ± 0.0748 | 0.7569 | 0.7702 | 0.7872 / 0.7314 / 0.7720 | 0.7635 ± 0.0289 |
| BBBP | 0.6450 | 0.6977 / 0.7183 / 0.6893 | 0.7018 ± 0.0149 | 0.6718 | 0.6672 | 0.6630 / 0.6647 / 0.6641 | 0.6639 ± 0.0009 |
| FreeSolv | 3.6066 | 2.4556 / 2.2947 / 2.4364 | 2.3956 ± 0.0879 | 2.4824 | 2.5493 | 2.2438 / 2.4701 / 2.5809 | 2.4316 ± 0.1718 |

比较 CSV 含种子 6 的六个数据集，以及上述三个数据集的种子 7、8，共 12 行。种子 6 上，GIMLET + adapter 在 BACE、BBBP、Tox21 和 ESOL 上取得五种配置中的最佳分数。HIV 上 GIMLET 原版最高，FreeSolv 上 GIFT 六层版最低。[五种配置的比较 CSV](../../GIMLET-adapter/research-results/GIFT-GIMLET-comparison.csv) · [GIMLET 之前的原始结果](../../GIMLET-adapter/research-results/gimlet-placement-study/raw/enc6/) · [本次复跑原始结果](../../GIMLET-adapter/research-results/gimlet-seed6-retest/raw/enc6/)

## 实验条件

五种配置均使用同一预训练模型。同一数据集和种子的 scaffold 划分、训练分子、标签和提示词已逐项核对。沿用仓库的 128-shot 分箱采样，Adam，有效 batch 128，学习率 0.01，60 轮。对每项任务在第 19、39、59 轮按验证集最佳值选轮，再取对应测试分数。Tox21 对 12 个属性等权平均。无 adapter 的 GIFT 基线使用 T5 共享预测头，两个 GIFT adapter 版本使用相同方式初始化的独立头。GIMLET + adapter 则训练六个独立的 encoder adapter 和共享预测头。种子 6 的两组对照及 BACE 的补充种子对照使用已核验的历史结果。为补齐三种子比较，在独立目录按旧版源码重新训练了 BBBP 和 FreeSolv 各两个 decoder adapter 对照，源码哈希与上次实验一致。

逐项核验了新版 GIFT 的 23 次训练和补跑的 4 次旧版对照，共 1,620 个 epoch。在按验证集选出的轮次上，各回归任务都对全部测试分子给出了数值预测。新版 GIFT 训练日志中出现非有限损失的属性为 Tox21 种子 6 属性 1（1 轮）、Tox21 种子 6 属性 3（1 轮）。所有验证及测试选轮指标均为有限值。

可在 GIFT 环境中用 `bash GIFT/run_experiments.sh --variant gift_adapter` 运行种子 6 的六数据集协议。已有结果时用 `--output_dir` 指定新的输出目录。新版训练 CSV 和日志按种子保存。[新版原始结果](../cache/baselines/gift_adapter_encoder/) · [旧版补跑对照](decoder-adapter-controls/)
