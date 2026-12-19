# GIFT 实验结果与论文

先看 [英文论文，35 页](GIFT-BiB.pdf)、[中文报告，9 页](REPORT_zh.pdf) 和 [四张主表](Tables.xlsx)。[历史稿](history/) 保留 12 页原稿和 31 页阶段稿。论文供内部评阅，署名、声明及研究者独立写作仍待作者完成。

## 结果查询

| 文件，均位于 results/ | 内容 |
|---|---|
| main.csv、contrasts.csv | 128 标签下各方法的成绩与配对差值 |
| budget_contrasts.csv、selected_vs_fixed.csv | 五档标签量与验证集选层 |
| instruction_contrasts.csv、prompt_extension_effects.csv | 问句替换与重训 |
| matched_contrasts.csv、readout_contrasts.csv | 共享投影与回归读出对照 |
| ranking_effects.csv、coverage_contrasts.csv、svm_contrasts.csv | 筛选指标、大骨架组留出和指纹核方法 |
| efficiency.csv、run_inventory.csv、inventory.json | 耗时、各阶段计数及复跑口径 |
| fit_index.csv | 13,650 个不同拟合的支持集、种子、选轮和原始预测位置 |

主实验 10,080 次，补充实验 3,570 次。固定权重评测和独立复跑另计。索引中的 directory 相对于解开的研究归档根目录 GIFT-BiB/。这些实验均已结束。

## 逐分子数据

轻量 ZIP 仅收录上述论文和结果。服务器上的 GIMLET-adapter/GIFT-BiB-final/archive/ 另存一份完整研究归档及 SHA-256，含原始数据、分子预测、实验清单、复算程序、论文源码及历史进度。模型权重仍在原训练环境。

要复核原始记录，在服务器的 GIMLET-adapter/GIFT-BiB-final 目录内执行以下命令。解压后按 README_reproduce.md 的离线复算说明操作。归档内的旧绝对路径仅记录原运行位置。

```bash
(cd archive && sha256sum -c GIFT-BiB-research.tar.gz.sha256)
dest="$(mktemp -d "$PWD/replay.XXXXXX")"
tar -xzf archive/GIFT-BiB-research.tar.gz -C "$dest"
cd "$dest/GIFT-BiB"
python3 -B review/package.py
```

清理后训练目录不再展开逐次输出。不要根据空目录判断实验未完成或重新启动训练。请按 results/run_inventory.csv 查询完成情况。
