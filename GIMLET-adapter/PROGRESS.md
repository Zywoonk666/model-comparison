# GIFT BiB 修订进度（UTC）

## 0 · 2026-12-12 05:31–05:33
仓库 HEAD cffa909，工作区原有大量归档移动和未提交改动。五种子训练实际使用 GIMLET-adapter 的六个 encoder adapter、绑定头；GIMLET-original 的单种子共享头、GIFT 的 encoder/decoder 放置、OT 等旧结果单列。独立解压 five-seed-study-archive.zip 至 ~/.cache/gift-bib-revision/history，内含原始日志、原始运行索引、源代码快照、逐种子结果和旧英文 DOCX/PDF。对全机和挂载目录按名称搜索，未定位指定 Standard ZIP/PDF 或 data/check_scores.py，故原稿 S1/S2 页表仍待原件核对。未在该归档发现逐分子输出及三轮候选权重。历史均值单独取整，差值从全精度值计算。

| 环节 | 已定位文件、函数或输入 |
|---|---|
| 数据、划分与采样 | ~/.cache/gift-study/property_data/{freesolv,esol,bbbp,bace,hiv,tox21}/{raw,processed}；dataloaders/molecule_datasets.py MoleculeDatasetSplitLabel、splitters.scaffold_split；downstream_test.py 的单属性循环 |
| 指令、模型 | prompts/selected_prompt_downstream_task.json、graph_text_transform.gimlet_add_prompt_conditional_generation_transform_single；model.get_model、GIMLETEncoderStack.forward、GraphExpertEncoderLayer.from_t5 |
| 训练、选轮、评测 | downstream_test.train、downstream_task_by_transform；GIFT/comparison_protocol.py select_validation_result；basic_pipeline.eval_result |
| 表格、归档 | research-results/five-seed-study-archive.zip 下 raw-result-index.csv、tools/aggregate.py、log-figures/plot_logs.py；本次 bib_revision/analysis/history.py |
| 硬件 | 8 vCPU，RTX 4090 24564 MiB，一张，起始空闲磁盘 136 GiB；Python 3.9.7，Torch 2.0.0+cu117，Transformers 4.28.1 |
| 资源复用 | 权重 ~/.cache/gift-study/gimlet/pytorch_model.bin，SHA256 d7e081be25379599645d22843caee9d717bdd2c762f7b604218278c61547ab68；tokenizer ~/.cache/gift-study/t5-small。复用预训练权重与原始分子图；因支持集和训练规则改变，正式组合须重训。固定权重指令干预可重推理。|

实际执行：从 GIMLET-adapter 运行 python3 bib_revision/analysis/history.py、TRANSFORMERS_OFFLINE=1 OUTDATED_IGNORE=1 DATA_ROOT=/root/.cache/gift-study/property_data /root/.cache/gift-study/venv/bin/python -m bib_revision.preflight。结果在 bib_revision/results/historical/。两分子 loss 2.89321，绑定头有非零梯度；255 次训练、765 对候选轮次，30 行逐种子汇总复算一致；分类均值 B 0.7036928775、C 0.6997449937、E 0.7035535009。FreeSolv E−C 残差 SD −0.19719157，Tox21 非有限 378/10800。旧指标不能换算成绝对预测误差。下一步：先 FreeSolv，再 ESOL 验证固定长度推理。

## 1 · 05:34–05:35
新增 bib_revision/metrics.py 和 check_regression.py。修订协议的 greedy 解码最多生成 16 个 token，仅传图、指令与编码器 mask。训练目标保留原两位小数格式，评分读取原 CSV 连续真值。严格解析有限数值；失败落盘原串并用该支持集均值回填，所有分子进入 RMSE、MAE、R²、偏差和残差 SD，同时报告失败率。验证 RMSE 最低且最早的候选轮次胜出。历史代码和结果另存。实际运行 python -m bib_revision.check_regression（同上环境）；FreeSolv、ESOL 两组的原标签、替换标签、删除所有目标输入均生成逐串相同结果；+5 偏差与无效输出测试通过。见 bib_revision/results/pilot/regression-check.log。下一步：按命名列核验 Tox21。

## 0 补件核验、2 · 05:35–05:36
收到指定原稿 ZIP 和 PDF。在 ~/.cache/gift-bib-revision/history/standard 解压，并从该根目录运行 python3 data/check_scores.py，退出 0。原稿 S1 的 90 个显示值，S2 的 180 个 assay 分数所生成的 36 个汇总、18 个消融汇总、30 项留一敏感性均通过包内核查。独立全精度归档复算如上。输出在 bib_revision/results/historical/standard-check.log。原 ZIP 哈希 dc7007f30b22378ab9a5cd6367d648ad603c36419e48644f624de54f91834a61。

python -m bib_revision.tasks 与 python -m bib_revision.check_training 通过。manifests/tox21_mapping.csv 保存 12 项原文、改写、修正及错配指令。7,831 行 × 12 列与 CSV 逐项数值相等（含缺失）；此缓存没有 −1，0 阴性，NaN 缺失，旧 get() 用 −100 忽略。修订训练在采样前排除无标签分子，按有效 token 归一梯度，每个 epoch 的尾批单独结算。两轮不等长微批的解析梯度与实际 SGD 参数更新相符。真实模型稳定性将在试跑复核。

## 3 · 05:36–05:39
python -m bib_revision.prepare 建立 3 个随机骨架划分，5 个配对种子、17 个任务与五档嵌套预算共 1,275 组支持集。首次导出发现 NumPy 整型冲突标签不能 JSON 编码，修正序列化后完整重跑。划分、原始行号、数据 SHA、冲突标签、各类数量、验证额外开销及跨数据集分子与骨架重叠均在 bib_revision/manifests/；各划分内三个集合骨架交集为零。原 loader 排除 11 行无效 BBBP 结构。原始真值校对已通过。主比较、超参、失败处理、层级扫描、统计方案在 protocol.md 冻结。预训练集可追溯至公开 GIMLET 数据集，但其与这一权重逐项对应的训练清单仍待核实。
 
## 4 · 05:38–05:39
修改原生 model/GIMLET/GIMLETEncoderStack.py、GraphExpertEncoderLayer.py。python -m bib_revision.check_paths 用真实模型检查 A–G：六层均实测到注意力概率 dropout 0.1。B/C 名义可训 16,838,016，D/E/F 为 34,139,520。相同权重的 t=6/7、第 5 层单独开放/第 5、6 层开放，在各变体的最终文本表示和 logits 最大绝对差均为 0。E 末层图 Q、图 FFN 梯度为零，图 K/V 有非零梯度。所有可训张量的名称、大小、实际非零数和掩码矩阵方向在 results/pilot/paths.json。H 为 2048 位 ECFP4 + 256 棵 RF。下一步：实跑 B/E 三任务单批与 A–H 短跑，再做 16 个完整试跑。

2026-12-12 05:45:50 UTC · 第 5 步验收通过，12 个短跑和 16 个 60 轮试跑已从落盘验证预测复算。耗时、峰值显存和 checkpoint 字节数见 bib_revision/results/pilot/cost.csv。开始 6.1，GPU worker 数 2；CPU 空闲线程并行 H。命令 bash bib_revision/run_batches.sh。

第 0 步补充：analysis/standard_tables.py 逐单元格对照原稿 TeX、原始 CSV 和归档全精度索引，核对 S1 的 90 个显示值、S2 的 36 组均值与 SD 及其 180 项选模结果，详见 results/historical/standard-archive-crosscheck.log。官方公开 ChEMBL 预训练分片已定位，分片哈希核验与骨架重叠分析另行进行。

05:52 UTC · H 的全部 255 个正式运行均已完成；python -m bib_revision.analysis.check_saved bib_revision/results/formal/*_H_* 独立核对每个验证、测试文件的分子 ID、真值及指标。6.1 继续在单张 GPU 上运行。两名 worker 只是本地训练进程。存活状态可用 systemctl status gift-bib-revision 和 python3 bib_revision/analysis/status.py 查询。66 组共享/专家投影复制、逐分支实际 FFN 和残差 dropout 已实测，见 results/pilot/dropout-and-initialization.json。

05:55 UTC · 在查看任何正式比较表之前，为研究问题 4 预先确定低/高预算语义诊断：利用 6.4 已计划权重，12 个 Tox21 任务、B/E、每类 8/128、三个划分的种子 5，共额外保留 144 个 checkpoint，6.5 固定权重重推理。使用同一 seed 与主预算配对；只作探索性分析。无额外拟合，见 manifests/semantic_budget_extension.md。

2026-12-12 06:13:35 UTC · 第 5 步验收通过，12 个短跑和 16 个 60 轮试跑已从落盘验证预测复算。耗时、峰值显存和 checkpoint 字节数见 bib_revision/results/pilot/cost.csv。开始 6.1，GPU worker 数 2；CPU 空闲线程并行 H。命令 bash bib_revision/run_batches.sh。

06:09–06:13 UTC · 工作稿在原 OUP 文档类下通过 XeLaTeX 和 BibTeX 编译，7 页，已检查架构图、原表 S1/S2、外部参考表和交叉引用。工作 PDF 在 bib_revision/paper/main.pdf。尚未写入任何未锁定的正式模型比较。HIV 预处理占用 CPU 时 GPU 等待，因而优化了已有 Floyd–Warshall 路径的五跳前缀展开，不改图、训练或推理数学。对所有六套原始图的 54,280 个分子、40,098,362 个原子对比较了完整边特征张量，所有元素相同，前缀构造合计从 169.29 秒降至 4.50 秒。真实选中权重再次推理，FreeSolv 的 64 条字符串与数值、NR-AR 的 724 条分类分数逐条完全相同。证据见 results/pilot/path-prefix-equivalence.json 和 fastpath-validation.log。两项正在训练的运行写出结果后重载本机服务，先前的 381 个正式运行全部保留。原、新源码哈希分别在 manifests/training-source.json 和 training-source-fastpaths.json，新运行写入 implementation.json。此变更仅涉及 CPU 路径前缀预处理；重载前的实测外推为主矩阵约 36.4 小时，尚不计固定权重重推理、统计与复现。

06:19–06:22 UTC · 公开上游 25 个分片已按 SHA-256 核对，记录 23,874,346 条、原始 SMILES 421,768 个。analysis/upstream.py 已生成每个下游分子的结构与骨架重叠标志。精确分子重叠为 FreeSolv 223/642，ESOL 514/1117，BBBP 598/1975，BACE 2/1513，HIV 19747/41127，Tox21 4219/7831。去除重合分子后 51 项任务×划分均仍可计算主指标；去除重合骨架后仅 45 项可算，含 FreeSolv 一组无剩余测试分子及五项 assay×划分无阳性。另查 1,036 个公开 ChEMBL assay ID 和 9,111,976 条缺 task ID 记录，后者的首条提示全部可按作者原始/扩增提示集定位性质。NCATS 的 12 个 PubChem AID 与 ChEMBL 跨来源数值 ID 会碰撞，限定为 PubChem 来源后未获得直接实验-ID 匹配；是否同一实验仍缺原始记录。证据在 manifests/upstream*.json、upstream_heldout_counts.csv 及 upstream_descriptor_prompts.csv。HIV 在支持种子 7 的新实现 B/C 完整拟合、验证、测试实测约各 43 秒。

06:26 UTC · 预处理优化后的 FreeSolv B 从干净目录、原始权重运行 60 个 epoch。全部 60 条逐轮记录和第 19、39、59 轮的三个压缩验证预测文件与优化前逐字节相同，校验和保存在 results/pilot/fastpath-fit-equivalence.json。更新后的单卡两进程外推为正式拟合矩阵约 24.8 小时（固定权重重推理、统计和复现另计），见 results/logs/resource-estimate-fastpaths.txt。该估算基于耗时，未读取正式模型间的效应。

06:30 UTC · 统计验收工具已用两种材料核验。随机森林 225 份实际分类测试预测复算了 15 项 Tox21 宏平均及 15 项四数据集均值；另用验证排序与测试排序相反的人工例子检验全部 102 个选层程序，均按验证结果选择。正式各批在完成后先用落盘预测生成相应表图再转下一批。Lipophilicity 的 4,200 个分子、连续真值及独立支持集已作为条件性外部回归的输入核对；是否拟合取决于锁定的回归对照。阈值、额外成本和分组误差报告口径在 bib_revision/manifests/conditional_extensions.md。

06:50 UTC · 6.1 的划分 101 全部 340 次已完成。独立读取 1,020 个候选验证输出、340 个选中权重测试输出，将分子 ID 与真值回接到清单，并复算 725,040 条验证和 241,760 条测试预测。20,400 条逐轮 loss 均有限，更新实际使用样本数与预算一致。证据在 results/stages/6.1-s101-integrity.json。转入划分 202 的配对训练。另将用户提供的 Standard PDF 第 8 页与 ZIP 中 CSV 逐格对照，90 个 S1 数值和 36 对 S2 均值/SD 全部吻合，见 results/historical/standard-archive-crosscheck.log。

07:49 UTC · 6.1 的划分 202 已完成 340 次拟合，均保存 3 份候选验证结果与选中权重的逐分子测试预测。前两个划分共 680/1,020 次，第三个划分 303 已启动。见 bib_revision/results/stages/6.1-s202-status.json。

08:05 UTC · 核对三组测试分区的分子与骨架交集，已写入 manifests/between_split_test_overlap.csv、test_coverage.csv。FreeSolv 的 320 个空骨架分子组成一个大组，在三个划分均超过留出配额；三个测试集的并集共 133 个分子。稿件已把适用范围限定到可留出的骨架组。

2026-12-12 08:47:37 UTC · 6.1 主消融完成。1,020 项拟合已从逐分子预测重建，配对表与交互效应在 bib_revision/results/stages/6.1。开始 6.2 神经基线。

08:50 UTC · 三组划分的 E−B 分类平均改变量为 +0.00065 [−0.00741, +0.00806]，同尺度交互 +0.00197 [−0.00377, +0.00737]。FreeSolv 与 ESOL 的平均 RMSE 分别下降 0.0659 和 0.5439，两项区间均含零。ESOL 的 B 在第 303 划分、种子 9 预测分子 744 为 47.56（真值 −8.176，解析成功）；留去种子 9 后平均差仅 0.0108。已在中英文工作稿写入主比较。跨划分同号偏差触发标量头比较，外部回归触发条件未满足。当前 6.2 的 255 个 RF 基线已经核验，765 个神经基线正在运行。本机后台服务环境没有 rg，原先仅影响恢复日志的一次重复写入；已改用 grep 并在同一路径环境验证工作稿编译。

2026-12-12 08:59:36 UTC · 恢复正式运行，已完成的运行标识直接复用。GPU worker 数 3。

08:59 UTC · 6.2 在同一张 RTX 4090 比较两与三进程，第三进程执行本批已排定的 18 个正式配置。按相同的六任务×三变体配对、不同支持种子，吞吐估计提高到 1.42 倍。两段采样平均 GPU 利用率为 63.0%、87.3%，三进程峰值占用 7451 MiB，期间主机仍有约 5 GiB 可用内存。已在单次拟合完成边界恢复三进程，保留 6.1 的 1,020 项和 6.2 已有的 342 项。详见 bib_revision/results/logs/three-worker-benchmark.json。

2026-12-12 10:18:55 UTC · 6.2 A/F/G/H 基线完成。八组匹配的分类、回归、效率与 E−F 配对表在 bib_revision/results/stages/6.2。开始 6.3 开放层扫描。

10:19 UTC · 6.2 按相同划分和支持集配对，四数据集均值 E−F 为 +0.0002 [−0.0061, +0.0068]，FreeSolv 的原始 RMSE 差为 +0.0726 [−0.0753, +0.2250] kcal/mol。八组分类、回归与析因表由已验收 CSV 写入原 OUP 稿件。

10:21 UTC · 英文工作稿现为 8 页，已从成品 PDF 对照 72 组均值/SD 与 21 组配对差值/区间，全数匹配阶段数据，见 results/stages/6.2/rendered-primary-tables.json。6.3 分划分推进，每个进程在当前拟合结束后使用开发划分参数恢复，已完成的 24 项直接复用。进入另两个划分前，从划分 101 的逐分子验证预测核对 34 个任务/专家条件的候选层级；该节点只用验证分数。

2026-12-12 10:21:39 UTC · 恢复正式运行，已完成的运行标识直接复用。GPU worker 数 3。

2026-12-12 11:43:31 UTC · 6.3 开发划分已核对 1,020 份选中轮次的逐分子验证输出，34 个任务与专家条件覆盖全部七种层级设置。开始其余预定划分。

13:10 UTC · 6.3 划分 202 的 680 项新增层级拟合均已落盘，含 2,040 份候选验证文件与 680 份选中轮次的测试预测。进程继续划分 303。

2026-12-12 14:32:54 UTC · 6.3 层级训练完成。两种专家条件的热力图、102 个验证选层结果及相应测试差值在 bib_revision/results/stages/6.3。开始 6.4 标签预算曲线。

14:33 UTC · 第 5 层在 102 个独立选层程序中入选 12 次，始终关闭入选 25 次。三个划分都唯一选同一层的条件只有无 GEM 的 NR-AhR（第 5 层），自适应门控扩展未触发。验证选层比固定第 5 层的分类平均测试差为 +0.0028 [−0.0028, +0.0083] 与 −0.0015 [−0.0066, +0.0064]（共享投影、图专家）。层级热图与结论已写入英文工作稿。

15:45 UTC · 6.4 的第一档预算已完成 1,275 个 A–E 拟合，分类每类 16 个标签，回归共 16 个标签；3,825 份候选验证预测和 1,275 份选中轮次的测试预测均已落盘。逐模型、划分、种子完整性计数在 results/stages/6.4-first-budget-status.json。

19:56 UTC · 第 3 步首轮的三档预算组合现已齐全。分类每类 16、64、128；回归总计 16、64、128。在五种变体、17 任务、三个划分及五个配对种子中，共 3,825 个配置，其中 2,550 个新增拟合、1,275 个复用。实际候选验证文件与测试文件数见 results/stages/6.4-priority-budgets.json。继续其余两档。

2026-12-12 22:40:54 UTC · 6.4 预算曲线训练完成。六数据集、五档预算和五个变体的曲线与 95% 区间在 bib_revision/results/stages/6.4。开始 6.5 固定权重指令干预，再独立重训。

22:42 UTC · 五档预算的分类均值 E−B 各自区间均跨零。已将六数据集、五变体和五预算的 150 个单元绘为预算曲线并核查。ESOL 的 32 标签曲线峰值追溯到分子 86，真值 −6.876，B/E 在同一拟合配对输出 509.58 与 511.57，原始输出全部保留。英文稿已纳入该图，开始 6.5 的 504 权重×五种指令推理。

22:54 UTC · 6.5 已从 504 个固定权重的 2,520 份预测独立重建 ROC-AUC 和 AP。主预算中性指令相对正确指令的 12 项宏 ROC-AUC 差为 B −0.0157、E −0.0138，两种架构的配对变化差 +0.0019 [−0.0018, +0.0063]。同义改写、八项历史错配、十二项循环置换及分预算效应在 results/stages/6.5-fixed，独立重训进行中。

2026-12-13 00:37:59 UTC · 6.5 指令实验完成。正式训练全部完成，进入统计复核。

00:43 UTC · 全部 10,080 项正式运行从候选验证和逐分子测试输出重建。独立重训的 E 中性−正确为 −0.006864（95% 区间 −0.013746 至 +0.000019），固定权重下降更大。固定宽度提示替换下，B 全六层、E 前四层图节点逐元素完全相同；E 在第 5、6 层出现平均余弦距离 0.00120 和 0.00432。封闭第 5 层后 Yes−No 边际的平均绝对变化为 0.350。标量回归头 60 次条件性拟合正在运行。

2026-12-13 00:57:28 UTC · 第 7 步：已从所有正式预测重建指标、配对区间和逐划分统计。见 bib_revision/analysis/tables。

2026-12-13 00:57:40 UTC · 第 8 步：英文修订稿编译已通过，见 bib_revision/paper/main.pdf。

2026-12-13 01:00:34 UTC · 第 9 步：已核对干净复跑、单分子和宏平均复算以及运行清单，见 bib_revision/REPORT_zh.md。

2026-12-13 01:01 UTC · 最终英文稿共 12 页（含补充材料）。已逐页检查排版，PDF 的 72 组均值/SD 和 21 组配对效应/区间与复算表一致。将 67 个文件的交付 ZIP 解压到临时空目录，经 XeLaTeX、BibTeX 和第二轮 XeLaTeX 生成与交付 PDF 完全相同的排版文本，见 results/reproduction/latex-source-roundtrip.json。统计执行记录与两份正式技能合约均通过校验。正式队列已结束，待运行配置为零。

## 2026-12-13 08:53–08:57 UTC　实验目录精简

已完成 10,080 次主实验、3,570 次补充拟合。清理期间未启动任何训练。常用文件在 [GIFT-BiB-final](GIFT-BiB-final/README_zh.md)，包括 35 页英文稿、9 页中文报告、四张 Excel 主表、12 页与 31 页历史稿、拟合索引和主要比较结果。

已实际解压研究归档，执行 python3 -B review/package.py，通过 109,909 个文件摘要、两条相对链接和 13,650 组运行路径核验。按 diff -qr 对照原训练输出、补充输出及早期分析表。保留原补充方案和空的启动日志。清除旧整包、分卷、重复展开目录、渲染预览、编译缓存及临时副本。GIFT-BiB-final/archive/GIFT-BiB-research.tar.gz 保留唯一一份完整研究数据与代码。恢复步骤见上述说明。旧训练工具只扫描已展开的结果，不要因空目录重新训练。

重新制作 GIFT-BiB-final.zip，仅含 21 份常用文件，不重复装入 553 MB 的研究归档。所有成员解压后逐一比对，四份 PDF 页数、拟合索引和两包 SHA-256 均已核对。完整实验过程记录在研究归档内的 GIFT-BiB/PROGRESS.md。
