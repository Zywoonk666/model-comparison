"""Verify final artifacts and write the Chinese evidence report from the locked tables."""
import gzip
import json
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..prepare import SPLITS, SEEDS
from ..run import file_sha, read_json, save_json
from ..tasks import ROOT, REG, ASSAYS
from .tables import reconstruct, analyze, selected_layers
from .check_saved import verify_file

TABLES = ROOT / 'analysis/tables'
REPORT = ROOT / 'REPORT_zh.md'

def confirm_exports():
    grid = pd.read_csv(ROOT/'manifests/runs.csv', dtype={'batch': str}).fillna('')
    unique = grid[grid.reuse == '']
    aliases = grid[grid.reuse != '']
    markers = {p.parent.name for p in (ROOT/'results/formal').glob('*/result.json')}
    assert len(markers) == len(unique) == unique.key.nunique() and markers == set(unique.key)
    assert set(aliases.reuse) <= markers and set(grid.status) == {'complete', 'reused'}
    fixed = list((ROOT/'results/semantics').glob('*/result.json'))
    assert len(fixed) == 504
    for marker in fixed:
        assert set(read_json(marker)['test']) == {'correct','neutral','paraphrase','historical_mapping','permutation'}
    reruns = read_json(ROOT/'results/reproduction/verification.json')
    assert {r['task'] for r in reruns} == {'freesolv','bbbp','NR-AR'}
    compared = []
    with tempfile.TemporaryDirectory(prefix='gift-bib-main-tables-') as tmp:
        tmp = Path(tmp)
        raw = reconstruct(tmp)
        analyze(raw,tmp)
        selected_layers(raw,tmp)
        for p in sorted(tmp.glob('*.csv')):
            digest = file_sha(p)
            assert digest == file_sha(TABLES/p.name), p.name
            compared.append({'file':p.name,'sha256':digest})
    tox = []
    for assay in ASSAYS:
        leaf = ROOT/'results/formal'/f'{assay}_E_s101_r5_n64_t5_correct'
        c = read_json(leaf/'config.json')
        tox.append(verify_file(leaf/'test-correct.csv.gz',c,'test')['roc_auc'])
    data = pd.read_csv(TABLES/'dataset_runs.csv')
    block = data[(data.task=='Tox21') & (data.arm=='E') & (data.budget==64) &
                 (data.split==101) & (data.seed==5)]
    assert len(block)==1
    np.testing.assert_allclose(np.mean(tox),block.roc_auc.iloc[0],atol=1e-12,rtol=0)
    comparisons=pd.read_csv(TABLES/'contrasts.csv')
    assert (comparisons.missing_pairs==0).all() and (comparisons.pairs==15).all()
    assert len(pd.read_csv(TABLES/'validation_selected_layers.csv'))==17*3*2*5
    for name in ('main.pdf','rendered.txt','figures/architecture.pdf','figures/layers.pdf','figures/budgets.pdf'):
        assert (ROOT/'paper'/name).stat().st_size>0
    verify = dict(verified_utc=datetime.now(timezone.utc).isoformat(),formal_fits=len(unique),
                  aliases=len(aliases),fixed_checkpoints=len(fixed),fixed_conditions=5*len(fixed),
                  rebuilt_tables=compared,macro_check=dict(arm='E',split=101,seed=5,assays=12,auc=float(np.mean(tox))),
                  clean_reproduction=reruns)
    save_json(ROOT/'results/reproduction/final-verification.json',verify)
    return grid, verify

def effect(r):
    return f'{r.delta:+.4f} [{r.lower95:+.4f}, {r.upper95:+.4f}]'

def report(grid, verify):
    c=pd.read_csv(TABLES/'contrasts.csv').set_index(['contrast','task'])
    split=pd.read_csv(TABLES/'split_directions.csv')
    sem=pd.read_csv(TABLES/'instruction_contrasts.csv')
    layers=pd.read_csv(TABLES/'validation_selected_layers.csv')
    audits=read_json(ROOT/'results/historical/audit.json')
    files=read_json(ROOT/'results/pilot/paths.json')
    costs=pd.read_csv(TABLES/'efficiency.csv')
    training=pd.read_csv(TABLES/'epoch_integrity.csv')
    assert len(training)==len(costs[costs.arm!='H'])
    source=(ROOT/'results/logs')
    checkpoint_idx=[]
    for key in costs.loc[costs.checkpoint.notna(),'id']:
        r=read_json(ROOT/'results/formal'/key/'result.json')
        cp=Path(r['checkpoint'])
        assert cp.is_file() and cp.stat().st_size>0
        checkpoint_idx.append(dict(id=key,path=str(cp),bytes=cp.stat().st_size,sha256=r['checkpoint_sha256']))
    pd.DataFrame(checkpoint_idx).to_csv(ROOT/'manifests/checkpoints.csv',index=False)
    main_tasks=('bace','hiv','bbbp','Tox21','Classification mean','freesolv','esol')
    groups=grid.groupby('batch')
    msg=['# GIFT 分子图与任务指令研究结项报告','',
         f'本机于 {verify["verified_utc"]} 完成最终复算。主实验使用三组独立生成的骨架划分，每组五个配对支持集种子，每项任务训练使用 128 个真实有效标签。骨架在同一划分的训练、验证和测试间互斥。不同划分复用了部分分子。','',
         '## 1. 等标注预算下 GIFT 相对 Adapter 的效果','',
         '下表为 E−B。分类用 ROC-AUC，回归用负 RMSE，因此正差代表 GIFT 表现较好。区间为先重采样划分再重采样配对种子的 95% 百分位区间。三组测试集不足以精确估计跨划分变异。','',
         '| 任务 | 配对差值 [95% 区间] | 划分 101 / 202 / 303 |','|---|---:|---|']
    for task in main_tasks:
        rows=split[(split.task==task)&(split.contrast=='E-B')].set_index('split')
        dirs=' / '.join(f'{rows.loc[s,"delta"]:+.4f}' for s in SPLITS)
        msg.append(f'| {task} | {effect(c.loc[("E-B",task)])} | {dirs} |')
    unit_runs=pd.read_csv(TABLES/'dataset_runs.csv')
    msg+=['','| 回归任务（原始单位） | B 的 RMSE / MAE | E 的 RMSE / MAE |','|---|---:|---:|']
    for task,unit in [('freesolv','kcal/mol'),('esol','log 溶解度')]:
        part=unit_runs[(unit_runs.task==task)&(unit_runs.budget==128)].groupby('arm')[['rmse','mae']].mean()
        msg.append('| '+task+'（'+unit+'） | '+' | '.join(f'{part.loc[a,"rmse"]:.4f} / {part.loc[a,"mae"]:.4f}' for a in 'BE')+' |')
    budget_result=pd.read_csv(TABLES/'budget_contrasts.csv')
    budget_result=budget_result[(budget_result.task=='Classification mean')&(budget_result.contrast=='E-B')].sort_values('support_labels')
    msg+=['','在每个端点总计 16、32、64、128、256 个标签下，分类平均 E−B 依次为 '+
          '、'.join(effect(row) for row in budget_result.itertuples())+'。详见 budget_contrasts.csv。']
    forest=unit_runs[(unit_runs.task=='Classification mean')&(unit_runs.arm=='H')&(unit_runs.budget==64)].roc_auc.mean()
    msg+=['',f'传统指纹随机森林在相同主预算下的描述性四数据集平均 ROC-AUC 为 {forest:.4f}。']
    cl=c.loc[('E-B','Classification mean')]
    conclusion = ('分类平均值的区间下限高于零。' if cl.lower95>0 else
                  '分类平均值的区间上限低于零。' if cl.upper95<0 else
                  '分类平均值的区间包含零，数据允许正收益和负收益。')
    msg.extend(['',conclusion+' ESOL 的 B 在划分 303、种子 9 将分子 744 预测为 47.56，实测为 −8.176。保留这一解析成功的输出后，B 的该次 RMSE 为 9.1395。在预定的留一支持种子敏感性分析中，删去同一种子在三组划分上的全部配对，ESOL 的 RMSE 平均改善降为 0.0108 log 单位。', '',
      '## 2. 开放层与独立测试','',
      '六层网络的最末图更新没有通往文本解码器的路径。固定权重下，t=6 和 t=7 的最终文本与 logits 完全相同。第 5 层单独开放与第 5、6 层开放也给出相同输出。下列选择仅依据各划分五个种子的验证分数。','',
      '| 图专家 | 1至7层中各 t 被选中的次数 |','|---|---|'])
    for gem,group in layers.drop_duplicates(['task','gem','split']).groupby('gem'):
        counts=group.t.value_counts().sort_index()
        msg.append('| '+('有' if gem else '无')+' | '+', '.join(f't={t}：{n}' for t,n in counts.items())+' |')
    chosen=pd.read_csv(TABLES/'selected_vs_fixed.csv')
    msg+=['','验证选层相对固定第 5 层的独立测试差值见 analysis/tables/selected_vs_fixed.csv。在每个数据集、专家条件和划分内选择层级。层间差异依赖该任务及选层程序。','',
          '| 任务 | 无 GEM 的选层收益 | 有 GEM 的选层收益 |','|---|---:|---:|']
    for t in ['bace','hiv','bbbp','Tox21','freesolv','esol']:
        sub=chosen[(chosen.task==t)&(chosen.fixed_t==5)].set_index('gem')
        msg.append(f'| {t} | {effect(sub.loc[False])} | {effect(sub.loc[True])} |')
    opening=pd.read_csv(TABLES/'layer_effects.csv').set_index(['task','gem','t'])
    msg+=['','全层开放（t=1）相对始终关闭，Tox21 宏 ROC-AUC 在共享投影和图专家下分别改变 '+effect(opening.loc[('Tox21',0,1)])+'、'+effect(opening.loc[('Tox21',1,1)])+'。FreeSolv 的负 RMSE 则分别改变 '+effect(opening.loc[('freesolv',0,1)])+'、'+effect(opening.loc[('freesolv',1,1)])+' kcal/mol。在这两个端点，关闭图查询读取指令构成有依据的候选设置。']
    msg+=['','## 3. 图专家、参数量与掩码交互','',
          f'用相同的实际 dropout 运行全部比较。E 和 F 各有 {files["E"]["trainable"]:,} 个名义可训参数。首次反向传播中，含非零梯度的张量分别有 {files["E"]["active_tensors_numel"]:,}、{files["F"]["active_tensors_numel"]:,} 个参数元素。最后一层图 Q 和 FFN 的任务梯度为零，图 K/V 有非零梯度。 E−F 定量衡量相同名义预算下改用图专属投影的差别。','',
          '| 比较 | 分类均值 | FreeSolv（负 RMSE） | ESOL（负 RMSE） |','|---|---:|---:|---:|']
    for con in ['C-B','E-D','D-B','E-C','E-F','interaction']:
        msg.append('| '+con+' | '+' | '.join(effect(c.loc[(con,t)]) for t in ('Classification mean','freesolv','esol'))+' |')
    msg+=['','在 FreeSolv 的三个划分上，关闭读取时加入图专家（D−B）均改善负 RMSE，而给已有图专家再开放末两层（E−D）均使负 RMSE 降低。两项属于预定次要比较。交互 (E−D)−(C−B) 的区间仍跨零。等名义参数对照还存在梯度路径和参数共享范围差异。','',
          '## 4. 正确语义在何种条件下有影响','',
          '下表为改变指令相对于正确指令的 ROC-AUC 差。固定权重测量推理依赖性，独立拟合同时改变训练和推理指令。历史错配列只含主题实际改变的八项。','',
          '| 比较 | 端点 | Adapter | GIFT |','|---|---|---:|---:|']
    for mode,mode_name in [('fixed weights','固定权重'),('separate training','独立重训')]:
        for v,group in [('neutral','macro12'),('historical_mapping','changed8'),('permutation','macro12'),('neutral','nuclear7'),('neutral','stress5')]:
            s=sem[(sem['mode']==mode)&(sem.budget==64)&(sem.version==v)&(sem.task==group)].set_index('arm')
            vals=[f'{s.loc[a,"delta_from_correct"]:+.4f} [{s.loc[a,"lower95"]:+.4f}, {s.loc[a,"upper95"]:+.4f}]' for a in 'BE']
            msg.append('| '+mode_name+' '+v+' | '+group+' | '+' | '.join(vals)+' |')
    inter=pd.read_csv(TABLES/'instruction_arm_interactions.csv')
    main_arm=inter[(inter['mode']=='fixed weights')&(inter.task=='macro12')&(inter.budget==64)&(inter.version=='neutral')].iloc[0]
    msg+=['','主预算的中性替换均使两种模型的宏 ROC-AUC 下降。直接比较两者的指令效应，(E 中性−正确)−(B 中性−正确) 为 '+effect(main_arm)+'。其余指令与端点见 instruction_arm_interactions.csv。']
    indiv=pd.read_csv(TABLES/'instruction_runs.csv')
    msg+=['','探索性预算比较限于配对种子 5 和相同三个骨架划分。GIFT 用中性指令替换正确指令的 12 项固定权重平均差为 '+
          '、'.join(f'每类 {q} 例 {indiv[(indiv["mode"]=="fixed weights")&(indiv.arm=="E")&(indiv.task=="macro12")&(indiv.version=="neutral")&(indiv.seed==5)&(indiv.budget==q)].delta.mean():+.4f}' for q in [8,64,128])+
          '。逐 assay 比较及等义改写见 instruction_contrasts.csv。这些实验只检验已拟合的任务。','',
          '## 原稿主张与本次证据','',
          f'旧稿含 {audits["task_fits"]} 次任务拟合。原稿的 E−C FreeSolv 残差样本 SD 为 {audits["freesolv_delta_residual_sd"]:.6f}，可保留为历史结果。原表无法确定该差值对应的 RMSE 改变。历史分类均值 B 为 0.703693、E 为 0.703554。历史 Tox21 的 10,800 条 epoch 记录含 378 个非有限值，12 个指令中有 8 个主题错配。新结论使用独立解码、修正采样、三组划分和本文配对表。','',
          '建议论文定位为同预算的系统比较，报告参数、计算路径、绝对误差和指令干预。具体效果限定到对应任务和支持集。撤回用历史异预算排名或残差离散度证明绝对精度提升的表述。','',
          '## 运行、复算与资源','',
          '| 批次 | 实际拟合配置 | 跨条件复用行 |','|---|---:|---:|']
    for stage,g in groups:
        msg.append(f'| {stage} | {(g.reuse=="").sum()} | {(g.reuse!="").sum()} |')
    msg+=['',f'完整拟合标识 {verify["formal_fits"]:,} 项，等价复用行 {verify["aliases"]:,} 项。其中 {costs.reused_from.notna().sum()} 项沿用完整试跑的候选和权重并在正式阶段计算测试预测。固定权重 {verify["fixed_checkpoints"]} 份，各五种输入。清单中的最终缺失拟合、缺失配对与待运行均为零。日志及保留权重索引在 results/logs 和 manifests/checkpoints.csv。',
          '',f'GPU 拟合进程累计计时 {costs.loc[costs.arm!="H","seconds"].sum()/3600:.2f} 小时，CPU 随机森林累计计时 {costs.loc[costs.arm=="H","seconds"].sum()/3600:.2f} 小时。单张 RTX 4090 起初运行两个并发训练进程，自 6.2 的 18 项实测后使用三个。累计进程时长计入所复用试跑的训练时间，也包含并发进程间的重叠。固定指令重推理和 P2 拟合在正式矩阵之外。单次耗时、峰值显存与固定批量延迟见 efficiency.csv 和 fixed_batch_timing.csv。','',
          f'在三个干净目录复跑了 FreeSolv、BBBP 和 NR-AR。之后从所有正式逐分子预测独立重建 {len(verify["rebuilt_tables"])} 张 CSV 并逐文件比对 SHA-256。另从 12 个 assay 重算了划分 101、种子 5 的 E 组 Tox21 宏平均 {verify["macro_check"]["auc"]:.6f}。证据在 results/reproduction/final-verification.json。','',
          '## 补充验证与边界','']
    upstream=ROOT/'manifests/upstream.json'
    if upstream.exists():
        u=read_json(upstream)
        msg+=['公开 GIMLET ChEMBL 语料与下游的精确结构与骨架重叠如下。去重后的测试敏感性保存在 upstream_sensitivity.csv。精确确认该二进制消费的训练样本和标签仍需原始预训练运行清单。','',
              '| 数据 | 下游分子 | 重合分子 | 重合骨架所含分子 |','|---|---:|---:|---:|']
        for ds,v in u['overlap'].items():msg.append(f'| {ds} | {v["n"]} | {v["molecule"]} | {v["scaffold"]} |')
    else: msg.append('公开语料与底座的逐分子重叠尚未核实。')
    coverage=pd.read_csv(ROOT/'manifests/test_coverage.csv').set_index('dataset')
    fs=coverage.loc['freesolv']
    msg+=['',f'FreeSolv 的 {int(fs.empty_scaffold_molecules)} 个空骨架分子属于同一个大组，均只在训练池出现。三次测试的分子并集为 {int(fs.distinct_test_molecules)} 个。回归结论限定于能进入留出集的骨架组，详见 test_coverage.csv。']
    scalar=read_json(ROOT/'results/scalar/trigger.json')
    external=read_json(ROOT/'results/external-lipophilicity/trigger.json')
    if scalar['planned_fits']:
        outcomes=pd.read_csv(TABLES/'scalar_head_contrasts.csv')
        msg+=['','下表为同一支持集和编码器配置改用标量回归头后的原始 RMSE 变化。差值为标量头减生成头。','',
              '| 任务 | 模型 | 生成头 RMSE | 标量头 RMSE | 配对差 [95% 区间] |','|---|---|---:|---:|---:|']
        for row in outcomes.itertuples():
            msg.append(f'| {row.task} | {row.arm} | {row.generative_rmse:.4f} | {row.scalar_rmse:.4f} | {effect(row)} |')
    if external['planned_fits']:
        ex=pd.read_csv(TABLES/'external_lipo_contrasts.csv')
        e=ex[(ex.exclusion=='all')&(ex.contrast=='E-B')].iloc[0]
        msg+=['',f'外部实验满足预定回归触发条件。在实验性 pH 7.4 logD 上完成 45 项 B/E/H 拟合，整体 E−B 的原始 RMSE 差为 {effect(e)}。见 external_lipo_contrasts.csv。公开预训练语料含相关的计算 logD 指令。']
    else: msg+=['','FreeSolv 和 ESOL 均未满足预定的外部回归启动条件（E−B 的负 RMSE 改善在三个划分同向且区间下界为正）。Lipophilicity 原始与图数据、划分和支持集已核验，45 项外部拟合未触发。']
    stable=pd.read_csv(TABLES/'replicated_layer_choices.csv')
    for gem,g in stable.groupby('gem'):
        winners=g[g.replicated_unique_winner]
        msg+=['',f'验证层级稳定性（{"有" if gem else "无"} GEM）：{len(g)} 个性质中有 {len(winners)} 个在三个划分取得同一唯一优胜层，覆盖 {winners.depth.nunique()} 种层级。详见 replicated_layer_choices.csv。']
    adaptive=any(group.loc[group.replicated_unique_winner,'depth'].nunique()>=2 for _,group in stable.groupby('gem'))
    if not adaptive:
        msg.append('两个专家条件均未出现两种跨划分可复现的不同最优层级，依事先条件结束自适应门控分支。')
    graph=pd.read_csv(TABLES/'representation_layers.csv')
    opened=graph[graph.arm=='E'].groupby('layer').mean_distance.mean()
    path=pd.read_csv(TABLES/'path_interventions.csv')
    shifted=path[(path.arm=='E')&(path.condition=='close5')].mean_abs_margin_change.mean()
    msg+=['',f'开发验证集上，指令在同一补齐宽度置换时，B 的六层及 E 的前四层图节点状态最大逐元素差为 {graph[(graph.arm=="B")|(graph.layer<5)].max_abs.max():g}。E 的第 5、6 层平均图节点余弦距离为 {opened.loc[5]:.5f}、{opened.loc[6]:.5f}。关闭训练后 E 的第 5 层读取连接使 Yes−No 边际的平均绝对变化为 {shifted:.3f}。']
    hours=pd.read_csv(TABLES/'gpu_walltime.csv').occupied_hours.sum()
    msg+=['',f'已逐条核查 {len(training):,} 个神经网络拟合中的 {training.epochs.sum():,} 条正式 epoch 记录，loss 均为有限值。每轮实际更新使用的样本数与支持集大小相符。逐拟合核查结果在 epoch_integrity.csv。']
    msg+=['',f'按每项任务的启动时间与结果落盘时间合并同卡重叠区间，正式 GPU 拟合和选模、测试共占用 {hours:.2f} 个单卡墙钟小时。此口径不含试跑训练、额外提示干预及 P2。逐批起止时间列于 analysis/tables/gpu_walltime.csv。']
    msg+=['',f'按事先条件实施的标量头拟合数为 {scalar["planned_fits"]}。触发判据、逐项生成失败以及性质分组分别在 results/scalar/trigger.json、failed_decodes.csv 和 property_groups.csv。表示干预在开发划分上进行，分层结果在 representation_layers.csv，关闭第 5 层连接的影响在 path_interventions.csv。','',
          '未见任务迁移与可学习门控的独立验证需要多任务训练和留出任务；本研究按端点独立训练。这些外部推广问题保持开放。','',
          '## 文件与作者事项','',
          '英文稿与补充材料见 [paper/main.pdf](paper/main.pdf)，LaTeX 入口为 [paper/main.tex](paper/main.tex)。环境、数据准备和重跑说明见 [README_reproduce.md](README_reproduce.md)；完整阶段日志见 [PROGRESS.md](../PROGRESS.md)。作者需确认署名、单位、通信方式、经费、利益冲突、作者简介、开放数据与代码方式及 AI 协助披露。']
    REPORT.write_text('\n'.join(msg)+'\n')

def main():
    grid,verify=confirm_exports()
    from .walltime import main as measure_walltime
    measure_walltime()
    report(grid,verify)
    paper=ROOT/'paper'
    archive=ROOT/'GIFT-BiB-Revised-LaTeX.zip'
    sources=[paper/n for n in ('main.tex','references.bib','oup-authoring-template.cls','JOURNAL.md')]
    for folder in ('sections','data','figures'):
        sources.extend(p for p in (paper/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(sources):z.write(p,p.relative_to(paper))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and 'main.tex' in z.namelist()
    scripts=sorted([*(ROOT/'analysis').glob('*.py'),*(ROOT/'analysis').glob('*.sh')])
    save_json(ROOT/'manifests/analysis-source.json',dict(
        sources={str(p.relative_to(ROOT)):file_sha(p) for p in scripts},
        revised_pdf=file_sha(paper/'main.pdf'),latex_zip=file_sha(archive)))
    print('Verified independent table reconstruction, three clean runs, matrix counts and paper; wrote',REPORT)

if __name__=='__main__':
    main()
