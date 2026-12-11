import csv,json,sys
from pathlib import Path
from statistics import mean,stdev
from verify import stages,names,pairs

work=Path(__file__).resolve().parent
runs={(v['stage'],v['dataset'],v['seed']):v['tasks'] for v in json.loads((work/'verified.json').read_text())}
def fmt(v):return f'{v:.4f}'
def delta(v):return f'{v:+.4f}'
def scores(d,s):
    arm=[mean(t['test'] for t in runs[a,d,s]) for a in stages]
    g=mean(t['gimlet'] for t in runs['full',d,s])
    return arm+[g]
def row(d,s,vals):
    f,o,g,m,ref=vals
    return [names[d],s,'residual_std_ddof1' if d in ('esol','freesolv') else 'roc_auc',12 if d=='tox21' else 1,
            *vals,o-f,g-o,m-g,m-ref]
header=['dataset','runseed','metric','n_tasks','full_GIFT','no_OT','no_OT_no_GEM','no_OT_no_GEM_no_progressive_mask','GIMLET_adapter_reference',
        'delta_remove_OT','delta_also_remove_GEM','delta_also_remove_progressive_mask','all_off_minus_GIMLET_adapter']
with (work/'table.csv').open('w',newline='') as output:
    w=csv.writer(output,lineterminator='\n')
    w.writerow(header)
    for d,s in pairs:w.writerow(row(d,s,scores(d,s)))
    w.writerow(row('bbbp','mean_6_7_8',[mean(v) for v in zip(*(scores('bbbp',s) for s in (6,7,8)))]))
summary=['# GIFT 三项累积消融','','从同一份预训练 GIMLET 权重分别重训四种 GIFT 配置，每组均保留六个独立的 encoder adapter、图投影层与独立预测头。表中每一行使用相同分子、提示词及种子。最后一列是同协议的原生 GIMLET + adapter 历史参考。','','## 六数据集测试结果（种子 6）','',
'| 数据集 | 指标 | 完整 GIFT | 去 OT | 再去 GEM | 再去渐进掩码（三项全关） | GIMLET + adapter |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
for d in names:
    met='残差标准差 ↓' if d in ('freesolv','esol') else ('宏平均 AUC ↑' if d=='tox21' else 'AUC ↑')
    summary.append('| '+ ' | '.join([names[d],met,*map(fmt,scores(d,6))])+' |')
better=[];worse=[];equal=[]
for d,n in names.items():
    f,o,g,m,ref=scores(d,6)
    diff=(ref-m) if d in ('esol','freesolv') else (m-ref)
    (better if diff>1e-12 else worse if diff< -1e-12 else equal).append(n)
comparison=f'种子 6 的六项比较中，三项全关相对 GIMLET + adapter 有 {len(better)} 项更好、{len(worse)} 项更差'
if equal: comparison+=f'、{len(equal)} 项相同'
if better: comparison+='。其中优于参考的有 '+'、'.join(better)
comparison+='。'
summary+=['',comparison]
summary+=['','## BBBP 逐种子复测（测试 AUC ↑）','','| 种子 | 完整 GIFT | 去 OT | 再去 GEM | 三项全关 | GIMLET + adapter |','| --- | ---: | ---: | ---: | ---: | ---: |']
bs=[scores('bbbp',s) for s in (6,7,8)]
for s,values in zip((6,7,8),bs):summary.append('| '+str(s)+' | '+' | '.join(map(fmt,values))+' |')
cols=list(zip(*bs))
summary.append('| 均值 ± 样本标准差 | '+' | '.join(f'{fmt(mean(v))} ± {fmt(stdev(v))}' for v in cols)+' |')
gap=mean(a[3]-a[4] for a in bs)
summary+=['',f'BBBP 三个种子中，三项全关相对 GIMLET + adapter 的平均 AUC 差值为 {gap:+.4f}。第一步去 OT 后，三个种子的 AUC 都下降，平均下降 {mean(a[0]-a[1] for a in bs):.4f}。']
summary+=['','## 实验条件与核验','',
'去 OT 时关闭按最优传输对齐后注入图节点的文本信息。再去 GEM 时，六个图专家块换回预训练 T5 块，图专家专属权重随之移除。最后关闭渐进掩码后，图节点在六层均不能通过注意力读取文本。启用渐进掩码时，前四层屏蔽，最后两层放开。逐层检查了每次训练首批输入的实际掩码。每次删减相对前一步的效果取决于删减顺序。',
'','四组都从 `haitengzhao/gimlet` 独立初始化，检查点 SHA-256 前缀为 `d7e081be25379599`。逐任务核对预训练权重，并在构造 adapter 前对齐完整组的初始化随机状态。六层 adapter、图投影层、预测头的初值，以及训练开始时的随机状态和首个训练批次均一致。六个 adapter 共 402,816 个参数。含 GEM 时共有 35,192,192 个可训练参数，去掉 GEM 后为 17,890,688 个。GIMLET + adapter 使用共享预测头，且图表示直接进入 encoder，因而三项全关的 GIFT 仍有结构和训练差异。',
'','采用同一 128-shot 分箱采样与 scaffold 划分，Adam、学习率 0.01、有效 batch 128、每项 60 轮。按验证集在第 19、39、59 轮中选轮，读取同轮测试分数。Tox21 是 12 个属性的等权平均。ESOL 和 FreeSolv 使用测试残差的样本标准差。四个 GIFT 阶段共 32 组运行、76 次单任务训练（4,560 轮）。BBBP 的三个种子共用测试集。']
nf=[(a,d,s,t['task'],len(t['nonfinite'])) for (a,d,s),ts in runs.items() for t in ts if t['nonfinite']]
cv=[(a,d,s,t['coverage']) for (a,d,s),ts in runs.items() for t in ts if t['coverage'] is not None]
full=[t for (a,d,s),ts in runs.items() if a=='full' for t in ts]
replicated=all(t['epoch']==t['historical_epoch'] and abs(t['test']-t['historical_full'])<1e-12 for t in full)
if replicated:summary+=['','完整 GIFT 本次重训的 19 次单任务结果均复现了此前的验证集选轮和测试分数。']
if nf:
    counts=[sum(t[-1] for t in nf if t[0]==a) for a in stages]
    targets='、'.join(sorted(set(names[t[1]] for t in nf)))
    desc=f'四组各有 {counts[0]} 轮训练损失为非有限值' if len(set(counts))==1 else '四组按消融顺序分别有 '+'、'.join(map(str,counts))+' 轮训练损失为非有限值'
    summary+=['',desc+'，涉及 '+targets+'。所有验证和测试选轮指标均为有限值。']
if cv:
    if min(t[-1] for t in cv)==1:summary+=['','在验证集选出的轮次上，所有回归配置都对全部测试分子给出了数值预测。']
    else:summary+=['','回归任务所选测试轮次的数值覆盖率范围为 '+f'{min(t[-1] for t in cv):.2%}–{max(t[-1] for t in cv):.2%}。']
summary+=['','CSV 包含各种子测试分数、每一步相对前一步的差值，以及三项全关和 GIMLET 参考的差值。[比较 CSV](GIFT-cumulative-ablation.csv) · [原始 CSV、训练日志和配置](../cache/baselines/gift_cumulative_ablation/raw/) · [核验脚本](../cache/baselines/gift_cumulative_ablation/verify.py)']
(work/'report.md').write_text('\n'.join(summary)+'\n')
