from pathlib import Path
import json
from statistics import mean,stdev

w=Path(__file__).resolve().parent
data=json.loads((w/'verified.json').read_text())
scores=data['results']
run_checks=data['rerun']
dsnames={'bace':'BACE','bbbp':'BBBP','hiv':'HIV','tox21':'Tox21','esol':'ESOL','freesolv':'FreeSolv'}
text=(w/'report-before.md').read_text()
text=text.replace('**三种子复测中，FreeSolv','**在三种 GIFT 配置的三种子复测中，FreeSolv',1)
i=text.index('两列差值均为')
j=text.index('## 实验条件',i)
summary=['各列均取验证集选轮对应的测试分数，粗体标出每行最优值。最后两列为 GIFT 六层版相对两种 GIFT 对照的差值。','',
         '| 数据集 | 指标 | GIMLET 原版 | GIMLET + adapter | GIFT 无 adapter | GIFT 旧 decoder adapter | GIFT 六层 encoder adapter | 六层减无 adapter | 六层减旧版 |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for ds,name in dsnames.items():
    reg=ds in ('esol','freesolv')
    values=scores[f'{ds}/6']
    best=(min if reg else max)(values)
    ranked=[f'**{v:.4f}**' if v==best else f'{v:.4f}' for v in values]
    metric='残差标准差 ↓' if reg else ('宏平均 AUC ↑' if ds=='tox21' else 'AUC ↑')
    summary.append(f'| {name} | {metric} | ' + ' | '.join(ranked)+f' | {values[4]-values[2]:+.4f} | {values[4]-values[3]:+.4f} |')
n_eq=sum(q['tasks'] for q in run_checks if q['max_test_diff']==q['max_valid_diff']==0 and q['same_epochs'])
nonfinite=[(q['ds'],t,n) for q in run_checks for t,n in q['nans']]
note='GIMLET + adapter 的 HIV、Tox21、ESOL 已用种子 6 独立复跑，合计 14 个属性、每项 60 轮。'
if n_eq==14:
    note+='14 项的验证集选轮、验证分数和测试分数均与原始 CSV 完全一致。'
else:
    for q in run_checks:
        note+=f"{dsnames[q['ds']]} 复跑与原始 CSV 的最大测试分数绝对差为 {q['max_test_diff']:.8g}。"
note+='BACE、BBBP、FreeSolv 的 GIMLET 分数直接读取已有种子 6 的 CSV。'
if nonfinite:
    note+='复跑训练中，'+ '、'.join(f'{dsnames[ds]} 属性 {t} 有 {n} 轮损失为 NaN' for ds,t,n in nonfinite)+'，其三次评估的验证和测试分数均为有限值。'
summary+=['',note+' Tox21 等权平均 12 个属性。','',
          '## BACE、BBBP、FreeSolv 三种子对比','',
          '种子顺序为 6、7、8，均值后的 ± 为三个种子的样本标准差。CSV 保留所有模型的逐种子分数。','',
          '| 数据集 | GIMLET 原版均值 | GIMLET + adapter 种子 6 / 7 / 8 | GIMLET + adapter 均值 ± 标准差 | GIFT 无 adapter 均值 | GIFT 旧 decoder 均值 | GIFT 六层种子 6 / 7 / 8 | GIFT 六层均值 ± 标准差 |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for ds in ('bace','bbbp','freesolv'):
    orig,enc6,base,dec,gift=zip(*(scores[f'{ds}/{s}'] for s in (6,7,8)))
    seeds=lambda xs: ' / '.join(f'{v:.4f}' for v in xs)
    summary.append(f'| {dsnames[ds]} | {mean(orig):.4f} | {seeds(enc6)} | {mean(enc6):.4f} ± {stdev(enc6):.4f} | {mean(base):.4f} | {mean(dec):.4f} | {seeds(gift)} | {mean(gift):.4f} ± {stdev(gift):.4f} |')
summary+=['','比较 CSV 含种子 6 的六个数据集，以及上述三个数据集的种子 7、8，共 12 行。种子 6 上，GIMLET + adapter 在 BACE、BBBP、Tox21 和 ESOL 上取得五种配置中的最佳分数。HIV 上 GIMLET 原版最高，FreeSolv 上 GIFT 六层版最低。[五种配置的比较 CSV](../GIFT-GIMLET-comparison.csv) · [GIMLET 之前的原始结果](../gimlet-placement-study/raw/enc6/) · [本次复跑原始结果](raw/enc6/)']
text=text[:i]+'\n'.join(summary)+'\n\n'+text[j:]
text=text.replace('三组均使用同一预训练模型和同种子的 scaffold 划分、训练分子、标签、提示词。','五种配置均使用同一预训练模型。同一数据集和种子的 scaffold 划分、训练分子、标签和提示词已逐项核对。',1)
text=text.replace('两个 adapter 版本使用相同方式初始化的独立头。','两个 GIFT adapter 版本使用相同方式初始化的独立头。GIMLET + adapter 则训练六个独立的 encoder adapter 和共享预测头。')
text=text.replace('逐项核验了新版的 23 次训练','逐项核验了新版 GIFT 的 23 次训练')
(w/'updated-report.md').write_text(text)
