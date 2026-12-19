"""Reconstruct each completed batch before advancing the experiment."""
import sys
from datetime import datetime,timezone
import pandas as pd
from ..tasks import ROOT
from ..run import save_json,read_json
from .tables import reconstruct,analyze,selected_layers,validation_depth_scores
from .plots import plotting_data,layer_plots,budget_plots

def development_layers():
    from .check_saved import verify_file,compare
    from ..tasks import REG
    dest=ROOT/'results/stages/6.3-dev'
    dest.mkdir(parents=True,exist_ok=True)
    grid=pd.read_csv(ROOT/'manifests/runs.csv',dtype={'batch':str}).fillna('')
    sampled=grid[(grid.batch=='6.3')&(grid.split==101)&(grid.t!=6)]
    scores=[]
    for r in sampled.itertuples():
        marker=ROOT/r.result
        run=read_json(marker)
        epoch=run['selected_epoch']
        candidate=next(v for v in run['validation'] if v['epoch']==epoch)
        measured=verify_file(marker.parent/f'valid-{epoch}.csv.gz',run['config'],'valid')
        compare(measured,candidate['metrics'])
        value=-measured['rmse'] if r.task in REG else measured['roc_auc']
        assert abs(value-run['best_validation_score'])<1e-10
        scores.append(dict(task=r.task,gem=r.arm=='E',t=int(r.t),seed=r.seed,valid_score=value,id=marker.parent.name))
    frame=pd.DataFrame(scores)
    assert len(frame)==17*2*6*5
    frame.to_csv(dest/'validation_fit_scores.csv',index=False)
    cells=[]
    for (task,gem),group in frame.groupby(['task','gem']):
        means=validation_depth_scores(group)
        assert means is not None
        for depth in range(1,8):
            cells.append(dict(task=task,gem=gem,t=depth,mean_validation=means.loc[7 if depth==6 else depth],
                         equivalent_to=7 if depth==6 else None,selected=depth==int(means.idxmax())))
    output=pd.DataFrame(cells)
    assert output.selected.sum()==34
    output.to_csv(dest/'validation_depth_grid.csv',index=False)
    save_json(dest/'verification.json',dict(split=101,unique_selected_epoch_files=len(frame),
             validation_cells=len(output),procedures=34,completed_utc=datetime.now(timezone.utc).isoformat()))
    print(f'Verified {len(frame)} held-out validation files and {len(output)} depth cells')

def main(stage):
    if stage=='6.3-dev':
        return development_layers()
    specs={'6.1':(1020,()),'6.2':(1020,('6.1',)),'6.3':(2040,('6.1',)),'6.4':(5100,('6.1','6.2'))}
    n,previous=specs[stage]
    base=ROOT/'results/stages';dest=base/stage
    dest.mkdir(parents=True,exist_ok=True)
    grid=pd.read_csv(ROOT/'manifests/runs.csv',dtype={'batch':str}).fillna('')
    group=grid[grid.batch==stage]
    keys=set(group.loc[group.reuse=='','key'])
    all_keys=set(group.loc[group.reuse!='','reuse'])|keys
    assert len(keys)==n and all((ROOT/'results/formal'/i/'result.json').exists() for i in all_keys)
    current=reconstruct(dest,fit_ids=keys)
    assert set(current.id)==keys
    # Keep batch-native per-molecule rebuilds separate, then bring in verified
    # previous batches only for the rows paired in this analysis.
    prior=[pd.read_csv(base/p/'run_metrics.csv') for p in previous]
    merged=pd.concat([current,*prior],ignore_index=True)
    if stage in ('6.1','6.2'):
        analyze(merged,dest)
        costs=[pd.read_csv(dest/'efficiency.csv')]+[pd.read_csv(base/p/'efficiency.csv') for p in previous]
        pd.concat(costs,ignore_index=True).to_csv(dest/'matched_efficiency.csv',index=False)
        contrasts=pd.read_csv(dest/'contrasts.csv')
        assert (contrasts.pairs==15).all()
        name='E-B' if stage=='6.1' else 'E-F'
        title='GIFT 相对简单 Adapter' if stage=='6.1' else 'GIFT 相对等名义参数共享微调'
        directions=pd.read_csv(dest/'split_directions.csv')
        lines=[f'# 批次 {stage} · {title}','','主预算为每个端点 128 个有效分子标签。每项含三个骨架划分、每划分五个配对种子。分类用 ROC-AUC，回归用负 RMSE，因此正数均表示 E 的结果较好。区间为先按划分，再按划分内配对种子重采样的描述性 95% 区间。','',
               '| 端点 | 配对差 | 95% 区间 | 划分 101 / 202 / 303 |','|---|---:|---|---|']
        for task in ('bace','hiv','bbbp','Tox21','Classification mean','freesolv','esol'):
            rr=contrasts[(contrasts.task==task)&(contrasts.contrast==name)].iloc[0]
            dd=directions[(directions.task==task)&(directions.contrast==name)].sort_values('split')
            across=' / '.join(f'{v:+.4f}' for v in dd.delta)
            lines.append(f'| {task} | {rr.delta:+.4f} | [{rr.lower95:+.4f}, {rr.upper95:+.4f}] | {across} |')
        lines+=['','原始单位的均值、SD 及全部析因比较见同目录 main.csv 和 contrasts.csv。三个测试划分可能共享分子。区间跨零时仍不能推断两个方法等效。']
        (dest/'summary_zh.md').write_text('\n'.join(lines)+'\n')
    elif stage=='6.3':
        selected_layers(merged,dest)
        selected=pd.read_csv(dest/'validation_selected_layers.csv')
        assert len(selected)==510
        development=pd.read_csv(base/'6.3-dev/validation_depth_grid.csv')
        expected=development[development.selected].set_index(['task','gem']).t.sort_index()
        actual=selected[selected.split==101].drop_duplicates(['task','gem']).set_index(['task','gem']).t.sort_index()
        pd.testing.assert_series_equal(expected.astype(int),actual.astype(int))
        layer_plots(plotting_data(merged),dest,dest)
    else:
        analyze(merged,dest)
        budget_plots(plotting_data(merged),dest,dest)
    save_json(dest/'verification.json',dict(batch=stage,new_fits=n,alias_rows=int((group.reuse!='').sum()),
             verified_molecule_output_fits=len(keys),reused_verified_batches=previous,
             completed_utc=datetime.now(timezone.utc).isoformat()))
    print(f'{stage} verified {len(keys)} native fit outputs and wrote {dest}')
if __name__=='__main__':main(sys.argv[1])
