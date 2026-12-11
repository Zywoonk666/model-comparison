"""Plot formal paired effects from bootstrap_repeated.py on metric-specific axes."""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('intervals',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--font',type=Path,help='Font containing simplified Chinese characters')
    args = parser.parse_args()
    font_path = str(args.font) if args.font else subprocess.check_output(
        ['fc-match','-f','%{file}','Noto Sans CJK SC:lang=zh-cn'],text=True)
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font_path).get_name(),
                         'axes.unicode_minus':False, 'font.size':11})
    records = {r['dataset']:r for r in json.loads(args.intervals.read_text())['datasets']}
    panels = [([('bace','BACE'),('tox21','Tox21'),('bbbp','BBBP'),('hiv','HIV')],'AUC 差（A − B）'),
              ([('esol','ESOL'),('freesolv','FreeSolv')],'RMSE 差（B − A）')]
    fig,axes=plt.subplots(2,1,figsize=(8.1,6.2),gridspec_kw={'height_ratios':[4,2]})
    fig.subplots_adjust(left=.16,right=.96,top=.81,bottom=.11,hspace=.65)
    fig.suptitle('原子级文字分配与共享摘要的预测差异',x=.045,y=.975,ha='left',fontsize=19)
    fig.text(.045,.885,'训练 60 轮。每个圆点是一个训练种子，菱形是均值。横线是重抽种子和测试骨架的 95% 区间。\n纵向位置错开以便辨认，零线右侧表示 A 更好。',fontsize=10,color='#38444c')
    for ax,(datasets,label) in zip(axes,panels):
        extent=[]
        for i,(ds,name) in enumerate(datasets):
            item=records.get(ds,{})
            values=list(item.get('per_seed_A_gain',{}).values())
            if not values:
                ax.text(.02,i,'待验证',transform=ax.get_yaxis_transform(),color='#606c73',va='center')
                continue
            extent.extend(values)
            ci=item.get('training_seeds_and_test_scaffolds')
            if ci:
                lo,hi=ci['percentile_95']
                extent.extend([lo,hi])
                ax.hlines(i,lo,hi,color='#394854',linewidth=1.8,zorder=2)
                ax.vlines([lo,hi],i-.07,i+.07,color='#394854',linewidth=1.3)
            offsets=np.linspace(-.17,.17,len(values)) if len(values)>1 else [0]
            ax.scatter(values,i+np.asarray(offsets),s=35,c='#197a83',edgecolor='white',linewidth=.65,zorder=3)
            ax.scatter(item['mean_A_gain'],i,s=64,marker='D',c='#ca651e',edgecolor='white',linewidth=.8,zorder=4)
        limit=max([abs(v) for v in extent]+[.01])*1.12
        ax.set_xlim(-limit,limit)
        ax.set_ylim(len(datasets)-.55,-.45)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([n for _,n in datasets])
        ax.set_xlabel(label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True))
        ax.grid(axis='x',color='#e4e9eb',lw=.8)
        ax.axvline(0,color='#657078',ls='--',lw=1.05)
        ax.set_axisbelow(True)
        for spine in ('top','right','left'):
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#a9b2b7')
        ax.tick_params(axis='y',length=0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=190,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
