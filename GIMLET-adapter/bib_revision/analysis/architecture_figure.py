"""Architecture schematic using the executed layer masks and gradient audit."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ..tasks import ROOT
def main():
    arch=json.loads((ROOT/'results/pilot/paths.json').read_text())['E']
    assert [a['graph_reads_text'] for a in arch['masks']]==[False]*4+[True]*2
    fig,ax=plt.subplots(figsize=(9.2,4.2))
    ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
    def box(x,y,w,h,label,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=0.07',
              facecolor=c,edgecolor='#405060',linewidth=1))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    def arrow(x,y,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.2,color='#374151'))
    box(0.1,3.55,1.45,.56,'Molecular graph','#daeee6')
    box(0.1,2.57,1.45,.56,'Task instruction','#e0ebf6')
    box(2.35,3.06,1.55,.8,'Joint encoder\nlayers 1–4','#f2f4f6')
    box(4.62,3.06,1.55,.8,'Joint encoder\nlayers 5–6','#f2f4f6')
    box(7.17,3.06,2.45,.8,'Text states → decoder\n→ tied vocabulary head','#e0ebf6')
    arrow(1.63,3.83,2.28,3.54);arrow(1.63,2.84,2.28,3.36);arrow(3.99,3.46,4.52,3.46);arrow(6.26,3.46,7.08,3.46)
    ax.text(.1,4.55,'GIFT with first opening at layer 5',fontsize=12,fontweight='bold')
    def mask(x,y,open_):
        for col,l in enumerate(['Graph','Text']):
            ax.text(x+.38+col*.79,y+1.24,l,ha='center',fontsize=8)
        for row,l in enumerate(['Graph','Text']):
            ax.text(x-.1,y+.84-row*.53,l,ha='right',va='center',fontsize=8)
            for col in range(2):
                allow=not (row==0 and col==1 and not open_)
                h=y+.58-row*.53
                ax.add_patch(plt.Rectangle((x+col*.79,h),.77,.51,color='#c9e5dc' if allow else '#f2dcd5'))
                ax.text(x+.38+col*.79,h+.25,'Read' if allow else 'Masked',ha='center',va='center',fontsize=7)
    mask(.75,.68,False);mask(3.35,.68,True)
    ax.text(.75,.37,'Layers 1–4',fontsize=9);ax.text(3.35,.37,'Layers 5–6',fontsize=9)
    ax.text(0,2.26,'Attention masks  ·  rows query, columns key',fontsize=10,fontweight='bold')
    ax.text(5.65,2.26,'Inside each expert block',fontsize=10,fontweight='bold')
    ax.text(5.65,1.83,'Graph Q/K/V and graph FFN     trainable copies',fontsize=9)
    ax.text(5.65,1.4,'Text Q/K/V and text FFN          frozen copies',fontsize=9)
    ax.text(5.65,.97,'Attention output projection       shared and frozen',fontsize=9)
    ax.text(5.65,.54,'Post-block bottleneck adapter   shared and trainable',fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT/'paper/figures/architecture.pdf',bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
if __name__=='__main__':main()
