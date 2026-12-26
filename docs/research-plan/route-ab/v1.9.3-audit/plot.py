from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
import csv,numpy as np
p=Path(__file__).resolve().parent
def rows(name):
    with (p/name).open() as f: return list(csv.DictReader(f))
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#1c3344','font.size':10,'axes.edgecolor':'#b4c2ce','xtick.color':'#355062','ytick.color':'#355062','text.color':'#122e42','axes.titleweight':'bold'})
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.4))
fig.subplots_adjust(top=.74,bottom=.25,wspace=.29,left=.085,right=.971)
for ax in [a,b]:
    ax.set_yscale('log')
    ax.set_ylim(3e-5,16)
    ax.grid(True,axis='y',color='#ebf1f4',lw=1)
    ax.axhline(.1,color='#36465a',ls=(0,(4,3)),lw=1)
    ax.set_xlabel('Retained rank per cut',labelpad=6)
    ax.set_xticks([24,48,96])
    ax.set_xlim(13,105)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}'))
a.set_ylabel('Maximum log-likelihood contrast error (nat)',labelpad=7)
a.set_title('A    One split   /   3 parameter pairs',loc='left',fontsize=12,pad=12)
b.set_title('B    Frequency tree   /   21 parameter pairs',loc='left',fontsize=12,pad=12)
for name,label,c,m in [('days','Split by day','#ac4b32','s'),('frequency','Split by frequency','#007971','o')]:
    d=[r for r in rows('full_pairs.csv') if r['cut']==name and int(r['rank']) in (18,24,32,48,64,96)]
    a.plot([int(r['rank']) for r in d],[float(r['all_max']) for r in d],marker=m,color=c,label=label,lw=2,markersize=5)
for name,label,c,m in [('tree_pairs.csv','Unconditioned','#ac4b32','s'),('fixed_pairs.csv','Anchor','#6965a5','^'),('hann_pairs.csv','Hann window','#007971','o')]:
    d=rows(name)[:3]
    b.plot([int(r['rank']) for r in d],[float(r['max_delta_logL']) for r in d],marker=m,color=c,label=label,lw=2,markersize=5)
for ax in [a,b]:
    ax.legend(loc='lower left',bbox_to_anchor=(0,-.335),ncol=3,fontsize=9,frameon=False,handlelength=1.2,columnspacing=1.3,borderaxespad=0)
fig.text(.04,.931,'The order of compression matters',weight='bold',fontsize=19)
fig.text(.04,.874,'Two days  /  395 frequencies per day  /  4,740 real coordinates  /  64 archived Gaussian observations',fontsize=11,color='#46627b')
fig.text(.04,.038,'Dashed line: 0.1 nat reference. Panels use different parameter pairs. Exploratory tests only, no 90-day inference.',fontsize=9.5,color='#46627b')
fig.savefig(p/'comparison.png',dpi=155)
