from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
H={}
for line in (base/'taiji_capacity_replay.txt').read_text().splitlines():
    w=line.split()
    if len(w)>8 and w[1]=='H':
        H[int(w[2]),int(w[3])]=[float(w[8]),float(w[6]),float(w[10])]
info={}
for line in (base/'signal.txt').read_text().splitlines():
    w=line.split()
    if len(w)>5 and w[1]=='KL_SD_check':
        info.setdefault((int(w[3]),int(w[4])),[]).extend([float(w[5]),float(w[6])])
assert len(H)==len(info)==14
with (base/'bands.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['bins_per_day','first_index_0based','real_dim','lower_bound_active','rho','H_P','no_SW_KL','no_SW_SD','shift_KL','shift_SD'])
    for k in H: out.writerow([*k,12*k[0],*H[k],*info[k]])
mpl.rcParams.update({'font.family':['DejaVu Sans','Heiti SC'],'axes.unicode_minus':False,'font.size':10.5,'text.color':'#15324a','axes.labelcolor':'#354f65','xtick.color':'#354f65','ytick.color':'#354f65','mathtext.fontset':'stix'})
fig,axs=plt.subplots(1,2,figsize=(12,5.8),dpi=146)
fig.subplots_adjust(left=.073,right=.97,top=.717,bottom=.238,wspace=.235)
fig.text(.044,.912,'两天等臂  |  扩频带来的信息与模型限制',size=20)
fig.text(.045,.837,'TDC II   /   第 05 项注入真值   ·   固定同一源表与响应   ·   低、中、高三个位置分别取连续子带',size=11,color='#526477')
for j,ax in enumerate(axs):
    ax.set_axisbelow(True)
    ax.spines[['left','right','top']].set_visible(False)
    ax.spines['bottom'].set_color('#b7c4ce')
    ax.set_yscale('log')
    ax.set_xlim(-.52,5.65)
    ax.set_xticks(range(6),['5 散点','16','32','64','128','395 全带'])
    ax.tick_params(axis='both',which='both',length=0,pad=6)
    ax.grid(axis='y',color='#dfe6ed',lw=.8)
    ax.set_title(['A    物理前景的四阶负双迹','B    移除声波后的期望对数似然损失  (nat)'][j],loc='left',pad=12,fontsize=13)
    vals=H if j==0 else info
    v=2 if j==0 else 0
    for n,(label,col,m) in enumerate(zip(['低频','中频','高频'],['#176896','#16836c','#bc620a'],['o','s','^'])):
        seq=[sorted(k for k in H if k[0]==width)[n] for width in [16,32,64,128]]
        ax.plot(np.arange(1,5),[vals[k][v] for k in seq],lw=1.8,marker=m,ms=6,color=col,label=label)
    for x,k in [(0,(5,0)),(5,(395,0))]:
        y=vals[k][v]
        ax.plot(x,y,marker='D',ms=6,color='#223d5b')
        ax.annotate(f'{y:.3g}',(x,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10)
    if j==0:
        ax.set_ylim(.15,220)
        ax.set_yticks([.3,1,3,10,30,100],['0.3','1','3','10','30','100'])
        ax.axhline(.97**4,color='#bc354b',ls='--',lw=1.5)
        ax.text(2.32,.486,'当前模型上限 0.885',fontsize=10,color='#aa2440')
    else:
        ax.set_ylim(.00008,19)
        ax.set_yticks([.0001,.001,.01,.1,1,10],['0.0001','0.001','0.01','0.1','1','10'])
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.049,.081),frameon=False,ncol=3,fontsize=10)
fig.text(.485,.119,'横轴为每日频点数，两图纵轴均取对数刻度。',size=10,color='#51647b')
fig.text(.048,.047,'单一注入点的确定性诊断。右图以完整协方差高斯为参考，固定其余参数，未做后验边缘化。',size=10,color='#51647b')
fig.savefig(base/'overview.png',facecolor='white')
