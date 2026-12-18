"""Pooled log-ratio in the same 12 leave-one-center-out folds."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator
out=Path(__file__).resolve().parent
def read(n): return np.genfromtxt(out/n,delimiter=',',names=True,dtype=None,encoding='utf-8')
q=read('loo.csv')
v=read('own_axes.csv')
c=read('fit_contracted.csv')
def mse(s): return [np.mean(s[x]) for x in ('diag_mse','mixed_mse','projection_mse')]
d=np.asarray(mse(q[q['method']=='dense'])+[np.mean(c['own_D_mse'])])
f=np.asarray(mse(q[q['method']=='rotated'])+[np.mean((v['rot_abs_k4']-v['phys_abs_k4'])**2)])
g=np.asarray(mse(c)+[np.mean(c['own_mse'])])
plt.rcParams.update({'font.family':'Hiragino Sans GB','mathtext.fontset':'stix','axes.unicode_minus':False,
    'font.size':11,'axes.labelcolor':'#263D52','text.color':'#132F46','xtick.color':'#435D71','ytick.color':'#435D71'})
fig,ax=plt.subplots(figsize=(10,4.85),dpi=170)
fig.subplots_adjust(left=.18,right=.93,bottom=.245,top=.76)
fig.text(.042,.895,'振幅拟合方法如何影响旋转方向的四阶误差',size=16.4,fontweight='bold')
fig.text(.042,.814,'两天等臂时域    /    60 维投影    /    12 个开发中心逐一留出    /    误差比低于 1 表示优于稠密高斯',size=10,color='#486077')
ax.set_xscale('log')
ticks=[.5,.75,1,2,4,8,16,32]
ax.set_xticks(ticks,labels=['0.5','0.75','1','2','4','8','16','32'])
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.set_xlim(.45,46);ax.set_ylim(-.62,3.57)
ax.axvspan(.45,1,color='#EAF5F4')
ax.grid(axis='x',color='#C9D5DE',alpha=.8,linewidth=.65)
ax.axvline(1,color='#496476',ls='--',lw=1.3)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0,pad=8)
ax.set_yticks([3,2,1,0],labels=['固定轴对角项','轴间混合项','24 个预设投影','8 个自选旋转轴'])
for vals,col,dy,lbl,mark in [(np.sqrt(f/d),'#B64426',.155,'拟合固定轴的对角与混合项','o'),(np.sqrt(g/d),'#007970',-.155,'拟合旋转轴上的逐源四阶量','D')]:
    ax.scatter(vals,np.arange(3,-1,-1)+dy,c=col,s=57,marker=mark,label=lbl,zorder=5)
    for j,vv in enumerate(vals):
        ax.annotate(f'{vv:.3f} ×' if vv<1 else f'{vv:.2f} ×',(vv,3-j+dy),xytext=(10,0),textcoords='offset points',va='center',bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=0.25),color=col,fontsize=10.5)
for y in [.5,1.5,2.5]: ax.axhline(y,color='#C9D5DE',lw=.65)
ax.legend(loc='upper center',bbox_to_anchor=(.708,.956),frameon=True,framealpha=1,edgecolor='#D4DEE6',borderpad=.8,fontsize=10)
ax.set_xlabel('四阶累积量 RMSE 相对于稠密高斯的倍数（对数轴）',labelpad=9)
fig.text(.042,.039,'每折仅用其余 11 个中心选择方向并估计振幅。逐源积分复核了自选轴上的物理值。以上均为开发诊断。',size=9.4,color='#486077')
fig.savefig(out/'targets.png',facecolor='white')
print('NNLS vs axis',np.sqrt(f/d),np.sqrt(g/d))
