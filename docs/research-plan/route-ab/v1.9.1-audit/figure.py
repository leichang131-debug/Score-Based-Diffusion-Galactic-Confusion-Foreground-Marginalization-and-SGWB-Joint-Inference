"""Summary figure of the 12 leave-one-center-out folds."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter
from pathlib import Path
out=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Hiragino Sans GB','mathtext.fontset':'stix','axes.unicode_minus':False,
                     'font.size':11,'axes.labelcolor':'#263D52','text.color':'#132F46','xtick.color':'#435D71','ytick.color':'#435D71'})
q=np.genfromtxt(out/'loo.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
v=np.genfromtxt(out/'own_axes.csv',delimiter=',',names=True)
def mse(s):
    h=q[q['method']==s]
    return np.array([h[n] for n in ['diag_mse','mixed_mse','projection_mse']])
x=v['phys_abs_k4'].reshape(12,8)
y=v['rot_abs_k4'].reshape(12,8)
err=np.vstack((mse('rotated'),np.mean((y-x)**2,1)))
ref=np.vstack((mse('dense'),np.mean(x**2,1)))
ratio=np.sqrt(err.mean(1)/ref.mean(1))
fig,ax=plt.subplots(figsize=(10,4.6),dpi=175)
fig.subplots_adjust(left=.19,right=.89,bottom=.24,top=.75)
fig.text(.045,.893,'旋转八方向的四阶误差取决于检查方向',size=17,fontweight='bold')
fig.text(.045,.80,'两天等臂时域，60 维投影    /    12 个开发中心逐一留出    /    圆点为各中心，菱形为合并 RMSE 比',size=10.3,color='#466379')
ax.set_xscale('log')
ticks=[.1,.3,1,3,10,30,100,300]
ax.set_xticks(ticks,labels=['0.1','0.3','1','3','10','30','100','300'])
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.set_xlim(.085,520)
ax.set_ylim(-.55,3.55)
ax.axvspan(.085,1,color='#F0F8F7')
ax.grid(axis='x',color='#C9D5DE',alpha=.8,linewidth=.65)
ax.axvline(1,color='#496476',ls='--',lw=1.3)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0,pad=8)
ax.set_yticks([3,2,1,0],labels=['60 个固定对角','1,770 个混合项','24 个预设投影','8 个自选旋转轴'])
for j,row in enumerate(np.sqrt(err/ref)):
    idx=3-j
    col='#087D73' if j<3 else '#BE492B'
    ax.scatter(np.sort(row),idx+np.tile([.125,-.125,0],4),c=col,alpha=.52,s=24,edgecolor='none')
    ax.scatter(ratio[j],idx,marker='D',s=76,c=col,ec='white',lw=1,zorder=5)
    ax.text(1.012,idx,f'{ratio[j]:.2f} ×',transform=ax.get_yaxis_transform(),color=col,va='center',fontweight='bold')
ax.set_xlabel('相对于稠密高斯的四阶 RMSE 倍数（对数轴，低于 1 表示改善）',labelpad=8)
fig.text(.045,.043,'每折只用其余 11 个中心选轴和拟合振幅。自选轴用逐源相位积分复核。结果仅用于开发诊断。',size=9.4,color='#496476')
fig.savefig(out/'rotation.png',facecolor='white')
