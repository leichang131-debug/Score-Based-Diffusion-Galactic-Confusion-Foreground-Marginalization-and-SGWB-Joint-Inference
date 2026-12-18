"""Rotation-independent fourth tensor error relative to dense Gaussian.
No fit, new observations, or fourth-order tensor construction.
"""
import numpy as np
from pathlib import Path
import csv
out=Path(__file__).resolve().parent
z=np.load('results/research/route-b/v19-step02/development-cumulants.npz')
k=-z['physical_dev']
ax=np.genfromtxt(out/'own_axes.csv',names=True,delimiter=',')
aa=ax['rot_abs_k4'].reshape(-1,8)
target=ax['phys_abs_k4'].reshape(-1,8)
rows=[]
for i in range(len(k)):
    y=np.delete(np.diagonal(k,axis1=1,axis2=2),i,axis=0)
    s=np.argsort(-(y**2).sum(axis=0))[:8]
    p=k[i].diagonal()
    for label,a,t in [('first8',y.mean(0)[:8],p[:8]),('best8',y.mean(0)[s],p[s]),('rotated',aa[i],target[i])]:
        gain=(a@a-2*a@t)
        # T = -sum of rank-one factors, each of squared fourth-tensor norm 1.
        # ||T||_F <= -tr_2(T) = H by triangle inequality for this physical model.
        h=k[i].sum()
        # Lower bound from the singlets and six permutations of each K_iijj, i<j
        lb=(p@p)+6*np.sum(k[i][np.triu_indices(60,1)]**2)
        assert lb<=h*h
        rlo=np.sqrt(max(0.,1+gain/(h*h if gain>=0 else lb)))
        rows.append({'center':i,'model':label,'excess_frobenius_squared':gain,
                     'model_norm':np.linalg.norm(a),'abs_overlap':a@t,
                     'physical_norm_lb':np.sqrt(lb),'physical_norm_ub':h,
                     'error_ratio_lower_bound':rlo})
with (out/'tensor.csv').open('w',newline='') as f:
    c=csv.DictWriter(f,list(rows[0]));c.writeheader();c.writerows(rows)
for label in ['first8','best8','rotated']:
    scores=np.array([e['excess_frobenius_squared'] for e in rows if e['model']==label])
    print(label,'mean, min, max excess squared norm and folds worse',scores.mean(),scores.min(),scores.max(),sum(scores>0))
print('median NNLS to physical per direction projection ratios', np.median(np.divide(aa,target)))
# Same statistic for old archived models (their tensors are diagonal) at 64 historical centers.
a=np.load("results/research/route-b/v19-step02/cumulants.npz")
for s in range(2):
    m=a['model_eval'][:,s]
    m2=(m*m).sum((1,2));ip=(m*a['physical_eval']).sum((1,2))
    diff=m2-2*ip
    print('old',s,'mean, min, max excess squared norm and centers worse',diff.mean(),diff.min(),diff.max(),(diff>0).sum())
