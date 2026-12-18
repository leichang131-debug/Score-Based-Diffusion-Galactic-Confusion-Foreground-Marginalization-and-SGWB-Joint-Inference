"""Exploratory leave-one-out counterproposal on dev only.
Use precisely the same rotation as the unconstrained NNLS fit. Each coefficient
is the mean magnitude of physical kappa4 on that axis over the 11 in-fold centers.
"""
import json,csv,runpy
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
api=runpy.run_path('scripts/research/route-b/verify-tdcii-v19-step02.py')
lc=runpy.run_path('scripts/research/route-b/run-tdcii-p66-lc57.py')
J=lc['J']
base=api['ROOT']
cfg=api['read'](api['CONFIG'])
step1,_=api['input_checks'](cfg)
dev=np.load(base/'v19-step02/development-cumulants.npz')
K=-dev['physical_dev']
N=len(K)
rot=[np.linalg.eigh(np.delete(K,i,axis=0).mean(axis=0))[1][:,::-1][:,:8] for i in range(N)]
all_u=np.concatenate(rot,axis=1)
ctx=runpy.run_path('scripts/research/route-b/run-tdcii-p6-pn.py')['load_context'](point_index=1)
kernel=dict(np.load(api['KERNEL']))
fn=lc['covariance_kernel'](kernel)
B=lc['bases']()
pos=np.asarray(api['read'](api['STAGE01']['PROTOCOL'])['observation']['positions'])
batches,_,_,_=api['library'](ctx,kernel,pos,step1,cfg['engineering'])
# All contractions produced together. Only training rows may contribute to coefficients for a fold.
proj=np.zeros((N,N,8))
for j,theta in enumerate(dev['dev_centers']):
    tw=J.whiten_rows(np.eye(60),J.covariance_factor(fn(theta)))@B@all_u
    ws=api['weights'](kernel,theta)
    for band,cols,co,si in batches:
        T=tw[cols]*ws[band]
        var=((co@T)**2+(si@T)**2)*.5
        proj[j]+=1.5*np.sum(var**2,axis=0).reshape(N,8)
check=np.genfromtxt(out/'own_axes.csv',names=True,delimiter=',')
rows=[]
for i,U in enumerate(rot):
    a=np.delete(proj[:,i],i,axis=0).mean(axis=0)
    assert np.all(a>=0) and a.max()<.97**4
    k=proj[i,i]
    np.testing.assert_allclose(k,check['phys_abs_k4'].reshape(-1,8)[i],atol=1e-12,rtol=1e-8)
    err=(U**2*a)@(U**2).T-K[i]
    extra=((dev['directions']@U)**4)@a+dev['physical_extra_dev'][i]
    rows.append(dict(center=i,diag_mse=np.mean(np.diag(err)**2),mixed_mse=np.mean(err[np.triu_indices(60,1)]**2),
                     projection_mse=np.mean(extra**2),own_mse=np.mean((a-k)**2),own_D_mse=np.mean(k**2),
                     tensor_excess=a@a-2*a@k))
def avg(key): return np.mean([e[key] for e in rows])
print('diag mixed projection own RMSE and own ratio', [np.sqrt(avg(k)) for k in ('diag_mse','mixed_mse','projection_mse','own_mse')],np.sqrt(avg('own_mse')/avg('own_D_mse')))
print('mean tensor excess, worse count',avg('tensor_excess'),sum(e['tensor_excess']>0 for e in rows))
with (out/'fit_contracted.csv').open('w',newline='') as fp:
    writer=csv.DictWriter(fp,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
