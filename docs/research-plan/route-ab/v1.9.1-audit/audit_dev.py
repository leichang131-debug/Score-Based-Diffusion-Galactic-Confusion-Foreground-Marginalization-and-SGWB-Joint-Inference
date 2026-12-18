"""Read-only retrospective v1.9 audit. Run in the 97d3937 repository with Triangle.
Only replays the existing dev centers, no new training, confirmation observations or chains.
"""
from pathlib import Path
import runpy, json, hashlib
import numpy as np
from scipy.optimize import nnls
import csv
base=Path('results/research/route-b')
out=Path(__file__).resolve().parent
src=Path('scripts/research/route-b')
api=runpy.run_path(str(src/'verify-tdcii-v19-step02.py'))
l=runpy.run_path(str(src/'run-tdcii-p66-lc57.py'))
J=l['J']
cfg=api['read'](api['CONFIG'])
step1,_=api['input_checks'](cfg)
dev_path=base/'v19-step02/development-cumulants.npz'
assert api['digest'](dev_path)==api['read'](dev_path.with_name('development.json'))['data_sha256']
z=np.load(dev_path)
K=-z['physical_dev']
N=len(K)
d=np.diag_indices(60)
u=np.triu_indices(60,1)
w=z['directions']
mats=[]
fold_rows=[]
methods=['dense','first8','best8','rotated']
for i in range(N):
    # Select and scale on the other 11 only, with equal weights for the two families.
    train=np.delete(K,i,axis=0)
    target=train.mean(0)
    idx=np.argsort(-np.mean(np.diagonal(train,axis1=1,axis2=2)**2,axis=0))[:8]
    eig=np.linalg.eigh(target)[1][:,::-1][:,:8]
    for method,U in zip(methods,[np.zeros((60,8)),np.eye(60)[:,:8],np.eye(60)[:,idx],eig]):
        V=U**2
        A=[];b=[]
        for pair in [d,u]:
            s=np.sqrt(np.mean(np.sum(train[:,pair[0],pair[1]]**2,axis=1)))
            A.append(V[pair[0]]*V[pair[1]]/s)
            b.append(target[pair]/s)
        a=nnls(np.vstack(A),np.hstack(b))[0] if method!='dense' else np.zeros(8)
        assert np.all(a>=0) and a.max()<.97**4
        diff=(V*a)@V.T-K[i]
        alt=(w@U)**4@a+z['physical_extra_dev'][i]
        fold_rows.append(dict(center=i,method=method,diag_mse=np.mean(diff[d]**2),
                             mixed_mse=np.mean(diff[u]**2),projection_mse=np.mean(alt**2)))
        if method=='rotated':
            mats.append((U,a))
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
save('loo.csv',fold_rows)
for m in methods:
    sub=[list(t.values())[2:] for t in fold_rows if t['method']==m]
    print(m,np.sqrt(np.mean(sub,axis=0)),np.sum(np.array(sub)<np.array([list(t.values())[2:] for t in fold_rows if t['method']=='dense']),axis=0),flush=True)
# Rebuild physical coefficients with the registered phases for the two identity checks only.
ctx=runpy.run_path(str(src/'run-tdcii-p6-pn.py'))['load_context'](point_index=1)
kernel=dict(np.load(api['KERNEL']))
fn=l['covariance_kernel'](kernel)
basis=l['bases']()
reg=api['read'](base/'p66-tdcii-lc58-prep/confirmation-plan.json')
positions=np.asarray(api['read'](api['STAGE01']['PROTOCOL'])['observation']['positions'])
batches,gram,s_err,g_err=api['library'](ctx,kernel,positions,step1,cfg['engineering'])
print('projection replay and Gram errors',s_err,g_err,flush=True)
labels=reg['direction_names']+['AST_amp','AST_slope','SW_amp','SW_peak']
names=labels+['nuisance_projected_'+s for s in labels[3:]]
width=np.ptp(cfg['design']['bounds_code'],axis=1)
directions=np.vstack((reg['directions'],np.diag(width)[6:]))
def tangent(theta,tw,h):
    def A(v):
        c=(fn(theta+h*v)-fn(theta-h*v))/(2*h)
        a=tw.T@c@tw
        return (a+a.T)*.5
    baseA=np.stack([A(v) for v in directions])
    # Remove the span of the two instrument and four galactic tangents.
    design=np.stack([A(v).ravel() for v in np.diag(width)[:6]]).T
    sgwb=baseA[3:].reshape(4,-1).T
    shifted=sgwb-design@np.linalg.lstsq(design,sgwb,rcond=1.e-12)[0]
    return np.vstack([baseA,shifted.T.reshape(-1,60,60)])
def stat(x,y,A):
    ax=x@A
    ay=y@A
    xx=(x*ax).sum(1); yy=(y*ay).sum(1); xy=(y*ax).sum(1)
    return np.sum((xx+yy)**2+2*(xx**2+yy**2+2*xy**2))/32.
axes=[]; score=[]; errors=[]
for i,(theta,(U,a)) in enumerate(zip(z['dev_centers'],mats,strict=True)):
    tw=J.whiten_rows(np.eye(60),J.covariance_factor(fn(theta)))@basis
    weights=api['weights'](kernel,theta)
    At=tangent(theta,tw,1.e-5)
    At2=tangent(theta,tw,5.e-6)
    rel=np.linalg.norm(At-At2,axis=(1,2))/np.linalg.norm(At,axis=(1,2))
    ratios=np.zeros(len(names))
    moment4=np.zeros(8);moment6=np.zeros(8)
    accK=np.zeros((60,60))
    # Work in small batches with active columns only.
    for band,cols,co,si in batches:
        T=tw[cols]*weights[band]
        x,y=co@T,si@T
        accK-=api['moments'](x,y)[0]
        s=.5*((x@U)**2+(y@U)**2)
        moment4+=1.5*(s**2).sum(axis=0)
        moment6+=10*(s**3).sum(axis=0)
        for h,A in enumerate(At):
            ratios[h]+=stat(x,y,A)
    error=np.max(np.abs(accK-K[i]))
    assert error<1.e-12
    errors.append(error)
    for j in range(8):
        axes.append(dict(center=i,axis=j+1,phys_abs_k4=moment4[j],rot_abs_k4=a[j],
                         ratio4=a[j]/moment4[j],phys_k6=moment6[j],rot_k6=8*a[j]**1.5,
                         matched4_ratio6=8*moment4[j]**1.5/moment6[j]))
    for j,A in enumerate(At):
        vf=.5*(A*A).sum()
        vv=.25*(a*np.diag(U.T@A@U)**2).sum()
        score.append(dict(center=i,direction=names[j],variance_D=vf,phys_minus_D=-ratios[j],
                          relative_reduction_physical=ratios[j]/vf,relative_reduction_rot=vv/vf,
                          relative_step_change=rel[j]))
    print('verified center',i,flush=True)
save('own_axes.csv',axes)
save('score_variances.csv',score)
print('K replay max error',max(errors))
a4=np.array([x['rot_abs_k4'] for x in axes]);p4=np.array([x['phys_abs_k4'] for x in axes])
print('own rms D/rot',np.sqrt(np.mean(p4**2)),np.sqrt(np.mean((a4-p4)**2)), 'rot-worse',sum(np.abs(a4-p4)>p4))
print('own k4 ratios',np.quantile(a4/p4,[0,.25,.5,.75,1]),'matched6',np.quantile([x['matched4_ratio6'] for x in axes],[0,.5,1]))
for lab in names:
    ss=[t for t in score if t['direction']==lab]
    print(lab,'percent decrease median/min/max; maximum step sensitivity')
    for field in ('relative_reduction_physical','relative_reduction_rot'):
        print(field,np.quantile([t[field]*100 for t in ss],[.5,0,1]))
    print(max(t['relative_step_change'] for t in ss))
