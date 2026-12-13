"""Exploratory LC2/LC3 recalculation on fixed public matrices (no sampler or fitting).
Run from repo root with the P6 environment and PYTHONPATH=src.
Usage: python docs/research-plan/route-ab/v1.8-exploratory/recompute.py --output /path/to/new_directory
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
import runpy
import json

if not __debug__:
    raise RuntimeError('Verification requires Python assertions enabled.')

root = Path.cwd()
sys.path.insert(0, str(root/'src'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
dest = parser.parse_args().output
if dest.exists():
    raise FileExistsError(dest)

def save_csv(name, rows):
    with (dest/name).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

# Canonical G-star, A-matched and strict B marginals in the LC3 coordinate system.
v=runpy.run_path("scripts/research/route-b/verify-tdcii-p66-lc3.py")
out=v['RESULTS']/'p66-tdcii-lc3'
cfg=v['read'](v['CONFIG'])
center,means,cov=v['contract'](out,cfg)
for file,meta,field in [('models','models','archive_sha256'),('simulator-moments','simulator','moments_archive_sha256'),('confirmation','confirmation-cohort','archive_sha256')]:
    assert v['digest'](out/(file+'.npz'))==v['read'](out/(meta+'.json'))[field]
h=cfg['h']*cfg['primary_level']
sym=lambda A: (A+A.swapaxes(-1,-2))/2
# If z~N(0,I), log q is a + b'z + z'Mz. Its variance is b'b + 2||M||_F^2.
def gaussian(m,C):
    P=np.linalg.inv(sym(C))
    u=P@m
    return -.5*(np.linalg.slogdet(C)[1]+m@u),u,-.5*P
def slope(m,C):
    return tuple((p-n)/(2*h) for p,n in zip(gaussian(m[1],C[1]),gaussian(m[0],C[0])))
def avg(t): return t[0]+np.trace(t[2])
def diff(s,g):return tuple(x-y for x,y in zip(s,g))
def var(e):return e[1]@e[1]+2*np.sum(sym(e[2])**2)
def vec(s,y):return s[0]+(y@s[1])+np.sum((y@s[2])*y,axis=-1)
def kl(C,m,Q):
    return .5*(np.linalg.slogdet(Q)[1]-np.linalg.slogdet(C)[1]+np.trace(np.linalg.solve(Q,C))+m@np.linalg.solve(Q,m)-len(m))
items=[]
with np.load(out/'confirmation.npz') as f:
 for c in range(4):
    z=center[c]
    sc=np.sqrt(z.diagonal())
    W=np.linalg.inv(np.linalg.cholesky(sym(z/sc[:,None]/sc[None,:])))/sc[None,:]
    y=f['states_'+str(c)]@W.T
    logs=f['loglike_'+str(c)]
    for j in range(3):
        def local(i):
            return means[c,j,1,:,i]@W.T, sym(W@cov[c,j,1,:,i]@W.T)
        g0,G=local(0)
        oracle=slope(g0,G)
        for i in [1,2,3]:
            m,Q=local(i)
            s=slope(m,Q)
            np.testing.assert_allclose(vec(s,y),(logs[j,1,1,i]-logs[j,1,0,i])/(2*h),atol=1e-6,rtol=0)
            # Replace the center distribution with exact G, retaining only local derivatives.
            ma=(m[1]-m[0])/2
            Qa=(Q[1]-Q[0])/2
            A=np.stack([np.eye(60)-Qa,np.eye(60)+Qa])
            assert np.linalg.eigvalsh(A).min()>0
            M=np.stack([-ma,ma])
            row=dict(center=cfg['centers'][c][0],direction=cfg['direction_names'][j],model=cfg['model_names'][i],kl_minus=kl(G[0],m[0],Q[0]),kl_plus=kl(G[1],m[1],Q[1]))
            for key, t in dict(raw=s,zero_mean=slope(0*m,Q),anchor=slope(M,A),anchor_zero_mean=slope(0*M,A),oracle_cov=slope(m,G)).items():
                e=diff(t,oracle)
                row[key+'_mean']=avg(t)
                row[key+'_bias']=avg(e)
                row[key+'_centered']=np.sqrt(var(e))
                row[key+'_rmse']=np.sqrt(avg(e)**2+var(e))
                row[key+'_empG'],row[key+'_empP_vs_G']=np.sqrt((vec(e,y)**2).mean(axis=1))
            row['true_rms']=np.sqrt(avg(oracle)**2+var(oracle))
            items.append(row)
def rms(rows,k):
    return np.sqrt(np.mean([r[k]**2 for r in rows]))
for model in cfg['model_names'][1:]:
    group=[r for r in items if r['model']==model]
    K=[r[k] for r in group for k in ['kl_minus','kl_plus']]
    print(model, 'KL',np.median(K),np.min(K),np.max(K))
    print('truth shifts', [(round(r['raw_mean'],4),round(r['zero_mean_mean'],4)) for r in group[:3]])
    print('n abs after zero >.5', sum(abs(r['zero_mean_mean'])>.5 for r in group))
    for dr in ['all',*cfg['direction_names']]:
        b=[r for r in group if dr=='all' or r['direction']==dr]
        print(dr, {k:round(rms(b,k),4) for k in ['raw_rmse','raw_centered','zero_mean_rmse','anchor_rmse','anchor_zero_mean_rmse','oracle_cov_rmse','true_rms','anchor_empG','anchor_empP_vs_G']})
    print("n worse",sum(r['anchor_rmse']>r['raw_rmse'] for r in group))

# Latent-phase label scale from complete-data Fisher information.

from scipy.linalg import block_diag
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.physics.foreground import target_band_power
from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
T=block_diag(*([block_diag(XYZ_BASIS,-XYZ_BASIS)]*10))[:,np.argsort(np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel())]
cache=v['RESULTS'].parent/'route-a/p3-tdcii-correlated/finite-window-cache.npz'
assert v['digest'](cache)==v['read'](out/'simulator.json')['p3_cache_sha256']
with np.load(cache) as f:
 D=T@complex_to_real(f['galactic_left'], f['galactic_pseudo'])@T.T
 edges,bands,powers,H,f0=(f[k] for k in ['band_edges_hz','populated_band_indices','uncut_catalogue_power','hubble_si','reference_frequency_hz'])
with np.load(out/'simulator-moments.npz') as f:
    components=sym(T@f['center_cov']@T.T)
    centers=f['centers']
    st=f['stencil']
def weight(t):
    return np.sqrt(target_band_power(edges,t[2:6],H,f0)[bands]/powers)
def inverse_root(z):
    sc=np.sqrt(z.diagonal())
    return np.linalg.inv(np.linalg.cholesky(sym(z/sc[:,None]/sc[None,:])))/sc[None,:]
label=[]
for c,theta in enumerate(centers):
    Cg=components[c,0]
    Cn=components[c,1:].sum(axis=0)
    C=Cn+Cg
    W=inverse_root(C)
    V=inverse_root(Cn)
    np.testing.assert_allclose(W@C@W.T,np.eye(60),atol=1.e-7)
    np.testing.assert_allclose(W@(np.einsum('b,bij->ij',weight(theta)**2,D)-Cg)@W.T,0,atol=1.e-7)
    for j in range(3):
        rec={'center':cfg['centers'][c][0],'direction':cfg['direction_names'][j]}
        for level in [0,1]:
            a,b=st[c,j,level]
            step=2*cfg["h"]*cfg["finite_difference_levels"][level]
            deriv=sym((cov[c,j,level,1,0]-cov[c,j,level,0,0])/step)
            if j==0:
                dB=(weight(b)-weight(a))/step
                B=np.einsum("b,bij->ij",dB**2,D)
                joint=np.trace(V@B@V.T)
            else:
                joint=0.5*np.sum((V@deriv@V.T)**2)
            gauss=0.5*np.sum((W@deriv@W.T)**2)
            rec['joint_sd_'+str(level)]=np.sqrt(joint)
            rec['G_sd_'+str(level)]=np.sqrt(gauss)
            rec['joint_vs_G_'+str(level)]=np.sqrt(joint/gauss)
        label.append(rec)
        print(c,j,'joint_sd,Gsd,ratio,h_ratio',*[round(rec[k],6) for k in ['joint_sd_1','G_sd_1','joint_vs_G_1','joint_vs_G_0']])

# Factorized Gaussian controls keep exact within-block moments and drop between-block moments.

day,bin_idx,feat=np.indices((2,5,6)).reshape(3,-1)
group=np.array([0,0,1,1,2])[bin_idx]
block=lambda x:(x[:,None]==x[None,:])
def proper(C):
    J=block_diag(*([np.kron([[0.,-1.],[1.,0.]],np.eye(3))]*10))
    return (C+J@C@J.T)/2
masks={'same_day_bin':block(day*5+bin_idx),'same_bin':block(bin_idx),'same_day':block(day),'same_day_group':block(day*3+group),'both_days_group':block(group),'proper_all':None}
structures=[]
for c in range(4):
    W=inverse_root(center[c])
    for j in range(3):
        X=sym(cov[c,j,1,:,0])
        G=sym(W@X@W.T)
        m=np.zeros((2,60))
        score0=slope(m,G)
        for k,mask in masks.items():
            Q=sym(W@(proper(X) if mask is None else X*mask)@W.T)
            np.linalg.cholesky(Q)
            e=diff(slope(m,Q),score0)
            structures.append(dict(center=cfg['centers'][c][0],direction=cfg['direction_names'][j],model=k,kl_minus=kl(G[0],m[0],Q[0]),kl_plus=kl(G[1],m[1],Q[1]),bias=avg(e),rmse=np.sqrt(var(e)+avg(e)**2)))
for k in masks:
    g=[i for i in structures if i['model']==k]
    print(k, "median KL",np.median([r[n] for r in g for n in ['kl_minus','kl_plus']]), "rmse",rms(g,"rmse"),"maxAbsBias", max(abs(r['bias']) for r in g))

# Fixed 000001 G/P, all 300 pair differences among the registered LC2 grid locations.

lc2=out.parent/'p66-tdcii-lc2'
assert v['digest'](lc2/'oracle.npz')==cfg['lc2_oracle_sha256']
physical=v['read'](lc2/'physical.json')
with np.load(lc2/'oracle.npz') as f:
    allC=sym(T@f['components'].sum(axis=1)@T.T)
    names=list(f['names'])
def ld(x,C):
    R=inverse_root(C)
    return -.5*(60*np.log(2*np.pi)+np.sum((R@x)**2)) + np.linalg.slogdet(R)[1]+np.linalg.slogdet(T)[1]
pairs=[]
for law in ['G','P']:
    raw=out.parent/'p66-tdcii'/'observation'/(law+'-A-matched.npz')
    with np.load(raw) as f:
        x=f['fft_xyz'][:,cfg['positions']].ravel()
        x=T@np.r_[x.real,x.imag]
    base=physical["targets"][law+"-B-linear"]['rows']
    gold=np.array([base[n]['G_star']['loglike'] for n in names])
    np.testing.assert_allclose(np.array([ld(x,C) for C in allC]),gold,rtol=0,atol=1.e-6)
    ii,jj=np.triu_indices(len(names),k=1)
    for k in ['A_matched','B0','B1',*masks]:
        if k in masks:
            m=masks[k]
            l=np.array([ld(x,proper(C) if m is None else C*m) for C in allC])
        elif k=='A_matched':
            l=np.array([base[n]['A']['loglike'] for n in names])
        else:
            t=physical["targets"][law+"-B-linear"+("-seed2" if k=="B1" else "")]['rows']
            l=np.array([t[n]['B']['loglike'] for n in names])
        e=l-gold
        rmse=np.mean((e[ii]-e[jj])**2)**.5
        pairs.append(dict(law=law,model=k,rmse=rmse,maximum=np.ptp(e)))
        print(law,k,rmse,np.ptp(e))

# Aggregation is equal-weight over 12 center/direction combinations.
summary=[]
for model in cfg['model_names'][1:]:
    g=[r for r in items if r['model']==model]
    K=np.array([[r['kl_minus'],r['kl_plus']] for r in g])
    K0=np.array([[r['kl_minus'],r['kl_plus']] for r in items if r['model']=='A_matched'])
    summary.append(dict(model=model,kl_median=np.median(K),lower_kl_than_A=int((K<K0).sum()),
        rmse=rms(g,'raw_rmse'),centered_rmse=rms(g,'raw_centered'),
        zero_mean_rmse=rms(g,'zero_mean_rmse'),exceeds_after_zero_mean=sum(abs(r['zero_mean_mean'])>.5 for r in g),
        anchor_rmse=rms(g,'anchor_rmse'),exact_cov_learned_mean_rmse=rms(g,'oracle_cov_rmse')))
structure_summary=[]
for k in masks:
    g=[i for i in structures if i['model']==k]
    structure_summary.append(dict(model=k,kl_median=np.median([r[n] for r in g for n in ['kl_minus','kl_plus']]),
        rmse=rms(g,"rmse"),lc2_observed_g_pair_rmse=next(r['rmse'] for r in pairs if r['law']=='G' and r['model']==k)))
assert all(np.isfinite(val) for table in [summary,structure_summary,items,structures,pairs,label] for rec in table
           for val in rec.values() if not isinstance(val,str))
dest.mkdir(parents=True,exist_ok=False)
for fname,rows in [('summary.csv',summary),('structure_summary.csv',structure_summary),
                   ('score_attribution.csv',items),('covariance_controls.csv',structures),
                   ('lc2_pair_errors.csv',pairs),('joint_teacher_scale.csv',label)]:
    save_csv(fname, rows)
paths=[cache,lc2/'physical.json',lc2/'oracle.npz',out/'models.npz',out/'simulator-moments.npz',
       out/'confirmation.npz',v['CONFIG'],root/'scripts/research/route-b/verify-tdcii-p66-lc3.py',
       *(out.parent/'p66-tdcii'/'observation'/(law+'-A-matched.npz') for law in ('G','P'))]
record=dict(inputs={str(p.relative_to(root)):v['digest'](p) for p in paths},
            numpy=np.__version__, python=sys.version, root_revision='341803b3bc3fc70d6376d86588440780db092213',
            study='exploratory analysis, fixed 60-coordinate projection, not a new acceptance test',
            outputs={p.name:v['digest'](p) for p in sorted(dest.glob('*.csv'))})
(dest/'checksums.json').write_text(json.dumps(record,indent=2)+'\n')
