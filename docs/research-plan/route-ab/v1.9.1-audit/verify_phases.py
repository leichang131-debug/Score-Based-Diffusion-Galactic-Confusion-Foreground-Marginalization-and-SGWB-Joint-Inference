"""Direct deterministic eight-phase check of audit_dev.py, all 12 dev centers."""
import runpy, json, csv
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
out=Path(__file__).resolve().parent
r=runpy.run_path("docs/research-plan/route-ab/v1.9-audit/tdcii-review-physical.py")
sc=runpy.run_path('scripts/research/route-b/verify-tdcii-v19-step02.py')
J=r['J']
ctx=runpy.run_path("scripts/research/route-b/run-tdcii-p6-pn.py")['load_context'](point_index=1)
kernel=dict(np.load(sc['KERNEL']))
fn=r['R']['covariance_kernel'](kernel)
B=r['R']['bases']()
pr=r['read'](r['BASE']/'p66-tdcii-lc58-prep/confirmation-plan.json')
dirs=np.asarray(pr['directions'])
pos=np.array(pr['coordinate_positions'])
batches=list(r['sources'](ctx,kernel,pos))
assert sum(len(pair[-1]) for pair in batches)==126308
print('source replay',pos)
def load(p):
    with (out/p).open() as f: return list(csv.DictReader(f))
ax=load('own_axes.csv')
sv=load('score_variances.csv')
dev=np.load(r['BASE']/'v19-step02/development-cumulants.npz')
K=dev['physical_dev']
errs=[];rows=[]
for i,t in enumerate(dev['dev_centers']):
    D=np.delete(K,i,axis=0)
    m=D.mean(0)
    U=np.linalg.eigh(-m)[1][:,::-1][:,:8]
    f=J.covariance_factor(fn(t))
    T=J.whiten_rows(np.eye(60),f)@B
    w=sc['weights'](kernel,t)
    h=1e-5
    A=np.stack([B.T@J.whiten_covariance((fn(t+h*v)-fn(t-h*v))/(2*h),*f)@B for v in dirs])
    # Four half-circle nodes plus their negatives are eight equally weighted phases.
    total=np.zeros(3)
    c4=np.zeros(8);c6=np.zeros(8)
    for band,cols,co,si in batches:
        x=co@(T[cols]*w[band]);y=si@(T[cols]*w[band])
        r2=np.zeros((len(x),8));r4=r2.copy();r6=r2.copy()
        for value in (x,(x+y)/np.sqrt(2.),y,(y-x)/np.sqrt(2.)):
            raw=(value@U)**2
            r2+=raw/4;r4+=raw**2/4;r6+=raw**3/4
            for j,P in enumerate(A):
                total[j]+=np.sum(np.sum((value@P)*value,axis=1)**2)/16
        c4+=np.sum(r4-3*r2**2,axis=0)
        c6+=np.sum(r6-15*r4*r2+30*r2**3,axis=0)
    fold=ax[i*8:i*8+8]
    other=sv[i*11:i*11+3]
    k4err=max(abs(c4+np.array([float(z['phys_abs_k4']) for z in fold])))
    k6err=max(abs(c6-np.array([float(z['phys_k6']) for z in fold])))
    scoreerr=max(abs(1+total/np.array([float(z['phys_minus_D']) for z in other])))
    rows.append([i,float(k4err),float(k6err),float(scoreerr)])
    print(rows[-1])
assert max(e[1] for e in rows)<1e-12 and max(e[2] for e in rows)<1e-12 and max(e[3] for e in rows)<1e-7
(out/'quadrature.json').write_text(json.dumps(dict(keys=['dev_center','max_abs_k4_error','max_abs_k6_error','max_relative_score_variance_delta_error_3_registered_directions'],rows=rows),indent=2)+'\n')
