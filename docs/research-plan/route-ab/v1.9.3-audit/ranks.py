"""Run from repository root. Compares cuts in the marginal law, not conditional ranks in a solver."""
import numpy as np,sys,csv
from scipy.linalg import cholesky,solve_triangular,svdvals
from pathlib import Path
out=Path(__file__).resolve().parent
P=np.load("results/research/route-b/v191-step04-confirmation/probe-physical.npz")
C=np.load(sys.argv[1])
assert C.shape==(4740,4740)
idx=np.arange(4740).reshape(2,395,6)
ix=idx[:,[0,1,197,198,394]].ravel()
scale=P["scale"]
sub=C[np.ix_(ix,ix)]/scale[:,None]/scale
print('anchor relative residual',np.linalg.norm(sub-P['covariance'][0])/np.linalg.norm(P['covariance'][0]),flush=True)
np.testing.assert_allclose(sub,P['covariance'][0],atol=1e-10,rtol=1e-10)
s=np.sqrt(C.diagonal())
C=C/s[:,None]/s
def result(a,b):
    a=a.ravel()
    b=b.ravel()
    L=cholesky(C[np.ix_(a,a)],lower=True)
    R=cholesky(C[np.ix_(b,b)],lower=True)
    x=solve_triangular(L,C[np.ix_(a,b)],lower=True)
    rho=svdvals(solve_triangular(R,x.T,lower=True))
    assert rho[0]<1
    # KL of discarding all pairs except the r leading canonical modes.
    losses=np.r_[np.cumsum(-.5*np.log1p(-rho[::-1]**2))[::-1],0.]
    rank=lambda tol: int(np.count_nonzero(losses>tol))
    return len(a),len(b),rho[0],losses[0],rank(.1),rank(.01),rank(.001),losses[min(18,len(rho))]
with open(out/'rank_by_cut.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('cut,n_bins,start,skipped,left_dim,right_dim,rho1,KL0,r_0.1,r_0.01,r_0.001,KL18'.split(','))
    def run(label,n,i,skip,a,b):
        row=(label,n,i,skip)+result(a,b)
        w.writerow(row)
        f.flush()
        if n in (5,395):print(row,flush=True)
    for n,starts in [(5,[0]),(16,[0,190,379]),(32,[0,182,363]),(64,[0,166,331]),(128,[0,134,267]),(395,[0])]:
        for i in starts:
            v=idx[:,[0,1,197,198,394]] if n==5 else idx[:,i:i+n]
            run('days',n,i,0,v[0],v[1])
            if n!=5:run('freq',n,i,0,v[:,:n//2],v[:,n//2:])
    for k in (4,28,64):
        run('separated',395,0,k,idx[:,:197-k//2],idx[:,197+k//2:])
    for k in (64,128,256,320):
        run('freq_other_cut',395,0,0,idx[:,:k],idx[:,k:])
