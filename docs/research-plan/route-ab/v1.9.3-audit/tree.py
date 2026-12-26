"""Dense diagnostic of a recursive factorization. Deliberately materializes all blocks.
Each child provides a whitening action for its approximate covariance; do not assume
that the inherited sibling coupling remains contractive. No clipping or jitter.
"""
import time,sys,csv
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular,svd
out=Path(__file__).resolve().parent
ka=np.load('results/research/route-b/p66-tdcii-lc54/known-answer.npz')
ix=np.arange(4740).reshape(2,395,6).transpose(1,0,2).ravel()
Y=ka['G_observations'][:,ix].T
class Breakdown(ValueError): pass
def tree(C,k,leaf,stats,level=0):
    n=len(C)
    if n<=12*leaf:
        L=cholesky(C,lower=True)
        def white(rhs):return solve_triangular(L,rhs,lower=True,check_finite=False)
        return white,np.log(L.diagonal()).sum()
    m=12*(n//24)
    left,l=tree(C[:m,:m],k,leaf,stats,level+1)
    right,r=tree(C[m:,m:],k,leaf,stats,level+1)
    X=right(left(C[:m,m:]).T).T
    u,s,vt=svd(X,full_matrices=False,check_finite=False)
    stats.append((level,n,s[0],s[k] if len(s)>k else 0.))
    if s[0]>=1.:raise Breakdown
    u,s,vt=u[:,:k],s[:k],vt[:k]
    plus=((1+s)**(-.5)-1)[:,None]*.5
    minus=((1-s)**(-.5)-1)[:,None]*.5
    def white(rhs):
        a,b=left(rhs[:m]),right(rhs[m:])
        p,q=u.T@a,vt@b
        h,j=plus*(p+q),minus*(p-q)
        return np.vstack((a+u@(h+j),b+vt.T@(h-j)))
    return white,l+r+.5*np.log1p(-s**2).sum()
def run(folder):
    with open(out/'tree_nodes.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('leaf,rank,index,max_rho,iterations_completed,abs_logL_error,elapsed_s'.split(','))
        table={}
        for i in [25,19,20,21,22,23,24]:
            fn=folder/f'far-{i}.npy'
            for _ in range(150):
                if fn.is_file() and fn.stat().st_size>=4740**2*8+128:break
                time.sleep(1)
            C=np.load(fn)[np.ix_(ix,ix)]
            sd=np.sqrt(C.diagonal())
            C=C/sd[:,None]/sd
            pref=1580*np.log(6)-2370*np.log(2*np.pi)-np.log(sd).sum()
            for k in [24,48,96]:
                stats=[];t=time.perf_counter()
                try:
                    op,ld=tree(C,k,32,stats)
                    e=pref-ld-.5*(op(Y/sd[:,None])**2).sum(0)-ka['full_reference'][i]
                    val=float(abs(e).max())
                    table[k,i]=e
                except Breakdown:
                    val='nonpositive'
                row=(32,k,i,max(a[2] for a in stats),len(stats),val,time.perf_counter()-t)
                w.writerow(row);f.flush();print(row,flush=True)
    with open(out/'tree_pairs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('rank,points,n_observations,comparisons,max_delta_logL,rms_delta_logL'.split(','))
        for k in [24,48,96]:
            if not all((k,i) in table for i in range(19,26)):
                w.writerow([k,7,64,0,'incomplete','incomplete']);continue
            a,b=np.triu_indices(7,1)
            E=np.stack([table[k,i] for i in range(19,26)])
            gap=E[a]-E[b]
            w.writerow([k,7,64,gap.size,np.max(abs(gap)),np.sqrt(np.mean(gap**2))])
        for mode in ['within_day_dense','radius_128','proper_dense']:
            E=(ka['full_'+mode]-ka['full_reference'])[19:26]
            a,b=np.triu_indices(len(E),1)
            gap=E[a]-E[b]
            w.writerow([mode,7,64,gap.size,np.max(abs(gap)),np.sqrt(np.mean(gap**2))])
if __name__=='__main__':run(Path(sys.argv[1]))
