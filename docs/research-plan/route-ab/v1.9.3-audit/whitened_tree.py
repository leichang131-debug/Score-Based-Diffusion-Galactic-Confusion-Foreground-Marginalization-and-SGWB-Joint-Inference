"""A fixed change of basis along frequency per day, coordinate and channel. Development only."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular,cholesky
from tree import ka,Y,out,ix,tree,Breakdown
anchor=np.load(sys.argv[1])[np.ix_(ix,ix)]
folder=Path(sys.argv[2])
groups=np.arange(4740).reshape(-1,12).T
L=[cholesky(anchor[np.ix_(g,g)],lower=True) for g in groups]
def whiten(R):
    X=np.empty_like(R)
    for g,l in zip(groups,L):
        X[g]=solve_triangular(l,R[g],lower=True)
    return X
pref=1580*np.log(6)-2370*np.log(2*np.pi)-sum(np.log(l.diagonal()).sum() for l in L)
YY=whiten(Y)
vals={}
with open(out/'fixed_nodes.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('leaf,rank,index,max_rho,iterations_completed,abs_logL_error,local_dense_check'.split(','))
    for i in (25,19,20,21,22,23,24):
        C=np.load(folder/f'far-{i}.npy')[np.ix_(ix,ix)]
        C=whiten(whiten(C).T)
        C=(C+C.T)/2
        A=cholesky(C,lower=True)
        check=max(abs(pref-np.log(A.diagonal()).sum()-.5*(solve_triangular(A,YY,lower=True)**2).sum(0)-ka['full_reference'][i]))
        assert check<.001
        for k in (24,48,96):
            stats=[]
            try:
                op,ld=tree(C,k,32,stats)
                e=pref-ld-.5*(op(YY)**2).sum(0)-ka['full_reference'][i]
                val=max(abs(e));vals[k,i]=e
            except Breakdown:
                val='nonpositive'
            row=(32,k,i,max(a[2] for a in stats),len(stats),val,check)
            w.writerow(row); f.flush(); print(row,flush=True)
with open(out/'fixed_pairs.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('rank,points,n_observations,comparisons,max_delta_logL,rms_delta_logL'.split(','))
    for k in (24,48,96):
        if not all((k,i) in vals for i in range(19,26)):
            w.writerow([k,7,64,0,'incomplete','incomplete']);continue
        a,b=np.triu_indices(7,1)
        E=np.stack([vals[k,i] for i in range(19,26)])
        gap=E[a]-E[b]
        w.writerow([k,7,64,gap.size,np.max(abs(gap)),np.sqrt(np.mean(gap**2))])
