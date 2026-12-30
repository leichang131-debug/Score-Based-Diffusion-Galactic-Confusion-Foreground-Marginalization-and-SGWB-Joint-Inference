"""Standalone FP64 microbenchmark with deterministic synthetic input, no physical draws.
This is a Linux-style NumPy expression tested on the current host, not the A800 job.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import numpy as np, scipy, sys, platform, json, csv, time, math, statistics
from scipy.linalg.blas import dsyrk
from pathlib import Path
print(platform.system(),platform.machine(),sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__, 'thread limit requested 1')
def bench(n,k):
    rows=np.arange(n,dtype=np.float64)[:,None]
    cols=np.arange(k,dtype=np.float64)[None,:]
    mat=np.asfortranarray((np.sin(rows*.13+cols*.24)**2+1.e-6)*np.exp2(-(rows%26)))
    mat[0]=2.**-27
    a=np.empty((n,n),order='F'); scratch=np.empty_like(a)
    data=[]
    def base():
        a[:] += np.triu(mat@mat.T)
    def explicit():
        tile=dsyrk(1.,mat,beta=0.,c=scratch,lower=0,overwrite_c=1)
        for j in range(n):a[:j+1,j]+=tile[:j+1,j]
    methods=[('numpy-triu',base),('dsyrk-add-upper',explicit)]
    idx=[(j,l) for j in (0,10,n//2,n-1) for l in (0,10,n//2,n-1) if l>=j]
    reference=[math.fsum(float(x)*float(y) for x,y in zip(mat[j],mat[l])) for j,l in idx]
    for iteration in range(4):
        for name,func in methods[::(1 if iteration%2==0 else -1)]:
            a.fill(0.)
            a[0,0]=1.
            t=time.perf_counter();func();elapsed=time.perf_counter()-t
            assert a[0,0]==1.+k*2.**-54 and a[-1,0]==0.
            error=max(abs(a[j,l]-y)/y for (j,l),y in zip(idx,reference) if l!=0)
            assert error<1e-10
            if iteration:data.append(dict(n=n,k=k,method=name,repeat=iteration,wall_seconds=elapsed,spot_rel_error=error))
    med=[statistics.median(r['wall_seconds'] for r in data if r['method']==name) for name,_ in methods]
    print(n,k,med,"relative speed",med[0]/med[1],flush=True)
    return data
records=[]
for n,k in [(2514,72),(3756,448),(4740,2048)]:
    records.extend(bench(n,k))
with (Path(sys.argv[1])/'local_kernel_times.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
