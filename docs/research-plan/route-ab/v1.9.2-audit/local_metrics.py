"""Existing arrays only, no drawing of random numbers."""
import numpy as np
from pathlib import Path
r=Path("results/research/route-b")
z=np.load(r/"v191-step03-extrapolation/moment-diagnostics.npz")
m=z['stratum_index']==2
q=z['gram_quadratic'][m]; p=z['reference_inner_products'][m]
print('min AST log amplitude, 03',z['theta'][:,6].min())
bad=q>2*p
print('intersection stratum n, both single counts, common count and best scalar medians',len(q),bad.sum(0),bad.all(1).sum(),np.median((p/q)[bad.all(1)],axis=0))
for k in range(8):
    i=z['stratum_index']==k
    a=z['physical_k6'][i,:24]
    b=z['candidate_k6'][i,:,:24]
    print('sixth ratio RMSE vs D', k, np.sqrt(((b-a[:,None,:])**2).mean((0,2))/(a*a).mean()))
z=np.load(r/'v191-step04-confirmation/lc4-grids.npz')
dm,bd=[np.abs(np.concatenate([z['center-%d/delta_'%i+key] for i in range(4)])) for key in ('D_minus_A','B_minus_D')]
print('04 grid',dm.shape,bd.shape,'abs median p95',np.quantile(dm,[.5,.95]),np.quantile(bd,[.5,.95]),'fraction larger',(dm[:,:,None]>bd).mean())
for i in [1,2]:
    p=np.load(r/f'v191-step05-acc-confirmations/confirmation_{i}/P/checkpoint-12288.npz')['theta'][:,256:].reshape(-1,10)
    theta0=np.load(r/'v191-step04-confirmation/probe-physical.npz')['theta'][0]
    a=10**(theta0[9]-p[:,9])
    logsw=p[:,8]+3*np.log10(a)+3.5*np.log10(7/(4+3*a*a))
    print('P',i,'N',len(p),'truth',theta0,'log10 SW at injected frequency',np.quantile(logsw,[.025,.5,.975]))
    print('low AST, fp above current band, fp above Nyquist',np.mean(p[:,6]<-13.25),np.mean(p[:,9]>np.log10(.00558847)),np.mean(p[:,9]>-1))
