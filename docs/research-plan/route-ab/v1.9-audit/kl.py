"""LC3 corrected-coordinates check, using the original contract without changing saved arrays."""
import runpy, json, numpy as np
v=runpy.run_path('scripts/research/route-b/verify-tdcii-p66-lc3.py')
out=v['RESULTS']/'p66-tdcii-lc3'
cfg=v['read'](v['CONFIG'])
center,means,cov=v['contract'](out,cfg)
h=cfg['h']*cfg['primary_level']
signs=np.tile([1,1,1,-1,-1,-1],10)
def sym(x): return .5*(x+x.swapaxes(-1,-2))
def score(M,C):
    P=np.linalg.inv(C)
    b=np.einsum('imn,in->im',P,M)
    c=-.5*(np.linalg.slogdet(C)[1]+(b*M).sum(-1))
    return tuple((t[1]-t[0])/(2*h) for t in (c,b,-P*.5))
def rmse(t,g):
    a,b,A=[x-y for x,y in zip(t,g)]
    return np.sqrt((a+np.trace(A))**2+b@b+2*(A**2).sum())
results={}
for m in (1,2,3):
    kl=[]; e=[]; anch=[]
    for c in range(4):
        z=center[c]
        s=np.sqrt(np.diag(z))
        W=np.linalg.inv(np.linalg.cholesky(sym(z/s[None,:]/s[:,None])))/s[None,:]
        for j in range(3):
            k=(c,j,1,slice(None))
            C=sym(W@cov[k+(0,)]@W.T)
            G=score(np.zeros((2,60)),C)
            M=(means[k+(m,)]*signs)@W.T
            Q=sym(W@(cov[k+(m,)]*np.outer(signs,signs))@W.T)
            kl.extend(.5*(np.linalg.slogdet(Q)[1]-np.linalg.slogdet(C)[1]+np.trace(np.linalg.solve(Q,C),axis1=1,axis2=2)+np.einsum('ti,tij,tj->t', M,np.linalg.inv(Q),M)-60))
            e.append(rmse(score(M,Q),G))
            A=np.eye(60)+(Q-Q.mean(0))
            assert np.linalg.eigvalsh(A).min()>0
            anch.append(rmse(score(M-M.mean(0),A),G))
    results[cfg['model_names'][m]]=dict(median_KL=float(np.median(kl)),KL=kl,raw_rmse=np.mean(np.square(e))**.5,anchored_rmse=np.mean(np.square(anch))**.5)
for k in list(results)[1:]:
    results[k]['lower_KL_than_matched']=int((np.array(results[k]['KL'])<np.array(next(iter(results.values()))['KL'])).sum())
print(json.dumps(results,indent=2))
