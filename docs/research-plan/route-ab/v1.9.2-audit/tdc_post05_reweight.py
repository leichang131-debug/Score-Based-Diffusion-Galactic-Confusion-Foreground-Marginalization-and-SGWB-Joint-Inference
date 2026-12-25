from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigvalsh
from scipy.interpolate import CubicSpline
from numpy.polynomial.chebyshev import chebinterpolate, chebval
import time
from tdcii_item05_target import Target
cfg=json.load(open("configs/research/route-b/tdcii-v191-step05-acc-formal.json"))
root=Path('results/research/route-b/v191-step05-acc-confirmations')
t=Target(cfg,'P')
q=t.model.kernel
theta=t.truth
print('truth',theta)
c0,a0,dc0,_=q.evaluate(theta,np.eye(10))
def info(C,Calt):
    d=eigvalsh(C,Calt)-1
    return np.sum(d-np.log1p(d))*.5, np.sqrt(.5*d.dot(d))
for alt in [{8:-100.},{9:np.log10(.020732)},{9:-1.75},{6:-100.},{6:-100.,8:-100.}]:
    th=theta.copy()
    for k,v in alt.items(): th[k]=v
    print('alternate',alt,info(c0,q.evaluate(th)[0]))
from scipy.linalg import solve_triangular
chol0=np.linalg.cholesky(c0)
a=solve_triangular(chol0,np.eye(60),lower=True)
J=(a@dc0@a.T).reshape(10,-1).T/np.sqrt(2.)
for j in range(6,10):
    js=np.delete(J,j,1)
    fit=js@np.linalg.lstsq(js,J[:,j],rcond=None)[0]
    print('gaussian local sensitivity',j,np.linalg.norm(J[:,j]),np.linalg.norm(J[:,j]-fit),np.linalg.norm(J[:,j]-fit)/np.linalg.norm(J[:,j]))
def calc_spectrum(x,kind):
    if kind=='ast':
        return q._project_spectrum(np.exp((2*x+1)*q._log_ast_x))
    f=q._frequency/10**(1.25*x-1.75)
    return q._project_spectrum(f**3*(7/(4+3*f**2))**3.5)
def kernel(kind,n):
    # Chebyshev interpolation on the registered slope and log-peak intervals.
    from scipy.fft import dct
    x=np.cos(np.pi*(np.arange(n)+.5)/n)
    points=np.stack([calc_spectrum(i,kind) for i in x])
    coef=dct(points,type=2,axis=0)/n
    coef[0]*=.5
    return coef.reshape(n,-1)
ka=kernel('ast',40)
ks=kernel('sw',100)
from numpy.polynomial.chebyshev import chebvander
def covbatch(th):
    powers = np.sum(q._quadrature_weights * np.exp(
        np.log(10)*th[:,2,None,None] + th[:,3,None,None]*q._log_gb_x + q._base_log_gb_power
        - np.logaddexp(0.,np.log(10)*th[:,4,None,None]+th[:,5,None,None]*q._log_gb_x)),axis=-1)
    gb=(powers/q._catalogue_power)@q._band_covariance.reshape(7,-1)
    ast=(10**th[:,6,None])*(chebvander((th[:,7]-1)/2,len(ka)-1)@ka)
    sw=(10**th[:,8,None])*(chebvander((th[:,9]+1.75)/1.25,len(ks)-1)@ks)
    c=th[:,0,None,None]**2*q._acc+th[:,1,None,None]**2*q._oms+(gb+ast+sw).reshape(-1,60,60)
    return (c+c.swapaxes(1,2))*.5
def logD(c,y):
    L=np.linalg.cholesky(c)
    z=np.linalg.solve(L,np.broadcast_to(y,(len(L),60)))
    return -30*np.log(2*np.pi)-np.log(L.diagonal(axis1=1,axis2=2)).sum(axis=1)-t.model.log_scale-.5*(z*z).sum(axis=1)
def weighted_quantiles(x,w):
    i=x.argsort()
    v=w[i].cumsum()-w[i]*.5
    return np.interp([.025,.5,.975],v/w.sum(),x[i])
for batch in [1,2]:
    for law in ['P','G']:
        s=time.perf_counter()
        target=t if law=='P' else Target(cfg,'G')
        with np.load(root/f'confirmation_{batch}'/law/'checkpoint-12288.npz') as f:
            theta=f['theta'][:,256:].reshape(-1,10)
            b=(f['target'][:,256:]-target.log_prior_eta(f['eta'][:,256:])).ravel()
            accept=f['accepted'][:,256:].sum()
        theta1,idx=np.unique(theta,return_inverse=True,axis=0)
        ld=np.concatenate([logD(covbatch(theta1[j:j+256]),target.y) for j in range(0,len(theta1),256)])[idx]
        delta=ld-b
        checks=np.unique(np.r_[np.linspace(0,len(b)-1,16).astype(int),delta.argmax(),delta.argmin(),theta.argmin(axis=0),theta.argmax(axis=0)])
        exact=np.vstack([target.model.clean_log_likelihood(target.y,theta[i])[0] for i in checks])
        print(law,batch,'direct errors',np.abs(exact-np.stack((ld[checks],b[checks]),axis=-1)).max(0), 'n',len(theta1),accept)
        w=np.exp(delta-delta.max());w/=w.mean()
        fp=theta[:,9]
        print('TV',np.abs(w-1).mean()/2,'weights minmax',w.min(),w.max(),'Kish fraction',1/np.mean(w*w),'p below inj B,D',(fp<-2.5).mean(),w[fp<-2.5].sum()/len(w),'above band',(fp>np.log10(.00558847)).mean(),'fpeak',10**np.median(fp)*1000,'time',time.perf_counter()-s)
        for j in range(6,10):
            x=theta[:,j]
            quant=np.quantile(x,[.025,.5,.975])
            print(j,quant,(quant[2]-quant[0])/(.95*t.width[j]),'D',weighted_quantiles(x,w))
        print('AST log amplitude < -13.25',np.mean(theta[:,6]<-13.25))
