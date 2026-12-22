"""Check normalized dictionary derivatives and replay on an unrelated short toy fixture."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from scipy.special import roots_hermitenorm
import torch

import tdcii_dictionary_fit as core


def check():
    rng = np.random.default_rng(61628071)
    torch.set_num_threads(1)
    m,d,k,p = 28,5,9,3
    raw = rng.normal(size=(k,d))
    C0 = np.eye(d)+.1*rng.normal(size=(d,d))**2
    C = C0@C0.T
    y = rng.normal(size=(m,d))
    q = rng.uniform(-1,1,size=(m,10))
    dirs = rng.normal(size=(p,10))*.1
    aa=rng.normal(size=(p,d,d))*.1
    dc=aa+aa.transpose(0,2,1)
    z,dz=core.fixed_whitening(y,C,dc,np.eye(d))
    U,dU=core.geometry(raw,C,np.eye(d),dc)
    expected_mu=np.linspace(.22,.76,m)
    strengths=expected_mu[:,None]**4*np.ones((m,k))/k
    cfg=dict(lambda_value=.5, delta_cap=.97, hidden=8, anchor_ridge=.001,
             residual_cap=.15,steps=24, batch_size=16, lr=.002, ema=.98,
             beta_start=.1,beta_end=20.,time_min=.001,batch_key=25,noise_key=27)
    anchor=core.fit_anchor(cfg,q,strengths)
    checkmax={}
    h=2e-5
    rows=np.arange(m)
    for model in (core.PositiveDictionary(cfg,k+1,0,anchor),core.LinearDictionary(k,0)):
        U_rows=np.tile(U[None,:,:],(m,1,1))
        dU_rows=np.tile(dU[None,:,:,:],(m,1,1,1))
        q_tan=np.tile(dirs[None,:,:],(m,1,1))
        typed=lambda arr:torch.tensor(arr,dtype=torch.float64)
        for alpha in (1.,.72,0.):
            actual=core.evaluate(model.state_arrays(),anchor,cfg,z,U_rows,q,dz,dU_rows,dirs,alpha)
            numer=[]
            for di in range(p):
                vals=[]
                for s in (-1,1):
                    cov=C+s*h*dc[di]
                    asx=core.geometry(raw,cov,np.eye(d))[0]
                    zy=np.linalg.solve(np.linalg.cholesky(cov),y.T).T
                    vals.append(core.evaluate(model.state_arrays(),anchor,cfg,zy,asx,q+s*h*dirs[di],alpha=alpha)[0])
                numer.append((vals[1]-vals[0])/(2*h))
            errs=np.max(np.abs(actual[1]-np.array(numer).T))
            kind=type(model).__name__
            checkmax[kind+" FD"]=max(float(errs),checkmax.get(kind+" FD",0.))
            if isinstance(model,core.LinearDictionary):
                coeff,dcoeff=model.distribution(typed(q),typed(q_tan))
                t=core._linear_torch(typed(z),typed(U_rows),coeff,typed(np.full(m,alpha)),
                                     typed(dz),typed(dU_rows),dcoeff)
            else:
                delta,lp,_,dd,dl=model.distribution(typed(q),typed(q_tan))
                t=core._pair_torch(typed(z),typed(U_rows),delta,lp,cfg["lambda_value"],
                                   typed(np.full(m,alpha)),typed(dz),typed(dU_rows),dd,dl)
            for col in range(3):
                dif=np.max(abs(actual[col]-t[col].detach().numpy()))
                checkmax[kind+" Torch"]=max(float(dif),checkmax.get(kind+" Torch",0.))
            rr=rng.normal(size=(m,d))
            fd=(core.evaluate(model.state_arrays(),anchor,cfg,z+h*rr,U_rows,q,alpha=alpha)[0]-
                core.evaluate(model.state_arrays(),anchor,cfg,z-h*rr,U_rows,q,alpha=alpha)[0])/(2*h)
            state_dif=np.max(np.abs(fd-np.einsum("nd,nd->n",actual[2],rr)))
            checkmax[kind+" state FD"]=max(float(state_dif),checkmax.get(kind+" state FD",0.))
    # A scalar projected mixture independently verifies exact normalization and moments.
    dl,lp,a,_,_=core._numpy_parameters(q[:1],None,anchor,cfg)
    w0=rng.normal(size=d)
    w0/=np.linalg.norm(w0)
    u=U@w0
    mu=u*dl[0]
    s=np.sqrt(1-mu**2)
    qn,qw=roots_hermitenorm(300)
    pr=np.r_[.5,np.exp(lp[0])*.25,np.exp(lp[0])*.25]
    dd0=np.r_[0.,mu,-mu]
    vv=np.r_[1.,s,s]
    dense=np.sum(norm.pdf(qn[:,None],loc=dd0[None,:],scale=vv[None,:])*pr,axis=1)/norm.pdf(qn)
    mm=np.array([np.dot(qw,dense*qn**j)/np.sqrt(2*np.pi) for j in (0,1,2,4,6)])
    truth=core.moment_fields(None,anchor,cfg,U,q[:1],w0[None,:])
    k4=mm[3]-3
    k6=mm[4]-15*mm[3]+30
    checkmax["mixture moment"] = float(np.max(abs(mm[:3]-[1,0,1])))
    checkmax["mixture k4 and k6"] = float(max(abs(k4-truth["k4"][0]),abs(k6-truth["k6"][0])))
    # Full Gram and original elementwise slice loss agree, including off-diagonals.
    sq=U**2
    K=-(sq.T*strengths[0])@sq
    projections=np.vstack((w0,U[:2]))
    kp= -((projections@U.T)**4)@strengths[0]
    b=-(U@U.T)**4@strengths[0]  # update to -κ4_P(u)
    dataset=dict(centers=rows,features=q,feature_tangents=dirs,z=z,z_tangent=dz,
                 U=np.tile(U[None,:,:],(m,1,1)), dU=np.tile(dU[None,:,:,:],(m,1,1,1)),
                 target=rng.normal(size=(m,p))*.1,
                 physical_K=np.tile(K[None,:,:],(m,1,1)),physical_k4=np.tile(kp[None,:],(m,1)),
                 physical_b=np.tile(-b[None,:],(m,1)),oracle=strengths,training_directions=projections,
                 tensor_norm_sq=np.ones(m)*.5)
    scales=core.fit_scales(dataset)
    prepared,_=core._training_data(dataset,scales)
    a0=strengths
    qm=np.einsum("nk,nmkl,nl->nm",a0,prepared["moment_gram"],a0)
    second=qm+2*np.einsum("nmj,nj->nm",prepared["moment_linear"],a0)+prepared["moment_constant"].numpy()
    kp0=-np.einsum("nk,knp->np",a0,np.broadcast_to(((U@projections.T)**4)[:,None,:],(k,m,3)))
    i,j=np.triu_indices(d,1)
    synthK=-np.einsum("ik,ni,ij->nkj",sq,a0,sq)
    original=np.column_stack((np.mean(((synthK-K).diagonal(axis1=1,axis2=2)/scales["diag"])**2,axis=1),
                              np.mean(((synthK-K)[:,i,j]/scales["mixed"])**2,axis=1),
                              np.mean(((kp0-kp)/scales["projection"])**2,axis=1)))
    checkmax["slice quadratic"]=float(np.max(abs(original-second)))
    weights={key:.2 for key in core.LOSS_NAMES}
    names=("L","B","B_noDSM")
    history={name:core.fit(cfg,name,81268,dataset,weights,scales,anchor)[1] for name in names}
    rb,rt=core.fit(cfg,"B",81268,dataset,weights,scales,anchor)
    assert history["B"]["initial_sha256"]==history["B_noDSM"]["initial_sha256"]
    assert history["B"]["ema_sha256"]==rt["ema_sha256"]
    assert np.array_equal(history["B"]["losses"],rt["losses"])
    assert all(len({h[name] for h in history.values()})==1 for name in ("batch_sha256","perturbations_sha256"))
    assert all(h["updates"]==cfg["steps"] for h in history.values())
    assert max(checkmax.values())<=1e-8, checkmax
    return dict(maximum_errors=checkmax,exact_train_replay=True,same_batch_perturbations=True,
                same_B_noDSM_initializer=True,physical_rng_used=False)


if __name__=="__main__":
    report=json.dumps(check(),indent=2)+"\n"
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(report)
    print(report,end="")
