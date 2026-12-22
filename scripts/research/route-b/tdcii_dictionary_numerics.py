"""Independent component-density, VP and normalization checks for frozen EMAs."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from time import perf_counter

from tdcii_budget_data import archive, require, save
from tdcii_dictionary_fit import evaluate, geometry
from tdcii_dictionary_training import chart, training_config


def components(z, u, mass, delta, alpha):
    """Enumerate normal components with explicit signed means and variances."""
    vari = 1-(alpha*delta)**2
    along = u @ z
    plus = -.5*((along-alpha*delta)**2/vari - along**2 + np.log(vari))
    minus = -.5*((along+alpha*delta)**2/vari - along**2 + np.log(vari))
    log_mass = np.full(len(mass),-np.inf)
    np.log(mass/2,out=log_mass,where=mass>0)
    return logsumexp(np.r_[np.log1p(-mass.sum()) if mass.sum()<1 else -np.inf,
                       log_mass+plus,log_mass+minus])


def normalized_four(delta):
    var=1-delta**2

    def density(t):
        terms=np.exp(-.5*(np.array([t-delta,t+delta])**2)/var)
        return np.array([1.,t,t*t,t**4])*terms.mean()/np.sqrt(2*np.pi*var)

    total,error=quad_vec(density,-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)
    return float(np.max(abs(total-np.array([1.,0.,1.,3.-2*delta**4])))),float(error)


def _gaussian_control(z,u,q,state,alpha):
    coefficient=(.7/len(u))*np.tanh(q@state["variance_weight"]+state["variance_bias"])
    cov=np.eye(len(z)) + u.T @ ((alpha**2*coefficient)[:,None]*u)
    sign,logdet=np.linalg.slogdet(cov)
    require(sign==1,"Linear covariance SPD")
    return -.5*(z@np.linalg.solve(cov,z)-z@z+logdet)


def verify_density(root,cfg,p,m):
    start=perf_counter()
    rows=np.flatnonzero(p["partition"]==1)
    widths=np.ptp(cfg["design"]["bounds"],axis=1)
    d=np.linalg.norm((p["theta"][rows,None,:]-p["theta"][None,rows,:])/widths,axis=2)
    np.fill_diagonal(d,np.inf)
    neighboring_rows=dict(zip(rows,rows[np.argmin(d,axis=1)],strict=True))
    syn=np.flatnonzero(m["split"]==2)[:24]
    seeds=cfg["streams"]["initialization"]
    numeric=cfg["numeric"]
    result={}
    for domain in ("physical","mixture"):
        anchor=archive(root/"weights"/f"{domain}-anchor.npz")
        opt=training_config(cfg,domain)
        lam=opt["lambda_value"]
        result[domain]={}
        for method in ("L","physics_anchor","B","B_noDSM"):
            for j,seed in enumerate(seeds):
                if method=="physics_anchor" and j:
                    result[domain][method][str(seed)]=result[domain][method][str(seeds[0])]
                    continue
                state=None if method=="physics_anchor" else archive(root/"weights"/f"{domain}-{method}-{seed}.npz")
                errors=np.zeros(6)
                max_delta=0.
                for i in rows if domain=="physical" else syn:
                    if domain=="physical":
                        q=chart(cfg,p["theta"][i])
                        u,_=geometry(p["raw_basis"],p["covariance"][i],p["basis"])
                        z=p["z"][i,[0,1]]
                        jrow=neighboring_rows[i]
                        delta_q=chart(cfg,p["theta"][jrow])
                        target_cov=p["covariance"][jrow]
                        target_axes=geometry(p["raw_basis"],target_cov,p["basis"])[0]
                        target_z=solve_triangular(np.linalg.cholesky(target_cov),p["obs"][i,[0]].T,
                                                  lower=True).T@p["basis"]
                    else:
                        q=m["q"][i]
                        u=np.eye(60)[opt["mixture_definition"]["axes_indices"]]
                        z=m["z"][i,:2]
                        delta_q=m["pair_q"][i,1,3]
                        target_axes=u
                        target_z=z[:1]
                    features=np.repeat(q[None],2,axis=0)
                    for alpha in (.15,.55,1.):
                        loglike,_,score,strength=evaluate(state,anchor,opt,z,u,features,alpha=alpha)
                        if method=="L":
                            direct=lambda x:_gaussian_control(x,u,q,state,alpha)
                        else:
                            a=strength[0]/alpha**4
                            delta=float((a.sum()/(2*lam))**.25)
                            # Rescale mass with an exact final normalization in the known mixture.
                            mass=lam*a/a.sum()
                            if lam==1:
                                mass/=mass.sum()
                            direct=lambda x:components(x,u,mass,delta,alpha)
                            mass_error=float(abs(mass.sum()-lam))
                            errors[3]=max(errors[3],mass_error,float(np.max(abs(np.linalg.norm(u,axis=1)-1))))
                            shape,quad_error=normalized_four(alpha*delta)
                            errors[3]=max(errors[3],shape)
                            errors[4]=max(errors[4],quad_error)
                            max_delta=max(max_delta,delta)
                        ref=np.array([direct(x) for x in z])
                        errors[0]=max(errors[0],float(np.max(abs(ref-loglike))))
                        errors[1]=max(errors[1],float(abs(np.diff(loglike)[0]-np.diff(ref)[0])))
                        edge,_,_,edge_strength=evaluate(state,anchor,opt,target_z,target_axes,
                                                           delta_q[None],alpha=alpha)
                        if method=="L":
                            reference_edge=_gaussian_control(target_z[0],target_axes,delta_q,state,alpha)
                        else:
                            b=edge_strength[0]/alpha**4
                            delta_edge=float((b.sum()/(2*lam))**.25)
                            reference_edge=components(target_z[0],target_axes,lam*b/b.sum(),delta_edge,alpha)
                        errors[5]=max(errors[5],float(abs((edge[0]-loglike[0])-(reference_edge-ref[0]))))
                        directions=u[:3]
                        step=1e-5
                        fd=np.array([(direct(z[0]+step*v)-direct(z[0]-step*v))/(2*step) for v in directions])
                        errors[2]=max(errors[2],float(np.max(abs(fd-directions@score[0]))))
                result[domain].setdefault(method,{})[str(seed)]=dict(
                    max_loglike_error=float(errors[0]),max_pair_error=float(errors[1]),
                    max_vp_data_score_fd_error=float(errors[2]),max_moment_error=float(errors[3]),
                    max_quadrature_error=float(errors[4]),max_fixed_y_parameter_pair_error=float(errors[5]),
                    max_delta=max_delta)
    keys=("max_loglike_error","max_pair_error","max_vp_data_score_fd_error","max_moment_error","max_quadrature_error","max_fixed_y_parameter_pair_error")
    summaries=[row for domain in result.values() for method in domain.values() for row in method.values()]
    maxima={k:max(r[k] for r in summaries) for k in keys}
    passed=(maxima[keys[0]]<=numeric["replay_abs"] and maxima[keys[1]]<=numeric["likelihood_pair_bias_allowance_nat"]
            and maxima[keys[2]]<=numeric["vp_score_fd_abs"] and maxima[keys[3]]<=numeric["normalized_moment_abs"]
            and maxima[keys[4]]<=numeric["normalized_moment_abs"]
            and maxima[keys[5]]<=numeric["likelihood_pair_bias_allowance_nat"])
    receipt=dict(passed=passed,maxima=maxima,per_arm=result,physical_pairs_evaluated=len(rows),mixture_pairs_evaluated=len(syn),
                 vp_signal_coefficients=[.15,.55,1.],seconds=perf_counter()-start,
                 interpretation="Explicit component mixture, with numerical scalar quadrature and whitened-unit direction lifting.")
    save(root/"density-and-vp.json",receipt)
    return receipt
