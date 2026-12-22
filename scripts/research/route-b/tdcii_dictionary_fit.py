"""Finite-window positive-mixture models and paired training for the 02.8 redo."""

from math import log, log1p
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, log_softmax, logsumexp
import torch

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_budget_fit import _digest_state
from tdcii_budget_model import ArrayWeights, fixed_whitening
from tdcii_explicit_density import log_ratio, ratio_derivatives
from tdcii_axis_diagnostics import gaussian_mixture_tails

LOSS_NAMES = ("dsm", "nll", "parameter", "diag", "mixed", "projection", "tensor", "anchor")


def geometry(raw, covariance, basis, covariance_tangents=None):
    """White unit response template rows and their fixed-catalogue parameter directions."""
    raw = np.asarray(raw, dtype=np.float64)
    if covariance_tangents is None:
        lower = np.linalg.cholesky(covariance)
        whitened = solve_triangular(lower, raw.T, lower=True, check_finite=False).T @ basis
        derivative = None
    else:
        whitened, derivative = fixed_whitening(raw, covariance, covariance_tangents, basis)
    norms = np.linalg.norm(whitened, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Expected finite nonzero white source templates")
    axes = whitened / norms[:, None]
    if derivative is None:
        return axes, None
    dot = np.einsum("kpd,kd->kp", derivative, axes)
    tangent = (derivative - dot[..., None]*axes[:, None, :]) / norms[:, None, None]
    return axes, tangent.transpose(1, 0, 2)


def fit_anchor(config, features, oracle):
    """Train-only smooth ridge predictor of feasible oracle amplitudes."""
    q = np.asarray(features, dtype=np.float64)
    a = np.asarray(oracle, dtype=np.float64)
    total = a.sum(axis=1)
    cap = 2*config["lambda_value"]*config["delta_cap"]**4
    if q.ndim != 2 or q.shape[1] != 10 or len(q) != len(a):
        raise ValueError("Expected one oracle vector per fitting center")
    if not np.isfinite(a).all() or np.any(a < 0.) or np.any(total > cap):
        raise ValueError("Oracle amplitudes outside feasible mass and shape")
    eps = config.get("anchor_simplex_floor", 1e-6)
    ridge = config.get("theta_ridge", config.get("anchor_ridge", 1e-3))
    if not 0 < eps < .1 or not ridge > 0:
        raise ValueError("Invalid registered anchor fitting settings")
    # Interior teaching targets have finite unconstrained logits. Estimate
    # these once from the fitting centers, preserving every validation split.
    fraction = eps + (1-2*eps)*total/cap
    shares = (a+eps*cap/a.shape[1])/(total[:, None]+eps*cap)
    logits = np.log(shares)
    y = np.column_stack((np.log(fraction)-np.log1p(-fraction),
                         logits-logits.mean(axis=1, keepdims=True)))
    design = np.column_stack((np.ones(len(q)), q, q*q))
    diag = np.diag([0., *([ridge]*(design.shape[1]-1))])
    coefficient = np.linalg.solve(design.T@design+diag, design.T@y)
    return {"anchor_bias":coefficient[0], "anchor_linear":coefficient[1:11],
            "anchor_square":coefficient[11:]}


def _omega(config):
    lam, cap = config["lambda_value"], config["delta_cap"]
    if not 0 < lam <= 1 or not 0 < cap < 1:
        raise ValueError("Invalid mixture mass or displacement")
    return lam, np.nextafter(float(cap), 0.)


def _numpy_parameters(features, state, anchor, config, tangents=None):
    q = features
    latent = anchor["anchor_bias"] + q@anchor["anchor_linear"] + (q*q)@anchor["anchor_square"]
    dq = None
    if tangents is not None:
        dq = tangents@anchor["anchor_linear"] + (2*q[:, None, :]*tangents)@anchor["anchor_square"]
    if state is not None:
        hidden = np.tanh(q@state["hidden_in"] + state["hidden_bias"])
        raw = state["residual_bias"]+q@state["residual_linear"]+hidden@state["hidden_out"]
        r = np.tanh(raw)
        limit = config.get("residual_logit_limit", config.get("residual_cap", .15))
        latent += limit*r
        if dq is not None:
            dh = (tangents@state["hidden_in"])*(1-hidden[:, None, :]**2)
            dres = tangents@state["residual_linear"]+dh@state["hidden_out"]
            dq += limit*(1-r[:, None, :]**2)*dres
    lam, cap = _omega(config)
    p = expit(latent[:, 0])
    delta = cap*p**.25
    lp = log_softmax(latent[:, 1:], axis=1)
    a = 2*lam*delta[:, None]**4*np.exp(lp)
    if dq is None:
        return delta, lp, a, None, None
    dd = .25*delta[:, None]*(1-p[:, None])*dq[..., 0]
    dl = dq[...,1:] - np.einsum("nk,npk->np", np.exp(lp), dq[...,1:])[..., None]
    return delta, lp, a, dd, dl


class PositiveDictionary(ArrayWeights):
    """A bounded positive correction around a physically fitted smooth anchor."""

    def __init__(self, config, width, seed, anchor):
        super().__init__()
        self.config = config
        rng = np.random.Generator(np.random.PCG64(seed))
        hidden = config["hidden"]
        self.residual_linear = self._parameter(rng.normal(0., .003, (10,width)))
        self.residual_bias = self._parameter(np.zeros(width))
        self.hidden_in = self._parameter(rng.normal(0., .15, (10,hidden)))
        self.hidden_bias = self._parameter(np.zeros(hidden))
        self.hidden_out = self._parameter(rng.normal(0., .003, (hidden,width)))
        for key, value in anchor.items():
            self.register_buffer(key, torch.tensor(value, dtype=torch.float64), persistent=False)

    @staticmethod
    def _parameter(x):
        return torch.nn.Parameter(torch.tensor(x, dtype=torch.float64))

    def distribution(self, q, tangents=None):
        hb = torch.tanh(q@self.hidden_in + self.hidden_bias)
        h = torch.tanh(q@self.residual_linear+self.residual_bias+hb@self.hidden_out)
        limit = self.config.get("residual_logit_limit", self.config.get("residual_cap", .15))
        latent = self.anchor_bias+q@self.anchor_linear+(q*q)@self.anchor_square+limit*h
        lam, cap = _omega(self.config)
        p = torch.sigmoid(latent[:, 0])
        delta = cap*p**.25
        lp = torch.log_softmax(latent[:, 1:], dim=1)
        a = 2*lam*delta[:, None]**4*torch.exp(lp)
        if tangents is None:
            return delta, lp, a, None, None
        dh = (tangents@self.hidden_in)*(1-hb[:, None, :]**2)
        dlatent = tangents@self.anchor_linear+(2*q[:, None, :]*tangents)@self.anchor_square
        dlatent += limit*(1-h[:, None, :]**2)*(tangents@self.residual_linear+dh@self.hidden_out)
        dd = .25*delta[:, None]*(1-p[:, None])*dlatent[...,0]
        dp = dlatent[...,1:] - torch.einsum("nk,npk->np",torch.exp(lp),dlatent[...,1:])[...,None]
        return delta, lp, a, dd, dp


class LinearDictionary(ArrayWeights):
    """Zero-mean Gaussian with a linear state score in the same white dictionary."""

    def __init__(self, rank, seed):
        super().__init__()
        rng = np.random.Generator(np.random.PCG64(seed))
        self.variance_weight = torch.nn.Parameter(torch.from_numpy(rng.normal(0., .01, (10,rank))))
        self.variance_bias = torch.nn.Parameter(torch.zeros(rank,dtype=torch.float64))

    def distribution(self, q, tangents=None):
        h = torch.tanh(q@self.variance_weight + self.variance_bias)
        coefficient = .7 / h.shape[1]
        t = coefficient*h
        dt = None if tangents is None else coefficient*(1-h[:,None,:]**2)*(tangents@self.variance_weight)
        return t, dt


def _gaussian_covariance(axis, coeff):
    return np.eye(axis.shape[-1]) + np.swapaxes(axis,-1,-2)@(axis*coeff[...,None])


def _numpy_linear(z, axis, q, state, dz, du, dq, alpha):
    h = np.tanh(q@state["variance_weight"]+state["variance_bias"])
    coefficient = .7/h.shape[1]
    t = coefficient*h*alpha[:, None]**2
    cov = _gaussian_covariance(axis, t)
    inverse = np.linalg.inv(cov)
    r = np.einsum("nij,nj->ni", inverse, z)
    logratio = -.5*(np.linalg.slogdet(cov)[1]+np.sum(z*(r-z),axis=1))
    param = None
    if dq is not None:
        dt = (coefficient*alpha[:, None, None]**2*(1-h[:,None,:]**2)
              *(dq@state["variance_weight"]))
        partial = np.einsum("npk,nki,nkj->npij",dt,axis,axis)
        axis_tangent = np.einsum("nk,npki,nkj->npij",t,du,axis)
        dc = partial+axis_tangent+axis_tangent.swapaxes(-1,-2)
        param = .5*(np.einsum("ni,npij,nj->np",r,dc,r)-np.einsum("nij,npji->np",inverse,dc))
        param += np.einsum("npi,ni->np",dz,z-r)
    return logratio,param,z-r,np.zeros_like(t)


def evaluate(state, anchor_state, config, z, U, features, dz=None, dU=None, feature_tangents=None, alpha=1.):
    """Evaluate clean log ratio, parameter score, state score residual, and κ4 strengths.

    Batch forms are z[N,D], U[N,K,D], q[N,10], dz[N,P,D] and dU[N,P,K,D].
    U may be a single K×D dictionary, and feature tangents may be shared P×10.
    VP time can be supplied through its signal coefficient alpha.
    """
    z, U, q = np.asarray(z), np.asarray(U), np.asarray(features)
    if z.ndim != 2 or q.shape != (len(z),10):
        raise ValueError("Expected one feature vector per observation")
    if not all(g is not None for g in (dz,dU,feature_tangents)) and any(
            g is not None for g in (dz,dU,feature_tangents)):
        raise ValueError("All parameter tangents are required together")
    if feature_tangents is not None:
        feature_tangents = np.broadcast_to(feature_tangents, (len(z),dz.shape[1],10))
        dU = np.broadcast_to(dU,(len(z),dz.shape[1],*U.shape[-2:]))
    U = np.broadcast_to(U,(len(z),*U.shape[-2:]))
    al = np.broadcast_to(alpha,(len(z),))
    if np.any((al < 0.) | (al > 1.)):
        raise ValueError("VP alpha outside [0,1]")
    if state is not None and "variance_weight" in state:
        return _numpy_linear(z,U,q,state,dz,dU,feature_tangents,al)

    if anchor_state is None:
        raise ValueError("The positive model requires its frozen anchor")
    lam, _ = _omega(config)
    delta, lp, a, dd, dl = _numpy_parameters(q,state,anchor_state,config,feature_tangents)
    d = al[:,None]*delta[:,None]
    x = np.einsum("nkd,nd->nk",U,z)
    term = log(lam)+lp+log_ratio(x,d)
    out = logsumexp(term,axis=1)
    if lam<1.:
        out = np.logaddexp(out,log1p(-lam))
    responsibility = np.exp(term-out[:,None])
    rx, rd = ratio_derivatives(x,d)
    correction = np.einsum("nk,nkd->nd",responsibility*rx,U)
    parameter = None
    if feature_tangents is not None:
        dx = np.einsum("npkd,nd->npk",dU,z)+np.einsum("nkd,npd->npk",U,dz)
        parameter = np.einsum("nk,npk->np",responsibility,
                              dl+rx[:,None,:]*dx+rd[:,None,:]*(al[:,None,None]*dd[...,None]))
    return out, parameter, correction, a*al[:,None]**4


def moment_fields(state, anchor, config, U, q, directions, include_tails=True, tail_directions=None):
    """Evaluate fourth slices, projected fourth/sixth moments, and folded tails."""
    if len(q)!=1 or U.ndim!=2:
        raise ValueError("Use one moment center at a time")
    lam,_ = _omega(config)
    w = np.asarray(directions)@U.T
    tail_w = None
    if include_tails:
        tail_w = w if tail_directions is None else np.asarray(tail_directions)@U.T
    if state is not None and "variance_weight" in state:
        t = (.7/len(U))*np.tanh(q@state["variance_weight"]+state["variance_bias"])[0]
        tails = None
        if tail_w is not None:
            variances = 1 + (tail_w*tail_w)@t
            tails = np.stack([gaussian_mixture_tails(np.zeros(1),np.sqrt([v]),np.ones(1),1e-10)
                              for v in variances])
        return dict(K=np.zeros((U.shape[1],U.shape[1])), k4=np.zeros(len(w)),
                    k6=np.zeros(len(w)), tails=tails, a=np.zeros(len(U)),delta=0.)
    d,l,a,_,_ = _numpy_parameters(q,state,anchor,config)
    powers = a[0]
    delta = float(d[0])
    pi = np.exp(l[0])
    k4 = -(w**4)@powers
    k6 = (w**6)@powers*(8*delta**2)
    sq = U**2
    K = -(sq.T*powers)@sq
    tails = None
    if tail_w is not None:
        prob = np.r_[1-lam,lam*pi]
        tails = np.stack([gaussian_mixture_tails(np.r_[0,delta*row],
                                                np.r_[1,np.sqrt(1-(delta*row)**2)],prob,1e-10)
                          for row in tail_w])
    return dict(K=K,k4=k4,k6=k6,tails=tails,a=powers,delta=delta)


def _pair_torch(z, U, delta, lp, lam, alpha=None, dz=None, dU=None, dd=None, dl=None):
    if alpha is not None:
        delta = alpha*delta
    d = delta[:,None]
    x = torch.einsum("nkd,nd->nk",U,z)
    v = 1-d*d
    y = d*x/v
    h = -.5*torch.log(v)-d*d*(1+x*x)/(2*v)+torch.logaddexp(y,-y)-log(2.)
    terms = log(lam)+lp+h
    out = torch.logsumexp(terms, dim=1)
    if lam < 1.:
        out = torch.logaddexp(out,torch.full_like(out,log1p(-lam)))
    resp = torch.exp(terms-out[:,None])
    th = torch.tanh(y)
    rx = (d*th-d*d*x)/v
    white = torch.einsum("nk,nkd->nd",resp*rx,U)
    parameter = None
    if dz is not None:
        rd = d/v+((1+d*d)*x*th-d*(1+x*x))/(v*v)
        dx = torch.einsum("npkd,nd->npk",dU,z)+torch.einsum("nkd,npd->npk",U,dz)
        if alpha is not None:
            dd = dd*alpha[:,None]
        parameter = torch.einsum("nk,npk->np",resp,dl+rx[:,None,:]*dx+rd[:,None,:]*dd[...,None])
    return out, parameter, white


def _linear_torch(z, U, coeff, alpha=None, dz=None, dU=None, dc=None):
    if alpha is not None:
        tau = alpha.square()
        coeff = coeff*tau[:,None]
        if dc is not None:
            dc = dc*tau[:,None,None]
    cov = torch.eye(z.shape[-1], dtype=z.dtype)+U.transpose(-1,-2)@(U*coeff[...,None])
    lower = torch.linalg.cholesky(cov)
    precision_z = torch.cholesky_solve(z[...,None],lower)[...,0]
    correction = z-precision_z
    out = .5*torch.sum(z*correction,dim=-1)-torch.log(lower.diagonal(dim1=-1,dim2=-2)).sum(dim=1)
    parameter = None
    if dc is not None:
        precision_U = torch.cholesky_solve(U.transpose(-1,-2),lower).transpose(-1,-2)
        mean = U@precision_z[...,None]
        diagonal = torch.sum(U*precision_U,dim=-1)
        first = .5*torch.einsum("npk,nk->np",dc,mean[...,0]**2-diagonal)
        second = torch.einsum("nk,npkd,nkd->np",coeff,dU,
                              mean[...,0,None]*precision_z[:,None,:]-precision_U)
        parameter = first+second+torch.einsum("npd,nd->np",dz,correction)
    return out,parameter,correction


def fit_scales(dataset, parameter_floor=.5, moment_floor=1e-10):
    """Calculate positive RMS scales from the fitting split alone."""
    K = dataset["physical_K"]
    i,j = np.triu_indices(K.shape[1],1)
    rms = lambda v: np.sqrt(np.mean(v**2))
    return dict(
        parameter=np.maximum(parameter_floor,np.sqrt(np.mean(dataset["target"]**2,axis=0))).tolist(),
        diag=float(max(moment_floor,rms(K.diagonal(axis1=1,axis2=2)))),
        mixed=float(max(moment_floor,rms(K[:,i,j]))),
        projection=float(max(moment_floor,rms(dataset["physical_k4"]))),
        tensor=float(max(moment_floor,np.sqrt(np.mean(dataset["tensor_norm_sq"])))),
    )


def _training_data(dataset, scales):
    z,q,c,U,dU = [np.asarray(dataset[k]) for k in ("z","features","centers","U","dU")]
    direction = np.asarray(dataset["training_directions"])
    nd, dim = z.shape
    nc, rank, d = U.shape
    b, a = [np.asarray(dataset[k]) for k in ("physical_b","oracle")]
    K = np.asarray(dataset["physical_K"])
    target = np.asarray(dataset["target"])
    kp = np.asarray(dataset["physical_k4"])
    dx = np.asarray(dataset["feature_tangents"])
    dz = np.asarray(dataset["z_tangent"])
    npar = target.shape[-1]
    valid = (
        q.shape==(nc,10) and d==dim and c.shape==(nd,) and c.dtype.kind in "iu"
        and np.all((c>=0)&(c<nc)) and K.shape==(nc,d,d) and b.shape==a.shape==(nc,rank)
        and dz.shape==(nd,npar,d) and dU.shape==(nc,npar,rank,d) and target.shape==(nd,npar)
        and dx.shape in ((npar,10),(nc,npar,10)) and kp.shape==(nc,len(direction))
        and direction.ndim==2 and direction.shape[1]==d
    )
    if not valid or not np.allclose(np.linalg.norm(U,axis=-1),1.,atol=1e-11,rtol=0.):
        raise ValueError("Expected aligned unit dictionaries and fitting tensors")
    i,j = np.triu_indices(d,1)
    sq = U**2
    diag = K.diagonal(axis1=1,axis2=2)
    mixed = K.copy()
    ii = np.arange(d)
    mixed[:,ii,ii] = 0.
    projection = (U@direction.T)**4
    v4 = sq**2
    diag_gram = v4@v4.transpose(0,2,1)
    mixed_gram = ((sq@sq.transpose(0,2,1))**2-diag_gram)/2
    physical_maps = (
        (diag_gram, np.sum(v4*diag[:,None,:],axis=-1), np.sum(diag**2,axis=-1),d),
        (mixed_gram, np.sum((sq@mixed)*sq,axis=-1)/2, np.sum(K[:,i,j]**2,axis=-1),len(i)),
        (projection@projection.transpose(0,2,1), np.sum(projection*kp[:,None,:],axis=-1),
         np.sum(kp**2,axis=-1),len(direction)),
    )
    normal = [(count*scales[k]**2) for k,(_,_,_,count) in zip(("diag","mixed","projection"),physical_maps,strict=True)]
    signed = {
        "q":q, "z":z, "dx":np.broadcast_to(dx,(nc,npar,10)), "U":U, "dU":dU,
        "dz":dz, "target":target, "b":b, "oracle":a,
        "moment_gram":np.stack([v[0]/normal[i] for i,v in enumerate(physical_maps)],axis=1),
        "moment_linear":np.stack([v[1]/normal[i] for i,v in enumerate(physical_maps)],axis=1),
        "moment_constant":np.stack([v[2]/normal[i] for i,v in enumerate(physical_maps)],axis=1),
        "gram":(U@U.transpose(0,2,1))**4,
    }
    if not all(np.isfinite(v).all() for v in signed.values()):
        raise ValueError("Nonfinite fitted dictionary input")
    return {key:torch.from_numpy(np.array(value,dtype=np.float64,copy=True))
            for key,value in signed.items()}, c


def _loss(model, data, index, centers, alpha, sigma, eps, config, scales):
    u,du = data["U"][centers],data["dU"][centers]
    q,dx = data["q"][centers],data["dx"][centers]
    z = data["z"][index]
    dz = data["dz"][index]
    noisy = alpha[:,None]*z+sigma[:,None]*eps
    if isinstance(model,LinearDictionary):
        t,dt = model.distribution(q,dx)
        ll,g,_ = _linear_torch(z,u,t,dz=dz,dU=du,dc=dt)
        _,_,state = _linear_torch(noisy,u,t,alpha=alpha)
        a = torch.zeros_like(t)
    else:
        delta,lp,a,dd,dl = model.distribution(q,dx)
        lam,_ = _omega(config)
        ll,g,_ = _pair_torch(z,u,delta,lp,lam,dz=dz,dU=du,dd=dd,dl=dl)
        _,_,state = _pair_torch(noisy,u,delta,lp,lam,alpha=alpha)
    dsm = torch.mean((eps+sigma[:,None]*(state-noisy))**2)
    joint = torch.mean(((g-data["target"][index])/torch.as_tensor(scales["parameter"],dtype=z.dtype))**2)
    mlinear = data["moment_linear"][centers]
    msquared = torch.einsum("nk,nmkl,nl->nm",a,data["moment_gram"][centers],a)
    moments = (msquared+2*torch.einsum("nmj,nj->nm",mlinear,a)+data["moment_constant"][centers]).mean(dim=0)
    gram = data["gram"][centers]
    difference = a-data["oracle"][centers]
    tensor = torch.sum(a*(torch.einsum("nkl,nl->nk",gram,a)-2*data["b"][centers]),dim=1)
    anchor = torch.einsum("nk,nkl,nl->n",difference,gram,difference)
    return torch.stack((dsm,-ll.mean(),joint,*moments,tensor.mean()/scales["tensor"]**2,
                        anchor.mean()/scales["tensor"]**2))


def fit(config, method, seed, dataset, weights, scales, anchor_state=None):
    """Fit one registered arm with shared batch and VP innovations, saving terminal EMA."""
    from hashlib import sha256
    from sys import platform
    from resource import getrusage, RUSAGE_SELF

    if method not in ("L","B","B_noDSM"):
        raise ValueError("Unknown trained model")
    if set(weights)!=set(LOSS_NAMES):
        raise ValueError("Loss weights must include the predeclared Gram anchor term")
    local_weights = dict(weights)
    if method=="B_noDSM":
        local_weights["dsm"] = 0.
    start = perf_counter()
    rank = dataset["U"].shape[1]
    if method=="L":
        model = LinearDictionary(rank,seed)
    else:
        if anchor_state is None:
            raise ValueError("Freeze shared anchor before fitting either learned arm")
        model = PositiveDictionary(config,rank+1,seed,anchor_state)
    initial = _digest_state(model.state_arrays())
    train, center_ids = _training_data(dataset,scales)
    schedule = VPSchedule(config["beta_start"],config["beta_end"])
    batch_rng = np.random.Generator(np.random.PCG64(config["batch_key"]))
    noise_rng = np.random.Generator(np.random.PCG64(config["noise_key"]))
    batch_hash,noise_hash = sha256(),sha256()
    n,d = dataset["z"].shape
    alpha_min = config["time_min"]
    local_coeff = torch.tensor([local_weights[k] for k in LOSS_NAMES],dtype=torch.float64)
    adam = torch.optim.Adam(model.parameters(),lr=config["lr"],foreach=False)
    running_ema = {key:param.detach().clone() for key,param in model.named_parameters()}
    loss_history=[]
    for step in range(config["steps"]):
        rows = batch_rng.integers(n,size=config["batch_size"],dtype=np.int64)
        t = noise_rng.uniform(alpha_min,1.,len(rows))
        eps = noise_rng.standard_normal((len(rows),d))
        rates = [schedule.coefficients(tt) for tt in t]
        alpha = torch.from_numpy(np.array([h.alpha for h in rates]))
        sigma = torch.from_numpy(np.sqrt([h.noise_variance for h in rates]))
        batch_hash.update(np.ascontiguousarray(rows,dtype="<i8").tobytes())
        for used in (t,eps):
            noise_hash.update(np.ascontiguousarray(used,dtype="<f8").tobytes())
        adam.zero_grad(set_to_none=True)
        values = _loss(model,train,rows,center_ids[rows],alpha,sigma,torch.from_numpy(eps),config,scales)
        loss = local_coeff@values
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite dictionary loss at update {step+1}")
        loss.backward()
        adam.step()
        with torch.no_grad():
            for key,param in model.named_parameters():
                running_ema[key].lerp_(param,1-config["ema"])
        loss_history.append([float(loss.detach()),*values.detach().tolist()])
    model.load_arrays({k:v.numpy() for k,v in running_ema.items()})
    model.eval()
    return model, dict(loss_names=["weighted_total",*LOSS_NAMES], losses=loss_history,
                       updates=config["steps"], wall_seconds=perf_counter()-start,
                       initial_sha256=initial, ema_sha256=_digest_state(model.state_arrays()),
                       batch_sha256=batch_hash.hexdigest(),perturbations_sha256=noise_hash.hexdigest(),
                       train_rows=n, parameter_count=sum(p.numel() for p in model.parameters()),
                       weights=local_weights, scales=scales,
                       peak_rss_gib=getrusage(RUSAGE_SELF).ru_maxrss/(2**30 if platform=="darwin" else 2**20))
