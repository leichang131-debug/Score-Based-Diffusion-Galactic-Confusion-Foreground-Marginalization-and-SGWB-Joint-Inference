"""Known-answer tests of the item 02.8 model and trainer on synthetic fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import multivariate_normal, norm

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_budget_fit import fit, fit_scales
from tdcii_budget_model import (
    ConditionalProduct, GaussianLinear, fixed_whitening, full_tensor_excess, gaussian_ratio,
    moments, numpy_displacement, numpy_evaluate, numpy_gaussian, numpy_ratio, torch_ratio,
)


def evaluate_model(model, f, z, axes, df, dz):
    state = model.state_arrays()
    x, zt, xt = (torch.as_tensor(x) for x in (f, dz@axes, df))
    with torch.no_grad():
        torch_log, torch_score = model.evaluate(torch.as_tensor(z@axes), x, zt, xt)
    log, score = numpy_evaluate(z,f,axes,state,.5,.97,dz,df)
    h = 1e-5
    upper = numpy_evaluate(z+h*dz[:,0],f+h*df[:,0],axes,state,.5,.97)[0]
    lower = numpy_evaluate(z-h*dz[:,0],f-h*df[:,0],axes,state,.5,.97)[0]
    fd = (upper-lower)/(2*h)
    np.testing.assert_allclose(torch_log,log,rtol=0,atol=2e-14)
    np.testing.assert_allclose(torch_score,score,rtol=0,atol=2e-14)
    np.testing.assert_allclose(fd,score[:,0],rtol=0,atol=8e-10)
    return max(np.max(np.abs(torch_log.numpy()-log)), np.max(np.abs(torch_score.numpy()-score))), float(
        np.max(np.abs(fd-score[:,0])))


def moment_test(rng):
    d,r = 5,3
    axes = np.linalg.qr(rng.normal(size=(d,r)))[0]
    delta = np.array([.31,.5,.72])
    direction = rng.normal(size=(1,d))
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    K,k4,k6 = moments(delta[None],axes,direction,.5)
    strengths = delta**4
    basis = np.einsum("ia,ja,ka,la->aijkl",axes,axes,axes,axes)
    tensor = -np.einsum("a,aijkl->ijkl",strengths,basis)
    other = rng.normal(0.,.002,tensor.shape) - .01*basis[0]
    # Orthogonal-mixture tensor symmetry plus arbitrary physical projection labels.
    own = np.einsum("ijkl,aijkl->a",other,basis)
    raw_excess = np.sum((tensor-other)**2)-np.sum(other**2)
    explicit = full_tensor_excess(delta[None],own[None],.5)[0]
    channel = direction[0]
    orth_proj = channel@axes
    signs = 2*((np.arange(2**r)[:,None] >> np.arange(r)) & 1)-1
    mu = signs@(delta*orth_proj)
    sd = np.sqrt(1-np.dot(delta*orth_proj,delta*orth_proj))
    def projection_pdf(x):
        return .5*norm.pdf(x)+.5*norm.pdf(x,mu,sd).mean()
    m = np.array([quad(lambda x: x**j*projection_pdf(x),-20.,20.,epsabs=1e-12)[0]
                 for j in (0,1,2,4,6)])
    expected_k4 = np.einsum("i,j,k,l,ijkl->",channel,channel,channel,channel,tensor)
    errors = [
        np.max(np.abs(K[0]-np.einsum("iijj->ij",tensor))),
        abs(k4[0,0]-expected_k4), abs(explicit-raw_excess),
        np.max(np.abs(m[:3]-[1.,0.,1.])),
        abs(k4[0,0]-(m[3]-3*m[2]**2)),
        abs(k6[0,0]-(m[4]-15*m[3]*m[2]+30*m[2]**3)),
    ]
    np.testing.assert_array_less(errors,2e-12)
    return list(map(float,errors))


def vp_test():
    """Compare the analytic smoothed correction against direct latent enumeration."""
    axes = np.eye(4)[:,:2]
    x = np.array([[.3,-1.3,.2,1.8]])
    delta = np.array([[.61,.53]])
    var0 = np.array([[1.4,.79]])
    schedule = VPSchedule(.1,20.)
    signs = np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
    errors = []
    for t in (0.,.001,.17,1.):
        a = schedule.coefficients(t).alpha
        da = delta*a
        nearest = signs*da
        var = 1-da[0]**2
        x_p = x@axes
        component = np.prod(norm.pdf(x_p,nearest,np.sqrt(var)),axis=1)
        den = norm.pdf(x_p).prod()
        exact = np.log(.5+.5*np.mean(component)/den)
        torch_log, torch_score, _ = torch_ratio(torch.as_tensor(x_p),torch.as_tensor(da),.5)
        value, dx, _ = numpy_ratio(x_p,da,.5)
        errors.append(abs(exact-value.item()))
        errors.append(abs(value.item()-torch_log.item()))
        errors.append(np.max(np.abs(dx-torch_score.detach().numpy())))
        def at(xp):
            component = np.prod(norm.pdf(xp,nearest,np.sqrt(var)),axis=1)
            return np.log(.5*norm.pdf(xp).prod()+.5*np.mean(component))
        v = np.array([[1.,-2.]])
        h = 2e-6
        directional = (at(x_p+h*v)-at(x_p-h*v))/(2*h)
        errors.append(abs(directional-np.sum((-x_p+dx)*v)))
        vg = 1+a**2*(var0-1)
        lr, dlog, _ = gaussian_ratio(x_p,vg)
        l0 = norm.logpdf(x_p).sum()
        g = multivariate_normal.logpdf(x_p[0], cov=np.diag(vg[0]))
        errors.extend((abs(lr.item()+l0-g), np.max(np.abs((-x_p+dlog)+x_p/vg))))
    np.testing.assert_array_less(errors,1e-9)
    return float(np.max(errors))


def whitening_test(rng):
    dim, k = 6,3
    matrix = rng.standard_normal((dim,dim))
    cov = matrix@matrix.T+np.eye(dim)
    tangent = rng.standard_normal((k,dim,dim))
    tangent = tangent+tangent.transpose(0,2,1)
    y = rng.standard_normal((8,dim))
    basis = np.linalg.qr(rng.standard_normal((dim,dim)))[0]
    z, dz = fixed_whitening(y,cov,tangent,basis)
    check_z = np.linalg.solve(np.linalg.cholesky(cov),y.T).T@basis
    np.testing.assert_allclose(z,check_z,rtol=0,atol=1e-14)
    h = 1e-6
    fd = np.stack([(np.linalg.solve(np.linalg.cholesky(cov+h*d),y.T).T@basis
                    -np.linalg.solve(np.linalg.cholesky(cov-h*d),y.T).T@basis)/(2*h)
                   for d in tangent],axis=1)
    np.testing.assert_allclose(dz,fd,rtol=0,atol=1e-9)
    return float(np.max(np.abs(dz-fd)))


def paired_fit(rng):
    n,d = 12,10
    rank = 2
    axis = np.eye(d)[:,:rank]
    direction = axis.T
    f = rng.uniform(-1.,1.,(n,10))
    z = rng.normal(size=(n,d))
    t = rng.normal(size=(n,3,10))
    dz = rng.normal(size=(n,3,d))
    target = rng.normal(size=(n,3))
    phys = -.5*.26**4*np.ones((n,rank))
    K = np.zeros((n,d,d))
    K[:,0,0] = phys[:,0]
    K[:,1,1] = phys[:,1]
    dataset = dict(features=f, feature_tangents=t, z=z, z_tangent=dz, score_residual_target=target,
                   physical_K=K, physical_k4=phys, physical_own_k4=phys)
    scales = fit_scales(dataset,.5,1e-10,np.sum(phys**2,axis=1))
    weights = dict(dsm=1., nll=.25, parameter=.15, diag=.25,mixed=.25,projection=.25,tensor=.50)
    config = dict(hidden=8, lambda_value=.5, delta_cap=.97, initial_delta=.12, beta_start=.1,
                  beta_end=20., steps=8, batch_size=5, lr=.002, ema=.98, noise_key=27, batch_key=29,
                  time_min=.001)
    values = {name:fit(config,name,10,dataset,axis,direction,weights,scales)[1]
              for name in ("L","B","B_noDSM")}
    same = [len({v[k] for v in values.values()})==1 for k in ("batch_sha256","perturbations_sha256")]
    assert all(same)
    assert values["B"]["initial_sha256"] == values["B_noDSM"]["initial_sha256"]
    assert values["B"]["ema_sha256"] != values["B_noDSM"]["ema_sha256"]
    assert values["B_noDSM"]["weights"]["dsm"]==0
    repeated = fit(config,"B",10,dataset,axis,direction,weights,scales)[1]
    assert repeated["ema_sha256"] == values["B"]["ema_sha256"]
    # Test admissible Gaussian and learned displacement checkpoint replay.
    return dict(shared_batch_and_perturbation=all(same), paired_initialization=True,
                different_dsm_trained_weights=True, deterministic_ema_replay=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(28)
    n,d,r = 8,10,3
    axes = np.linalg.qr(rng.standard_normal((d,r)))[0]
    f = rng.uniform(-1,1,size=(n,10))
    z = rng.standard_normal((n,d))
    df = rng.standard_normal((n,3,10))
    dz = rng.standard_normal((n,3,d))
    models = {"B":ConditionalProduct(r,8,.5,.97,initial_delta=.55,seed=7),
              "L":GaussianLinear(r,7)}
    report = dict(
        model_checks={k:evaluate_model(m,f,z,axes,df,dz) for k,m in models.items()},
        moment_errors=moment_test(rng), vp_score_and_log_max=vp_test(),
        fixed_whitening_fd_abs=whitening_test(rng), training=paired_fit(rng))
    if args.receipt:
        args.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
