"""Independent three-row spot check of the archived 02.7 pair and density calculations."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from tdcii_domain_design import make_centers
from tdcii_domain_pairs import build_source_bank
from tdcii_explicit_covariance import CovarianceKernel


def read(path):
    return json.loads(Path(path).read_text())


def component_root(matrix):
    symmetric = (matrix+matrix.T)/2
    try:
        return np.linalg.cholesky(symmetric)
    except np.linalg.LinAlgError:
        values, axes = np.linalg.eigh(symmetric)
        return axes*np.sqrt(np.maximum(values, 0))


def independent_pairs(i, split, theta, evaluated, batches, gram, ids, kernel_acc, kernel_oms, design):
    full_cov, amp, *_ = evaluated
    remainder = full_cov - np.einsum("b,bij->ij", amp**2, gram)
    remainder = (remainder+remainder.T)/2
    acc, oms = theta[0]**2*kernel_acc, theta[1]**2*kernel_oms
    roots = [component_root(matrix) for matrix in (acc, oms, remainder-acc-oms)]
    nrep = design["replicates"]
    observations = np.empty((2*nrep, len(full_cov)))
    centers_p = np.zeros((nrep, len(amp), len(full_cov)))
    order = np.argsort(ids)
    for rep in range(nrep):
        def rng(key):
            return np.random.default_rng(np.random.SeedSequence([
                design["streams"]["phase_and_noise"][split], i, rep, design["component_tags"][key]
            ]))
        noise = sum(transform @ rng(key).standard_normal(len(full_cov))
                    for transform, key in zip(roots, ("acc","oms","sgwb"), strict=True))
        p_angles = rng("P_phase").uniform(0, 2*np.pi, len(ids))
        g_basis = rng("G_coeff").standard_normal((len(ids),2))*np.sqrt(.5)
        coeff = np.empty((2, len(ids)), dtype=complex)
        coeff[0, order] = g_basis[:,0] + 1j*g_basis[:,1]
        coeff[1, order] = np.exp(1j*p_angles)
        foreground = np.zeros((2, len(full_cov)))
        cursor = 0
        for band, col, a, b in batches:
            g, p = 2*np.real(coeff[:,cursor:cursor+len(a)] @ (a-1j*b)/2)
            foreground[0,col] += amp[band]*g
            centers_p[rep,band,col] += p
            cursor += len(a)
        foreground[1] = amp @ centers_p[rep]
        observations[2*rep:2*rep+2] = foreground + noise
    return observations, centers_p


def fds(theta, directions, steps, bounds, call, base):
    low, high = np.asarray(bounds).T
    values = np.zeros((len(steps), len(directions), *base.shape))
    forms = np.zeros((len(steps), len(directions)), dtype=int)
    available = np.ones((len(steps),len(directions),*base.shape), dtype=bool)
    for j, step in enumerate(steps):
        for i, direction in enumerate(directions):
            for form, offsets in enumerate(([-1.,1.],[0.,1.,2.],[0.,-1.,-2.])):
                nodes = theta + (np.asarray(offsets)*step)[:,None]*direction
                if np.any(nodes<low) or np.any(nodes>high):
                    continue
                weights = np.linalg.solve(np.asarray(offsets)[None]**np.arange(len(offsets))[:,None],
                                          np.r_[0.,1.,np.zeros(len(offsets)-2)]) / step
                ordinates = np.stack([base if offset==0 else call(point) for point,offset in zip(nodes,offsets)])
                valid = np.isfinite(ordinates).all(axis=0)
                available[j,i] = valid
                difference = np.where(valid,ordinates,0.)-np.where(valid,base,0.)
                values[j,i] = np.tensordot(weights,difference,axes=1)
                forms[j,i] = form
                break
            else:
                forms[j,i] = -1
                available[j,i] = False
    return values, forms, available


def normalized_g_scores(y, conditional_mean, gram, kernel, directions, theta, bounds):
    def normalized_likelihood(point):
        cov, amp, *_ = kernel.evaluate(point)
        gn = cov - np.einsum("b,bij->ij", amp**2, gram)
        mean_p = np.einsum("b,rbj->rj",amp,conditional_mean)
        loglike = np.empty(len(y))
        loglike[::2] = multivariate_normal.logpdf(y[::2], cov=cov)
        loglike[1::2] = multivariate_normal.logpdf(y[1::2]-mean_p,cov=(gn+gn.T)/2)
        return loglike
    base = normalized_likelihood(theta)
    steps = [2e-6, 1e-6]
    raw, form, valid = fds(theta,directions,steps,bounds,normalized_likelihood,base)
    if not valid.all():
        raise ValueError("Missing finite-difference reference score")
    return raw[-1].T, form[-1], float(np.max(np.abs(raw[-1]-raw[0])))


def direct_explicit(y, batches, mask, evaluated, log_scale, lam, cap):
    """Eight signed phase components evaluated as shifted Gaussians."""
    cov, amp, *_ = evaluated
    q = cho_solve(cho_factor(cov), np.eye(len(cov)))
    normalized = multivariate_normal.logpdf(y, cov=cov) - log_scale
    terms = []
    cursor = 0
    weights_full, weights_comp = 0., 0.
    for band, cols, a, b in batches:
        keep = mask[cursor:cursor+len(a)]
        cursor += len(a)
        q_local = q[np.ix_(cols,cols)]
        qy_local = y @ q[:,cols]
        # List the exact eight angle representatives, including the antipodes.
        primary = [a, (a+b)/np.sqrt(2), b, (b-a)/np.sqrt(2)]
        for vector in primary+[-p for p in primary]:
            valid = np.any(vector!=0, axis=1)
            vv = vector[valid]
            if len(vv)==0:
                continue
            norm_sq = np.sum((vv@q_local)*vv,axis=1)
            mass = (amp[band]**2*norm_sq)**2/8
            similarity = qy_local @ vv.T / np.sqrt(norm_sq)
            terms.append((similarity,mass,keep[valid]))
            weights_full += mass.sum()
            weights_comp += mass[keep[valid]].sum()
    masses = np.array([0.,weights_full,weights_comp])
    delta = (masses/(2*lam))**.25
    is_valid = delta < cap
    loglike = np.array([normalized, np.full(len(y),np.nan), np.full(len(y),np.nan)])
    for model in (1,2):
        if not is_valid[model]:
            continue
        mixture = np.full(len(y), np.log1p(-lam))
        for t,w,selected in terms:
            if model==2:
                t,w = t[:,selected],w[selected]
            if len(w)==0:
                continue
            # One signed normal per angle. Even pairing is a separate expression.
            log_norm_ratio = norm.logpdf(t,loc=delta[model],scale=np.sqrt(1-delta[model]**2)) - norm.logpdf(t)
            part = logsumexp(log_norm_ratio + np.log(w*lam/masses[model]),axis=1)
            mixture = np.logaddexp(mixture,part)
        loglike[model] = normalized+mixture
    return loglike, delta, is_valid


def prepare(out):
    s = Path("scripts/research/route-b")
    r = Path("results/research/route-b")
    cfg = read("configs/research/route-b/tdcii-v191-step027.json")
    d = cfg["design"]
    theta, layer, split = make_centers(cfg)
    layer_names = [spec["name"] for spec in d["layers"]]
    index = [
        int(np.flatnonzero((layer==layer_names.index("low_acc"))&(split==2))[0]),
        int(np.flatnonzero((layer==layer_names.index("P4_stall_neighborhood"))&(split==2))[0]),
        int(np.flatnonzero((layer==layer_names.index("prior_faces"))&(split==2)&(theta[:,0]==0))[0]),
    ]
    orig = runpy.run_path(str(s/"verify-tdcii-v19-step02.py"))
    old_cfg = orig["read"](orig["CONFIG"])
    step1,_ = orig["input_checks"](old_cfg)
    ctx = runpy.run_path(str(s/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    with np.load(orig["KERNEL"],allow_pickle=False) as f:
        raw = dict(f)
    with np.load(r/"v191-step025/panel.npz",allow_pickle=False) as f:
        scale, chosen = f["fixed_scale"], f["anchor_order"][:1264]
    batches,gram,ids,source_error,gram_error = build_source_bank(
        orig,ctx,raw,cfg["observation"]["positions"],step1,old_cfg,scale)
    del ctx
    print(f"Source replay {source_error:.3g}, Gram {gram_error:.3g}",flush=True)
    mask = np.zeros(len(ids), dtype=bool)
    mask[chosen] = True
    p = runpy.run_path(str(s/"audit-tdcii-p66-lc5.py"))["project_stationary"]
    kernel = CovarianceKernel(raw,p,scale)
    acc,oms = [raw[key]/scale[:,None]/scale for key in ("acc","oms")]
    directions = np.vstack((read(r/"p66-tdcii-lc58-prep/confirmation-plan.json")["directions"],
                            np.diag(np.ptp(d["bounds"],axis=1))))
    rows = []
    for i in index:
        t = theta[i]
        value = kernel.evaluate(t)
        y, p_mean = independent_pairs(i,split[i],t,value,batches,gram,ids,acc,oms,d)
        teacher, forms, teacher_stability = normalized_g_scores(
            y, p_mean, gram, kernel, directions, t, d["bounds"])
        log_scale = np.log(scale).sum()
        loglike,delta,valid = direct_explicit(y,batches,mask,value,log_scale,d["lambda_value"],d["delta_cap"])
        def raw_at(point):
            return direct_explicit(y,batches,mask,kernel.evaluate(point),log_scale,d["lambda_value"],
                                   d["delta_cap"])[0]
        derivative, raw_form, available = fds(
            t,directions[[1,3]],cfg["evaluation"]["thresholds"]["steps"],d["bounds"],raw_at,loglike
        )
        rows.append(dict(theta=t,obs=y,teacher=teacher,center_delta=delta,model_valid=valid,
                         loglike=loglike,teacher_stability=teacher_stability,forms=forms,
                         fd_score=derivative,fd_form=raw_form,fd_valid=available))
        print(f"Row {i} {layer_names[layer[i]]} delta {delta}, teacher FD stability {teacher_stability:.3g}",
              flush=True)
    np.savez(out,indices=index,source_error=source_error,gram_error=gram_error,
             **{key:np.stack([row[key] for row in rows]) for key in rows[0]})


def compare(spot,panel,receipt=None):
    with np.load(spot,allow_pickle=False) as file:
        expected = dict(file)
    with np.load(panel,allow_pickle=False) as file:
        archived = {name:file[name][expected["indices"]] for name in (
            "theta","obs","teacher","center_delta","model_valid","loglike","fd_stencil","fd_valid","fd_score")}
    np.testing.assert_array_equal(archived["theta"],expected["theta"])
    differences = {}
    for name,tol in (("obs",2e-10),("teacher",5e-7),("center_delta",1e-11),("loglike",2e-9)):
        available = expected["model_valid"] if name=="loglike" else slice(None)
        mismatch = np.max(np.abs(archived[name][available]-expected[name][available]))
        np.testing.assert_allclose(archived[name][available],expected[name][available],rtol=0,atol=tol)
        differences[name] = float(mismatch)
        print(f"Spot {name} maximum discrepancy {mismatch:.6g}")
    np.testing.assert_array_equal(archived["model_valid"],expected["model_valid"])
    np.testing.assert_array_equal(archived["fd_stencil"],np.repeat(expected["forms"][...,None],2,axis=2))
    available = np.moveaxis(expected["fd_valid"][...,0],-1,1)
    archived_available = archived["fd_valid"][:,:,[1,3]].transpose(0,1,3,2)
    np.testing.assert_array_equal(available,archived_available)
    expected_fd = np.moveaxis(expected["fd_score"],3,1)
    archived_fd = archived["fd_score"][...,[1,3]].transpose(0,1,2,4,3)
    maximum = np.max(np.abs(expected_fd[available]-archived_fd[available]))
    np.testing.assert_allclose(archived_fd[available],expected_fd[available],atol=2e-7,rtol=0)
    differences["fd_score"] = float(maximum)
    print(f"Spot comparable D/E/E1 raw finite-difference discrepancy {maximum:.6g}")
    if receipt is not None:
        with panel.open("rb") as f:
            panel_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        report = {
            "scope": "Three fixed development holdout rows, no reserved streams",
            "passed": True,
            "panel_sha256": panel_sha256,
            "rows_zero_based": expected["indices"].tolist(),
            "layers": ["low_acc", "P4_stall_neighborhood", "prior_faces_ACC_zero"],
            "max_absolute_differences": differences,
            "caps_and_stencil_membership_match": True,
            "teacher_fd_stability": expected["teacher_stability"].tolist(),
            "phase_sum_peak_relative": float(expected["source_error"]),
            "band_gram_peak_relative": float(expected["gram_error"]),
        }
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    args = argparse.ArgumentParser(
        description=__doc__,
        epilog="First generate ARCHIVE. Then use the same ARCHIVE with --panel and optionally --receipt.",
    )
    args.add_argument("archive", type=Path, help="Temporary independent replay NPZ")
    args.add_argument("--panel", type=Path, help="Production panel NPZ to compare")
    args.add_argument("--receipt", type=Path, help="Write a JSON receipt bound to the production panel")
    inputs = args.parse_args()
    if inputs.receipt is not None and inputs.panel is None:
        args.error("--receipt requires --panel")
    if inputs.panel:
        compare(inputs.archive, inputs.panel, inputs.receipt)
    else:
        prepare(inputs.archive)
