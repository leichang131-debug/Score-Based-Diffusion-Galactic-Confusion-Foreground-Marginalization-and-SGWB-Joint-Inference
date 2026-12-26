#!/usr/bin/env python3
"""Exercise the reusable exact factor on observations and template right-hand sides."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import FrequencyGaussianLayout,TDCIIFrequencyGaussian


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
HISTORICAL = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def rel(got, want):
    return float(np.linalg.norm(got-want)/np.linalg.norm(want))


def column_relative(got, want):
    return float(np.max(np.linalg.norm(got-want,axis=0)/np.linalg.norm(want,axis=0)))


def action_controls(factor,c,rhs):
    layout = factor.layout
    permuted = layout.to_frequency(rhs)
    scale = factor.scales
    y = permuted/scale[:,None]
    m = layout.covariance(c)/scale[:,None]/scale
    lower = cholesky(m,lower=True,check_finite=False)
    dense_white = solve_triangular(lower,y,lower=True,check_finite=False)
    dense_solve = cho_solve((lower,True),y,check_finite=False)
    model_solve = factor.tree.solve(y)
    raw_solve = factor.solve(rhs)
    raw_dense = layout.frequency_adjoint(dense_solve/scale[:,None])
    normalized_raw = raw_solve.T @ rhs
    dense_raw = dense_white.T @ dense_white
    white = factor.whiten(rhs)
    native_action = factor.matvec(raw_solve)
    balanced_residual = y-factor.tree.matvec(model_solve)
    variational = 2*np.sum(y*model_solve,axis=0)-np.sum(model_solve*factor.tree.matvec(model_solve),axis=0)
    energy = np.sum(factor.tree.whiten(balanced_residual)**2,axis=0)
    point_terms = np.sum(white**2,axis=0)
    dense_logdet = float(2*(np.log(lower.diagonal()).sum()+np.log(scale).sum()-layout.window.logabsdet))
    known = -.5*(len(m)*np.log(2*np.pi)+dense_logdet+np.sum(dense_white*dense_white,axis=0))
    density = factor.logpdf(rhs)
    return dict(
        exact_relative_solve_balanced=column_relative(model_solve,dense_solve),
        exact_relative_solve_in_input_chart=column_relative(raw_solve,raw_dense),
        raw_recovered_rhs_relative=column_relative(native_action,rhs),
        whitening_inverse_relative=column_relative(factor.unwhiten(white),rhs),
        shared_quadratics_and_template_gram_relative=max(rel(normalized_raw,dense_raw),rel(white.T@white,dense_raw)),
        exact_logdet_difference=float(abs(factor.logdet-dense_logdet)),
        normalized_density_difference=float(np.max(np.abs(density-known))),
        exact_variational_roundoff_gap=float(np.max(np.abs(point_terms-variational-energy))),
        solve_residual_energy_max=float(energy.max()),
    )


def run(protocol,physical,out):
    cfg = json.loads(protocol.read_text())
    location = cfg["physical_cache_manifest"]
    if sha(location) != cfg["pinned_sha256"][location] or sha(HISTORICAL) != cfg["pinned_sha256"][str(HISTORICAL)]:
        raise ValueError("Changed 06.0.4 covariance or observation custody")
    parent = json.loads(Path(location).read_text())
    p = physical/"cov-0.npy"
    if sha(p) != parent["matrices"][1]["sha256"]:
        raise ValueError("Changed center matrix")
    raw = np.load(p,mmap_mode="r",allow_pickle=False)
    spec = cfg["layout"]
    bins = np.arange(spec["full_fft_bin_inclusive"][0],spec["full_fft_bin_inclusive"][1]+1)
    indices = np.arange(len(raw)).reshape(spec["days"],len(bins),6)[:,spec["positions"]].ravel()
    with np.load(HISTORICAL,allow_pickle=False) as f:
        observed = f["G_observations"][:2].T
    rng = np.random.default_rng(np.random.SeedSequence([
        cfg["development_randomness"]["root"],cfg["development_randomness"]["roles"]["acceptance_numerical"]]))
    templates = rng.normal(size=(len(raw),4))*np.sqrt(raw.diagonal())[:,None]
    targets = np.concatenate((observed,templates),axis=1)
    options = (
        ("full",raw,targets,bins,cfg["tree"]["leaf_max_bins"]),
        ("projected",raw[np.ix_(indices,indices)],targets[indices],bins[spec["positions"]],1),
    )
    tests = {}
    for label,c,rhs,f,leaf in options:
        before = perf_counter()
        layout = FrequencyGaussianLayout.from_window(spec["fft_samples"],spec["days"],f)
        g = TDCIIFrequencyGaussian.factor(layout,c,leaf_width=leaf)
        stored = action_controls(g,c,rhs)
        tests[label] = dict(dimension=len(c),relative_metrics=stored,leaf_width=leaf,
                            fixed_window_sha256=layout.window.fingerprint,couplings=sum(
                                x["kind"]=="coupling" for x in g.tree.nodes),
                            factor_and_audit_seconds=perf_counter()-before,
                            shared_rhs_sha256=sha256(np.ascontiguousarray(rhs,dtype="<f8").tobytes()).hexdigest())
        del g
    gate = cfg["error_budget"]["algebra_relative_max"]
    small = tests["projected"]["relative_metrics"]
    full = tests["full"]["relative_metrics"]
    passed = (
        all(max(row["relative_metrics"][k] for k in (
            "exact_relative_solve_balanced","exact_relative_solve_in_input_chart",
            "whitening_inverse_relative","shared_quadratics_and_template_gram_relative")) <= gate
            for row in tests.values())
        and max(small["exact_logdet_difference"],small["normalized_density_difference"]) <= 1e-7
        and max(full["exact_logdet_difference"],full["normalized_density_difference"]) <=
        cfg["error_budget"]["full_direct_reference_absolute_nat_max"]
    )
    report = dict(passed=bool(passed), protocol_sha256=sha(protocol), covariance_sha256=sha(p),
                  number_of_G_right_hand_sides=2, registered_synthetic_templates=4,
                  checks=tests, numerical_scope="Exact shared operator applied to fixed observations and templates",
                  legacy_sampling=cfg["legacy_sampling"],independent_physical_confirmation_opened=False)
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    if not passed:
        raise ValueError("Reusable Gaussian interface did not match exact targets")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.protocol,a.physical,a.out)
