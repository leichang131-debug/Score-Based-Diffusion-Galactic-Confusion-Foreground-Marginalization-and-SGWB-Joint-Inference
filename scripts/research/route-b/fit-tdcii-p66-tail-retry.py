#!/usr/bin/env python3
"""Diagnose v2 tails and freeze the G B-linear v3 proposal."""
import argparse
from pathlib import Path
import runpy
from time import perf_counter

import arviz as az
import numpy as np
from scipy.special import logit

from sgwb_diffusion.inference.p66_evidence import digest, read, require_receipt, stream_keys, write_receipt

HERE = Path(__file__).resolve()
S = runpy.run_path(str(HERE.with_name("sample-tdcii-p66.py")))
ROOT = S["ROOT"]
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-joint-retry-v3.json"
FIT = runpy.run_path(str(HERE.with_name("fit-tdcii-p66-weighted-mixture.py")))["fit"]


def source(path, cfg):
    audit = path / "formal/audit.json"
    r = require_receipt(audit)
    identity = r["identity"]
    if (r["stage"] != "formal" or r["passed"] or r["extend_eligible"]
            or identity["id"] != cfg["observation"] or
            f"{identity['cell']}-{identity['method']}" != cfg["target"]):
        raise ValueError(f"Unexpected development source: {path}")
    with np.load(path / "formal/checkpoint.npz", allow_pickle=False) as a:
        x = a["draws"][:, read(audit)["warmup"]:]
    return x, r


def tail_diagnostics(draws, names, quantiles):
    report = {}
    for name in ("alpha2", "alpha_ast"):
        j = names.index(name)
        values = draws[..., j]
        rows = {}
        for q in quantiles:
            cut = float(np.quantile(values, q))
            # ArviZ quantile ESS operates on the indicator x <= quantile.
            # Complementing the upper indicator preserves its ESS.
            flag = values <= cut if q < 0.5 else values > cut
            visits = []
            for x, mask in zip(draws, flag, strict=True):
                changes = np.diff(np.r_[False, mask, False].astype(int))
                lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
                visits.append(dict(mass=float(mask.mean()),
                    crossings=int(np.count_nonzero(np.diff(mask))),
                    longest_visit=int(lengths.max()) if lengths.size else 0,
                    unique_joint_states=int(len(np.unique(x[mask],axis=0)))))
            rows[str(q)] = dict(cut=cut, quantile_ess=float(az.ess(values, method="quantile", prob=q)),
                                chains=visits)
        report[name] = rows
    return report


def capped_draws(draws, stride, cap):
    points, weights = [], []
    for chain in draws:
        # Group exact repeats within each chain and cap their fitting influence.
        # This changes the proposal fit only. All draws remain in the audits.
        unique, count = np.unique(chain[::stride], axis=0, return_counts=True)
        weight = np.minimum(count, cap).astype(float)
        points.append(unique)
        weights.append(weight / weight.sum() / len(draws))
    return np.concatenate(points), np.concatenate(weights)


def build(output):
    start = perf_counter()
    cfg = read(CONFIG)
    _, matrix, _, _ = S["P"]["registry"]()
    names = matrix["prior"]["parameter_order"]
    lo, hi = np.asarray(matrix["prior"]["bounds_code"]).T
    v2_path = ROOT / cfg["v2_archive"]
    v2, r = source(v2_path, cfg)
    old, prev = source(ROOT / cfg["earlier_archive"], cfg)
    target_sha = r["identity"]["receipt_sha256"]
    proposal_path = v2_path/"proposal.json"
    if (prev["identity"]["receipt_sha256"] != target_sha
            or digest(proposal_path) != r["identity"]["proposal_sha256"]):
        raise ValueError("Development sources disagree with frozen target or proposal")
    readbacks = tail_diagnostics(v2, names, cfg["tail_quantiles"])

    xa, wa = capped_draws(v2, cfg["retained_stride"], cfg["fit_repeat_cap"])
    xb, wb = capped_draws(old, cfg["retained_stride"], cfg["fit_repeat_cap"])
    x = np.concatenate([xa, xb])
    fraction = cfg["earlier_fit_fraction"]
    w = np.r_[(1 - fraction) * wa, fraction * wb]
    z = logit((x-lo)/(hi-lo))
    if not np.isfinite(z).all():
        raise ValueError("Invalid development coordinates")
    center = w @ z
    deviations = z-center
    covariance = (deviations.T*w) @ deviations
    root = np.linalg.cholesky(covariance)
    white = np.linalg.solve(root, deviations.T).T

    chain_hashes = [r["checkpoint_sha256"], prev["checkpoint_sha256"]]
    binding = dict(target_sha256=target_sha, source_checkpoints=chain_hashes, config_sha256=digest(CONFIG))
    fit_key, test_key = (stream_keys(cfg["fit_master"], ["proposal-fit", purpose], binding, count=1)[0]
                         for purpose in ("fit","hastings-check"))
    centers, shapes, proportions, objective = FIT(white, w, cfg["base_components"], fit_key)
    mass = cfg["mixture_mass"]
    components = [dict(center=(center+root@m).tolist(), shape=(root@c@root.T).tolist(), df=12)
                  for m,c in zip(centers,shapes,strict=True)]
    weights = list(mass["development_fit"]*proportions)

    def add(mask, weight):
        block = z[mask]
        if len(block) < 20:
            raise ValueError("Insufficient distinct states for a tail or peak-region component")
        ww = w[mask]/w[mask].sum()
        m = ww@block
        delta = block-m
        c = .95*((delta.T*ww)@delta)+.05*covariance
        components.append(dict(center=m.tolist(),shape=c.tolist(),df=8))
        weights.append(weight)
        return len(block)

    strata = {}
    # Upper Galactic slope and lower AST slope are the v2 trouble spots.
    for name, quantile in (("alpha2", "0.95"), ("alpha_ast", "0.05")):
        j = names.index(name)
        cut = readbacks[name][quantile]["cut"]
        mask = x[:,j]>cut if quantile=="0.95" else x[:,j]<=cut
        # Give tail states on both sides of the mid-frequency separator support.
        for k, band in enumerate((x[:,9]<-2.5, x[:,9]>=-2.5)):
            strata[f"{name}/{quantile}/peak-half-{k}"]=add(mask&band,mass["focused_tails"]/4)
    bins = np.digitize(x[:,9],cfg["peak_cuts"])
    for i, weight in enumerate(cfg["regional_weights"]):
        strata[f"peak-region-{i}"]=add(bins==i, mass["peak_regions"]*weight)

    defense = read(proposal_path)["tail_mixture"]
    components.extend(defense["components"])
    weights.extend(mass["v2_defensive"]*np.asarray(defense["weights"]))
    axes = [names.index(x) for x in cfg["conditional_coordinates"]]
    proposal = dict(center=center.tolist(), covariance=covariance.tolist(),
        target_receipt_sha256=target_sha, conditional_axes=axes,
        local_kernel=dict(version=1, axes=axes, probability=cfg["conditional_probability"],
                          covariance=covariance[np.ix_(axes,axes)].tolist()),
        tail_mixture=dict(version=1, weights=weights, components=components),
        retry_fit=dict(rng_plan=dict(master_seed=cfg["fit_master"], fit_key=fit_key, check_key=test_key),
            source_checkpoint_sha256=chain_hashes, config_sha256=digest(CONFIG),
            script_sha256=digest(HERE), objective=objective))
    mixture = S["M"]["Proposal"](proposal, S["M"]["read"](S["M"]["CONFIG"]))
    conditional = S["ConditionalProposal"](mixture, axes)
    rng = np.random.default_rng(test_key)
    errors = []
    for point in mixture.draw(rng, 128):
        candidate, ratio = conditional.draw(point,rng)
        np.testing.assert_array_equal(candidate[conditional.fixed],point[conditional.fixed])
        errors.append(ratio-(mixture.logpdf(point)-mixture.logpdf(candidate)))
    np.testing.assert_allclose(errors,0,atol=1e-8,rtol=0)
    output.mkdir(parents=True,exist_ok=False)
    p = output/"proposal.json"
    write_receipt(p,proposal)
    rpath = output/"rng-plan.json"
    write_receipt(rpath,dict(version=1,attempt=output.name,target_sha256=target_sha,
        proposal_sha256=digest(p),proposal_fit=cfg["fit_master"],pilot=cfg["pilot_master"],
        production=cfg["production_master"],confirmation=cfg["confirmation_masters"]))
    write_receipt(output/"fit-audit.json",dict(v2_tails=readbacks, v2_source_checkpoint_sha256=chain_hashes[0],
        earlier_source_checkpoint_sha256=chain_hashes[1],proposal_sha256=digest(p),rng_plan_sha256=digest(rpath),
        components=len(components), conditional_coordinates=cfg["conditional_coordinates"],
        component_support_counts=strata, conditional_ratio_max_error_nat=float(np.max(np.abs(errors))),
        elapsed_seconds=perf_counter()-start))
    print("Frozen v3",digest(p),"maximum Hastings error",max(abs(x) for x in errors),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    build(parser.parse_args().output)
