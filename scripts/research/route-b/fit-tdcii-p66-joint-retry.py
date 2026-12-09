#!/usr/bin/env python3
"""Freeze a ten-dimensional mixture and a nine-dimensional G B-linear update."""
import argparse
from copy import deepcopy
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import logit

from sgwb_diffusion.inference.p66_evidence import digest, read, require_receipt, stream_keys, write_receipt

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "sample-tdcii-p66.py"))
F = runpy.run_path(str(HERE / "fit-tdcii-p66-weighted-mixture.py"))["fit"]
ROOT = S["ROOT"]
PLAN = ROOT / "configs/research/route-b/tdcii-p66-joint-retry.json"


def check_source(parent, passed, method, cfg):
    audit = parent / "formal/audit.json"
    verified = require_receipt(audit)
    identity = verified["identity"]
    if (verified["passed"] != passed or identity["method"] != method or identity["stage"] != "formal"
            or identity["cell"] != "G" or identity["id"] != cfg["observation"]):
        raise ValueError(f"Unregistered proposal development source: {parent}")
    proposal = parent / "proposal.json"
    if digest(proposal) != identity["proposal_sha256"]:
        raise ValueError(f"Changed source proposal: {parent}")
    return verified, read(proposal)


def build(output, plan):
    start = perf_counter()
    cfg = read(plan)
    previous_attempt = cfg.get("required_previous_attempt")
    if previous_attempt:
        first = output.parent / previous_attempt / "restart/audit.json"
        pilot = require_receipt(first)
        settings = S["M"]["read"](S["SETTINGS"])
        if pilot["stage"] != "pilot" or pilot["passed"] or (
                pilot["minimum_crossings"]["-2.95"] >= settings["pilot_min_crossings_per_chain"]):
            raise ValueError("Follow-up requires a verified failure at the lowest crossing")
    frozen, matrix, _, _ = S["P"]["registry"]()
    parent = ROOT / cfg["chain_archive"]
    failed_path = parent / cfg["development_attempt"]
    failed, previous = check_source(failed_path, False, "B-linear", cfg)
    matched, defense = check_source(parent / cfg["defensive_attempt"], True, "A-matched", cfg)
    names = matrix["prior"]["parameter_order"]
    low, high = np.asarray(matrix["prior"]["bounds_code"]).T
    with np.load(failed_path / "formal/checkpoint.npz", allow_pickle=False) as data:
        sample = data["draws"][:, frozen["discard"]::cfg["thin"]].reshape(-1, len(names))
    logits = logit((sample-low)/(high-low))
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite development draws")
    center = logits.mean(axis=0)
    covariance = np.cov(logits.T)
    root = np.linalg.cholesky(covariance)
    white = np.linalg.solve(root, (logits-center).T).T
    target_sha = failed["identity"]["receipt_sha256"]
    source_hashes = {"B-linear": failed["checkpoint_sha256"], "A-matched": matched["checkpoint_sha256"]}
    binding = dict(config_sha256=digest(plan), target_sha256=target_sha, chains_sha256=source_hashes)
    fit_key, check_key = (stream_keys(cfg["fit_master"], ["proposal-fit", key], binding, count=1)[0]
                          for key in ("mixture", "ratio-check"))
    means, cov, proportion, objective = F(
        white, np.full(len(white), 1/len(white)), cfg["components"], fit_key)
    mixture = [dict(center=(center+root@m).tolist(),
                    shape=(root@c@root.T).tolist(), df=12) for m,c in zip(means,cov,strict=True)]
    mass = cfg["mixture_mass"]
    weights = list(mass["fitted"]*proportion)
    bins = np.digitize(sample[:, 9], cfg["peak_cuts"])
    counts = np.bincount(bins, minlength=len(cfg["peak_cuts"])+1)
    if min(counts) < len(names)+1:
        raise ValueError("Insufficient draws to build all registered regional components")
    regional_weights = cfg.get("regional_weights", [1/len(counts)]*len(counts))
    if len(regional_weights) != len(counts) or not np.isclose(sum(regional_weights),1.):
        raise ValueError("Invalid regional weights")
    for band in range(len(counts)):
        points = logits[bins == band]
        # Shrink each region to a shared positive definite reference.
        shape = .9*np.cov(points.T)+.1*covariance
        mixture.append(dict(center=points.mean(axis=0).tolist(), shape=shape.tolist(), df=8))
        weights.append(mass["regional"]*regional_weights[band])
    for label, source in (("previous", previous), ("matched", defense)):
        m = source["tail_mixture"]
        mixture.extend(m["components"])
        weights.extend(mass[label]*np.asarray(m["weights"]))

    axes = [i for i,name in enumerate(names) if name != cfg["fixed_coordinate"]]
    proposal = dict(center=center.tolist(), covariance=covariance.tolist(),
                    target_receipt_sha256=target_sha, conditional_axes=axes,
                    local_kernel=dict(version=1, axes=axes, probability=cfg["local_probability"],
                                      covariance=covariance[np.ix_(axes,axes)].tolist()),
                    tail_mixture=dict(version=1, weights=weights, components=mixture))
    params = S["M"]["read"](S["M"]["CONFIG"])
    global_mix = S["M"]["Proposal"](proposal, params)
    conditional = S["ConditionalProposal"](global_mix, axes)
    rng = np.random.default_rng(check_key)
    difference = []
    for state in global_mix.draw(rng, 128):
        new, ratio = conditional.draw(state, rng)
        np.testing.assert_array_equal(state[conditional.fixed], new[conditional.fixed])
        difference.append(ratio-(global_mix.logpdf(state)-global_mix.logpdf(new)))
    np.testing.assert_allclose(difference, 0., atol=1e-8, rtol=0)
    proposal["retry_fit"] = dict(
        rng_plan={"master_seed": cfg["fit_master"], "fit_key": fit_key, "check_key": check_key},
        source_checkpoint_sha256=source_hashes,
        source_proposal_sha256={"B-linear": failed["identity"]["proposal_sha256"],
                                "A-matched": matched["identity"]["proposal_sha256"]},
        script_sha256=digest(Path(__file__)), config_sha256=binding["config_sha256"],
        development_draws=len(sample), development_draws_by_peak_region=counts.tolist(),
        objective=objective, conditional_ratio_max_abs_error_nat=float(np.max(np.abs(difference))),
        stage="proposal development only")
    output.mkdir(parents=True, exist_ok=True)
    dest = output/"proposal.json"
    rng_path = output/"rng-plan.json"
    if dest.exists() or rng_path.exists():
        raise FileExistsError("Choose a fresh proposal attempt folder")
    write_receipt(dest, proposal)
    write_receipt(rng_path, dict(version=1, attempt=output.name, target_sha256=target_sha,
        proposal_sha256=digest(dest), proposal_fit=cfg["fit_master"], pilot=cfg["pilot_master"],
        production=cfg["production_master"], confirmation=deepcopy(cfg["confirmation_masters"])))
    write_receipt(output/"fit-audit.json", dict(
        target=cfg["target"], observation=cfg["observation"], proposal_sha256=digest(dest),
        rng_plan_sha256=digest(rng_path), fit_wall_seconds=perf_counter()-start,
        components=len(mixture), conditional_coordinates=[names[i] for i in axes],
        regional_counts=counts.tolist(), regional_weights=regional_weights,
        conditional_ratio_max_abs_error_nat=proposal["retry_fit"]["conditional_ratio_max_abs_error_nat"]))
    print(read(output/"fit-audit.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    a = parser.parse_args()
    build(a.output, a.plan)
