#!/usr/bin/env python3
"""Verify fixed prewhitening as a change of coordinates on the dense D law."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS


PROTOCOL = Path("configs/research/route-b/v193-step0604/protocol.json")
ROOT = Path("results/research/route-b")
HISTORICAL = ROOT/"p66-tdcii-lc54/known-answer.npz"
STABLE = ROOT/"p66-tdcii-lc54/curvature.npz"
MODES = ("diagonal_only", "development_anchor", "window_only")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def fingerprint(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8")).hexdigest()


def check(ok, case):
    if not ok:
        raise ValueError(case)


def rel(a, b):
    scale = np.linalg.norm(b)
    return float(np.linalg.norm(a-b)/scale) if scale else float(np.any(a != b))


def factor(covariance):
    variance = covariance.diagonal()
    check(np.isfinite(covariance).all() and np.all(variance > 0),
          "Covariance has nonfinite values or nonpositive variances")
    scale = np.sqrt(variance)
    scaled = covariance/scale[:,None]/scale[None,:]
    lower = cholesky((scaled+scaled.T)*.5,lower=True,check_finite=False)
    logdet = float(2*(np.log(scale).sum()+np.log(lower.diagonal()).sum()))
    return lower, scale, logdet


def absolute(factored, row_observations):
    lower, scale, logdet = factored
    white = solve_triangular(lower,row_observations.T/scale[:,None],lower=True,check_finite=False)
    quadratic = np.sum(white**2,axis=0)
    raw = -.5*(len(lower)*np.log(2*np.pi)+logdet+quadratic)
    return raw, quadratic, white


def relative(change, center_factor, white):
    """Stable endpoint-centered ratio, after differencing original covariances."""
    chol, scale, _ = center_factor
    result = solve_triangular(chol,change/scale[:,None]/scale[None,:],
                               lower=True,check_finite=False)
    result = solve_triangular(chol,result.T,lower=True,check_finite=False)
    delta = (result+result.T)*.5
    moved = delta @ white
    # I + delta is positive definite for the exact target.
    delta.flat[::len(delta)+1] += 1
    lower = cholesky(delta,lower=True,check_finite=False)
    ratio = -np.log(lower.diagonal()).sum()+.5*np.sum(moved*cho_solve((lower,True),white),axis=0)
    return ratio


def maps(nfft, bins, anchor, days):
    masks = [np.asarray(bins)]*days
    return {
        "diagonal_only":FixedWindowPrewhitening.from_anchor(anchor,masks,diagonal_only=True),
        "development_anchor":FixedWindowPrewhitening.from_anchor(anchor,masks),
        "window_only":FixedWindowPrewhitening.from_window(nfft,masks),
    }


def derivatives(values, near, steps):
    step = np.asarray(steps)[None,:,None]
    a, b = values[near[:,:,0]], values[near[:,:,1]]
    derivative = (b-a)/(2*step)
    curve = ((b-values[0])+(a-values[0]))/step**2
    return derivative,curve


def stable_budget(candidate, raw, reference_second, historical, near, steps, matched):
    a,b = np.triu_indices(len(raw),1)
    anchors = (candidate-raw)
    dual = raw-reference_second
    # Include the exact-reference dual gap pointwise for every pair.
    err = (anchors[b]-anchors[a])
    uncertainty = np.abs(dual[b]-dual[a])
    upper = np.abs(err)+uncertainty
    near_nodes = np.unique(np.r_[0,near.ravel()])
    split = ~np.isin(a,near_nodes) | ~np.isin(b,near_nodes)
    separate = lambda z: float(np.sqrt(np.mean(z**2)))
    e0 = matched-historical
    sd,cd = derivatives(anchors,near,steps)
    sdu,cdu = derivatives(dual,near,steps)
    _, raw_curvature = derivatives(raw,near,steps)
    historical_offset = raw-historical
    # The archived mixed arithmetic uses a second physical reconstruction.
    # Account for the entire observed reference discrepancy in the full band.
    verification_uncertainty = np.abs(historical_offset[b]-historical_offset[a])
    combined_budget = upper + verification_uncertainty
    sarchive,carchive = derivatives(historical_offset,near,steps)
    result = dict(
        direct_near_nat_max=float(np.abs(err[~split]).max()),
        direct_far_nat_max=float(np.abs(err[split]).max()),
        reference_pair_bound_nat=float(uncertainty.max()),
        near_with_reference_nat_max=float(combined_budget[~split].max()),
        far_with_reference_nat_max=float(combined_budget[split].max()),
        with_reference_rmse=separate(combined_budget),
        independent_historical_pair_bound_nat=float(verification_uncertainty.max()),
        e0_matched_rmse=separate(e0[b]-e0[a]),
        score_with_reference_nat_per_u_max=float(np.max(np.abs(sd)+np.abs(sdu)+np.abs(sarchive))),
        curvature_with_reference_scaled_max=float(np.max((np.abs(cd)+np.abs(cdu)+np.abs(carchive))/np.maximum(1,np.abs(raw_curvature)))),
        historical_absolute_difference_nat_max=float(np.abs(candidate-historical).max()),
        historical_pair_difference_nat_max=float(np.ptp(candidate-historical,axis=0).max()),
        near_pairs=int(np.count_nonzero(~split)),far_pairs=int(np.count_nonzero(split)),
        pair_observation_count=int(upper.size),
    )
    return result, np.stack((err,uncertainty,verification_uncertainty))


def check_budget(metrics, limits):
    rmse = min(limits["pair_rmse_nat_cap"],limits["pair_rmse_relative_to_matched"]*metrics["e0_matched_rmse"])
    return (
        max(metrics["reference_pair_bound_nat"],metrics["independent_historical_pair_bound_nat"]) <= limits["strict_reference_pair_nat_max"]
        and metrics["near_with_reference_nat_max"] <= limits["full_near_max_with_reference_nat"]
        and metrics["far_with_reference_nat_max"] <= limits["full_far_max_with_reference_nat"]
        and metrics["with_reference_rmse"] <= rmse
        and metrics["score_with_reference_nat_per_u_max"] <= limits["direction_nat_per_u_max"]
        and metrics["curvature_with_reference_scaled_max"] <= limits["scaled_curvature_max"]
    )


def full_or_marginal(family, transform, observations, templates, matrices, ids,
                     reference, history, historical, steps, limits, arrays):
    before = perf_counter()
    dimension = observations.shape[1]
    label = "full" if ids is None else "small"
    marker = f"{label}_{family}"
    raw_xyz_jac = (dimension//3)*np.log(6.)
    fetch = (lambda m:np.asarray(m)) if ids is None else (lambda m:m[np.ix_(ids,ids)])
    baseline = fetch(matrices[0])
    observation_hash = fingerprint(observations)
    transform_hash = transform.fingerprint
    transformed = transform.forward(observations)
    ww = rel(transform.inverse(transformed),observations)
    template_w = transform.forward(templates)
    template_error = rel(transform.inverse(template_w),templates)
    center = factor(transform.covariance(baseline))
    center_value, _, fixed_state = absolute(center,transformed)
    center_value = center_value+transform.logabsdet+raw_xyz_jac
    rows = []
    for i, matrix in enumerate(matrices):
        data = fetch(matrix)
        mapped = transform.covariance(data)
        direct = factor(mapped)
        roundtrip = rel(transform.inverse_covariance(mapped),data)
        del mapped
        omission, quadratic, _ = absolute(direct,transformed)
        stable_difference = relative(transform.covariance(data-baseline),center,fixed_state) if i else np.zeros(len(observations))
        rows.append((omission,quadratic,direct[-1],stable_difference,roundtrip))
        if label == "full" and (i+1)%5 == 0:
            print(f"{family} {i+1}/{len(matrices)} full exact changes",flush=True)
    omit, quad, logdet, centered, roundtrip = map(np.asarray,zip(*rows,strict=True))
    raw_chart = omit+transform.logabsdet
    absolute_original = raw_chart+raw_xyz_jac
    stable = center_value+centered
    exp = reference[f"{label}_stable_reference"]
    cholesky_center = reference[f"{label}_center_density"]
    lu = reference[f"{label}_centered_lu"]+cholesky_center
    historic_prefix = "marginal" if label == "small" else "full"
    metrics, pair_errors = stable_budget(stable,exp,lu,historical[f"{historic_prefix}_stable_reference"],
                                         history["near"],steps,history[f"{historic_prefix}_matched"])
    omitted = omit+raw_xyz_jac
    absolute_error = float(np.abs(absolute_original-exp).max())
    stable_absolute_error = float(np.abs(stable-exp).max())
    omission_error = float(np.abs(omitted-exp).max())
    omitted_constant_defect = float(np.max(np.abs((absolute_original-omitted)-transform.logabsdet)))
    stable_vs_direct = float(np.abs(stable-absolute_original).max())
    direct_absolute_limit = limits["strict_reference_pair_nat_max"]
    det_center_gap = abs(logdet[0] - 2*transform.logabsdet - reference[f"{label}_center_logdet"].item())
    quadratic_center_gap = float(np.abs(quad[0]-reference[f"{label}_center_quadratic"]).max())
    unchanged = (transform.fingerprint == transform_hash and fingerprint(observations) == observation_hash)
    accept = (
        max(ww,template_error,float(roundtrip.max())) <= limits["relative_roundtrip_max"]
        and check_budget(metrics,limits) and unchanged
        and max(absolute_error,stable_absolute_error,stable_vs_direct,det_center_gap,quadratic_center_gap) <= direct_absolute_limit
        and omitted_constant_defect <= limits["good_small_absolute_nat_max"]
        and omission_error > limits["good_small_absolute_nat_max"]
    )
    if label == "small":
        accept = (accept and max(absolute_error,stable_absolute_error,stable_vs_direct) <= limits["good_small_absolute_nat_max"]
                  and metrics["near_with_reference_nat_max"] <= limits["good_small_pair_nat_max"]
                  and metrics["far_with_reference_nat_max"] <= limits["good_small_pair_nat_max"])
    arrays.update({
        marker+"_stable_raw_xyz":stable,marker+"_absolute_raw_xyz":absolute_original,
        marker+"_without_W_jacobian_raw_xyz":omitted,marker+"_quadratic":quad,
        marker+"_transformed_logdet":logdet,marker+"_covariance_roundtrip":roundtrip,
        marker+"_pair_error_and_reference_bound":pair_errors,
    })
    return dict(
        passed=bool(accept), transform_sha256=transform_hash,
        observation_sha256=observation_hash, input_hash_and_transform_unchanged=bool(unchanged),
        dimension=dimension, observation_count=len(observations), covariance_nodes=len(matrices),
        vector_roundtrip_relative=ww, template_roundtrip_relative=template_error,
        covariance_roundtrip_max_relative=float(roundtrip.max()),
        transform_logabsdet=transform.logabsdet, raw_xyz_jacobian=raw_xyz_jac,
        absolute_against_dense_nat=absolute_error, stable_absolute_against_dense_nat=stable_absolute_error,
        omitted_absolute_nat=omission_error, jacobian_constant_reproduction_nat=omitted_constant_defect,
        stable_vs_absolute_direct_nat=stable_vs_direct,
        corrected_center_logdet_difference=det_center_gap, center_quadratic_difference=quadratic_center_gap,
        min_center_cholesky_pivot=float(center[0].diagonal().min()),
        case_seconds=perf_counter()-before, point_pair_and_derivative_gates=metrics,
    )


def mask_fixture(cfg, output):
    """Independent explicit rows with different valid time samples and bin masks."""
    rng = np.random.default_rng(np.random.SeedSequence([
        cfg["development_randomness"]["root"],cfg["development_randomness"]["roles"]["masked_fixture"]]))
    nfft = 32
    mask = np.ones((2,nfft),dtype=bool)
    mask[0,[3,14,19]] = False
    mask[1,[2,17]] = False
    bins = [np.array([1,2,7,8]),np.array([2,3,5])]
    transform = FixedWindowPrewhitening.from_window(nfft,bins,valid_samples=mask)
    independent = []
    blocks = []
    for day,keep in enumerate(bins):
        t = np.flatnonzero(mask[day])
        centered = np.eye(len(t))-1/len(t)
        f = np.exp(-2j*np.pi*keep[:,None]*t/nfft)*np.hanning(nfft)[t]
        rows = f @ centered
        for part in (rows.real,-rows.imag):
            gram = part@part.T
            blocks.append(gram)
        independent.append(np.kron(np.stack((rows.real,-rows.imag),axis=1).reshape(-1,len(t)),XYZ_BASIS))
    from scipy.linalg import block_diag
    a = block_diag(*independent)
    # Add finite correlated time variance to exercise real/imag and channel coupling.
    coefficients = rng.normal(size=(a.shape[1],12))
    c = a@(np.eye(a.shape[1])+coefficients@coefficients.T/20)@a.T
    identity = np.eye(len(c))
    operator = transform.forward(identity).T
    actual = transform.covariance(c)
    vector = rng.normal(size=(5,len(c)))
    z = transform.forward(vector)
    candidate = absolute(factor(actual),z)[0]+transform.logabsdet
    raw = absolute(factor(c),vector)[0]
    logdet = np.linalg.slogdet(operator)[1]
    # Directly check the Gram-induced standardization on each part within each day.
    iid = a @ a.T
    normalized = transform.covariance(iid)
    part_errors = []
    first = 0
    for day in bins:
        grouped = np.arange(len(day)*6).reshape(-1,6)+first
        for channel in range(6):
            index = grouped[:,channel]
            sub = normalized[np.ix_(index,index)]
            part_errors.append(rel(sub,np.eye(len(day))*(XYZ_BASIS@XYZ_BASIS.T)[channel%3,channel%3]))
        first += len(day)*6
    vector_round = rel(transform.inverse(z),vector)
    cov_round = rel(transform.inverse_covariance(actual),c)
    congruence = rel(actual,operator@c@operator.T)
    density = float(max(np.abs(candidate-raw)))
    determinant_error = abs(float(logdet-transform.logabsdet))
    tol = cfg["acceptance"]["relative_roundtrip_max"]
    check(max(vector_round,cov_round,congruence,max(part_errors),determinant_error) <= tol
          and density <= cfg["acceptance"]["good_small_absolute_nat_max"],"Masked window oracle failed")
    output.update(masked_raw_covariance=c,masked_operator=operator,masked_transformed_covariance=actual,
                  masked_observations=vector,masked_raw_density=raw,masked_corrected_density=candidate,
                  masked_valid_samples=mask)
    return dict(
        passed=True, dimensions=len(c), retained_bins=[b.tolist() for b in bins],
        valid_samples_per_day=mask.sum(axis=1).tolist(), vector_roundtrip_relative=vector_round,
        covariance_roundtrip_relative=cov_round, independent_congruence_relative=congruence,
        independent_window_block_white_relative=max(part_errors), absolute_density_nat=density,
        determinant_nat_error=determinant_error, transform_sha256=transform.fingerprint,
    )


def paired_public_controls(cfg, transforms, cov, arrays):
    """Two preexisting public physical G/P observations in the exact 60D chart."""
    path = ROOT/"v191-step04-confirmation/probe-physical.npz"
    with np.load(path,allow_pickle=False) as f:
        scale = f["scale"]
        stress_observations = f["obs"][:,0]*scale
        stress_cov = f["covariance"]*scale[:,None]*scale
        target = stress_cov[0]
    small_anchor_error = rel(cov,target)
    check(small_anchor_error <= 1e-10, "Public paired covariance target disagrees with physical anchor")
    output = {}
    for name,w in transforms.items():
        full_raw, full_corrected, full_unadjusted = [], [], []
        for pair,candidate in zip(stress_observations,stress_cov,strict=True):
            l0 = absolute(factor(candidate),pair)[0]
            without = absolute(factor(w.covariance(candidate)),w.forward(pair))[0]
            full_raw.append(l0)
            full_unadjusted.append(without)
            full_corrected.append(without+w.logabsdet)
        raw = np.array(full_raw)
        new = np.array(full_corrected)
        gap = new-raw
        abs_error, pair_error = float(np.abs(gap).max()),float(np.ptp(gap,axis=0).max())
        check(max(abs_error,pair_error)<=cfg["acceptance"]["good_small_absolute_nat_max"],"Public paired density fail")
        output[name] = {"absolute_nat_max":abs_error,"center_difference_nat_max":pair_error,
                        "original_only_natural_measure":True}
        arrays[f"public_{name}_raw_density"] = raw
        arrays[f"public_{name}_corrected_density"] = new
        arrays[f"public_{name}_omitted_density"] = np.array(full_unadjusted)
    arrays["public_observations"] = stress_observations
    return dict(passed=True,covariance_relative=small_anchor_error,
                observation_count=int(stress_observations.shape[0]*stress_observations.shape[1]),
                point_specific_stress_observations=True,group_count=len(stress_observations),
                observations_sha256=fingerprint(stress_observations), centre_controls=output, normalized_archive_unscaled_to_input_chart=True)


def development_full_pair(cfg, transforms, cache, arrays):
    """Attach independent stationary draws to the already public 06.0.2 foreground pair."""
    from sgwb_diffusion.likelihoods.tdcii_stationary_operator import ObservationOperator
    from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
    from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz

    sources = ROOT/"v193-step0602/population-retarded/streamed-actions.npz"
    spectra = ROOT/"v193-step0603/spectral-tables.npz"
    with np.load(sources,allow_pickle=False) as source, np.load(spectra,allow_pickle=False) as spec:
        theta = np.asarray(cfg["development_anchor"]["theta"]).copy()
        theta[2:6] = source["theta_gb"][1]
        raw_pair = source["observations"][1,:,0]
        tables = {name:spec[name] for name in ("frequency_hz","response","acc_transfer","oms_transfer")}
        psd = stationary_component_psds(tables,theta,spec["hubble_si"].item())
    layout = cfg["layout"]
    count = layout["raw_samples_per_day"]
    nfft = layout["fft_samples"]
    bins = np.arange(layout["full_fft_bin_inclusive"][0],layout["full_fft_bin_inclusive"][1]+1)
    days = layout["days"]
    dt = layout["cadence_s"]
    length = days*count
    root = cfg["development_randomness"]["root"]
    role = cfg["development_randomness"]["roles"]["fixed_G_P_stationary_components"]
    keys = [[root, role, i] for i in range(4)]
    draws = [draw_stationary_xyz(np.random.default_rng(np.random.SeedSequence(key)),component[1:-1],length,dt)
             for key,component in zip(keys,psd.values(),strict=True)]
    a = ObservationOperator(length,nfft,np.arange(days)*count+layout["crop_each_side"],bins)
    stationary = a.forward(np.sum(draws,axis=0))
    paired = raw_pair+stationary
    # Fixed observation across stress candidates; its injection model is for
    # provenance, while evaluating density identities needs no candidate truth.
    candidates = [0,19,25]
    raw_result, by_method = [], {name: [] for name in transforms}
    for index in candidates:
        c = np.load(cache/f"cov-{index}.npy",mmap_mode="r",allow_pickle=False)
        raw_result.append(absolute(factor(c),paired)[0])
        for name,transform in transforms.items():
            result = absolute(factor(transform.covariance(c)),transform.forward(paired))[0]
            by_method[name].append(result+transform.logabsdet)
    raw_result = np.array(raw_result)
    result = {}
    for name, points in by_method.items():
        gap = np.array(points)-raw_result
        pair_delta = float(np.ptp(gap,axis=0).max())
        check(pair_delta <= cfg["acceptance"]["strict_reference_pair_nat_max"],"Development G/P pair density")
        result[name] = {"absolute_nat_max":float(np.abs(gap).max()),"fixed_observation_pair_nat_max":pair_delta}
        arrays[f"new_gp_{name}_with_jacobian"] = np.array(points)
    arrays.update(new_gp_raw_density=raw_result,new_gp_paired_observations=paired)
    return dict(passed=True, source_archive_sha256=digest(sources),stationary_stream_keys=keys,
                injection_code=theta.tolist(), observation_sha256=fingerprint(paired),
                target_rows=candidates, by_method=result, number_of_probes=len(paired),
                mode="Fresh shared stationary component draws combined with an already public G/P foreground pair")


def main(protocol, cache, out, subset):
    cfg = json.loads(protocol.read_text())
    for name, expected in cfg["pinned_sha256"].items():
        check(digest(Path(name)) == expected,f"Frozen input changed: {name}")
    paths = [cache/f"cov-{i}.npy" for i in range(26)]
    anchored = np.load(cache/"anchor.npy",mmap_mode="r",allow_pickle=False)
    matrices = [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
    matrix_hashes = [digest(p) for p in paths]
    generator = json.loads((cache/"physical-reference.json").read_text())
    check(matrix_hashes == [r["sha256"] for r in generator["matrices"][1:]]
          and digest(cache/"anchor.npy") == generator["matrices"][0]["sha256"],
          "Input covariance differs from the frozen exact replay")
    with np.load(HISTORICAL,allow_pickle=False) as f, np.load(STABLE,allow_pickle=False) as stable, \
            np.load(cache/"raw-reference.npz",allow_pickle=False) as raw:
        history = {name:f[name] for name in ("G_observations","theta","near","far","full_matched","marginal_matched")}
        historical = {name:stable[name] for name in ("full_stable_reference","marginal_stable_reference")}
        reference = {key:raw[key] for key in raw.files}
    np.testing.assert_array_equal(history["theta"],reference["theta"])
    full = history["G_observations"]
    check(full.shape == (64,4740),"Incomplete full-band historical denominator")
    layout = cfg["layout"]
    nfft = layout["fft_samples"]
    days = layout["days"]
    bins = np.arange(layout["full_fft_bin_inclusive"][0],layout["full_fft_bin_inclusive"][1]+1)
    mini = reference["small_indices"]
    small = full[:,mini]
    np.testing.assert_array_equal(small,reference["G_observations_60"])
    full_maps = maps(nfft,bins,anchored,days)
    marg_maps = maps(nfft,np.array(layout["projection_fft_bins"]),anchored[np.ix_(mini,mini)],days)
    rng = np.random.default_rng(np.random.SeedSequence([
        cfg["development_randomness"]["root"], cfg["development_randomness"]["roles"]["synthetic_templates"]]))
    templates = rng.standard_normal((5,4740))*np.sqrt(anchored.diagonal())
    result, arrays = {}, {"theta":history["theta"],"near":history["near"],
                         "near_and_far_pairs":reference["pair_indices"]}
    out.mkdir(parents=True,exist_ok=False)
    for mode in subset:
        fid = full_maps[mode]
        fsm = marg_maps[mode]
        result[mode] = dict(
            full=full_or_marginal(mode,fid,full,templates,matrices,None,reference,history,historical,
                                  cfg["uncompressed"]["steps"],cfg["acceptance"],arrays),
            small=full_or_marginal(mode,fsm,small,templates[:,mini],matrices,mini,reference,history,historical,
                                   cfg["uncompressed"]["steps"],cfg["acceptance"],arrays),
            full_factor_diagnostics=fid.diagnostics(), small_factor_diagnostics=fsm.diagnostics(),
        )
    fixture = mask_fixture(cfg,arrays)
    public = paired_public_controls(cfg,{k:marg_maps[k] for k in subset},anchored[np.ix_(mini,mini)],arrays)
    pair = development_full_pair(cfg,{k:full_maps[k] for k in subset},cache,arrays)
    evidence = out/"density-conservation.npz"
    np.savez_compressed(evidence,**arrays)
    report = dict(
        protocol_sha256=digest(protocol), physical_raw_reference_sha256=digest(cache/"raw-reference.npz"),
        physical_anchor_sha256=digest(cache/"anchor.npy"), physical_matrix_sha256=matrix_hashes,
        density_arrays_sha256=digest(evidence),modes=result, masked_fixture=fixture,
        public_pair_checks=public,new_stationary_on_public_foreground_pair=pair, no_truncation=True,
        legacy_sampling=cfg["legacy_sampling"],blind_confirmation_opened=False,
        passed=all(s["full"]["passed"] and s["small"]["passed"] for s in result.values()),
    )
    (out/"density-conservation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not report["passed"]:
        raise RuntimeError("Density acceptance failed; see retained complete receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--physical",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=MODES,action="append")
    args = parser.parse_args()
    main(args.protocol,args.physical,args.out,args.mode or MODES)
