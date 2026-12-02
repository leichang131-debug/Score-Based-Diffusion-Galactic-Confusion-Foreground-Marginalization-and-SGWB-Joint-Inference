#!/usr/bin/env python3
"""Validate normalized joint and same-coordinate block TDC II likelihoods."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from scipy.stats import chi2, kstest

from verify_tdcii_p2_pilot import ROOT, file_digest, read
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.likelihoods.tdcii_correlated import MODES, load_tdcii_correlated, packed_probes
from sgwb_diffusion.physics.foreground import target_band_power
from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection, stationary_real_covariance


ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p3-correlated.json"
MATRIX = ROUTE / "tdcii-p3-experiment-matrix.json"


def rel(a, b):
    return float(np.max(np.abs(a-b))/np.max(np.abs(b)))


def fft_projection_control(saved, positions, case):
    """Check both Fourier signs using the actual preprocessing on six basis draws."""
    transfer = saved["transfer"]
    n, dt = saved["length"].item(), saved["cadence_s"].item()
    count = case["time_tcb_s"].shape[1]
    layout = {"raw_samples_per_segment": count, "cadence_s": dt, "raw_start_indices": np.arange(n//count)*count}
    # Recover the registered local length from the fundamental retained frequency.
    freq = case["frequency"]
    nfft = round(1/(dt*(freq[1]-freq[0])))
    layout["fft_samples"] = nfft
    layout["frequency_grid_hz"] = np.fft.rfftfreq(nfft,dt)
    layout["rfft_bin_indices"] = np.rint(freq*nfft*dt).astype(int)
    rows = real_fft_projection(layout,positions)
    np.testing.assert_array_equal(np.fft.rfft(rows,axis=-1)[:,1:-1],transfer)
    global_bins = [1, int(round(freq[positions[0]]*n*dt)), int(round(freq[positions[-1]]*n*dt))]
    measured = []
    reference = []
    for k in global_bins:
        for z in (1, 1j):
            coeff = np.zeros((n//2+1,3), dtype=complex)
            coeff[k] = z*np.array([1, 0.2+0.6j, -0.5+0.1j])
            raw = np.fft.irfft(coeff,n=n,axis=0)
            fft = tdcii_spectra(raw.reshape(-1,count,3),layout).fft_xyz
            measured.append(packed_probes(fft,positions))
            reference.append((2/n*(transfer[:,k-1,None].conj()*coeff[k]).real).ravel())
    err = rel(measured, np.asarray(reference))
    # An independent real outer-product sum for a single elliptically polarized Fourier mode.
    k = global_bins[1]
    z = np.array([1, 0.2+0.6j, -0.5+0.1j])
    left = np.zeros((len(saved["stationary_frequency_hz"]),3,3),complex)
    left[k-1] = z.conj()[:,None]*z[None,:] * (2*dt/n)
    expected = np.stack(measured[2:4])
    exact = expected.T @ expected / 2
    covariance_error = rel(stationary_real_covariance(transfer,left,n,dt),exact)
    if max(err,covariance_error)>1e-10:
        raise ValueError("Exact window transform disagrees with real time-domain FFT")
    return {"six_real_time_fft_controls_relative_error":err,"single_fourier_mode_covariance_relative_error":covariance_error}


def reference_finite(theta,saved):
    """Assemble covariance with independent channel-wise matrix products."""
    f = saved["stationary_frequency_hz"]
    q = f/10**theta[9]
    omega = 10**theta[6]*(f/0.001)**theta[7] + 10**theta[8]*q**3*(7/(4+3*q*q))**3.5
    h0 = saved["hubble_si"].item()
    shape = (3*h0*h0/(4*np.pi*np.pi)*omega/f**3)
    transfer = saved["transfer"]
    psd = saved["summed_response"] * shape[:,None,None]
    n,dt = saved["length"].item(),saved["cadence_s"].item()
    out = theta[0]**2*saved["acc_real_for_code_unit"] + theta[1]**2*saved["oms_real_for_code_unit"]
    for i,j in np.ndindex(3,3):
        out[i::3,j::3] += ((transfer * psd[:,i,j]) @ transfer.conj().T).real/(n*dt)
    used = saved["populated_band_indices"]
    weights = target_band_power(saved["band_edges_hz"],theta[2:6],h0,saved["reference_frequency_hz"].item(),
                                saved["quadrature_order"].item())[used] / saved["uncut_catalogue_power"]
    common = out.copy()
    for w,l,p in zip(weights,saved["galactic_left"],saved["galactic_pseudo"]):
        # The cross covariance follows E[Re(D_i) Im(D_j)] = Im(P_ij + L_ij)/2.
        size = len(l)
        out[:size,:size] += w*(l+p).real/2
        out[size:,size:] += w*(l-p).real/2
        out[:size,size:] += w*(p+l).imag/2
        out[size:,:size] += w*(p+l).imag.T/2
    return (out+out.T)/2, out-common


def reference_local(theta, saved, case, positions, galactic_real):
    f = case["frequency"][positions]
    q = f / 10**theta[9]
    omega = 10**theta[6]*(f/0.001)**theta[7] + 10**theta[8]*q**3*(7/(4+3*q*q))**3.5
    h0 = saved["hubble_si"].item()
    out = galactic_real.copy()
    ncomplex = len(out)//2
    for day, bin_id in np.ndindex(len(case["time_tcb_s"]), len(positions)):
        j = positions[bin_id]
        left = ((3*h0**2/(4*np.pi**2*f[bin_id]**3)*omega[bin_id])*case["tables/response"][j]
                + (1e-15*theta[0])**2*case["tables/acc_transfer"][j]
                + (1e-12*theta[1])**2*case["tables/oms_transfer"][j])
        left *= case["fft_psd_factor"]/2
        indices = 3*(day*len(positions)+bin_id) + np.arange(3)
        ii = indices+ncomplex
        out[np.ix_(indices,indices)] += left.real
        out[np.ix_(ii,ii)] += left.real
        out[np.ix_(indices,ii)] += left.imag
        out[np.ix_(ii,indices)] -= left.imag
    return (out+out.T)/2


def normalized_reference(cov,y):
    scale = np.sqrt(np.diag(cov))
    scaled = cov/(scale[:,None]*scale)
    eigenvalues, eigenvectors = np.linalg.eigh(scaled)
    if np.any(eigenvalues<=0):
        raise ValueError("Nonpositive independent normalized covariance")
    rotated = eigenvectors.T @ (y/scale)
    return float(-0.5*(len(y)*np.log(2*np.pi) + np.log(eigenvalues).sum()
                       + 2*np.log(scale).sum() + np.sum(rotated**2/eigenvalues)))


def distances(samples,cov):
    s = np.sqrt(np.diag(cov))
    chol = np.linalg.cholesky(cov/(s[:,None]*s))
    whitened = np.linalg.solve(chol,(samples/s).T).T
    return whitened,np.sum(whitened**2,axis=-1)


def statistics(q,df):
    return {"count":len(q),"mean_mahalanobis_squared":float(q.mean()),
            "expected_mean":df,"mean_standard_errors_from_target":float((q.mean()-df)/np.sqrt(2*df/len(q))),
            "central_90_percent_fraction":float(np.mean((chi2.ppf(.05,df)<=q)&(q<=chi2.ppf(.95,df)))),
            "ks_p_value_against_chi_square":float(kstest(q,chi2(df).cdf).pvalue)}


def run(args):
    cfg, build = read(CONFIG),read(args.build_report)
    ensemble_manifest = read(RESULTS/"p2-tdcii-ensemble/verification.json")
    if (file_digest(args.cache)!=build["cache"]["sha256"] or file_digest(args.fixture)!=build["fixture_sha256"]
            or file_digest(CONFIG)!=build["coordinate_config_sha256"]
            or file_digest(args.ensemble)!=ensemble_manifest["artifact"]["sha256"]):
        raise ValueError("Wrong frozen artifacts")
    with np.load(args.cache,allow_pickle=False) as data:
        saved = dict(data)
    positions = saved["probe_positions"]
    modelsets, cases = {}, {}
    for selection in ("primary_interior_pair", "secondary_interior_pair"):
        for experiment,matched in (("E5","E3"),("E6","E4")):
            key = selection+"/"+experiment
            case, models = load_tdcii_correlated(MATRIX,args.fixture,args.cache,experiment,selection)
            original = load_experiment(MATRIX,args.fixture,matched,selection)
            np.testing.assert_array_equal(case["case"]["data/fft_xyz"], original["case"]["data/fft_xyz"])
            np.testing.assert_array_equal(case["prior_bounds_code"],original["prior_bounds_code"])
            modelsets[key],cases[key] = models,case
    primary = cases["primary_interior_pair/E5"]
    truth = primary["case"]["parameters_true"]
    bounds = primary["prior_bounds_code"]
    controls = fft_projection_control(saved,positions,primary["case"])
    rng = np.random.default_rng(cfg["stress_seed"])
    varied = rng.uniform(bounds[:,0],bounds[:,1],(cfg["interior_stress_points"],len(bounds)))
    edge = truth.copy()
    edge[:2] = 0
    points = np.vstack((truth,varied,edge))
    raw = packed_probes(primary["case"]["data/fft_xyz"],positions)
    dimension = len(raw)
    memberships = np.tile(np.repeat(np.arange(dimension//6),3),2)
    mask = memberships[:,None] == memberships
    references = [reference_finite(theta,saved) for theta in points]
    comparisons, corner_checks = [], []
    timing = {}
    outside = truth.copy()
    outside[2]=np.nextafter(bounds[2,0],-np.inf)
    for key,models in modelsets.items():
        y = packed_probes(cases[key]["case"]["data/fft_xyz"],positions)
        for mode,model in models.items():
            start = perf_counter()
            truth_ll = float(model.loglike(truth))
            first = perf_counter()-start
            if model.loglike(outside)!=-np.inf:
                raise ValueError("Outside-domain point accepted")
            start = perf_counter()
            for theta in points:
                float(model.loglike(theta))
            timing[key+"/"+mode]={"first_call_seconds":first,"mean_synchronized_seconds":(perf_counter()-start)/len(points),
                                   "truth_loglike":truth_ll}
            test_count = len(points) if key.startswith("primary_") else 1
            for i,(theta,(ref,gal)) in enumerate(zip(points[:test_count],references[:test_count])):
                cov = np.asarray(model.covariance(theta))
                if mode == MODES[0]:
                    expected = reference_local(theta,saved,cases[key]["case"],positions,np.where(mask,gal,0))
                else:
                    expected = ref if mode == MODES[2] else np.where(mask,ref,0)
                s = np.sqrt(np.diag(cov))
                minimum = float(np.linalg.eigvalsh(cov/(s[:,None]*s))[0])
                error = rel(cov,expected)
                actual = float(model.loglike(theta))
                ll_error = abs(actual-normalized_reference(expected,y))
                corner = i == len(points)-1
                if (minimum<=0 or error>cfg["relative_covariance_tolerance"] or not np.isfinite(actual)
                        or (not corner and ll_error>cfg["absolute_loglike_tolerance"])):
                    raise ValueError(f"Failed {key}/{mode}/{i}: {minimum=} {error=} {ll_error=}")
                if mode!=MODES[2] and np.any(cov[~mask]!=0):
                    raise ValueError("Diagonal comparison leaked cross-block covariance")
                rows = corner_checks if corner else comparisons
                rows.append({"case":key,"mode":mode,"point":i,"loglike":actual,"absolute_error":ll_error,
                                    "relative_covariance_error":error,"min_correlation_eigenvalue":minimum})

    models = modelsets["primary_interior_pair/E5"]
    covariances = {mode:np.asarray(model.covariance(truth)) for mode,model in models.items()}
    with np.load(args.ensemble,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["theta"][1],truth)
        g = np.array([packed_probes(x,positions) for x in data["G_fft_xyz"][1]])
        p = np.array([packed_probes(x,positions) for x in data["P_fft_xyz"][1]])
    corr = covariances[MODES[2]]
    rng = np.random.default_rng(cfg["gaussian_calibration_seed"])
    generated = rng.standard_normal((cfg["gaussian_calibration_draws"],dimension)) @ np.linalg.cholesky(corr).T
    stats = {}
    arrays = {"probe_positions":positions,"candidate_points":points,"finite_window_gaussian_fft_real":generated}
    for mode,cov in covariances.items():
        arrays[mode+"_covariance"]=cov
        for label,values in (("model_gaussian",generated),("p2_7_G",g),("p2_7_P",p)):
            _,q = distances(values,cov)
            arrays[mode+"_"+label+"_mahalanobis_squared"]=q
            stats[mode+"/"+label] = statistics(q,dimension)
    for sample in ("model_gaussian","p2_7_G"):
        item = stats[MODES[2]+"/"+sample]
        if abs(item["mean_standard_errors_from_target"])>4 or item["ks_p_value_against_chi_square"]<.001:
            raise ValueError(f"Gaussian reference calibration failed: {sample}")
    if jax.default_backend()!="cpu" or not jax.config.jax_enable_x64:
        raise ValueError("Expected float64 CPU")
    with args.evidence_array.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    report = {"status":"pass_tdcii_finite_window_and_a_correlated", "code_sha256":{
        str(x.relative_to(ROOT)):file_digest(x) for x in (Path(__file__).resolve(),
            ROOT/"src/sgwb_diffusion/likelihoods/tdcii_correlated.py")},
        "config_sha256":file_digest(CONFIG),"fixture_sha256":build["fixture_sha256"],
        "cache_sha256":build["cache"]["sha256"],"build_report_sha256":file_digest(args.build_report),
        "p2_7_ensemble_sha256":file_digest(args.ensemble),"same_observations_and_prior_as_e3_e4":True,
        "coordinate_count_complex":dimension//2,"coordinate_count_real":dimension,
        "modes":list(MODES),"projection_controls":controls,"candidate_points":points.tolist(),
        "max_regular_absolute_loglike_error":max(x["absolute_error"] for x in comparisons),
        "max_finite_covariance_relative_error":max(x["relative_covariance_error"] for x in comparisons),
        "minimum_scaled_eigenvalue":min(x["min_correlation_eigenvalue"] for x in comparisons),
        "off_block_relative_peak":rel(corr,covariances[MODES[1]]),
        "finite_vs_local_block_relative_peak":rel(covariances[MODES[1]],covariances[MODES[0]]),
        "artifact_sha256":file_digest(args.evidence_array),
        "cases":comparisons,"double_zero_noise_boundary_diagnostics":corner_checks,"timing":timing,"calibration":stats}
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"PASS: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","cache","ensemble","build-report","output","evidence-array"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
