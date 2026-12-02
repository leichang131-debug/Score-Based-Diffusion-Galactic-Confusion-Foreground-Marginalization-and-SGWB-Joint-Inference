#!/usr/bin/env python3
"""Freeze and replay the TDC II Route B block Gaussian reference and probe control."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))
from sgwb_diffusion.data.route_b_features import fft_real_covariance, pack_xyz, unpack_xyz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike, spectrum_components
from sgwb_diffusion.likelihoods.gaussian_reference import ReferenceError
from sgwb_diffusion.likelihoods.tdcii_correlated import load_tdcii_correlated, packed_probes
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import (CHANNEL_BASIS, CHANNEL_LOGDET,
    correlated_probe_coordinates, load_tdcii_route_b_reference)
from sgwb_diffusion.likelihoods.tdcii_null_basis import channel_congruence
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT/"configs/research/route-b/tdcii-p3-handoff.json"
MATRIX = ROOT/"configs/research/route-a/tdcii-p3-experiment-matrix.json"
A = ROOT/"results/research/route-a"
MATCHED = A/"p3-tdcii-matched/band-csd.npz"
CORRELATED = A/"p3-tdcii-correlated/finite-window-cache.npz"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def pinned(path,rev):
    committed = subprocess.check_output(["git","-C",str(ROOT),"show",f"{rev}:{path.relative_to(ROOT)}"])
    if committed != path.read_bytes():
        raise ValueError(f"Frozen upstream result changed: {path}")
    return json.loads(committed)


def direct(y, mean, covariance):
    """Independent scaled Cholesky normalized density, score and divergence."""
    delta = y-mean
    scale = np.sqrt(np.diagonal(covariance,axis1=-2,axis2=-1))
    chol = np.linalg.cholesky(covariance/(scale[..., :,None]*scale[...,None,:]))
    white = np.linalg.solve(chol,(delta/scale)[...,None])
    score = -np.linalg.solve(chol.swapaxes(-1,-2),white)[...,0]/scale
    ldet = 2*(np.log(scale)+np.log(np.diagonal(chol,axis1=-2,axis2=-1))).sum()
    inverse_factor = np.linalg.solve(chol,np.broadcast_to(np.eye(y.shape[-1]),covariance.shape))
    divergence = -float(np.sum((inverse_factor/scale[...,None,:])**2))
    value = -.5*(y.size*np.log(2*np.pi)+ldet+np.sum(white**2))
    return float(value),score,divergence


def low_noise_checks(case,ref,packed,theta,schedule,cfg):
    """Verify the stable lift against adaptive source-band quadrature."""
    with np.load(MATCHED,allow_pickle=False) as data:
        h0,f0 = data["hubble_si"].item(),data["reference_frequency_hz"].item()
        edges,used = data["band_edges_hz"],data["populated_band_indices"]
        power = data["uncut_catalogue_power"]
        blocks = channel_congruence(data["band_csd_fft"])
    f,q = case["frequency"],ref.fft_psd_factor
    a1,alpha1,a2,alpha2 = theta[2:6]
    constant = 3*h0**2/(4*np.pi**2)

    def integrand(log_f):
        nu = np.exp(log_f)
        x = nu/f0
        return 10**a1*x**alpha1/(1+10**a2*x**alpha2)/nu**2

    ratios = np.array([constant*quad(integrand,np.log(edges[i]),np.log(edges[i+1]),
                                     epsabs=0,epsrel=5e-13)[0] for i in used])/power
    gb = np.sum(ratios[:,None,None,None,None]*blocks,axis=0)/q
    response,acc,oms = (channel_congruence(case[f"tables/{key}"]) for key in ("response","acc_transfer","oms_transfer"))
    ast_sw = spectrum_components(f,theta)[1:].sum(axis=0)
    stationary_gw = (constant*ast_sw/f**3)[:,None,None]*response
    b = np.moveaxis(packed,0,-1) @ CHANNEL_BASIS.T
    jacobian = np.prod(ref.data_shape[:2])*CHANNEL_LOGDET
    unit = np.sqrt(np.diagonal(ref.raw_covariance(theta),axis1=-2,axis2=-1))
    mix = np.eye(6)
    mix[0,3],mix[3,1] = .07,-.05
    fixed = FixedWhitening(mix/unit[...,None,:], .13*unit, ref.data_shape)
    results = []
    for fraction in cfg["low_noise_fractions_of_midpoint"]:
        candidate = theta.copy()
        candidate[:2] *= fraction
        cb = gb+stationary_gw+(candidate[0]*1e-15)**2*acc+(candidate[1]*1e-12)**2*oms
        cov = fft_real_covariance(cb,q)
        expected = direct(b,0,cov)[0]+jacobian
        actual = ref.prepare(candidate,schedule).raw_logpdf(packed)
        legacy = float(ref.route_a_observed_loglike(candidate))
        error = abs(actual-expected)
        fixed_error = abs(ref.prepare(candidate,schedule,whitening=fixed).raw_logpdf(packed)-expected)
        if max(error,fixed_error)>cfg["low_noise_absolute_log_density_tolerance"]:
            raise ValueError(f"Low-noise conditioned reference failed: {fraction=} {error=}")
        results.append({"both_amplitudes_fraction_of_midpoint":fraction,"reference_logpdf":expected,
                        "conditioned_absolute_error":error,"fixed_map_restored_absolute_error":fixed_error,
                        "legacy_xyz_absolute_error":abs(legacy-expected)})
    return results


def audit(args):
    cfg = read(CONFIG)
    rev = cfg["reference_revision"]
    paths = {
        "p2_handoff":A/"p2-tdcii-handoff/verification.json",
        "matrix":MATRIX,
        "matched":MATCHED.with_name("verification.json"),
        "correlated":CORRELATED.with_name("boundary-audit.json"),
        "p3_5":A/"p3-tdcii-higher-order/acceptance.json",
        "p3_6":A/"p3-tdcii-diagnostic-fits/acceptance.json",
        "p3_7":A/"p3-tdcii-figures/acceptance.json",
        "p3_7_plot_manifest":A/"p3-tdcii-figures/verification.json",
    }
    evidence = {k:pinned(v,rev) for k,v in paths.items()}
    check = evidence["p3_7_plot_manifest"]
    if (evidence["p3_5"]["status"]!="pass_p3_tdcii_5_acceptance_and_cli_gates"
            or evidence["p3_6"]["repeat_gates_passed"]!=6
            or evidence["p3_7"]["status"]!="pass_p3_tdcii_7_pilot_artifact_readback"
            or evidence["p3_7"]["manifest_sha256"]!=sha(paths["p3_7_plot_manifest"])):
        raise ValueError("Upstream P3 acceptance incomplete")
    for name, info in check["outputs"].items():
        if sha(paths["p3_7_plot_manifest"].with_name(name))!=info["sha256"]:
            raise ValueError(f"Changed figure source or product: {name}")
    fixture = args.fixture.resolve()
    expected = {"expected_matrix_sha256":sha(MATRIX),
                "expected_fixture_sha256":evidence["p2_handoff"]["archive"]["sha256"],
                "expected_cache_sha256":evidence["matched"]["cache_sha256"]}
    bad_fingerprint = {**expected,"expected_cache_sha256":"0"*64}
    try:
        load_tdcii_route_b_reference(MATRIX,fixture,MATCHED,"E3",**bad_fingerprint)
    except ValueError as error:
        if "SHA-256 mismatch" not in str(error):
            raise
    else:
        raise ValueError("Tampered cache fingerprint was accepted")
    corr_sha = evidence["correlated"]["cache_sha256"]
    if sha(CORRELATED)!=corr_sha:
        raise ValueError("Changed correlated probe cache")
    seeds = [*cfg["control_seeds"].values(), *cfg["held_out_namespaces"].values()]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Overlapping synthetic and future data namespaces")
    schedule = VPSchedule(cfg["vp_control"]["beta_start"],cfg["vp_control"]["beta_end"])

    with np.load(fixture,allow_pickle=False) as data:
        regression,truths,positions,h0 = (data[k] for k in ("points","theta","probe_bin_positions","hubble_si"))
    result = {}
    payload = {"probe_positions":positions}
    saved = None
    block_errors,original_errors,probe_errors = [],[],[]
    low_noise = {}
    for selection in ("primary_interior_pair","secondary_interior_pair"):
        for experiment,correlated,law in (("E3","E5","G"),("E4","E6","P")):
            entry,ref = load_tdcii_route_b_reference(MATRIX,fixture,MATCHED,experiment,selection,**expected)
            case = entry["case"]
            theta = case["parameters_true"]
            fft = case["data/fft_xyz"]
            if list(ref.data_shape)!=cfg["scope"]["block_shape"]:
                raise ValueError("Route B size differs from registered pilot dimensions")
            packed = pack_xyz(fft)
            np.testing.assert_array_equal(unpack_xyz(packed),fft)
            np.testing.assert_array_equal(packed,case["data/packed_xyz"])
            probes = correlated_probe_coordinates(packed,positions)
            np.testing.assert_array_equal(probes,packed_probes(fft,positions))
            _, corr = load_tdcii_correlated(MATRIX,fixture,CORRELATED,correlated,selection,
                                           expected_cache_sha256=corr_sha)
            corr_model = corr["finite_window_correlated"]
            original = make_gaussian_loglike(case,ref.fft_psd_factor,h0.item())
            f = case["frequency"]
            tables = (case[f"tables/{name}"] for name in ("response","acc_transfer","oms_transfer"))
            tables = tuple(tables)
            gen = np.random.default_rng(cfg["control_seeds"]["interior_candidates"])
            bounds = ref.prior_bounds
            candidates = [(str(tag),x) for tag,x in zip(regression,truths,strict=True)]
            candidates += [(f"interior_{i}",x) for i,x in enumerate(gen.uniform(bounds[:,0],bounds[:,1],(4,10)))]
            small = theta.copy()
            small[1]=0
            candidates.append(("zero_oms",small))
            rows = []
            y = np.moveaxis(packed,0,-1)
            for name,point in candidates:
                cov = ref.raw_covariance(point)
                real = direct(y,0,cov)[0]
                route_a = float(ref.route_a_observed_loglike(point))
                independent_vp = ref.prepare(point,schedule).raw_logpdf(packed)
                errors = [abs(real-route_a),abs(independent_vp-route_a)]
                rtol = cfg["zero_oms_relative_log_density_tolerance"] if name=="zero_oms" else 0
                tol = cfg["absolute_log_density_tolerance"]+rtol*abs(route_a)
                if max(errors)>tol:
                    raise ValueError(f"Real and complex A-matched density differ: {name}, {errors}")
                block_errors.append(max(errors))
                row = {"candidate":name,"theta":point.tolist(),"route_a_logpdf":route_a,
                       "direct_real_absolute_error":errors[0],"reference_vp_t0_absolute_error":errors[1]}
                if name=="box_midpoint":
                    orig = covariance_xyz(f,point,*tables,h0.item())
                    orig = fft_real_covariance(np.broadcast_to(orig,(len(fft),*orig.shape)),ref.fft_psd_factor)
                    err = abs(direct(y,0,orig)[0]-float(original(point)))
                    original_errors.append(err)
                    density = float(corr_model.loglike(point))
                    pcov = np.asarray(corr_model.covariance(point))
                    err_corr = abs(direct(probes,0,pcov)[0]-density)
                    probe_errors.append(err_corr)
                    row.update(a_original_absolute_error=err,a_correlated_probe_absolute_error=err_corr)
                rows.append(row)
            if max(original_errors+probe_errors)>cfg["absolute_log_density_tolerance"]:
                raise ValueError("Raw comparator density regression failed")
            invalid = theta.copy()
            invalid[2]=np.nextafter(bounds[2,0],-np.inf)
            try:
                ref.prepare(invalid,schedule)
            except ReferenceError as error:
                if error.status!="outside_prior":
                    raise
            else:
                raise ValueError("Route B accepted an out-of-domain candidate")
            payload[f"{selection}_{law}_packed"] = packed
            payload[f"{selection}_{law}_probe_vector"] = probes
            key = f"{selection}/{experiment}"
            result[key] = rows
            low_noise[key] = low_noise_checks(case,ref,packed,theta,schedule,cfg)
            if saved is None:
                saved = (entry,ref,corr_model,packed)

    entry,ref,corr_model,packed = saved
    case = entry["case"]
    theta = case["parameters_true"]
    cov = ref.raw_covariance(theta)
    gen = np.random.default_rng(cfg["control_seeds"]["block_null"])
    latent = gen.standard_normal(ref.data_shape)
    y = (np.linalg.cholesky(cov)@latent[...,None])[...,0]
    synthetic = np.moveaxis(y,-1,0)
    log_null = direct(y,0,cov)[0]
    copied = ref.prepare(theta,schedule).raw_logpdf(synthetic)
    if abs(copied-log_null)>cfg["absolute_log_density_tolerance"]:
        raise ValueError("Exact block Gaussian control failed")
    pcov = np.asarray(corr_model.covariance(theta))
    gen = np.random.default_rng(cfg["control_seeds"]["probe_null"])
    probe_draw = np.linalg.cholesky(pcov)@gen.standard_normal(len(pcov))
    scale = np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1))
    # Fixed analytic test maps chosen once and held fixed for all candidates.
    tests = {"shared":np.median(scale,axis=(0,1)),
             "frequency":np.mean(scale,axis=0),"day_frequency":scale}
    affines = {}
    other = truths[0]
    baseline_ratio = ref.prepare(other,schedule).raw_logpdf(packed)-ref.prepare(theta,schedule).raw_logpdf(packed)
    for mode,unit in tests.items():
        mix = np.eye(6)
        mix[0,3],mix[3,1],mix[1,1] = .07,-.05,1.08
        W = mix/unit[...,None,:]
        center = .13*unit
        whiten = FixedWhitening(W,center,ref.data_shape)
        prepared = ref.prepare(theta,schedule,whitening=whiten)
        alt = ref.prepare(other,schedule,whitening=whiten)
        x = prepared.transform_observation(packed)
        mean,cov_x = whiten.reference_moments(cov)
        ratio = alt.raw_logpdf(packed)-prepared.raw_logpdf(packed)
        restored = prepared.raw_logpdf(packed)
        error0 = abs(restored-float(ref.route_a_observed_loglike(theta)))
        if max(error0,abs(ratio-baseline_ratio))>cfg["absolute_log_density_tolerance"]:
            raise ValueError(f"Fixed affine density or ratio failed: {mode}")
        times=[]
        for t in cfg["vp_control"]["times"]:
            coefficients = schedule.coefficients(t)
            # Nonzero affine centering and a fixed observed value exercise all VP moments.
            cov_t = coefficients.signal_variance*cov_x + coefficients.noise_variance*np.eye(6)
            predicted = direct(x,coefficients.alpha*mean,cov_t)
            actual = prepared.gaussian.evaluate(x,t)
            errors = {"time":t,"logpdf_absolute_error":abs(actual.logpdf-predicted[0]),
                      "score_relative_error":float(np.linalg.norm(actual.score-predicted[1])/np.linalg.norm(predicted[1])),
                      "divergence_relative_error":abs((actual.divergence-predicted[2])/predicted[2])}
            if (errors["logpdf_absolute_error"]>cfg["absolute_log_density_tolerance"]
                    or errors["score_relative_error"]>cfg["relative_score_tolerance"]
                    or errors["divergence_relative_error"]>cfg["relative_divergence_tolerance"]):
                raise ValueError(f"Analytic VP control failed: {mode} {errors}")
            times.append(errors)
        affines[mode] = {"absolute_jacobian_error":error0,"log_ratio_absolute_error":abs(ratio-baseline_ratio),
                         "log_abs_det":whiten.log_abs_det,"vp_controls":times}
    payload.update(known_block_gaussian_packed=synthetic,known_block_gaussian_standard_noise=latent,
                   known_block_covariance=cov,known_probe_gaussian_vector=probe_draw,known_probe_covariance=pcov,
                   fixture_theta=theta,prior_bounds_code=ref.prior_bounds,parameter_names=case["parameter_names"],
                   frequency_hz=case["frequency"],raw_day_start_tcb_s=case["time_tcb_s"][:,0],
                   fft_psd_factor=np.asarray(ref.fft_psd_factor))
    args.output.mkdir(parents=True,exist_ok=False)
    archive = args.output/"reference-fixtures.npz"
    np.savez_compressed(archive,**payload)
    with np.load(archive,allow_pickle=False) as data:
        for name,value in payload.items():
            np.testing.assert_array_equal(value,data[name])
    implementation = ROOT/"src/sgwb_diffusion/likelihoods"
    report = {"status":"pass_tdcii_p3_8_route_b_gaussian_reference",
              "scope":cfg["scope"],"reference_revision":rev,"config_sha256":sha(CONFIG),
              "code_sha256":{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__).resolve(),
                  implementation/"tdcii_route_b_reference.py",implementation/"tdcii_matched.py",
                  implementation/"matched_gaussian.py",implementation/"gaussian_reference.py",
                  implementation/"tdcii_correlated.py",implementation/"tdcii_null_basis.py",
                  ROOT/"src/sgwb_diffusion/data/route_b_features.py",ROOT/"src/sgwb_diffusion/data/route_b_whitening.py")},
              "input_evidence_sha256":{str(p.relative_to(ROOT)):sha(p) for p in paths.values()},
              "fixture_and_cache_hashes":{**expected,"expected_correlated_cache_sha256":corr_sha},
              "verified_p3_7_products":len(check["outputs"]),"observed_density_checks":result,
              "max_block_density_absolute_error":max(block_errors),
              "low_noise_checks":low_noise,
              "max_original_density_absolute_error":max(original_errors),
              "max_correlated_probe_density_absolute_error":max(probe_errors),
              "out_of_prior_cases_rejected":len(result),"tampered_cache_fingerprint_rejected":True,
              "fixed_affine_controls":affines,
              "known_block_null_logpdf":log_null,"known_block_null_absolute_error":abs(copied-log_null),
              "known_correlated_probe_null_logpdf":direct(probe_draw,0,pcov)[0],
              "training_whitening_status":cfg["whitening"]["fit_status"],
              "physical_split_status":"namespaces reserved; P2/P3 observations reserved for exposed engineering regression",
              "archive":{"name":archive.name,"sha256":sha(archive),
                         "shapes":{k:list(v.shape) for k,v in payload.items()}}}
    (args.output/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args())
