#!/usr/bin/env python3
"""Verify the Route B coordinates, Gaussian reference and locked pilot handoff."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask
from sgwb_diffusion.data.route_b_features import fft_real_covariance, pack_xyz, unpack_xyz
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian

CONFIG = ROOT / "configs/research/route-b/p3.8-handoff.json"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def checked(path, sha256):
    require(digest(path) == sha256, f"Changed handoff input: {path}")
    return path


def csd(z):
    return z.conj()[..., :, None] * z[..., None, :]


def real_logpdf(y, cov):
    v = np.moveaxis(y, 0, -1)
    scale = np.max(np.abs(cov), axis=(-2, -1))
    chol = np.linalg.cholesky(cov / scale[..., None, None])
    solved = np.linalg.solve(chol, (v / np.sqrt(scale)[..., None])[..., None])
    logdet = 6*np.log(scale) + 2*np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    return float(-0.5*np.sum(6*np.log(2*np.pi) + logdet + (solved[..., 0]**2).sum(axis=-1)))


def assemble(observed, cache, cal, calibration):
    f = cache["frequency_hz"]
    require(observed.shape == (len(cache["days_one_based"]),len(f),3), "Unexpected observation dimensions")
    bands = cache["populated_band_index"]
    edges = cache["band_edges_hz"]
    packed = {"frequency": f, "data/obs_csd_star": csd(observed),
              **{f"tables/{name}": cache[name] for name in ("response", "acc_transfer", "oms_transfer")}}
    opts = {"band_csd_fft": cache["unweighted_left_csd_by_band"],
            "band_intervals_hz": np.column_stack((edges[bands],edges[bands+1])),
            "catalogue_power": np.asarray([x["source_power"] for x in calibration["calibrated_bands"]])[bands],
            "reference_frequency": cal["target_reference_frequency_hz"],
            "quadrature_order": cal["target_quadrature_order"]}
    np.testing.assert_array_equal(edges, cal["calibration_band_edges_hz"])
    return packed, opts


def verify_case(name, observed, cache, theta_points, factor, h0, cal, calibration, config):
    packed, opts = assemble(observed, cache, cal, calibration)
    y = pack_xyz(observed)
    require(list(y.shape) == config["fixtures"][name]["shape"], "Wrong packed shape")
    np.testing.assert_array_equal(unpack_xyz(y), observed)
    np.testing.assert_array_equal(csd(unpack_xyz(y)), packed["data/obs_csd_star"])
    model = make_matched_gaussian(packed, factor, h0, **opts)
    # A fixed, invertible transform for the algebra check only. This is
    # separate from the training-only fit of the production whitening map.
    w = 1e19 * np.array([[1,0,0,0.1,0,0],[0,1.2,0,0,0,0],[0,0,0.9,0,0,0],
                         [0,0,0,1.1,0,0],[0,0,0,0,0.95,0.1],[0,0,0,0,0,1.05]])
    x = np.einsum("ij,jdf->idf",w,y)
    jacobian = y.shape[1]*y.shape[2]*np.linalg.slogdet(w)[1]
    relative = {}
    truth_values = None
    tolerance = config["absolute_loglike_tolerance"]
    for key, theta in theta_points.items():
        cov = fft_real_covariance(model.covariance(theta),factor)
        real = real_logpdf(y,cov)
        physical = float(model.loglike(theta))
        transformed = real_logpdf(x,w@cov@w.T) + jacobian
        np.testing.assert_allclose([real,transformed],physical,atol=tolerance,rtol=0)
        if truth_values is None:
            truth_values = np.array([real,transformed,physical])
        delta = np.array([real,transformed,physical]) - truth_values
        np.testing.assert_allclose(delta[:2],delta[2],atol=tolerance,rtol=0)
        relative[key] = {"matched_gaussian_loglike": physical,"packed_real_absolute_error":abs(real-physical),
                         "fixed_transform_absolute_error":abs(transformed-physical),
                         "max_relative_to_injection_error":float(np.max(abs(delta[:2]-delta[2])))}
    original = make_gaussian_loglike(packed,factor,h0)
    theta = next(iter(theta_points.values()))
    old = covariance_xyz(cache["frequency_hz"],theta,cache["response"],cache["acc_transfer"],cache["oms_transfer"],h0)
    old_real = real_logpdf(y,fft_real_covariance(np.broadcast_to(old,(y.shape[1],*old.shape)),factor))
    original_injection = float(original(theta))
    np.testing.assert_allclose(old_real,original_injection,atol=tolerance,rtol=0)
    result = {"points":relative,"A_original_injection_loglike":original_injection,
              "original_real_absolute_error":abs(old_real-original_injection),
              "packed_shape":list(y.shape),"example_fixed_transform_log_jacobian":float(jacobian)}
    return y, result, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load(CONFIG)
    namespaces = cfg["evaluation"]["fresh_realization_seed_namespaces"]
    require(set(namespaces) == {"train","validation","locked_test"} and
            len(set(namespaces.values()) | {cfg["terminal_controls"]["known_gaussian"]["seed"]}) == 4,
            "Random stream namespaces overlap")
    paths = {k:checked(ROOT / v["path"],v["sha256"]) for k,v in cfg["inputs"].items()}
    reports = {k:load(paths[k]) for k in ("p2_handoff","matrix","p33","matched_checks","p35","p36","p36_index",
                                       "p36_seed_checks","expanded_checks","expanded_covariance_checks","p37")}
    require(reports["p35"]["status"] == "pass_p3_5_diagnostic_fits"
            and reports["p36"]["unique_complete_pairs"] == 28
            and reports["p36_seed_checks"]["passed"] == reports["p36_seed_checks"]["scheduled"] == 6
            and reports["expanded_covariance_checks"]["guard_pass"]
            and reports["expanded_checks"]["fits"] == 9
            and reports["p37"]["status"] == "pass_p3_7_numerical_and_figure_build","Route A evidence did not pass")
    for name, row in reports["p37"]["artifacts"].items():
        checked(paths["p37"].parent/name,row["sha256"])

    cal, calibration = load(paths["foreground"]),load(paths["band_calibration"])
    gaussian, raw, matched = (archive(paths[k]) for k in ("gaussian_inputs","observed_pair","matched_observation"))
    base_cache = archive(paths["band_covariance"])
    base_cache.update({key: gaussian[key] for key in ("response","acc_transfer","oms_transfer")})
    expanded = archive(paths["expanded_covariance"])
    for source in (raw,matched,base_cache):
        for k in ("frequency_hz","days_one_based"):
            np.testing.assert_array_equal(source[k],gaussian[k])
    [ext] = [r for r in reports["expanded_checks"]["reports"] if r["injection"]["observation"]=="expanded-00"]
    ext_path = paths["expanded_checks"].parent/"expanded-00"/"coefficients.npz"
    ext_data = archive(checked(ext_path,ext["injection"]["archive_sha256"]))
    for key in ("frequency_hz","days_one_based"):
        np.testing.assert_array_equal(ext_data[key],expanded[key])

    names = [row["name"] for row in load(paths["parameters"])["parameters"]]
    np.testing.assert_array_equal(gaussian["parameter_names"],names)
    np.testing.assert_array_equal(gaussian["prior_bounds_code"],reports["matrix"]["prior_bounds_code"])
    np.testing.assert_array_equal(gaussian["injection_code"],reports["matrix"]["injection_code"])
    obs = load(paths["observation"])
    full, mask, _ = frequency_grid_and_mask(obs)
    full = full[mask]
    np.testing.assert_array_equal(full[gaussian["original_retained_bin_indices"]],gaussian["frequency_hz"])
    f_idx = np.searchsorted(full,expanded["frequency_hz"])
    np.testing.assert_array_equal(full[f_idx],expanded["frequency_hz"])
    factor,h0 = float(gaussian["likelihood_factor"]),float(gaussian["hubble_s_inv"])
    np.testing.assert_equal(factor,obs["likelihood_factor"])
    np.testing.assert_equal(h0,cal["target_hubble_s_inv"])

    points = {"injection":gaussian["injection_code"],
              **{key:np.asarray(row["theta_code"]) for key,row in reports["p2_handoff"]["points"]["P"].items()
                 if key != "paper_injection"}}
    np.testing.assert_array_equal(csd(raw["P"]),gaussian["P_csd"])
    np.testing.assert_array_equal(csd(matched["G_matched_coefficients"]),matched["G_matched_csd"])
    arrays, results = {}, {}
    for name, d, cache in (("P",raw["P"],base_cache),("G_matched",matched["G_matched_coefficients"],base_cache),
                           ("expanded-00",ext_data["P"],expanded)):
        arrays[f"{name}_packed"],results[name],model = verify_case(name,d,cache,points,factor,h0,cal,calibration,cfg)
        if name=="P":
            cov = fft_real_covariance(model.covariance(points["injection"]),factor)
            rng = np.random.default_rng(cfg["terminal_controls"]["known_gaussian"]["seed"])
            standard = rng.normal(size=cov.shape[:-1])
            chol = np.linalg.cholesky(cov)
            arrays["known_gaussian_packed"] = np.moveaxis(np.einsum("dfij,dfj->dfi",chol,standard),-1,0)
            null_data = unpack_xyz(arrays["known_gaussian_packed"])
            packed,opts = assemble(null_data,base_cache,cal,calibration)
            null = make_matched_gaussian(packed,factor,h0,**opts)
            exact = float(-0.5*(standard.size*np.log(2*np.pi)+(standard**2).sum())
                          - np.log(np.diagonal(chol,axis1=-2,axis2=-1)).sum())
            actual = float(null.loglike(points["injection"]))
            np.testing.assert_allclose(exact,actual,atol=cfg["absolute_loglike_tolerance"],rtol=0)
            null_test = {"exact_loglike":exact,"matched_loglike":actual,"absolute_error":abs(exact-actual)}

    pilot_ids = [r["id"] for r in reports["p36_index"]["observations"]]
    expanded_ids = [row["injection"]["observation"] for row in reports["expanded_checks"]["reports"]]
    require(len(pilot_ids)==28 and len(expanded_ids)==4
            and len(set(pilot_ids+expanded_ids))==32,"Repeated pilot identifiers")
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    npz = out/"route-b-convention-fixtures.npz"
    np.savez_compressed(npz,**arrays,parameter_names=np.asarray(names),injection_code=gaussian["injection_code"],
                        prior_bounds_code=gaussian["prior_bounds_code"],likelihood_factor=np.asarray(factor),
                        frequency_four_day_hz=gaussian["frequency_hz"],frequency_eight_day_hz=expanded["frequency_hz"],
                        four_day_mask_indices=gaussian["original_retained_bin_indices"],eight_day_mask_indices=f_idx,
                        days_four_day=gaussian["days_one_based"],days_eight_day=expanded["days_one_based"])
    check = archive(npz)
    for k,v in arrays.items():
        np.testing.assert_array_equal(check[k],v)
    payload = {"status":"pass_p3_8_engineering_handoff_ready_for_p4",
               "reference_revision":cfg["reference_revision"],"config_sha256":digest(CONFIG),
               "verifier_sha256":digest(Path(__file__)),
               "packing_sha256":digest(ROOT/"src/sgwb_diffusion/data/route_b_features.py"),
               "verified_input_count":len(paths), "expanded_fixture_input_sha256":digest(ext_path),
               "reference_likelihood":cfg["reference_likelihood"],"historical_comparator":cfg["paper_comparator"],
               "points_checked_per_case":len(points),"fft_factor":factor,"fixture_checks":results,
               "analytic_block_null":null_test,"pilot_regression_only_ids":pilot_ids+expanded_ids,
               "training_whitening_status":cfg["fixed_whitening"]["status"],
               "production_split_status":cfg["evaluation"]["production_split_status"],
               "fresh_realization_seed_namespaces":namespaces,
               "artifact":{"name":npz.name,"sha256":digest(npz),"bytes":npz.stat().st_size}}
    (out/"verification.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print(payload["status"],flush=True)


if __name__ == "__main__":
    main()
