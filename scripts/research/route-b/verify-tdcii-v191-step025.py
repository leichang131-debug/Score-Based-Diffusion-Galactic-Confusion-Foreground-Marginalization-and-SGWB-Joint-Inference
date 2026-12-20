#!/usr/bin/env python3
"""Recalculate the archived 02.5 acceptance and compression diagnostics.

Run from the repository root. The archived statistics can be verified without
opening the external source catalogue. Source ordering by individual source
strength and physical P fixture generation require the full source replay.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np


CONFIG = Path("configs/research/route-b/tdcii-v191-step025.json")
OLD_CONFIG = Path("configs/research/route-b/tdcii-v19-step02.json")
ROOT = Path("results/research/route-b")
SCRIPTS = Path(__file__).resolve().parent
CODE_FILES = (
    "run-tdcii-v191-step025.py",
    "tdcii_explicit_covariance.py",
    "tdcii_explicit_density.py",
    "tdcii_explicit_tensor.py",
)
METHODS = ("D", "E", "source_1pct", "source_5pct", "source_10pct")


def check(condition, label):
    if not np.all(condition):
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, reference, label, rtol=1e-9, atol=1e-14):
    check(np.shape(actual) == np.shape(reference), f"{label}: shape")
    np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol,
                               equal_nan=False, err_msg=label)


def bind(cfg, receipt, archive):
    """Link the acceptance record to the frozen plan, software and arrays."""
    frozen = subprocess.check_output(
        ["git", "show", f'{receipt["protocol_commit"]}:{CONFIG}']
    )
    check(frozen == CONFIG.read_bytes(), "Protocol drift")
    check(subprocess.run(["git", "merge-base", "--is-ancestor",
                          cfg["base_revision"], receipt["protocol_commit"]],
                         check=False).returncode == 0, "Git registration lineage")
    check(sha(CONFIG) == receipt["protocol_sha256"], "Protocol SHA-256")
    check(sha(archive) == receipt["data_sha256"], "Panel SHA-256")
    check(set(receipt["code_sha256"]) == set(CODE_FILES), "Required source files")
    for name, value in receipt["code_sha256"].items():
        check(sha(SCRIPTS / name) == value, f"Source SHA-256: {name}")
    for name, value in cfg["pinned_sha256"].items():
        check(sha(Path(name)) == value, f"Pinned SHA-256: {name}")
    past = read(ROOT / "v191-step024/verification.json")
    check(past["admission"]["step025_prototype"] is True, "02.4 handoff")
    check(past["sampling"] == cfg["sampling"] == receipt["sampling"] ==
          {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}, "Sampling pause")
    check(set(cfg["design"]["held_streams"]) == {2612691904, 2612691905},
          "Separate held streams")
    check(cfg["design"]["observation_stream"] not in cfg["design"]["held_streams"],
          "Development stream isolation")
    check(receipt["disposition"] == dict(step025_complete=True, step026_development=True,
                                         formal_step03=False), "Handoff scope")


def max_abs(x):
    return float(np.max(np.abs(x)))


def under(actual, limit, label):
    check(np.isfinite(actual) & (np.asarray(actual) >= 0) &
          (np.asarray(actual) <= limit), f"{label} exceeds budget")


def panels(data, cfg, receipt):
    """Check development centers, directions, dimensions and frozen subset sizes."""
    design, event = cfg["design"], cfg["observation"]
    centers, scales = data["centers"], data["fixed_scale"]
    n = len(design["center_rows"])
    dim, terms = event["dimension"], event["phase_count_after_sign_merge"]
    cases = 2 * design["replicates"]
    bank = event["source_count"]
    d, m = 13, len(METHODS)
    steps = len(cfg["evaluation"]["fd_steps"])
    nodes = 7
    reps = cfg["evaluation"]["timing_repeats"]
    support = receipt["support"]
    expected_shapes = {
        "centers": (n, 10), "directions": (d, 10), "fixed_scale": (dim,),
        "scaled_y": (n, cases, dim), "methods": (m,), "known_moments": (4,),
        "moments": (n, m, 4), "tensors_check": (n, 5), "density": (n, m, cases),
        "score": (n, m, cases, d), "stencil": (n, m, cases, d, steps),
        "stencil_valid": (n, d, steps), "lc1_base": (n, nodes, m, cases),
        "lc1_ref": (n, nodes, cases), "block_ref": (n, nodes, cases),
        "timing": (n, m, reps, 2), "anchor_order": (bank,),
        "K_ref": (n, dim, dim), "K_E": (n, dim, dim),
        "k4_ref": (n, 32), "k4_E": (n, 32), "H_ref": (n,), "H_E": (n,),
        "norm_ref_squared": (n,), "norm_E_squared": (n,), "full_error_squared": (n,),
        "omitted_norm_squared": (n, m-2), "compressed_delta_T": (n,m-2),
        "omitted_H": (n,m-2), "H_compressed": (n,m-2),
    }
    for key, shape in expected_shapes.items():
        check(data[key].shape == shape, f"Panel shape: {key} requires {shape}")
        if key != "methods":
            check(np.isfinite(data[key]), f"Nonfinite panel field: {key}")
    check(np.array_equal(data["methods"], METHODS), "Frozen method order")
    check(np.issubdtype(data["anchor_order"].dtype, np.integer) and
          np.array_equal(np.sort(data["anchor_order"]), np.arange(bank)),
          "Anchor ranking must be a permutation of the frozen source bank")
    check(np.all(scales > 0), "Fixed coordinate scale")
    check(len(np.unique(data["scaled_y"].reshape(-1,dim),axis=0)) == n*cases,
          "Repeated fixture")
    old = read(OLD_CONFIG)
    widths = np.ptp(old["design"]["bounds_code"], axis=1)
    plan = read(ROOT / "p66-tdcii-lc58-prep/confirmation-plan.json")
    expected_directions = np.vstack((plan["directions"], np.diag(widths)))
    np.testing.assert_array_equal(data["directions"], expected_directions)
    with np.load(design["center_archive"], allow_pickle=False) as orig:
        np.testing.assert_array_equal(centers, orig["theta"][design["center_rows"]])
        close(data["H_ref"], orig["H"][design["center_rows"]],
              "Independent 02.4 total fourth mass", rtol=0, atol=1e-12)
    check(support["sources"] == bank and support["observations"] == n*cases and
          support["active_center_rows"] == design["center_rows"], "Support counts")
    check(0 < support["merged_terms"] <= bank*terms and
          support["unmerged_terms"] == 2*support["merged_terms"], "Antipodal term counts")
    check(data["stencil_valid"].dtype == np.bool_, "Stencil mask type")
    expected_stencils = np.ones_like(data["stencil_valid"])
    expected_stencils[:, 3:, :2] = False
    check(np.array_equal(expected_stencils, data["stencil_valid"]), "Frozen stencil panel")
    check(np.all(data["stencil"][:,:, :,3:,:2] == 0), "Inactive stencil values")


def check_dense(data, cfg, receipt):
    """Reconstruct the original Gaussian kernel, G fixtures and dense scores."""
    orig = runpy.run_path("scripts/research/route-b/run-tdcii-p66-lc57.py")
    with np.load(ROOT / "p66-tdcii-lc57/kernel/kernel.npz", allow_pickle=False) as cache:
        cov = orig["covariance_kernel"](dict(cache))
    design = cfg["design"]
    with np.load(design["center_archive"], allow_pickle=False) as before:
        anchor = before["theta"][design["anchor_row"]]
    scale = np.sqrt(np.diag(cov(anchor)))
    close(data["fixed_scale"] / scale, np.ones(len(scale)), "Frozen scale convention",
          rtol=0, atol=2e-12)
    for i, t in enumerate(data["centers"]):
        c = cov(t) / scale[:,None] / scale
        root = np.linalg.cholesky(c)
        y = data["scaled_y"][i]
        seed = design["observation_stream"]
        row = design["center_rows"][i]
        noise = np.stack([np.random.default_rng([seed,row,rep,1]).normal(size=len(scale))
                          for rep in range(design["replicates"])])
        close(y[::2], noise @ root.T, "Gaussian fixture reconstruction", rtol=0, atol=5e-12)
        white = np.linalg.solve(root, y.T)
        expected = -.5*(len(scale)*np.log(2*np.pi) + (white**2).sum(axis=0))
        expected -= np.log(np.diag(root)).sum() + np.log(scale).sum()
        close(data["density"][i,0] - expected, np.zeros(len(y)), "Raw-measure Gaussian D",
              rtol=0, atol=1e-9)
        close(data["lc1_base"][i,-1], data["density"][i],
              "Center likelihood bound to derivative panel", rtol=0, atol=2e-12)
        # Numerical derivative of an independent legacy Gaussian implementation.
        di = data["directions"]
        def gaussian(t0):
            norm = cov(t0) / scale[:,None] / scale
            factor = np.linalg.cholesky(norm)
            w = np.linalg.solve(factor, y.T)
            return -.5*np.sum(w*w, axis=0) - np.log(np.diag(factor)).sum()
        h = 1e-5
        gd = np.array([(gaussian(t+h*v) - gaussian(t-h*v))/(2*h) for v in di])
        score = data["score"][i,0].T
        check(np.abs(gd-score) <= 2e-6 + 1e-6*np.abs(score), "Gaussian derivative replay")
    closures = receipt["source_closure"]
    thresholds = cfg["evaluation"]["thresholds"]
    under(closures["source_sum"], thresholds["source_sum_peak_relative"], "Source replay")
    under(closures["gram"], thresholds["gram_peak_relative"], "Band Gram")


def check_moments(data, cfg, receipt):
    limits = cfg["evaluation"]["thresholds"]
    moment_limits = [limits["weight_abs"], limits["mean_cov_abs"],
                     limits["mean_cov_abs"], limits["tensor_abs"]]
    values = np.max(data["moments"], axis=(0,1))
    check(data["moments"] >= 0, "Moment errors must be nonnegative")
    close(receipt["moment_max_by_column"], values, "Moment maxima")
    under(values, moment_limits, "Density mass and first/second/fourth moments")
    known = receipt["known_answer"]
    close(data["known_moments"], known["known_moments"], "Known-answer moments")
    under(data["known_moments"], moment_limits, "Known-answer moment error")
    for k,a in (("known_density","known_density_nat"),("known_score","known_score_nat_per_u"),
                ("zero_density","zero_identity_nat"),("zero_score","zero_identity_score_nat_per_u")):
        under(known[k], limits[a], k)
    check(known["cap_rejected"] is True, "Amplitude cap guard")
    ref, e = data["K_ref"], data["K_E"]
    hr, he = data["H_ref"], data["H_E"]
    close(ref, ref.swapaxes(-1,-2), "Reference slice symmetry")
    close(e, e.swapaxes(-1,-2), "Model slice symmetry")
    check((ref <= 1e-15) & (e <= 1e-15), "Expected nonpositive physical cumulants")
    check((data["k4_ref"] <= 1e-15) & (data["k4_E"] <= 1e-15),
          "Expected nonpositive projected cumulants")
    close(hr, -ref.sum(axis=(1,2)), "Reference double-trace fourth mass")
    close(he, -e.sum(axis=(1,2)), "Model double-trace fourth mass")
    check(data["full_error_squared"] >= 0, "Fourth tensor residual norm sign")
    close(data["tensors_check"][:,:4], np.column_stack((
        np.max(np.abs(ref-e),axis=(1,2)),
        np.max(np.abs(data["k4_ref"]-data["k4_E"]),axis=1),
        np.abs(hr-he),
        np.sqrt(data["full_error_squared"]),
    )), "Tensor panel contractions", rtol=0, atol=2e-15)
    maximum = np.max(data["tensors_check"], axis=0)
    close(receipt["tensor_max_by_column"], maximum, "Tensor maxima")
    tensor_limits = np.full(5, limits["tensor_abs"])
    tensor_limits[1] = limits["tensor_projection_abs"]
    under(maximum, tensor_limits, "Exact tensor error")
    norm_ref, norm_e = data["norm_ref_squared"], data["norm_E_squared"]
    check((norm_ref > 0) & (norm_e > 0), "Tensor norm must be positive")
    close(norm_ref, norm_e, "Tensor norm identity")
    for k,norm,H in ((ref,norm_ref,hr),(e,norm_e,he)):
        diag = np.diagonal(k,axis1=1,axis2=2)
        bound = 3*np.sum(k*k,axis=(1,2))-2*np.sum(diag**2,axis=1)
        check((norm >= bound-1e-14) & (norm <= H**2+1e-14),
              "Fourth norm must enclose slice mass")
    dropped, retained = data["omitted_H"], data["H_compressed"]
    np.testing.assert_allclose(dropped+retained, np.repeat(he[:,None], retained.shape[1], axis=1),
                               rtol=0, atol=1e-12)
    check((dropped >= 0) & (retained >= 0), "Compressed fourth mass")
    omitted = data["omitted_norm_squared"]
    check((omitted >= 0) & (omitted <= dropped*dropped+1e-14), "Omitted tensor norm bound")
    check(np.diff(omitted,axis=1) <= 1e-14, "Nested source subsets must reduce dropped tensor norm")
    close(data["compressed_delta_T"], omitted - norm_ref[:,None],
          "Compression delta_T against D")
    d = cfg["design"]
    delta = (he / (2*d["lambda"]))**.25
    check(np.max(delta) < d["delta_max"], "Registered amplitude cap")
    close(receipt["exact_delta_min_max"], [delta.min(), delta.max()], "Amplitude range")


def check_numerical(data, cfg, receipt):
    values = data["lc1_base"][:,:,1,:]
    err = values - data["lc1_ref"]
    stencil = data["stencil"][:,1]
    exact = data["score"][:,1]
    calculated = {
        "lc1_pair_range": np.ptp(err,axis=1).max(),
        "strict_block_max_abs": max_abs(values - data["block_ref"]),
        "lc3_step": max_abs(stencil[:,:,:3,0] - stencil[:,:,:3,1]),
        "lc3_analytic": max_abs(stencil[:,:,:3,1] - exact[:,:,:3]),
        "fine_step": max_abs(stencil[:,:,:,2] - stencil[:,:,:,3]),
        "fine_analytic": max_abs(stencil[:,:,:,3] - exact),
    }
    gates = dict(lc1_pair_range="lc1_pair_range_nat", strict_block_max_abs="strict_block_nat",
                 lc3_step="lc3_step_nat_per_u", lc3_analytic="lc3_analytic_nat_per_u",
                 fine_step="fine_step_nat_per_u", fine_analytic="fine_analytic_nat_per_u")
    expected = receipt["numerical"]
    check(set(calculated) <= set(expected), "Numerical evidence fields")
    for name, value in calculated.items():
        close(expected[name], value, name)
        under(value, cfg["evaluation"]["thresholds"][gates[name]], gates[name])
    h = cfg["evaluation"]["fd_steps"][0]
    recomputed = np.stack([(data["lc1_base"][:,2*j+1] - data["lc1_base"][:,2*j])/(2*h)
                            for j in range(3)],axis=-1)
    close(recomputed, data["stencil"][:,:,:,:3,0], "LC1/LC3 shared fixed-observation evaluations")


def check_compression(data, cfg, receipt):
    targets = cfg["evaluation"]["compression_diagnostic_targets"]
    omitted = data["omitted_norm_squared"]
    for index, (label,take,summary) in enumerate(zip(
            METHODS[2:], cfg["design"]["selected_fraction"], receipt["compressed"], strict=True)):
        method = index + 2
        n = int(np.ceil(len(data["anchor_order"])*take))
        check(summary["method"] == label and summary["selected_sources"] == n,
              "Compressed subset receipt")
        relative = np.sqrt(omitted[:,index]/data["norm_ref_squared"])
        error = data["lc1_base"][:,:,method] - data["lc1_base"][:,:,1]
        score = data["score"][:,method] - data["score"][:,1]
        delta_T = data["compressed_delta_T"][:,index]
        calculated = dict(
            relative_tensor_error_max=relative.max(),
            relative_tensor_error_median=np.median(relative),
            log_density_abs_max=max_abs(error),
            pair_range_nat=np.ptp(error,axis=1).max(),
            gradient_max_abs=max_abs(score),
            mean_gradient_bias_by_direction=score.reshape(-1,score.shape[-1]).mean(axis=0),
            gradient_rmse_by_direction=np.linalg.norm(score.reshape(-1,score.shape[-1]),axis=0)
                                    / np.sqrt(np.prod(score.shape[:-1])),
            all_parameter_fine_stencil_max_abs=max_abs(
                data["stencil"][:,method,:,:,3] - data["score"][:,method]),
            delta_T_min_max=[delta_T.min(), delta_T.max()],
        )
        check(set(calculated) <= set(summary["errors"]), "Compressed evidence fields")
        for k,v in calculated.items():
            close(summary["errors"][k],v,f"{label} {k}")
        passes = (calculated["relative_tensor_error_max"] <= targets["relative_frobenius_tensor_error_max"]
                  and calculated["pair_range_nat"] <= targets["pair_range_nat"]
                  and calculated["gradient_max_abs"] <= targets["max_abs_score_difference_nat_per_u"])
        check(bool(passes) == summary["all_screening_targets"], f"{label} screening result")


def check_timing(data, cfg, receipt):
    time = receipt["timing"]
    x = data["timing"]
    check(np.all(x > 0), "Nonpositive timing sample")
    check(tuple(time["methods"]) == METHODS and time["columns"] ==
          ["fresh_theta_and_fixed_y_score","prepared_theta_fixed_y_score"], "Timing label order")
    check(time["calls_per_method"] == x.shape[0]*x.shape[2], "Timing sample count")
    p50p95 = np.quantile(x, (.5,.95), axis=(0,2))
    close(time["slots_p50_p95"], p50p95, "Measured call quantiles")
    elapsed = time["wall_seconds"]
    check(0 < time["source_rebuild_seconds"] <= elapsed and
          0 < time["tensor_cache_seconds"] <= elapsed, "Preparation costs")
    limits = cfg["evaluation"]["thresholds"]
    check(0 < elapsed <= limits["wall_seconds"], "Wall time budget")
    check(0 < time["peak_rss_bytes"] <= limits["max_rss_gib"]*1024**3, "RSS budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(CONFIG)
    receipt = read(args.verify_dir/"verification.json")
    archive = args.verify_dir/"panel.npz"
    bind(cfg, receipt, archive)
    with np.load(archive,allow_pickle=False) as loaded:
        data = dict(loaded)
    panels(data,cfg,receipt)
    check_dense(data,cfg,receipt)
    print("PASS locked panel, Gaussian fixtures and raw-measure reference score")
    check_moments(data,cfg,receipt)
    print("PASS density moment and exact full-tensor gates")
    check_numerical(data,cfg,receipt)
    check_compression(data,cfg,receipt)
    check_timing(data,cfg,receipt)
    print("PASS likelihood and derivative budgets, compressed contrasts and measured costs")
    print("PASS 02.6 development admission and sampling pause")


if __name__ == "__main__":
    main()

