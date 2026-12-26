#!/usr/bin/env python3
"""Replay the archived 06.0.4 admission and same-budget comparison."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0604/protocol.json")
RESULTS = Path("results/research/route-b/v193-step0604")
SCRIPTS = Path("scripts/research/route-b")
HISTORICAL = RESULTS.parent/"p66-tdcii-lc54"


def digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def numeric(value, tolerance, label):
    check(np.isfinite(value) and 0 <= value <= tolerance,f"{label} exceeds its bound: {value}")


def verify_density(root, protocol, cfg):
    proof = read(root/"density-conservation.json")
    raw_path = root/"raw-reference.npz"
    data = root/"density-conservation.npz"
    physical = read(root/"physical-reference.json")
    check(proof["passed"] and proof["no_truncation"] and not proof["blind_confirmation_opened"]
          and proof["legacy_sampling"] == cfg["legacy_sampling"]
          and proof["protocol_sha256"] == digest(protocol) and proof["density_arrays_sha256"] == digest(data)
          and proof["physical_raw_reference_sha256"] == digest(raw_path)
          and proof["physical_anchor_sha256"] == physical["matrices"][0]["sha256"]
          and proof["physical_matrix_sha256"] == [r["sha256"] for r in physical["matrices"][1:]],
          "Wrong density reference custody")
    v = runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0604-density.py"))
    scope = cfg["uncompressed"]
    accept = cfg["acceptance"]
    with (np.load(data,allow_pickle=False) as f, np.load(raw_path,allow_pickle=False) as raw,
          np.load(HISTORICAL/"known-answer.npz",allow_pickle=False) as known,
          np.load(HISTORICAL/"curvature.npz",allow_pickle=False) as stable):
        modes = cfg["compression_screen"]["modes"]
        check(set(proof["modes"]) == set(modes),"Missing transformation")
        np.testing.assert_array_equal(f["theta"],known["theta"])
        np.testing.assert_array_equal(f["near"],known["near"])
        np.testing.assert_array_equal(f["near_and_far_pairs"],np.stack(np.triu_indices(26,1),axis=1))
        full = known["G_observations"]
        small = full[:,raw["small_indices"]]
        for mode in modes:
            for label, data_set, historic in (("full",full,"full"),("small",small,"marginal")):
                case = proof["modes"][mode][label]
                name = f"{label}_{mode}"
                check(case["passed"] and case["input_hash_and_transform_unchanged"]
                      and case["observation_sha256"] == v["fingerprint"](data_set)
                      and case["observation_count"] == scope["historical_G"]
                      and case["covariance_nodes"] == len(scope["physical_nodes"])
                      and case["dimension"] == data_set.shape[-1], f"Missing denominator for {name}")
                for key in ("vector_roundtrip_relative","template_roundtrip_relative"):
                    numeric(case[key],accept["relative_roundtrip_max"],f"{name}/{key}")
                numeric(f[name+"_covariance_roundtrip"].max(),accept["relative_roundtrip_max"],name)
                sure = f[name+"_stable_raw_xyz"]
                corrected = f[name+"_absolute_raw_xyz"]
                omits = f[name+"_without_W_jacobian_raw_xyz"]
                jac = case["transform_logabsdet"]
                raw_jac = case["raw_xyz_jacobian"]
                logdet = f[name+"_transformed_logdet"]
                quad = f[name+"_quadratic"]
                terms = -.5*(case["dimension"]*np.log(2*np.pi)+logdet[:,None]+quad)
                np.testing.assert_allclose(terms+raw_jac,omits,rtol=0,atol=1e-9)
                np.testing.assert_allclose(omits+jac,corrected,rtol=0,atol=1e-9)
                numeric(abs(raw_jac-(case["dimension"]//3)*np.log(6.)),1e-10,"Separate XYZ Jacobian")
                check(abs(jac)>1e-7,"Missing discriminating transform Jacobian control")
                ref = raw[f"{label}_stable_reference"]
                alt = raw[f"{label}_centered_lu"]+raw[f"{label}_center_density"]
                budget, errors = v["stable_budget"](sure,ref,alt,stable[f"{historic}_stable_reference"],
                                                      known["near"],scope["steps"],known[f"{historic}_matched"])
                np.testing.assert_allclose(errors,f[name+"_pair_error_and_reference_bound"],rtol=1e-8,atol=1e-12)
                check(budget["near_pairs"] == scope["near_pairs"] and budget["far_pairs"] == scope["far_pairs"]
                      and budget["pair_observation_count"] == scope["historical_G"]*scope["all_pairs"]
                      and v["check_budget"](budget,accept),"Full likelihood error budget")
                direct = float(np.abs(corrected-ref).max())
                stable_gap = float(np.abs(sure-corrected).max())
                if label == "small":
                    numeric(direct,accept["good_small_absolute_nat_max"],"Small absolute density")
                    numeric(max(budget["near_with_reference_nat_max"],budget["far_with_reference_nat_max"]),
                            accept["good_small_pair_nat_max"],"Small likelihood differences")
                numeric(stable_gap,accept["strict_reference_pair_nat_max"],"Stable vs absolute")
        numeric(float(np.max(np.abs(f["masked_raw_density"]-f["masked_corrected_density"]))),
                accept["good_small_absolute_nat_max"],"Masked window")
        masked = proof["masked_fixture"]
        for k in ("covariance_roundtrip_relative","vector_roundtrip_relative","independent_congruence_relative",
                  "independent_window_block_white_relative","determinant_nat_error"):
            numeric(masked[k],accept["relative_roundtrip_max"],k)
        for mode in modes:
            error = f[f"public_{mode}_raw_density"]-f[f"public_{mode}_corrected_density"]
            numeric(float(np.abs(error).max()),accept["good_small_absolute_nat_max"],"Public paired check")
            probe_delta = f["new_gp_raw_density"]-f[f"new_gp_{mode}_with_jacobian"]
            numeric(float(np.ptp(probe_delta,axis=0).max()),accept["strict_reference_pair_nat_max"],
                    "Same development G/P observations")
        reproducible_pair = proof["new_stationary_on_public_foreground_pair"]
        check(reproducible_pair["source_archive_sha256"] ==
              cfg["pinned_sha256"][str(RESULTS.parent/"v193-step0602/population-retarded/streamed-actions.npz")]
              and reproducible_pair["observation_sha256"] == v["fingerprint"](f["new_gp_paired_observations"]),
              "Changed public source or development pair")
    return proof


def verify_compression(root, protocol, cfg, exact):
    proof = read(root/"compression-screen.json")
    path = root/"compression-screen.npz"
    screen = cfg["compression_screen"]
    known = HISTORICAL/"known-answer.npz"
    check(proof["passed"] and proof["compression_is_diagnostic"] and not proof["production_solver_accepted"]
          and proof["protocol_sha256"] == digest(protocol) and proof["array_sha256"] == digest(path)
          and proof["source_sha256"] == digest(SCRIPTS/"compare-tdcii-v193-step0604-compression.py")
          and proof["observation_file_sha256"] == digest(known)
          and proof["anchor_sha256"] == exact["physical_anchor_sha256"] and proof["nodes"] == screen["physical_nodes"],
          "Compression screen identity")
    for key, checksum in proof["covariance_sha256"].items():
        check(exact["physical_matrix_sha256"][int(key)] == checksum,"Compression parameter matrix mismatch")
    outcomes = {}
    with (np.load(path,allow_pickle=False) as f, np.load(known,allow_pickle=False) as old,
          np.load(root/"density-conservation.npz",allow_pickle=False) as baseline):
        rows = f["nodes"]
        a,b = np.triu_indices(len(rows),1)
        np.testing.assert_array_equal(rows,screen["physical_nodes"])
        np.testing.assert_array_equal(f["ranks"],screen["ranks"])
        np.testing.assert_array_equal(f["modes"],screen["modes"])
        np.testing.assert_array_equal(f["raw_observation_ids"],np.arange(screen["historical_G"]))
        np.testing.assert_array_equal(f["theta"],old["theta"][rows])
        np.testing.assert_array_equal(f["pair_nodes"],rows[np.stack((a,b),axis=1)])
        perm = np.arange(cfg["layout"]["full_real_dimension"]).reshape(2,-1,6).transpose(1,0,2).ravel()
        np.testing.assert_array_equal(f["frequency_permutation"],perm)
        simple = sha256(np.ascontiguousarray(old["G_observations"],dtype="<f8")).hexdigest()
        check(simple == proof["observation_values_sha256"],"Changed observations")
        for name in screen["modes"]:
            report = proof["modes"][name]
            case = exact["modes"][name]["full"]
            check(case["transform_sha256"] == report["transform_fingerprint"],"Used different prewhitening")
            corrected = f[name+"_exact_log_density"]
            omitted = f[name+"_exact_log_density_no_jacobian"]
            np.testing.assert_allclose(omitted+report["prewhite_logabsdet"],corrected,rtol=0,atol=1e-9)
            difference = corrected+proof["archived_xyz_jacobian"]-baseline[f"full_{name}_absolute_raw_xyz"][rows]
            numeric(float(np.abs(difference).max()),cfg["acceptance"]["strict_reference_pair_nat_max"],
                    "Exact reference in compression screen")
            row_values = {}
            for rank, rr, record in zip(screen["ranks"],f[name+"_approximate_errors"],report["comparisons"],strict=True):
                valid = np.isfinite(rr).all(axis=1)
                p = valid[a]&valid[b]
                errors = rr[a[p]]-rr[b[p]]
                check(record["rank"] == rank and record["observation_pairs_measured"] == errors.size
                      and record["observation_pairs_expected"] == screen["pairs"]*screen["historical_G"]
                      and record["completed_nodes"] == valid.sum(),"Recorded rank denominator")
                if errors.size:
                    np.testing.assert_allclose(float(np.abs(errors).max()),record["max_absolute_pair_error_nat"],
                                               rtol=1e-10,atol=1e-12)
                    np.testing.assert_allclose(float(np.sqrt(np.mean(errors**2))),record["pair_rmse_nat"],
                                               rtol=1e-10,atol=1e-12)
                row_values[str(rank)] = record
            outcomes[name] = row_values
    return outcomes


def verify_transform(root, protocol, cfg, density):
    artifact = root/"window-factors.npz"
    proof = read(root/"transform-audit.json")
    check(proof["passed"] and proof["protocol_sha256"] == digest(protocol)
          and proof["window_factors_sha256"] == digest(artifact)
          and proof["covariance_sha256"] == density["physical_matrix_sha256"][0]
          and not proof["independent_physical_confirmation_opened"], "Window factor release custody")
    limit = cfg["acceptance"]["relative_roundtrip_max"]
    metrics = ("vector_roundtrip_relative","normalized_adjoint","inverse_adjoint_roundtrip_relative",
               "covariance_roundtrip_relative","covariance_symmetry_relative",
               "matrix_free_dense_from_native_input_relative","action_output_relative_after_native_recovery")
    for name,case in proof["full_scope"].items():
        for metric in metrics:
            numeric(case[metric],limit,f"{name}/{metric}")
    with np.load(artifact,allow_pickle=False) as arrays:
        fft = cfg["layout"]["fft_samples"]
        support = cfg["layout"]["full_fft_bin_inclusive"]
        np.testing.assert_array_equal(arrays["bins"],np.arange(support[0],support[1]+1))
        np.testing.assert_equal(arrays["fft_samples"],fft)
        w = density["modes"]["window_only"]["full"]
        check(arrays["fingerprint"].item() == w["transform_sha256"],"Window-only implementation fingerprint")
        logdet = 0.
        for part in ("cosine","sine"):
            lower = arrays[f"{part}_lower"]
            known = arrays[f"{part}_gram"]
            check(np.min(np.diag(lower)) > 0 and not np.any(np.triu(lower,k=1)),
                  f"Invalid {part} factor")
            numeric(float(np.linalg.norm(lower@lower.T-known)/np.linalg.norm(known)),limit,f"{part} Gram")
            logdet -= cfg["layout"]["days"]*3*np.log(lower.diagonal()).sum()
        numeric(abs(logdet-w["transform_logabsdet"]),1e-10,"Window-only complete log determinant")
    return proof


def verify(protocol, root):
    cfg = read(protocol)
    physical_verifier = runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0604-physical.py"))
    actual = physical_verifier["verify"](protocol,root,SCRIPTS/"build-tdcii-v193-step0604-physical.py")
    recorded = read(root/"physical-verification.json")
    check(recorded.pop("verified_local_dense_files"),"Full local physical file verification was not recorded")
    # The portable check uses reference arrays, digests and the generator receipt.
    actual.pop("verified_local_dense_files")
    check(actual.pop("parent_0603_anchor_actions_relative") is None,
          "Portable verification unexpectedly used an external scratch matrix")
    numeric(recorded.pop("parent_0603_anchor_actions_relative"),cfg["acceptance"]["relative_roundtrip_max"],
            "Recorded 06.0.3 anchor action overlap")
    check(matches(actual,recorded),"Physical replay receipt mismatch")
    density = verify_density(root,protocol,cfg)
    compression = verify_compression(root,protocol,cfg,density)
    transform = verify_transform(root,protocol,cfg,density)
    raw_sums = density["modes"]
    pair_bound, rank_diagnostics = {}, {}
    for name,item in raw_sums.items():
        pair_bound[name] = {
            size:{
                "vector_roundtrip":row["vector_roundtrip_relative"],
                "covariance_roundtrip":row["covariance_roundtrip_max_relative"],
                "largest_absolute_nat":row["absolute_against_dense_nat"],
                "largest_score_with_reference_nat_per_u":row["point_pair_and_derivative_gates"][
                    "score_with_reference_nat_per_u_max"],
                "largest_scaled_curvature_with_reference":row["point_pair_and_derivative_gates"][
                    "curvature_with_reference_scaled_max"],
                "largest_with_reference_nat":max(row["point_pair_and_derivative_gates"]["near_with_reference_nat_max"],
                                                 row["point_pair_and_derivative_gates"]["far_with_reference_nat_max"]),
            }
            for size,row in item.items() if size in ("small","full")
        }
        rank_diagnostics[name] = {
            k: vals["max_absolute_pair_error_nat"] for k,vals in compression[name].items()
        }
    return dict(
        passed=True, stage=cfg["stage"], protocol_sha256=digest(protocol),
        equal_arm_scope=dict(full_dimension=4740,projected_dimension=60,physical_points=26,observations_G=64,
                             paired_parameter_differences=20800,near_node_pairs=171,far_node_pairs=154),
        no_truncation=pair_bound, strict_physical_reference=actual["density"],
        fixed_window_design_accepted=True, no_jitter_no_coordinate_deletion=True,
        window_action_random_transformed_relative=transform["full_scope"]["window_only"]["matrix_free_dense_relative"],
        window_action_original_coordinate_recovery_relative=transform["full_scope"]["window_only"][
            "action_output_relative_after_native_recovery"],
        compression_diagnostic_max_error_by_rank_nat=rank_diagnostics,
        compression_production_solver_accepted=False,
        eligible_for_06_0_5=True,item_06_0_5_started=False,
        ninety_day_or_other_geometries_validated=False,
        legacy_sampling=cfg["legacy_sampling"], independent_physical_confirmation_opened=False,
    )


def matches(value, known):
    if isinstance(value,dict):
        return (isinstance(known,dict) and value.keys() == known.keys()
                and all(matches(x,known[k]) for k,x in value.items()))
    if isinstance(value,float):
        return isinstance(known,(int,float)) and np.isclose(value,known,rtol=1e-9,atol=1e-12)
    return value == known


def manifest(root):
    file = root/"SHA256SUMS"
    registered = set()
    for row in file.read_text().splitlines():
        checksum,relpath = row.split("  ",1)
        path = Path(relpath)
        check(not path.is_absolute() and ".." not in path.parts and relpath == path.as_posix()
              and relpath not in registered and digest(root/path) == checksum,"Invalid archived artifact "+relpath)
        registered.add(relpath)
    actual = {x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file() and x!=file}
    check(actual == registered,"Missing or additional archive files")
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--manifest",action="store_true")
    args = parser.parse_args()
    decision = verify(args.protocol,args.results)
    if args.manifest:
        check(matches(decision,read(args.results/"decision.json")),"Published decision mismatch")
        decision["manifest_files_verified"] = manifest(args.results)
    print(json.dumps(decision,indent=2,allow_nan=False))
