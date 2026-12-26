#!/usr/bin/env python3
"""Recheck the published v1.9.3 stationary-operator acceptance archive."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky


DEFAULT = Path("results/research/route-b/v193-step0603")
PROTOCOL = Path("configs/research/route-b/v193-step0603/protocol.json")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(test, message):
    if not test:
        raise ValueError(message)


def rel(got, want):
    denom = np.linalg.norm(want)
    return float(np.linalg.norm(got-want)/denom) if denom else float(np.any(got != want))


def check_below(value, limit, label):
    check(np.isfinite(value) and 0 <= value <= limit, f"{label}: {value} exceeds {limit}")


def safe_cholesky(matrix):
    check(np.all(np.diag(matrix) > 0), "Invalid coordinate variance")
    scale = np.sqrt(np.diag(matrix))
    scaled = matrix/scale[:,None]/scale[None,:]
    pivots = np.diag(cholesky((scaled+scaled.T)/2, lower=True))
    check(np.isfinite(pivots).all() and pivots.min() > 0, "Invalid full Cholesky")
    return float(pivots.min())


def table_receipt(root, protocol, settings):
    data = root/"spectral-tables.npz"
    proof = read(root/"spectral-validation.json")
    check(proof["passed"] and proof["protocol_sha256"] == sha(protocol)
          and proof["archive_sha256"] == sha(data)
          and not proof["independent_physical_confirmation_opened"],
          "Inconsistent spectral table receipt")
    tol = settings["acceptance"]["matrix_relative_frobenius_max"]
    for name, error in proof["overlap_frobenius_errors"].items():
        check_below(error, tol, name)
    for name, error in proof["hermitian_residuals"].items():
        check_below(error, tol, f"{name} Hermitian")
    with np.load(data, allow_pickle=False) as arrays:
        layout = settings["layout"]
        length = layout["raw_samples_per_day"]*layout["days"]
        np.testing.assert_array_equal(arrays["frequency_hz"],np.fft.rfftfreq(length,layout["cadence_s"]))
        for name in ("response","acc_transfer","oms_transfer"):
            values = arrays[name]
            check(values.shape == (length//2+1,3,3) and np.isfinite(values).all()
                  and not np.any(values[[0,-1]]), f"Invalid spectral table or endpoints: {name}")
        np.testing.assert_array_equal(arrays["theta"][0],settings["physical_theta"])
    return proof


def error_from_actions(got, want, probes, registry, tol, namespace, global_norm=None):
    check(got.shape == want.shape == probes.shape and len(registry) == len(probes), "Missing wide tests")
    checked, local = [], []
    for row, (name, case) in enumerate(registry.items()):
        check(np.isfinite(got[row]).all() and np.isfinite(want[row]).all(), f"Nonfinite {namespace}/{name}")
        err = np.linalg.norm(got[row]-want[row])
        expected = np.linalg.norm(want[row])
        local_error = float(err/expected) if expected else float(np.any(got[row] != want[row]))
        recorded = case["local_relative"]
        check(np.isclose(local_error,recorded,rtol=1e-8,atol=1e-25),
              f"Changed {namespace}/{name} error")
        global_relative = case["global_relative"]
        if global_norm is not None:
            scale = global_norm*np.linalg.norm(probes[row])
            check(case["global_scale_used"] == (expected <= 1e-7*scale),
                  f"Changed near-zero classification for {namespace}/{name}")
            check(np.isclose(err/max(scale,expected),global_relative,rtol=1e-8,atol=1e-25),
                  f"Changed global norm for {namespace}/{name}")
        if case["global_scale_used"]:
            check("common_channel" in name and expected > 0
                  and (local_error == 0 or global_relative <= 1e-7*local_error), f"Unsupported global norm for {name}")
        target_error = global_relative if case["global_scale_used"] else local_error
        check(np.isclose(target_error,case["checked_relative"],rtol=1e-8,atol=1e-25),
              f"Changed accepted norm for {namespace}/{name}")
        check_below(target_error, tol, f"{namespace}/{name}")
        checked.append(case["checked_relative"])
        local.append(local_error)
    return {"checked":max(checked), "local":max(local)}


def dense_receipt(root, protocol, settings):
    proof = read(root/"dense-reference.json")
    archive = root/"dense-reference.npz"
    check(proof["passed"] and proof["protocol_sha256"] == sha(protocol)
          and proof["physical_spectra_sha256"] == sha(root/"spectral-tables.npz")
          and proof["dense_reference_npz_sha256"] == sha(archive) and not proof["confirmation_opened"],
          "Dense reference custody")
    for name, checksum in proof["archived_cache_sha256"].items():
        check(sha(Path(name)) == checksum == settings["pinned_sha256"][name], "Changed dense oracle")
    tol = settings["acceptance"]["vector_relative_l2_max"]
    wide = proof["physical_wide"]
    n = settings["layout"]["full_real_dimension"]
    check(wide["dimension"] == n and wide["number_of_reference_entries"] == n**2, "Full dense dimensions")
    for key in ("reference_symmetry_relative","operator_symmetry_relative","adjoint_relative"):
        check_below(wide[key], tol, key)
    with np.load(archive,allow_pickle=False) as arrays:
        for name, fixture in proof["synthetic_cases"].items():
            spectrum = arrays[f"{name}_operator"]
            reference = arrays[f"{name}_dense"]
            check_below(rel(spectrum,reference),tol,f"{name} dense Gram")
            check_below(rel(spectrum,spectrum.T),tol,f"{name} symmetry")
            for metric in ("symmetry_relative","adjoint_relative","forward_rows_relative"):
                check_below(fixture[metric],tol,f"{name}/{metric}")
            safe_cholesky(spectrum)
        for point, case in proof["physical_small"].items():
            operator = arrays[f"{point}_component_60_operator"]
            dense = arrays[f"{point}_component_60_dense"]
            archived = arrays[f"{point}_component_60_archive"]
            galactic = arrays[f"{point}_galactic_60_archive"]
            total = arrays[f"{point}_full_60_covariance"]
            check(len(total) == 60 and len(operator) == 4, "Incomplete small physical reference")
            for i, (got, want, known) in enumerate(zip(operator,dense,archived,strict=True)):
                check_below(max(rel(got,want),rel(got,known),rel(got,got.T)),tol,f"{point}/{i}")
            check_below(rel(total,operator.sum(axis=0)+galactic),tol,"Component uniqueness in full D")
            check(safe_cholesky(total) > 0 and case["full_D_positive_definite"]["min_eigenvalue"] > 0,
                  f"No SPD certificate for {point}")
        probes = arrays["wide_probes"]
        primary = error_from_actions(arrays["wide_operator_actions"],arrays["wide_dense_actions"],
                                     probes,wide["probe_results"],tol,"all stationary components",
                                     wide["dense_frobenius_scale"])
        per_component = {
            component:error_from_actions(arrays[f"wide_{component}_operator_actions"],
                                         arrays[f"wide_{component}_dense_actions"],probes,table,tol,component)
            for component, table in wide["component_probe_results"].items()
        }
        check(set(per_component) == {"ACC","OMS","AST","SW"}, "Incomplete physical components")
        complete = arrays["wide_full_d_operator_actions"]
        complete_dense = arrays["wide_full_d_dense_actions"]
        check(complete.shape == complete_dense.shape == (3,n)
              and np.isfinite(complete).all() and np.isfinite(complete_dense).all(),
              "Missing full D closure on the three shared probes")
        for i, (actual, want) in enumerate(zip(complete,complete_dense,strict=True)):
            check_below(rel(actual,want),tol,f"Complete D action {i}")
        check_below(wide["coherent_gb_center_cross_renderer_relative"],tol,"Coherent foreground bridge")
        parent = Path(settings["parent_decision"]).parent
        check(wide["coherent_gb_archive_sha256"] == sha(parent/"population-retarded/streamed-actions.npz")
              and wide["coherent_gb_reference_sha256"] == sha(parent/"population-forward/streamed-actions.npz"),
              "Changed coherent foreground reference")
        pivots = arrays["wide_scaled_cholesky_pivots"]
        check(pivots.shape == (n,) and np.isfinite(pivots).all() and pivots.min() > 0
              and pivots.min() == wide["stationary_full_cholesky"]["positive_pivot_min"]
              and wide["stationary_full_cholesky"]["added_diagonal"] == 0,
              "Full stationary pivot audit failed")
    return {"synthetic_cases":len(proof["synthetic_cases"]), "dimension":n,
            "dense_probe_count":len(probes), "combined_stationary_probes":primary,
            "per_component_probes":per_component, "adjoint_relative":wide["adjoint_relative"],
            "full_D_3_shared_probes_max": max(rel(a,b) for a,b in zip(complete,complete_dense,strict=True)),
            "symmetry_relative":wide["operator_symmetry_relative"], "positive_pivot_min":float(pivots.min())}


def unequal_receipt(root, protocol, cfg):
    proof = read(root/"unequal-response.json")
    path = root/"unequal-response.npz"
    check(proof["passed"] and proof["protocol_sha256"] == sha(protocol)
          and proof["archive_sha256"] == sha(path), "Unequal-arm OMS custody")
    tol = cfg["acceptance"]["vector_relative_l2_max"]
    with np.load(path,allow_pickle=False) as arrays:
        actual = arrays["operator_dense"]
        want = arrays["exact_dense"]
        probes = arrays["probes"]
        check(actual.shape == want.shape == (60,60) and np.isfinite(actual).all()
              and np.isfinite(want).all(), "Unequal-arm output dimensions")
        check_below(rel(actual,want),tol,"Unequal-arm dense Gram")
        for i,(got, expected) in enumerate(zip(arrays["obs_action"],probes@want.T,strict=True)):
            check_below(rel(got,expected),tol,f"Unequal-arm probe {i}")
        safe_cholesky(actual)
    for key, error in proof["exact_metrics"].items():
        check_below(error,tol,key)
    check(proof["stationary_midpoint_frobenius_error"] > tol
          and proof["max_actual_relative_residual_from_midpoint_direct_solve"] > tol,
          "Midpoint negative control did not exercise the alternate noise law")
    spec = cfg["verification_matrix"]["time_varying"]
    check(proof["n_time"] == spec["days"]*spec["raw_samples_per_day"]
          and proof["midnight_join_tcb_s"] == 86400 and proof["padding_length"] >= 2*proof["n_time"]-1,
          "Nonperiodic boundary or midnight support mismatch")
    return proof


def verify(protocol, root):
    cfg = read(protocol)
    for name, digest in cfg["pinned_sha256"].items():
        check(digest == sha(Path(name)), f"Changed registered input: {name}")
    parent = read(Path(cfg["parent_decision"]))
    check(parent["eligible_for_06_0_3"] and parent["passed"], "No parent admission")
    table = table_receipt(root, protocol, cfg)
    dense = dense_receipt(root, protocol, cfg)
    unequal = unequal_receipt(root, protocol, cfg)
    contract = read(root/"operator-contract.json")
    check(contract["passed"] and contract["protocol_sha256"] == sha(protocol)
          and contract["spectral_tables_sha256"] == table["archive_sha256"]
          and all(contract["input_rejections"].values()) and contract["endpoint_known_answer"]
          and contract["physical_multiplier_endpoints_exact_zero"]
          and not contract["multiplied_by_local_flat_factor"]
          and not contract["independent_physical_confirmation_opened"],
          "Operator contract failed its registered rejection or endpoint tests")
    check_below(contract["raw_observation_parity_relative"],
                cfg["acceptance"]["vector_relative_l2_max"],"Existing preprocessor overlap")
    check(parent["preexisting_sampler_pause_flags"] == cfg["legacy_sampling"] == contract["legacy_sampling"]
          and all(cfg["legacy_sampling"].values()) and not cfg["independent_physical_confirmation_opened"],
          "Sampler or confirmation scope changed")
    return dict(
        passed=True, protocol_sha256=sha(protocol), stage=cfg["stage"],
        equal_arm_dense=dense,
        unequal_arm_oms_measurement=unequal["exact_metrics"],
        stationary_midpoint_true_residual=unequal["max_actual_relative_residual_from_midpoint_direct_solve"],
        cpu_matvec_seconds=contract["timings"]["projected_stationary_matvec"]["median_s"],
        eligible_for_06_0_4=True, item_06_0_4_started=False,
        scope="Frozen two-day equal-arm 4740D periodic midpoint reference; separate nonperiodic controls and short unequal-arm link OMS",
        ninety_day_or_full_unequal_arm_qualified=False,
        independent_physical_confirmation_opened=False,
        legacy_sampling=cfg["legacy_sampling"],
    )


def decision_matches(actual, expected):
    if isinstance(actual, dict):
        return (isinstance(expected, dict) and actual.keys() == expected.keys()
                and all(decision_matches(value, expected[key]) for key, value in actual.items()))
    if isinstance(actual, float):
        return isinstance(expected, (int, float)) and bool(np.isclose(actual,expected,rtol=1e-8,atol=1e-25))
    return actual == expected


def manifest_check(root):
    listed = {}
    manifest = root/"SHA256SUMS"
    for row in manifest.read_text().splitlines():
        checksum, relativ = row.split("  ",1)
        name = Path(relativ)
        check(not name.is_absolute() and ".." not in name.parts and name.as_posix() == relativ
              and relativ not in listed and checksum == sha(root/name), f"Bad archive hash {row}")
        listed[relativ] = checksum
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p != manifest and not p.name.startswith(".")}
    check(actual == set(listed), "Archive membership changed")
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--results",type=Path,default=DEFAULT)
    parser.add_argument("--manifest",action="store_true")
    args = parser.parse_args()
    decision = verify(args.protocol,args.results)
    if args.manifest:
        published = read(args.results/"decision.json")
        check(decision_matches(decision,published), "Published stage decision does not match replay")
        decision["manifest_files_verified"] = manifest_check(args.results)
    print(json.dumps(decision,indent=2,allow_nan=False))
