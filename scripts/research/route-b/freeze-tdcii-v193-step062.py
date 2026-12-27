#!/usr/bin/env python3
"""Freeze the 06.2 dense Gaussian and fast-solve diagnostic input registry."""

import argparse
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


ROUTE = Path("results/research/route-b")
SPECS = Path("configs/research/route-b")
CFG = SPECS / "v193-step062/protocol.json"
STAGE_061 = SPECS / "v193-step061/protocol.json"
OBS_RELEASE = ROUTE / "v193-step061"
HISTORY = ROUTE / "p66-tdcii-lc54"
MATRIX_ARCHIVE = ROUTE / "v193-step0604"
PREVIOUS = ROUTE / "v193-step0605"
CONFIRMATIONS = ROUTE / "v191-step05-acc-confirmations"
PLAN = Path("docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.tex")
ANCHOR_REPOSITORY_REVISION = "4e0e92ee4e5ee26d7ad6104d6b1947a003f10d45"
PAUSED = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sha_array(value):
    return sha256(np.ascontiguousarray(value, dtype="<f8").tobytes()).hexdigest()


def archive(path, **details):
    return {"archive": path.as_posix(), "sha256": sha(path), **details}


def snapshot(paths):
    return {path.as_posix(): sha(path) for path in paths}


def write_new(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def posterior_probes(bounds):
    """Read already published development chains and select actual joint draws."""
    decision = read(CONFIRMATIONS / "decision.json")
    require(decision["independent_replay_passed"] and decision["eligible_for_item_06"],
            "Posterior diagnostic source was not independently accepted")
    widths = bounds[:, 1] - bounds[:, 0]
    probes = []
    for law in ("G", "P"):
        batch = "confirmation_1"
        file = CONFIRMATIONS / decision["terminal_chain_files"][batch][law]
        require(sha(file) == decision["final_checkpoint_sha256"][batch][law],
                "Checkpoint source checksum differs from its accepted confirmation receipt")
        burn = 256
        with np.load(file, allow_pickle=False) as chain:
            values = chain["theta"]
        require(values.shape == (4, 12288, 10) and np.isfinite(values).all(),
                "Posterior diagnostic source does not match the archived quartet")
        draws = values[:, burn:, :]
        median = np.median(draws.reshape(-1, 10), axis=0)
        distance = np.sum(np.square((draws - median) / widths), axis=2)
        chain_index, retained_index = np.unravel_index(np.argmin(distance), distance.shape)
        point = draws[chain_index, retained_index]
        probes.append({
            "id": f"posterior_{law}",
            "theta": point.tolist(),
            "classification": "joint development posterior draw; diagnostic only",
            "source": archive(file, law=law, batch=batch, burn=burn, chain_index=int(chain_index),
                              step_index=int(burn + retained_index),
                              selection="Minimum prior-width-scaled L2 distance to the marginal medians of the accepted archived 60D confirmation draws; ties take the first chronological row within chain order."),
        })
    return probes


def prior_protocol():
    plan = read(STAGE_061)
    decision = read(OBS_RELEASE / "decision.json")
    verification = read(OBS_RELEASE / "independent-verification.json")
    require(decision["passed"] and decision["joint_395_passed"] and decision["eligible_for_06_2_engineering"]
            and decision["legacy_sampling"] == plan["legacy_sampling"] == PAUSED
            and decision["held_out_physical_confirmation_opened"] is False
            and not plan["full_band_production_admitted"], "06.1 does not authorize this controlled scope")
    require(verification["passed"] and verification["decision_sha256"] == sha(OBS_RELEASE / "decision.json")
            and verification["protocol_sha256"] == sha(STAGE_061)
            and decision["closure_witness_sha256"] == sha(OBS_RELEASE / "closure-witness.npz")
            and decision["coordinates_sha256"] == sha(OBS_RELEASE / "coordinates.csv")
            and decision["input_freeze_sha256"] == sha(OBS_RELEASE / "input-freeze.json"),
            "06.1 validation evidence changed")
    require([(row["bins_per_day"], row["starts"]) for row in plan["ladders"]]
            == [(5, []), (16, [0, 190, 379]), (32, [0, 182, 363]), (64, [0, 166, 331]),
                (128, [0, 134, 267]), (395, [0])],
            "Unexpected 06.1 frequency ladder")
    require(sum(len(ladder["windows"]) for ladder in plan["ladders"]) == 14, "Incomplete frequency register")
    return plan


def panel_data(inputs, plan, prior_cfg, ancestral):
    """Read and independently reconstruct the original 26 nodes and 325 pairs."""
    with np.load(inputs["historical_g"]["archive"], allow_pickle=False) as original,             np.load(inputs["history_error_budget"]["archive"], allow_pickle=False) as budget,             np.load(inputs["matched_baseline"]["archive"], allow_pickle=False) as matched:
        theta, near, far, direction = (original[k] for k in ("theta", "near", "far", "directions"))
        require(theta.shape == (26, 10) and near.shape == (3, 3, 2) and far.shape == (3, 2)
                and direction.shape == (3, 10), "Incomplete LC5.4 panel")
        np.testing.assert_array_equal(theta, budget["theta"])
        np.testing.assert_array_equal(theta, matched["theta"])
        np.testing.assert_array_equal(near, budget["near"])
        pairs = np.asarray(list(combinations(range(26), 2)), dtype=np.int64)
        np.testing.assert_array_equal(pairs, budget["pairs"])
        is_near = ~np.isin(pairs, [*far.ravel(), 25]).any(axis=1)
        np.testing.assert_array_equal(is_near, budget["pair_is_near"])
        require(is_near.sum() == 171 and len(pairs) - is_near.sum() == 154, "Historical near/far denominator changed")
        observed = np.asarray(original["G_observations"])
        require(observed.shape == (64, 4740) and np.isfinite(observed).all(), "Historical G cohort changed")
        require(matched["blocks"].shape == (26, 2, 2, 395, 6, 6), "Historical matched baseline chart changed")
    steps = ancestral["steps"]
    lc54 = read(SPECS / "tdcii-p66-lc54.json")
    require(steps == lc54["steps"] and ancestral["direction_labels"] == lc54["direction_names"],
            "Directional reference disagrees with LC5.4")
    signed = np.asarray([-1., 1.])
    rebuilt = theta[0] + direction[:, None, None, :] * np.asarray(steps)[None, :, None, None] * signed[None, None, :, None]
    np.testing.assert_array_equal(rebuilt, theta[near])
    np.testing.assert_array_equal(theta[0] + direction[:, None, :] * np.asarray(lc54["far_offsets"])[None, :, None],
                                  theta[far])
    bounds = np.asarray(prior_cfg["prior_bounds"], dtype=np.float64)
    require(bounds.shape == (10, 2) and np.all(bounds[:, 0] < bounds[:, 1]), "Invalid prior box")
    corner = theta[0].copy()
    for name, side in lc54["interior_edge_axes"].items():
        axis = int(name)
        corner[axis] += lc54["interior_edge_fraction"] * (bounds[axis, int(side == "upper")] - corner[axis])
    np.testing.assert_array_equal(corner, theta[25])
    anchors = [
        {"id": "anchor", "theta": plan["covariance_points"]["anchor"],
         "classification": "exact D engineering anchor, diagnostic only", "source": archive(STAGE_061)},
        {"id": "paired_midpoint", "theta": plan["covariance_points"]["paired_midpoint"],
         "classification": "06.1 disclosed G/P generating point, diagnostic only", "source": archive(STAGE_061)},
        *posterior_probes(bounds),
    ]
    all_theta = np.vstack((theta, [item["theta"] for item in anchors]))
    require(len(np.unique(all_theta, axis=0)) == 30 and np.isfinite(all_theta).all() and
            np.all((bounds[:, 0] < all_theta) & (all_theta < bounds[:, 1])),
            "Duplicated or non-interior Gaussian reference parameters")
    return {
        "theta": theta.tolist(),
        "theta_labels": ["center", *[f"{name}_h{step}_{sign}" for name in lc54["direction_names"]
                                    for step in range(3) for sign in ("minus", "plus")],
                         *[f"{name}_far_{sign}" for name in lc54["direction_names"] for sign in ("minus", "plus")],
                         "prior_interior_edge"],
        "center_index": 0,
        "interior_edge_index": 25,
        "near": near.tolist(),
        "far": far.tolist(),
        "pairs": pairs.tolist(),
        "pair_is_near": is_near.tolist(),
        "directions": direction.tolist(),
        "direction_labels": lc54["direction_names"],
        "steps": steps,
        "direction_stencil_order": ["minus", "plus"],
        "far_offsets": lc54["far_offsets"],
        "near_far_counts": {"near": 171, "far": 154, "total": 325},
        "additional_diagnostics": anchors,
        "additional_comparison_node": 0,
        "parameter_order": prior_cfg["parameter_order"],
        "prior_bounds": bounds.tolist(),
    }, observed


def historical_measure(inputs, panel):
    """Reproduce the inherited radius-128 far-point guard before new timings."""
    with np.load(inputs["historical_g"]["archive"], allow_pickle=False) as values,             np.load(inputs["stable_lc54"]["archive"], allow_pickle=False) as stable:
        exact = stable["full_stable_reference"]
        rs = stable["full_stable_score"][:, -1]
        rc = stable["full_stable_curvature"][:, -1]
        fast = values["full_radius_128"]
        match = values["full_matched"]
    require(exact.shape == fast.shape == match.shape == (26, 64), "Incomplete old radius panel")
    pairs, near = np.asarray(panel["pairs"]), np.asarray(panel["pair_is_near"])

    def contrasts(ll):
        residual = ll - exact
        return residual[pairs[:, 0]] - residual[pairs[:, 1]]

    residual = contrasts(fast)
    far_error = np.abs(residual[~near])
    i, draw = np.unravel_index(np.argmax(far_error), far_error.shape)
    row = np.flatnonzero(~near)[i]
    indexes = np.asarray(panel["near"])
    h = panel["steps"][-1]

    def finite(ll):
        a, b = ll[indexes[:, -1, 0]], ll[indexes[:, -1, 1]]
        return (b - a) / (2 * h), ((b - ll[0]) + (a - ll[0])) / h**2

    s, c = finite(fast)
    historical = read(HISTORY / "replay.json")["domains"]["full"]["stable_candidate_metrics"]["radius_128"]
    result = {
        "pair_rmse_nat": float(np.sqrt(np.mean(residual**2))),
        "near_max_nat": float(np.abs(residual[near]).max()),
        "far_max_nat": float(far_error[i, draw]),
        "matched_E0_pair_rmse_nat": float(np.sqrt(np.mean(contrasts(match)**2))),
        "score_rmse": np.sqrt(np.mean((s - rs)**2, axis=1)).tolist(),
        "curvature_rmse": np.sqrt(np.mean(((c - rc)/np.maximum(1, np.abs(rc)))**2, axis=1)).tolist(),
        "worst_far_pair": pairs[row].tolist(),
        "worst_far_observation_index_zero_based": int(draw),
        "historical_draws": 64,
        "passed": False,
    }
    for name in ("pair_rmse_nat", "near_max_nat", "far_max_nat", "score_rmse", "curvature_rmse"):
        np.testing.assert_allclose(result[name], historical[name], atol=1e-11, rtol=1e-11)
    require(not historical["passed"] and result["far_max_nat"] > 0.1, "Old radius finding was not reproduced")
    return result


def build():
    plan = prior_protocol()
    prior_cfg = read(SPECS / "v193-step0601/protocol.json")
    cfg05 = read(SPECS / "v193-step0605/protocol.json")
    ancestral = cfg05["full_matrix"]
    require(plan["layout"] == cfg05["layout"], "Physical source and numerical charts differ")
    inputs = {
        "historical_g": archive(HISTORY / "known-answer.npz", key="G_observations", count=64),
        "disclosed_gp": archive(MATRIX_ARCHIVE / "density-conservation.npz", key="new_gp_paired_observations",
                                laws=["G", "P"], count=2),
        "stable_lc54": archive(HISTORY / "curvature.npz"),
        "dense_reference_0604": archive(MATRIX_ARCHIVE / "raw-reference.npz"),
        "history_error_budget": archive(PREVIOUS / "error-budget.npz"),
        "matched_baseline": archive(HISTORY / "models.npz", key="blocks", candidate_index=1,
                                    packing="node, candidate, day, original bin, real XYZ chart, real XYZ chart"),
    }
    panel, observed = panel_data(inputs, plan, prior_cfg, ancestral)
    history = historical_measure(inputs, panel)
    with np.load(inputs["disclosed_gp"]["archive"], allow_pickle=False) as file:
        pair = file[inputs["disclosed_gp"]["key"]]
    require(pair.shape == (2, 4740) and sha_array(pair) == plan["observations"]["pair_sha256"],
            "06.1 fixed G/P pair disagrees with inherited archive")
    row_hashes = [sha_array(row) for row in observed]
    source = read(HISTORY / "generator.json")
    require(row_hashes == source["realization_value_hashes"][:64],
            "Archived G row custody does not match original generator")
    require(source["source_count"] == plan["foreground"]["source_ids_count"] and
            source["source_rows_sha256"] == plan["foreground"]["source_ids_sha256"],
            "Historical G and the 06.1 pair do not share the canonical source catalog")
    root = cfg05["development_randomness"]["root"]
    role = cfg05["development_randomness"]["roles"]["operator_probes"]
    pins = snapshot((
        PLAN, STAGE_061, OBS_RELEASE / "decision.json", OBS_RELEASE / "independent-verification.json",
        OBS_RELEASE / "closure-witness.npz", OBS_RELEASE / "input-freeze.json", OBS_RELEASE / "coordinates.csv",
        SPECS / "v193-step0601/protocol.json", SPECS / "v193-step0605/protocol.json", SPECS / "tdcii-p66-lc54.json",
        PREVIOUS / "decision.json", PREVIOUS / "error-budget.json", HISTORY / "replay.json", HISTORY / "generator.json",
        CONFIRMATIONS / "decision.json", MATRIX_ARCHIVE / "physical-reference.json", MATRIX_ARCHIVE / "window-factors.npz",
        ROUTE / "v193-step0603/spectral-tables.npz", ROUTE / "p66-tdcii-lc57/kernel/kernel.npz",
        ROUTE / "v193-step0602/population-forward/streamed-actions.npz",
    ))
    pins.update({spec["archive"]: spec["sha256"] for spec in inputs.values()})
    pins.update({item["source"]["archive"]: item["source"]["sha256"] for item in panel["additional_diagnostics"]})
    for name, expected in plan["pinned_repository_sha256"].items():
        require(sha(name) == expected, f"Inherited frozen 06.1 parent input changed: {name}")
    cfg = {
        "stage": "v1.9.3 06.2",
        "parent_commit": ANCHOR_REPOSITORY_REVISION,
        "geometry": plan["geometry"],
        "layout": plan["layout"],
        "ladders": plan["ladders"],
        "foreground": plan["foreground"],
        "parent_protocol": STAGE_061.as_posix(),
        "parent_decision": (OBS_RELEASE / "decision.json").as_posix(),
        "pinned_repository_sha256": dict(sorted(pins.items())),
        "pinned_local_sha256": plan["pinned_local_sha256"],
        "inputs": inputs,
        "observation_order": {"historical_g": [0, 64], "range_convention": "zero-based half-open",
                              "disclosed_g": 64, "disclosed_p": 65},
        "panel": panel,
        "acceptance": cfg05["error_budget"],
        "historical_radius_128": history,
        "methods": {
            "dense_D": "Independent equilibrated Cholesky/LU using S C(theta) S^T, plus center-relative covariance changes for comparison of symmetric stencils.",
            "matched_M": "Historical conditional moment blocks selected at original day and FFT-bin indices; common raw XYZ measure once.",
            "radius_128": "Take the same full physical S C(theta) S^T, retain covariance when absolute original FFT bin distance is at most 128, including cross-day terms and all six coordinates; supported banded factorization, no diagonal jitter.",
            "whitening": "Verify factor, solve, round-trip, quadratic form and log determinant against represented matrix and check approximate whitening/solve against true C separately.",
            "directions": "Primary new validation uses maximum per-observation score and pointwise-scaled curvature differences by direction and all registered step sizes with reference arithmetic budgets; finest-step per-direction RMSE additionally reproduces the archived LC5.4 metric.",
            "normalization": "Raw unscaled FFT XYZ chart with the stable XYZ real Jacobian 4*F*log(6) applied exactly once for two days.",
            "separate_diagnostic_design": "Additional nodes compared with node 0 and excluded from the 325 registered pairs, directional stencils and fixed-subset E0.",
            "failure_policy": "Keep any failed denominators and candidate as diagnostic. Dense reference engineering handoff can advance independently. Approximation lacking full gates and certification cannot be the final likelihood, and may only be a precursor with separately established exact second-stage correction.",
        },
        "action_and_whitening_probes": {
            "root": root, "role": role, "count": ancestral["action_and_whitening_probes"],
            "scope": "Reproduce the registered 06.0.5 full-width PCG64 probes, reindex to physical packed coordinates as needed.",
        },
        "legacy_sampling": PAUSED,
        "held_out_physical_confirmation_opened": False,
        "full_band_production_admitted": False,
    }
    verified = {
        "passed": True,
        "input_sha256_count": len(pins),
        "selector_count": 14,
        "historical_G_count": len(observed),
        "historical_G_sha256": sha_array(observed),
        "historical_G_rows_independently_verified": len(row_hashes),
        "shared_GP_sha256": sha_array(pair),
        "shared_GP_rows_sha256": [sha_array(row) for row in pair],
        "observations_sha256": sha_array(np.vstack((observed, pair))),
        "main_node_count": len(panel["theta"]),
        "additional_node_count": len(panel["additional_diagnostics"]),
        "pair_counts": panel["near_far_counts"],
        "direction_stencils_verified": len(panel["direction_labels"]) * len(panel["steps"]),
        "source_ids_sha256": plan["foreground"]["source_ids_sha256"],
        "source_count": plan["foreground"]["source_ids_count"],
        "legacy_sampling": PAUSED,
        "held_out_physical_confirmation_opened": False,
        "historical_radius_128": history,
    }
    return cfg, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CFG)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--verify-local", action="store_true", help="Hash the three pinned local input data files")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg, checks = build()
    if args.freeze:
        write_new(args.protocol, cfg)
    else:
        require(read(args.protocol) == cfg, "Registered 06.2 protocol changed")
    checks["protocol_sha256"] = sha(args.protocol)
    if args.verify_local:
        for name, expected in cfg["pinned_local_sha256"].items():
            require(sha(name) == expected, f"Local physical file hash mismatch: {name}")
        checks["local_data_sha256_count"] = len(cfg["pinned_local_sha256"])
    if args.out:
        write_new(args.out, checks)
    else:
        print(json.dumps(checks, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
