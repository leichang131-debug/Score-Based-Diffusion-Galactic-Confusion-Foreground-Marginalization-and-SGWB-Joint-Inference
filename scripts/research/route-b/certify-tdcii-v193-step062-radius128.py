#!/usr/bin/env python3
"""Independently bound the effect of the registered radius-128 covariance mask."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular


PROTOCOL = Path("configs/research/route-b/v193-step062/protocol.json")
FREEZE = Path("results/research/route-b/v193-step062/input-freeze.json")
BOUND_IMPLEMENTATION = Path("scripts/research/route-b/verify-tdcii-v193-step0605-budget.py")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, values):
    path.write_text(json.dumps(values, allow_nan=False, indent=2) + "\n")


def load_inputs(protocol_path, freeze_path, bank_dir):
    cfg = read(protocol_path)
    freeze = read(freeze_path)
    bank_file = bank_dir / "covariance-bank.json"
    bank = read(bank_file)
    require(
        freeze["passed"] and digest(protocol_path) == bank["protocol_sha256"] == freeze["protocol_sha256"]
        and digest(freeze_path) == bank["input_freeze_sha256"]
        and bank["source_count"] == cfg["foreground"]["source_ids_count"]
        and bank["source_ids_sha256"] == cfg["foreground"]["source_ids_sha256"]
        and bank["matrix_dimension"] == cfg["layout"]["full_real_dimension"],
        "The physical bank is outside the frozen protocol.",
    )
    inputs = cfg["inputs"]
    with np.load(inputs["historical_g"]["archive"], allow_pickle=False) as historical:
        theta = historical["theta"]
        observations = historical["G_observations"]
    with np.load(inputs["disclosed_gp"]["archive"], allow_pickle=False) as disclosed:
        observations = np.vstack((observations, disclosed["new_gp_paired_observations"]))
    observation_digest = sha256(np.ascontiguousarray(observations, dtype="<f8")).hexdigest()
    require(
        np.array_equal(theta, cfg["panel"]["theta"]) and observations.shape == (66, bank["matrix_dimension"])
        and observation_digest == freeze["observations_sha256"],
        "The 64 historical G and two disclosed G/P observations differ from the freeze.",
    )
    nodes = np.vstack((theta, [row["theta"] for row in cfg["panel"]["additional_diagnostics"]]))
    require(len(nodes) == len(bank["nodes"]), "Incomplete parameter panel.")
    return cfg, bank_file, bank, nodes, observations


def selectors(cfg):
    first, last = cfg["layout"]["full_fft_bin_inclusive"]
    full = np.arange(first, last + 1)
    packed = np.arange(12 * len(full)).reshape(2, len(full), 6)
    for entry in (window for level in cfg["ladders"] for window in level["windows"]):
        bins = np.asarray(entry["fft_bins"])
        indices = packed[:, bins - first, :].ravel()
        labels = np.repeat(np.tile(bins, 2), 6)
        omitted = np.abs(np.subtract.outer(labels, labels)) > 128
        yield entry["id"], bins, indices, omitted


def whitened_residual(covariance, observations, omitted):
    """Factor the mask independently of the banded candidate, in packed order."""
    scale = np.sqrt(np.diag(covariance))
    require(np.isfinite(scale).all() and np.all(scale > 0), "Invalid covariance variances.")
    residual = np.array(covariance, dtype=np.float64, order="F")
    residual /= scale[:, None]
    residual /= scale[None, :]
    masked = np.array(residual, order="F")
    masked[omitted] = 0.0
    residual[~omitted] = 0.0
    factor = cholesky(masked, lower=True, overwrite_a=True, check_finite=False)
    coordinates = solve_triangular(factor, observations.T / scale[:, None], lower=True, check_finite=False)
    q = np.sum(coordinates * coordinates, axis=0)
    whitened_left = solve_triangular(factor, residual, lower=True, overwrite_b=True, check_finite=False)
    whitened = solve_triangular(factor, whitened_left.T, lower=True, check_finite=False).T
    require(np.isfinite(whitened).all() and np.isfinite(q).all(), "Nonfinite whitened covariance residual.")
    eta = float(np.linalg.norm(whitened.ravel(order="K")))
    symmetric_difference = float(np.linalg.norm((whitened - whitened.T).ravel(order="K")))
    factor_apply = factor @ coordinates
    coordinate_residual = float(np.linalg.norm(factor_apply - observations.T / scale[:, None])
                                / np.linalg.norm(observations.T / scale[:, None]))
    return eta, q, {
        "eta_frobenius_float64": eta,
        "whitened_residual_transpose_defect_frobenius_float64": symmetric_difference,
        "triangular_data_solve_relative_residual": coordinate_residual,
        "masked_equilibrated_cholesky_min_diagonal": float(np.min(np.diag(factor))),
    }


def budget_summary(budget, eta, q, dimension, panel):
    bound, valid = budget["structural_point_bound"](eta, q, dimension)
    pairs = np.asarray(panel["pairs"])
    near = np.asarray(panel["near"])
    steps = np.asarray(panel["steps"])
    close = np.asarray(panel["pair_is_near"])
    record = {"bounded_nodes": int(np.count_nonzero(valid)), "node_count": len(valid)}
    arrays = {"eta_frobenius": eta, "candidate_quad_independent": q, "point_structural_bound_nat": bound}
    if valid.all():
        pair = bound[pairs[:, 0]] + bound[pairs[:, 1]]
        score, curve = budget["propagated_endpoint_bound"](bound, near, steps)
        record.update(
            largest_endpoint_bound_nat=float(bound.max()),
            pair_bounds=budget["measure_pairs"](pair, close),
            score_bound_max_nat_per_u=float(score.max()),
            unscaled_curvature_bound_max_nat_per_u2=float(curve.max()),
        )
        arrays.update(pair_structural_bound_nat=pair, score_structural_bound=score, curvature_structural_bound=curve)
    return record, arrays


def run(protocol_path, freeze_path, bank_dir, output):
    begin = perf_counter()
    cfg, bank_file, bank, theta, observations = load_inputs(protocol_path, freeze_path, bank_dir)
    registered = list(selectors(cfg))
    active = [entry for entry in registered if entry[3].any()]
    identity = [entry for entry in registered if not entry[3].any()]
    require({entry[0] for entry in active} == {"five-scattered", "f395-0"} and len(identity) == 12,
            "The selected FFT bin IDs do not match the frozen radius-mask ladder.")
    output.mkdir(parents=True, exist_ok=False)
    observations_by_window = {name: observations[:, idx] for name, _, idx, _ in active}
    eta = {name: [] for name, _, _, _ in active}
    quad = {name: [] for name in eta}
    rows = []
    for index, node in enumerate(bank["nodes"]):
        mark = perf_counter()
        path = bank_dir / node["file"]
        verified_sha = digest(path)
        require(node["index"] == index and node["theta"] == theta[index].tolist() and verified_sha == node["sha256"],
                f"The physical bank covariance at node {index} has changed.")
        covariance = np.load(path, mmap_mode="r", allow_pickle=False)
        require(covariance.dtype == np.dtype("float64") and covariance.shape == (bank["matrix_dimension"],) * 2,
                f"Invalid covariance shape at node {index}.")
        details = {}
        for name, _, idx, omitted in active:
            selected = covariance if len(idx) == len(covariance) else covariance[np.ix_(idx, idx)]
            eta_value, q, detail = whitened_residual(selected, observations_by_window[name], omitted)
            eta[name].append(eta_value)
            quad[name].append(q)
            details[name] = detail
        rows.append({"index": index, "bank_filename": node["file"], "covariance_sha256_verified": verified_sha,
                     "windows": details, "wall_seconds": perf_counter() - mark})
        write(output / "radius128-structural-bound-progress.json", rows)
        print(f"{index + 1}/{len(theta)}  eta full {eta['f395-0'][-1]:.6g}  "
              f"eta scattered {eta['five-scattered'][-1]:.6g}  ({rows[-1]['wall_seconds']:.2f}s)", flush=True)

    budget = runpy.run_path(str(BOUND_IMPLEMENTATION))
    summaries = {}
    arrays = {"theta": theta}
    for name, bins, idx, omitted in active:
        record, entries = budget_summary(budget, np.asarray(eta[name]), np.asarray(quad[name]), len(idx), cfg["panel"])
        summaries[name] = dict(record, dimension=len(idx), fft_bins=bins.tolist(),
                               masked_scalar_entries=int(np.count_nonzero(omitted)),
                               eta_frobenius_float64_max=max(eta[name]))
        arrays.update({f"{name}__{key}": values for key, values in entries.items()})
    witness = output / "radius128-structural-bound.npz"
    np.savez_compressed(witness, **arrays)
    write(output / "radius128-structural-bound.json", {
        "protocol_sha256": digest(protocol_path),
        "input_freeze_sha256": digest(freeze_path),
        "covariance_bank_sha256": digest(bank_file),
        "bounds_0605_implementation_sha256": digest(BOUND_IMPLEMENTATION),
        "witness_sha256": digest(witness),
        "script_sha256": digest(Path(__file__)),
        "observation_count": len(observations),
        "observations_sha256": sha256(np.ascontiguousarray(observations, dtype="<f8")).hexdigest(),
        "mask": "zero both same-day and cross-day covariance entries only when absolute physical FFT-bin distance exceeds 128",
        "eta": "spectral norm of the candidate-whitened covariance residual is bounded by its Frobenius norm in exact arithmetic",
        "roundoff_scope": "Float64 estimates of the analytical upper bound, with no interval or directed rounding arithmetic. "
                          "For identity masks the structural error is exactly zero for every input covariance and observation.",
        "density_scope": "Point, pair and stencil envelopes report structural truncation only. Numerical solver and independent "
                         "reference errors are additive and are evaluated separately in the main receipt.",
        "gate_scope": "This structural envelope neither certifies the rejected radius-128 choice nor expands the registered "
                      "parameter domain. Full-band and five-scattered envelopes use 30 nodes and 66 observations, with the "
                      "frozen 325 pairs and directional grid drawn from the first 26 nodes.",
        "exact_mask_identity_windows": {name: {"fft_bins": bins.tolist(), "dimension": len(idx),
                                                 "eta_exact_arithmetic": 0.0}
                                        for name, bins, idx, _ in identity},
        "windows": summaries,
        "nodes": rows,
        "wall_seconds": perf_counter() - begin,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--freeze-receipt", type=Path, default=FREEZE)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.protocol, args.freeze_receipt, args.bank, args.out)


if __name__ == "__main__":
    main()
