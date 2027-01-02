#!/usr/bin/env python3
"""Build the two-day current-library reference, retaining the original XYZ2 chart."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import cholesky, lu_factor, lu_solve, solve_triangular
from scipy.linalg.blas import dtrsm

from tdcii_v193_step062_gaussian import DenseGaussian, balanced_covariance, native_algebra_probes
from tdcii_v193_step065a_block_factor_product import dot_enclosure, known_answer


SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
OLD = RESULTS / "v1961-d2-variance-pilot/c6-current"
PIN = "509dd44d7a3967cdddb674ac74d060a01dce4a749a8a7d93fdba455bec798883"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def atomic_write(path, record):
    data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == data, f"Changed immutable receipt: {path.name}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.pending")
    try:
        with tmp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def shifted_density(logdet, quadratic, dimension):
    return np.asarray([math.fsum((dimension // 3 * math.log(6.0),
                               -0.5 * dimension * math.log(2 * math.pi),
                               -0.5 * logdet, -0.5 * value)) for value in quadratic])


def triangular_parts(lower, scale, white):
    logdet = 2 * math.fsum(np.r_[np.log(lower.diagonal()), np.log(scale)])
    quad = [math.fsum(np.square(column)) for column in white.T]
    return shifted_density(logdet, quad, len(scale)), logdet, quad


def lu_parts(balanced, scaled_rhs, scale):
    factor, swaps = lu_factor(balanced, check_finite=False)
    diagonal = factor.diagonal()
    require(np.all(diagonal != 0) and (np.count_nonzero(swaps != np.arange(len(scale)))
            + np.count_nonzero(diagonal < 0)) % 2 == 0, "LU determinant is nonpositive")
    weighted_rhs = lu_solve((factor, swaps), scaled_rhs, check_finite=False)
    quadratic = [math.fsum(a * b) for a, b in zip(scaled_rhs.T, weighted_rhs.T, strict=True)]
    require(np.isfinite(quadratic).all() and min(quadratic) >= 0, "Invalid LU quadratic")
    logdet = math.fsum(np.r_[np.log(np.abs(diagonal)), 2 * np.log(scale)])
    return shifted_density(logdet, quadratic, len(scale)), logdet, quadratic, weighted_rhs, factor, swaps


def rms_columns(array):
    return np.linalg.norm(array, axis=0)


def evaluate(node, theta, rhs, context, oracle, cfg):
    """Build one source covariance and evaluate three separately factored densities."""
    t0 = perf_counter()
    prior_path = OLD / "raw" / f"node-{node:02}.json"
    prior = read(prior_path)
    require(prior["index"] == node and np.array_equal(theta, prior["theta"]), "Changed node coordinates")
    cov = context.physical.direct(theta)
    cov_hash = array_hash(cov)
    require(cov_hash == prior["artifact_sha256"]["covariance"], f"Original covariance changed at node {node}")
    t1 = perf_counter()
    balanced, scale = balanced_covariance(cov)
    scaled_rhs = rhs / scale[:, None]
    lower = cholesky(balanced, lower=True, check_finite=False)
    require(np.all(lower.diagonal() > 0), "Nonpositive Cholesky diagonal")
    z0 = solve_triangular(lower, scaled_rhs, lower=True, check_finite=False)
    z1 = dtrsm(1.0, lower, scaled_rhs, lower=1)
    require(array_hash(lower) == prior["artifact_sha256"]["native_lower"] and
            array_hash(z0) == prior["direct_cholesky"]["white_sha256"], "Changed original triangular chart")
    t2 = perf_counter()
    d0, logdet0, q0 = triangular_parts(lower, scale, z0)
    d1, logdet1, q1 = triangular_parts(lower, scale, z1)
    d2, logdet2, q2, lu_solution, lu_factors, lu_swaps = lu_parts(balanced, scaled_rhs, scale)
    model = context.physical.models
    ratio0 = np.array([oracle(theta, z0.T, net) for net in model])
    ratio1 = np.array([oracle(theta, z1.T, net) for net in model])
    original_ratio = context.module.head(model, theta, z0.T)
    alternate_ratio = context.module.head(model, theta, z1.T)
    t3 = perf_counter()
    native = DenseGaussian(lower, scale)
    grid = np.arange(1, len(scale) + 1, dtype=np.float64)
    probes = np.concatenate((np.sin(grid[:, None] / [1, 3, 7, 11]),
                             np.cos(grid[:, None] / [3, 5, 7, 11])), axis=1) / np.sqrt(len(scale))
    checks = native_algebra_probes(native, cov, probes)
    raw = cov / scale[:, None] / scale[None, :]
    probe_rhs = lower @ probes
    probe_solution = lu_solve((lu_factors, lu_swaps), probe_rhs, check_finite=False)
    right = np.column_stack((lu_solution, probe_solution))
    full_rhs = np.column_stack((scaled_rhs, probe_rhs))
    full_white = np.column_stack((z0, probes))
    action_high, action_low, action_radius = dot_enclosure(raw.T, right)
    # Cancel the RHS before reintroducing the lower component of the product.
    compensated_residual = (action_high - full_rhs) + action_low
    check_residual = lambda residual: rms_columns(dtrsm(1.0, lower, residual, lower=1)) / rms_columns(full_white)
    lu_direct_relative = check_residual(raw @ right - full_rhs)
    lu_compensated_relative = check_residual(compensated_residual)
    white_relative = rms_columns(z1 - z0) / rms_columns(z0)
    projection_abs = np.array([np.max(np.abs(net["axis"] @ z1 - net["axis"] @ z0), axis=(0, 1))
                               for net in model])
    metrics = {
        "white_relative": float(white_relative.max()),
        "projection_abs": float(projection_abs.max()),
        "algebra_relative": max(*checks.values(), float(lu_direct_relative.max()),
                                float(lu_compensated_relative.max())),
        "formula_ratio_abs": float(max(np.abs(ratio0 - original_ratio).max(),
                                       np.abs(ratio1 - alternate_ratio).max())),
        "dual_density_abs": float(max(np.abs(d0 - d1).max(), np.abs(d0 - d2).max(),
                                      np.abs((d0 + ratio0) - (d1 + ratio1)).max(),
                                      np.abs((d0 + ratio0) - (d2 + ratio1)).max())),
        "candidate_density_abs": float(max(np.abs(d0 - prior["candidate"]["D"]).max(),
                                           np.abs((d0 + ratio0) - prior["candidate"]["B"]).max())),
        "zero_correction_abs": float(np.abs((d0 + np.zeros_like(d0)) - d0).max()),
    }
    require(all(np.isfinite(value) for value in metrics.values()), "Nonfinite node scope")
    limits = cfg["limits"]
    passed = all(metrics[key] <= limits[name] for key, name in (
        ("white_relative", "per_rhs_white_relative"), ("projection_abs", "projection_absolute"),
        ("algebra_relative", "original_algebra_relative"), ("formula_ratio_abs", "logratio_absolute_nat"),
        ("dual_density_abs", "density_absolute_nat"), ("candidate_density_abs", "density_absolute_nat"),
        ("zero_correction_abs", "zero_correction_absolute_nat_max")))
    return dict(
        index=node, theta=theta.tolist(), archived_node_sha256=sha(prior_path),
        covariance_sha256=cov_hash, lower_sha256=array_hash(lower),
        lower_white_sha256=array_hash(z0), alternate_white_sha256=array_hash(z1),
        gaussian=[d.tolist() for d in (d0, d1, d2)],
        quad=[list(q) for q in (q0, q1, q2)], logdet=[logdet0, logdet1, logdet2],
        ratio=[ratio0.tolist(), ratio1.tolist()], algebra=checks,
        lu_original_action_relative=lu_direct_relative.tolist(),
        lu_compensated_action_relative=lu_compensated_relative.tolist(),
        compensated_action_radius_max=float(action_radius.max()),
        white_relative=white_relative.tolist(), projection_abs=projection_abs.tolist(),
        metrics=metrics, passed=passed,
        elapsed_s=dict(assembly=t1-t0, triangular=t2-t1, densities=t3-t2, algebra=perf_counter()-t3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "bank", "preflight", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--nodes", nargs="+", type=int, required=True)
    args = parser.parse_args()
    require(sha(args.protocol) == PIN, "Protocol was not frozen")
    cfg = read(args.protocol)
    require(all(os.getenv(key) == value for key, value in cfg["environment"].items()), "Thread setting changed")
    require(all(sha(Path(path)) == value for path, value in cfg["pinned_inputs_sha256"].items()), "Input changed")
    for name in ("verification.json", "contrasts.npz"):
        require(sha(args.preflight / name) == cfg["pinned_inputs_sha256"][str(OLD / name)],
                "Prior scope independent replay changed")
    require(read(args.preflight / "verification.json")["current_bank_pass"], "Prior candidate is not eligible")
    previous = runpy.run_path(str(SCRIPTS / "run-tdcii-v196-c6-1-exact-cache.py"))
    context = previous["Context"](previous["PARENT"], args.bank)
    require(context.binding["bank"] == cfg["pinned_bank_inputs_sha256"], "Source library differs")
    oracle = previous["REFERENCE"]["ratio_oracle"]
    history = read(CONFIG / "v193-step062/protocol.json")["inputs"]["historical_g"]
    g = context.module.field(context.module.checked(Path(history["archive"]), history["sha256"]), history["key"])
    rhs = np.concatenate((g, context.physical.y), axis=0).T
    prior_context = read(OLD / "raw/context.json")
    require(rhs.shape == (4740, 66) and np.isfinite(rhs).all() and context.binding == prior_context["context"],
            "Observation or reproducibility context differs")
    with np.load(RESULTS / "v193-step062/solver-witness.npz", allow_pickle=False) as witness:
        points = witness["theta"]
    require(len(set(args.nodes)) == len(args.nodes) and set(args.nodes) <= set(cfg["node_order"]),
            "Duplicate or unknown nodes")
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = dict(protocol_sha256=PIN, runner_sha256=sha(Path(__file__)),
                   eligible_preflight_sha256=sha(args.preflight / "verification.json"),
                   bank=context.binding["bank"], rhs_sha256=prior_context["rhs_sha256"],
                   rhs_payload_sha256=array_hash(rhs), backend=context.binding["backend"],
                   compensated_product_known_answer=known_answer(),
                   machine=platform.machine(), scipy=scipy.__version__, sealed=cfg["sealed"])
    atomic_write(args.out / "context.json", receipt)
    context_sha = sha(args.out / "context.json")
    if any(node not in (19, 25) for node in args.nodes):
        for node in (19, 25):
            gate = read(args.out / f"node-{node:02}.json")
            require(gate["passed"] and gate["context_sha256"] == context_sha,
                    f"Pressure preflight not passed at node {node}")
    for node in args.nodes:
        target = args.out / f"node-{node:02}.json"
        require(not target.exists(), f"Node {node} already has an immutable receipt")
        result = evaluate(node, points[node], rhs, context, oracle, cfg)
        atomic_write(target, dict(result, context_sha256=context_sha))
        print(f"C6 current reference {node:02}: {'PASS' if result['passed'] else 'FAIL'} "
              f"({sum(result['elapsed_s'].values()):.2f} s)", flush=True)
        require(result["passed"], f"Current reference node {node} exceeded an original gate")


if __name__ == "__main__":
    main()
