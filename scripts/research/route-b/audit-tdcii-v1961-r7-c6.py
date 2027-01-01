#!/usr/bin/env python3
"""Rehash the C6.2a historical witnesses and test the normalized open-node atlas."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_solve, cholesky, lu_factor, lu_solve, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes, rhs_array

ROOT = Path("results/research/route-b")
PREVIOUS = ROOT / "v1961-first-parallel/cache"
WITNESS = ROOT / "v193-step062/solver-witness.npz"
MODEL_HELPERS = Path("docs/research-plan/route-ab/v1.9.5-audit/benchmark.py")
PIN = "9685f6a3d711034ec3a62e98e909d9ed46178a7f3d96f5ca6014b621e1d07b52"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_digest(path, sha256):
    require(digest(path) == sha256, f"Changed frozen input {path.name}")


def max_abs(array):
    return float(np.abs(array).max())


def relative_columns(value, expected):
    return np.linalg.norm(value - expected, axis=0) / np.maximum(
        np.linalg.norm(expected, axis=0), np.finfo(float).tiny
    )


def lower_solve(factor, value):
    return solve_triangular(factor, value, lower=True, check_finite=False)


class AnchorChart:
    """Fixed P with determinant retained and anchor residual covariance S0 measured."""

    def __init__(self, factor, covariance, rhs, xyz_log_jacobian=0.0):
        self.anchor = factor
        self.covariance = covariance
        self.z = factor.whiten(rhs_array(rhs, len(covariance)))
        self.s0 = self.congruence(covariance)
        self.r0 = cholesky(self.s0, lower=True, check_finite=True)
        self.y0 = lower_solve(self.r0, self.z)
        self.xyz_log_jacobian = xyz_log_jacobian
        self.anchor_logdet = factor.logdet + 2 * math.fsum(np.log(np.diag(self.r0)))
        self.absolute = self.xyz_log_jacobian - 0.5 * (
            len(covariance) * math.log(2 * math.pi)
            + self.anchor_logdet + np.square(self.y0).sum(axis=0)
        )

    def congruence(self, covariance):
        scale = self.anchor.scale
        normalized = covariance / scale[:, None] / scale[None, :]
        # Roundoff symmetry convention matches the direct balanced problem.
        half = lower_solve(self.anchor.lower, normalized)
        full = lower_solve(self.anchor.lower, half.T)
        return 0.5 * (full + full.T)

    def shift(self, covariance, *, independent_lu=True):
        delta = self.congruence(covariance - self.covariance)
        check = lower_solve(self.r0, delta)
        change = lower_solve(self.r0, check.T)
        change = 0.5 * (change + change.T)
        identity_plus = change.copy()
        identity_plus.flat[::len(change) + 1] += 1.0
        root = cholesky(identity_plus, lower=True, check_finite=True)
        movement = change @ self.y0
        delta_chol = -math.fsum(np.log(np.diag(root))) + 0.5 * np.sum(
            movement * cho_solve((root, True), self.y0, check_finite=False), axis=0
        )
        delta_lu = None
        if independent_lu:
            # Factor S0 and S0+Delta directly in the original anchor chart.
            # The LU path does not use the Cholesky correction R0.
            s0 = self.s0
            u0, piv0 = lu_factor(s0, check_finite=False)
            u1, piv1 = lu_factor(s0 + delta, check_finite=False)
            positions = np.arange(len(s0))
            for matrix, piv in ((u0, piv0), (u1, piv1)):
                negative_pivots = np.count_nonzero(np.diag(matrix) < 0)
                swaps = np.count_nonzero(piv != positions)
                require((negative_pivots + swaps) % 2 == 0, "Nonpositive LU determinant")
            diagonal_logs = np.log(np.abs(np.diag(u1))) - np.log(np.abs(np.diag(u0)))
            first = lu_solve((u0, piv0), self.z, check_finite=False)
            second = lu_solve((u1, piv1), self.z, check_finite=False)
            delta_lu = -0.5 * math.fsum(diagonal_logs) + 0.5 * np.sum(
                (delta @ first) * second, axis=0
            )
        # Whiten relative to the target, preserving positive triangular chart.
        white = lower_solve(root, self.y0)
        composition = self.anchor.lower @ self.r0 @ root
        return {
            "delta_cholesky": delta_chol,
            "delta_lu": delta_lu,
            "white": white,
            "factor": DenseGaussian(composition, self.anchor.scale),
        }


def direct_oracle(cov, rhs):
    """Independent direct target evaluation in the fixture's original chart."""
    precision_rhs = np.linalg.solve(cov, rhs)
    sign, logdet = np.linalg.slogdet(cov)
    require(sign > 0, "Expected a positive covariance determinant")
    return -0.5 * (len(cov) * math.log(2 * math.pi) + logdet +
                  np.sum(rhs * precision_rhs, axis=0))


def controls(spec):
    results = {}
    x = np.array([[0.0, 0.25, 2.0, -3.125]])
    first = np.array([[1.7]])
    second = np.array([[0.8]])
    anchor = AnchorChart(DenseGaussian(np.array([[0.5]]), np.ones(1)), first, x)
    moved = anchor.shift(second)
    results["one_dimensional_S0"] = float(anchor.s0.item())
    results["one_dimensional_cholesky_nat"] = max_abs(
        anchor.absolute + moved["delta_cholesky"] - direct_oracle(second, x)
    )
    results["one_dimensional_lu_nat"] = max_abs(
        anchor.absolute + moved["delta_lu"] - direct_oracle(second, x)
    )
    rng = np.random.default_rng(7706027)
    m = rng.normal(size=(5, 5))
    first = m @ m.T + np.diag(np.arange(1, 6))
    second = first + 0.15 * np.add.outer(np.arange(5.0), np.arange(5.0))
    arbitrary_lower = np.tril(rng.normal(size=(5, 5)), k=-1) + np.diag(
        np.array([1.5, 2.0, 1.1, 1.2, 3.0])
    )
    x = rng.normal(size=(5, 11))
    anchor = AnchorChart(DenseGaussian(arbitrary_lower, np.ones(5)), first, x)
    moved = anchor.shift(second)
    results["five_dimensional_cholesky_nat"] = max_abs(
        anchor.absolute + moved["delta_cholesky"] - direct_oracle(second, x)
    )
    results["five_dimensional_lu_nat"] = max_abs(
        anchor.absolute + moved["delta_lu"] - direct_oracle(second, x)
    )
    results["five_dimensional_doubled_evidence_white"] = max_abs(
        moved["white"] - DenseGaussian.factor(second).whiten(x)
    )
    results["zero_shift_nat"] = max_abs(anchor.shift(first)["delta_cholesky"])
    for key, value in results.items():
        if key != "one_dimensional_S0":
            require(value <= spec["control_tolerance"], key)

    # Integrate against an independent fixing of the proposal's absolute measure.
    first = np.array([[1.4, .14, -.11], [.14, 1.22, .08], [-.11, .08, 1.3]])
    second = np.array([[1.2, .18, -.15], [.18, .95, .03], [-.15, .03, 1.05]])
    proposal = np.array([[1.5, .05, 0.0], [.05, 1.3, .02], [0.0, .02, 1.4]])
    nodes, weights = hermgauss(36)
    points = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1)
    gh_weight = np.prod(
        np.stack(np.meshgrid(weights, weights, weights, indexing="ij")).reshape(3, -1),
        axis=0,
    ) / math.pi**1.5
    x = math.sqrt(2.0) * cholesky(proposal, lower=True) @ points
    partial = np.array([[.8, 0, 0], [.2, 1.15, 0], [.07, .11, .94]])
    xyz = math.log(6.0)
    anchor = AnchorChart(DenseGaussian(partial, np.ones(3)), first, x, xyz)
    moved = anchor.shift(second)
    log_proposal = direct_oracle(proposal, x) + xyz
    white = moved["white"].T
    model = GroupedNormalization(
        np.array([[[1.0, 0, 0]], [[0.36, 0.48, 0.8]]]),
        np.array([[.34], [.42]]),
        np.array([.45, .55]),
        .5,
    )
    correction = model.evaluate(white).log_ratio
    log_target = anchor.absolute + moved["delta_cholesky"]
    for key, logpdf in (("gaussian", log_target), ("grouped", log_target + correction)):
        integral = float(gh_weight @ np.exp(logpdf - log_proposal))
        require(abs(integral - 1) <= spec["numerical_integral_tolerance"],
                f"Known-answer integral {key}")
        results[f"{key}_xyz_integral"] = integral
    return results


def historical_identity(work, spec):
    original = {
        "lc54": dict(enumerate(read(ROOT / "p66-tdcii-lc54/physical.json")["dense_sha256"])),
        "v062": {row["index"]: row["sha256"] for row in read(
            ROOT / "v193-step062/covariance-bank.json")["nodes"]},
    }
    previous = read(PREVIOUS / "history-identity.json")["nodes"]
    archive = read(PREVIOUS / "decision.json")["history"]
    rows = []
    for family in spec["families"]:
        for node in spec["ids"]:
            path = work / f"{family}-{node:02}.npy"
            registered = original[family][node]
            reported = previous[family][str(node)]
            require(registered == reported["expected"], "Original hash ledger disagreement")
            recovered = path.is_file()
            actual = digest(path) if recovered else None
            if recovered:
                require(actual == reported["actual"], "Reconstruction bytes changed")
            rows.append({
                "family": family, "node": node,
                "original_manifest_sha256": registered,
                "prior_reconstruction_rehashed": recovered,
                "reconstruction_sha256": actual,
                "matches_original": recovered and actual == registered,
            })
    return {
        "rows": rows,
        "reconstructed_matrices_rehashed": sum(row["prior_reconstruction_rehashed"] for row in rows),
        "original_hash_matches": sum(row["matches_original"] for row in rows),
        "historical_gate": False,
        "historical_templates": archive["stencils"],
        "prior_historical_excess_count": archive["number_over_limit"],
        "prior_historical_max": archive["max_original_history_budget"],
        "scope": "Only archived expected hashes and six locally preserved reconstruction files. "
                 "A historical original would require a separate hash match."
    }


def curvature(stencils, limit):
    prior = read(PREVIOUS / "decision.json")["history"]
    with np.load(WITNESS, allow_pickle=False) as npz:
        ref = npz["f395-0__dense__relative_cholesky"]
        lu = npz["f395-0__dense__relative_lu"]
        near = npz["near"]
        steps = npz["steps"]
    with np.load(ROOT / "p66-tdcii-lc54/curvature.npz", allow_pickle=False) as npz:
        old = npz["full_stable_reference"]
    left, middle, right = (stencils[k] for k in ("left", "middle", "right"))
    h = Fraction(stencils["h"])
    require(near[stencils["direction_index"], 2].tolist() == [left, right]
            and middle == 0 and steps[2] == stencils["h"], "Changed curvature template")
    vals = {}
    for kind in ("delta_cholesky", "delta_lu"):
        new = stencils[kind]
        # All original Gs. Preserve exact signed differences of stored binary64.
        rows = []
        for col in range(64):
            def curve(panel):
                return (Fraction(float(panel[left][col])) +
                        Fraction(float(panel[right][col])) -
                        2 * Fraction(float(panel[middle][col]))) / h**2
            baseline = curve(ref)
            denom = max(1, abs(baseline))
            legacy = abs(curve(old) - baseline) / denom
            dual = abs(curve(lu) - baseline) / denom
            across = abs(curve(new) - baseline) / denom
            budget = legacy + dual + across
            rows.append(dict(
                column=col, value=float(curve(new)), old_reference=float(legacy),
                cross_bank=float(across), reference_lu=float(dual),
                total=float(budget), within_original_numerical_limit=budget <= Fraction(str(limit)),
            ))
        vals[kind] = {"columns": rows, "max": max(row["total"] for row in rows),
                      "exceeds": sum(not row["within_original_numerical_limit"] for row in rows)}
    vals.update({"original_curvature_limit": limit, "original_historical_templates": prior["stencils"],
                 "original_historical_max": prior["max_original_history_budget"],
                 "historical_identity_gate": False})
    return vals


def open_panel(work, engineering, limits):
    nodes = engineering["nodes"]
    anchors = engineering["anchors"]
    for node in nodes:
        rec = read(PREVIOUS / f"input-{node:02}.json")
        for filename, sha256 in rec["artifacts"].items():
            check_digest(work / filename, sha256)
    check_digest(work / "rhs.npy", read(PREVIOUS / "source.json")["rhs"])
    rhs = np.load(work / "rhs.npy", allow_pickle=False)
    require(rhs.shape == (engineering["dimension"], engineering["observations"]),
            "Changed open observation panel")
    with np.load(WITNESS, allow_pickle=False) as bank:
        theta = bank["theta"]
    archive = [json.loads(line) for line in
               (ROOT / "v196-first-parallel/cache/raw/nodes.jsonl").read_text().splitlines()]
    models_module = runpy.run_path(str(MODEL_HELPERS))
    models = models_module["load_models"]()
    head = models_module["head"]
    xyz = len(rhs) // 3 * math.log(6.0)
    direct = {}
    for node in nodes:
        path = work / f"cov-{node:02}.npy"
        cov = np.load(path, mmap_mode="r", allow_pickle=False)
        base = DenseGaussian.factor(cov)
        d0 = base.logpdf(rhs, raw_xyz_measure=True)
        ref = archive[node]["reference"]
        white = base.whiten(rhs)
        # Archive fingerprint binds ordered unrounded FP64 observations in native white.
        raw_sha = __import__("hashlib").sha256(
            np.ascontiguousarray(white).view(np.uint8)
        ).hexdigest()
        require(raw_sha == ref["white_sha256"], f"Changed native white at node {node}")
        b0 = head(models, theta[node], white.T)
        require(max_abs(d0 - np.array(ref["D"])) <= limits["density_absolute_nat"]
                and max_abs(b0 - np.array(ref["rho"])) <= limits["logratio_absolute_nat"],
                "Independent native recomputation disagrees with archived target")
        direct[node] = {"white": white, "D": d0, "rho": b0}
    now = perf_counter()
    traces, rows = {}, []
    probe_grid = np.arange(1, len(rhs)+1, dtype=float)
    probes = np.cos(probe_grid[:, None] / np.array([3., 5., 7., 11.])) / math.sqrt(len(rhs))
    for a in anchors:
        cov0 = np.load(work / f"cov-{a:02}.npy", mmap_mode="r", allow_pickle=False)
        low = np.load(work / f"original-{a:02}.npy", allow_pickle=False)
        high = np.load(work / f"refined-{a:02}.npy", allow_pickle=False)
        factor = DenseGaussian(low + engineering["damping_fraction"] * (high - low),
                               np.sqrt(cov0.diagonal()))
        chart = AnchorChart(factor, cov0, rhs, xyz)
        s0_identity = chart.s0 - np.eye(len(rhs))
        require(max_abs(chart.absolute - direct[a]["D"]) <= limits["density_absolute_nat"],
                "Absolute anchor failed native normalized D")
        for node in nodes:
            t = perf_counter()
            cov = np.load(work / f"cov-{node:02}.npy", mmap_mode="r", allow_pickle=False)
            moved = chart.shift(cov)
            d = chart.absolute + moved["delta_cholesky"]
            ld = chart.absolute + moved["delta_lu"]
            rho = head(models, theta[node], moved["white"].T)
            ref = direct[node]
            project = max(max_abs(m["axis"] @ (moved["white"] - ref["white"])) for m in models)
            b = d + rho
            b0 = ref["D"] + ref["rho"]
            delta_b = moved["delta_cholesky"] + (rho - direct[a]["rho"])
            delta_b_lu = moved["delta_lu"] + (rho - direct[a]["rho"])
            chol_lu_d = max_abs(moved["delta_cholesky"] - moved["delta_lu"])
            chol_lu_b = np.abs(delta_b - delta_b_lu).max(axis=1).tolist()
            traces[a, node] = np.vstack((moved["delta_cholesky"], delta_b))
            if a == 0:
                traces["stencil", node] = {
                    method: moved[method].tolist() for method in ("delta_cholesky", "delta_lu")
                }
            white = float(relative_columns(moved["white"], ref["white"]).max())
            algebra = native_algebra_probes(moved["factor"], cov, probes)
            rows.append(dict(
                anchor=a, node=node, column_count=len(rhs.T),
                S0_max_identity_error=max_abs(s0_identity),
                S0_spectral_identity_error_upper=float(np.max(abs(s0_identity).sum(axis=1))),
                anchor_direct_abs_nat=max_abs(chart.absolute - direct[a]["D"]),
                D_direct_abs_nat=max_abs(d - ref["D"]),
                D_LU_direct_abs_nat=max_abs(ld - ref["D"]),
                B_direct_abs_nat=np.abs(b - b0).max(axis=1).tolist(),
                D_chol_LU_nat=chol_lu_d, B_chol_LU_nat=chol_lu_b,
                B_ratio_abs_nat=np.abs(rho - ref["rho"]).max(axis=1).tolist(),
                max_projection_abs=project, maximum_white_relative=white, algebra=algebra,
                zero_relative_nat=max_abs(moved["delta_cholesky"]) if a == node else None,
                wall_seconds=perf_counter()-t,
            ))
            print(f"anchor {a:02} node {node:02} | ΔD/LU {chol_lu_d:.3g} | "
                  f"white {white:.3g} | native {max(algebra.values()):.3g}", flush=True)
        del chart, factor, s0_identity
    closure = dict(reversal_nat=0.0, triangle_nat=0.0, anchor_placement_nat=0.0)
    for a in anchors:
        for b in anchors:
            closure["reversal_nat"] = max(
                closure["reversal_nat"], max_abs(traces[a, b] + traces[b, a])
            )
            for node in nodes:
                net = traces[a, b] + traces[b, node] - traces[a, node]
                key = "triangle_nat" if node in anchors else "anchor_placement_nat"
                closure[key] = max(closure[key], max_abs(net))
    groups = dict(
        density_absolute=all(max(r["D_direct_abs_nat"], r["D_LU_direct_abs_nat"],
                                 *r["B_direct_abs_nat"]) <= limits["density_absolute_nat"] for r in rows),
        original_algebra=all(max(r["algebra"].values()) <= limits["original_algebra_relative"] for r in rows),
        white=all(r["maximum_white_relative"] <= limits["per_rhs_white_relative"] for r in rows),
        projected=all(r["max_projection_abs"] <= limits["projection_absolute"] for r in rows),
        ratio=all(max(r["B_ratio_abs_nat"]) <= limits["logratio_absolute_nat"] for r in rows),
        dual_reference=all(max(r["D_chol_LU_nat"], *r["B_chol_LU_nat"]) <= limits["dual_reference_nat"]
                           for r in rows),
        zero_difference=all(r["zero_relative_nat"] == 0.0 for r in rows if r["anchor"] == r["node"]),
        shift_closed=max(closure.values()) <= limits["dual_reference_nat"],
    )
    history = read(PREVIOUS / "decision.json")["history"]
    left, middle, right = history["nodes"]
    template = dict(left=left, middle=middle, right=right, h=history["h"],
                    direction_index=history["direction"])
    stencils = {**template, **{
        method: {n: traces["stencil", n][method] for n in nodes} for method in ("delta_cholesky", "delta_lu")
    }}
    return dict(
        nodes=nodes, anchors=anchors, observation_columns=66, absolute_density_measure="original XYZ",
        head_seeds=engineering["head_seeds"], rows=rows, scope="Open engineering subset",
        checks=groups, panel_subset_passes=all(groups.values()), closure=closure,
        direct_wall_seconds=perf_counter()-now,
        curvature=curvature(stencils, limits["curvature"]),
    )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "parent", "work", "out"):
        arg.add_argument(f"--{name}", type=Path, required=True)
    args = arg.parse_args()
    check_digest(args.protocol, PIN)
    policy = read(args.protocol)
    check_digest(args.parent, policy["parent_protocol_sha256"])
    for path, sha256 in policy["governing_protocols"].items():
        check_digest(Path(path), sha256)
    start = perf_counter()
    history = historical_identity(args.work, policy["historical"])
    check = controls(policy["engineering"])
    panel = open_panel(args.work, policy["engineering"], policy["original_thresholds"])
    with args.out.open("x") as stream:
        json.dump({
            "protocol_sha256": PIN, "parent_protocol_sha256": policy["parent_protocol_sha256"],
            "implementation_sha256": digest(Path(__file__)),
            "history_identity": history, "known_answer_controls": check,
            "open_engineering_panel": panel, "formal_c6_2a_issued": False,
            "history_waived": False, "original_full_panel_run": False,
            "held": read(args.parent)["restrictions"], "wall_seconds": perf_counter() - start,
        }, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
