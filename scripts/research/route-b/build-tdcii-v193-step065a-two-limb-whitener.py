#!/usr/bin/env python3
"""Build and certify a shared two-limb triangular whitening action for all coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/repaired-whitening.json")
REPAIR = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-refined-cholesky.py"))
DIRECTION_RUNNER = Path(__file__).with_name("replay-tdcii-v193-step065a-repaired-whitening.py")
FLAGS = {
    "original_sha256_gate_passed": False, "formal_52_started": False, "new_observation_draws": 0,
    "held_out_physical_confirmation_opened": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}
up, outward, frob, require, digest, read, write = (REPAIR[k] for k in (
    "up", "upper", "frob", "require", "digest", "read", "write"))
CORE = REPAIR["CORE"]
two_sum = CORE["two_sum"]


def left_defect(bh, bl, fh, fl):
    """Enclose (bh+bl)(fh+fl)-I using the same exact-leading split as the factor proof."""
    hi, lo, radius = REPAIR["dot_enclosure"](np.ascontiguousarray(bh.T), fh)
    diagonal = np.diag_indices(len(fh))
    hi[diagonal], err = two_sum(hi[diagonal], -1.)
    radius[diagonal] = outward(radius[diagonal] + np.abs(err), 8)
    for b, f in ((bh, fl), (bl, fh), (bl, fl)):
        h = CORE["matmul"](b, f)
        r = outward(CORE["gamma"](2*len(f) + 5) * CORE["abs_product"](b, f)
                    + 32*len(f)*CORE["TINY"], 10)
        hi, lo, radius = CORE["represented_sum"](hi, lo, radius, h)
        radius = up(radius + r)
    val, tail = two_sum(hi, lo)
    rad = outward(radius + np.abs(tail) + 16*CORE["TINY"], 10)
    bound = float(frob(outward(np.abs(val) + rad, 10)))
    require(np.isfinite(bound), "Nonfinite compensated inverse defect")
    return val, rad, bound


def refine(anchor, fh, fl):
    """Apply a signed compensated residual correction in the full triangular chart."""
    h = np.asarray(anchor)
    l = np.zeros_like(h)
    iterations = []
    for _ in range(2):
        val, rad, norm = left_defect(h, l, fh, fl)
        iterations.append({"left_defect_frobenius_upper": norm,
                           "enclosure_radius_frobenius_upper": float(frob(rad))})
        require(0 <= norm < 1, "Triangular preconditioner is not contractive")
        correction = -CORE["matmul"](val, h)
        h, e = two_sum(h, correction)
        h, l = two_sum(h, l + e)
    val, rad, norm = left_defect(h, l, fh, fl)
    require(0 <= norm < 1 and np.array_equal(h, np.tril(h)) and np.array_equal(l, np.tril(l))
            and np.all(h.diagonal() > np.abs(l.diagonal())), "Repaired inverse is uncertified")
    return h, l, {
        "iterations": iterations, "left_defect_frobenius_upper": norm,
        "left_defect_midpoint_frobenius_upper": float(frob(val)),
        "left_defect_enclosure_frobenius_upper": float(frob(rad)),
    }


def known_answer():
    import mpmath as mp
    from scipy.linalg import solve_triangular

    cases = []
    for diag in (1., 4e-6, 3e-8):
        factor = np.array([[1., 0., 0.], [.37, diag, 0.], [-.12, .25, 1.3]])
        low = np.tril(np.array([[8., 0., 0.], [-1., 2., 0.], [3., 4., -5.]]))*1e-19
        anchor = solve_triangular(factor, np.eye(len(factor)), lower=True)
        h, l, report = refine(anchor, factor, low)
        with mp.workdps(100):
            f = mp.matrix(factor.tolist()) + mp.matrix(low.tolist())
            represented = mp.matrix(h.tolist()) + mp.matrix(l.tolist())
            defect = represented*f-mp.eye(len(factor))
            actual = mp.sqrt(sum(x*x for x in defect))
            require(actual <= report["left_defect_frobenius_upper"]
                    and report["left_defect_frobenius_upper"] <
                    report["iterations"][0]["left_defect_frobenius_upper"],
                    "Independent multiprecision inverse closure failed")
        cases.append({"diagonal": diag, "digits": 100, "certified": True, "comparison": report})
    return {"passed": True, "cases": cases}


def registration(args):
    plan = read(PLAN)
    require(all(plan[k] == v for k, v in FLAGS.items())
            and plan["thresholds"]["whitening_relative"] == 2e-11
            and plan["thresholds"]["total_relative"] == 1e-10,
            "Protected controls or numerical budget changed")
    priority = read(args.priority_gate)
    require(priority["schema"] == "tdcii-v193-step065a-repaired-whitening-receipt-v1"
            and priority["mode"] == "priority"
            and (priority["center"], priority["bank"]) == ("a-012", "A")
            and priority["protocol_sha256"] == digest(PLAN)
            and priority["priority_passed"] is True
            and all(priority[k] == v for k, v in FLAGS.items()), "Priority gate is not qualified")
    chart_path = args.chart / "chart.json"
    factor_path = args.factor / "receipt.json"
    chart, factor = read(chart_path), read(factor_path)
    require(factor["chart_receipt_sha256"] == digest(chart_path)
            and (factor["center"], factor["bank"]) == (chart["center"], chart["bank"])
            and chart["center"] in plan["controls"]["centers"] and chart["bank"] in plan["controls"]["banks"]
            and factor["dimension"] == plan["dimension"], "Ineligible factor or coordinate chart")
    require(not args.out.exists() or args.mode == "run", "Do not overwrite frozen inverse artifacts")
    return {"schema": "tdcii-v193-step065a-shared-two-limb-whitener-freeze-v1",
            "center": chart["center"], "bank": chart["bank"], "target": args.target,
            "protocol_sha256": digest(PLAN), "chart_sha256": digest(chart_path),
            "factor_sha256": digest(factor_path), "priority_sha256": digest(args.priority_gate),
            "implementation_sha256": digest(Path(__file__)),
            "arithmetic_kernel_sha256": digest(SCRIPTS / "verify-tdcii-v193-step065a-refined-cholesky.py"),
            "inputs": {"inverse": factor["original_inverse_outputs"]["inverse.npy"],
                       **factor["targets"][args.target]["outputs"]},
            "thresholds": plan["thresholds"], **FLAGS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("freeze", "run", "known-answer"), required=True)
    for name in ("chart", "factor", "priority-gate", "out"):
        p.add_argument("--" + name, type=Path, required=name == "out")
    p.add_argument("--target", choices=("factor_only", "combined"))
    args = p.parse_args()
    if args.mode == "known-answer":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "known-answer.json", known_answer())
        return
    frozen = registration(args)
    if args.mode == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "registration.json", frozen)
        return
    reg = args.out / "registration.json"
    require(frozen == read(reg) and not (args.out / "receipt.json").exists(),
            "Changed input to the completed/frozen inverse")
    start = perf_counter()

    def load(path, pin):
        require(digest(path) == pin, f"Changed input {path.name}")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    pins = frozen["inputs"]
    anchor = load(args.factor / "inverse.npy", pins["inverse"])
    hi, lo = (load(args.factor / args.target / name, pins[name]) for name in
              ("factor-hi.npy", "factor-lo.npy"))
    h, l, info = refine(anchor, hi, lo)
    require(all(np.isfinite(x).all() for x in (h, l)), "Unexpected nonfinite inverse")
    outputs = {}
    for name, array in (("inverse-hi.npy", h), ("inverse-lo.npy", l)):
        p = args.out / name
        np.save(p, array, allow_pickle=False)
        outputs[name] = digest(p)
    write(args.out / "receipt.json", {
        **frozen, "schema": "tdcii-v193-step065a-shared-two-limb-whitener-v1",
        "registration_sha256": digest(reg), "outputs": outputs, **info,
        "verified_against_two_limb_triangular_factor": True,
        "wall_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    main()
