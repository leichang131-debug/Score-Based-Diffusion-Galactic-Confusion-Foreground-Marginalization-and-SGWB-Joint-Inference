#!/usr/bin/env python3
"""All-coordinate repaired-whitening numerical enclosures without point estimates."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_v193_step065a_full_family_caps import FAMILIES, model_caps, known_answer, phase_gap, up

TINY = np.nextafter(0.,1.)
UNIT = 2.**-53
ARITHMETIC_ULPS = 128. * UNIT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def certified_basis_bounds(axes, masses, q, eps, rho, kappa, limit_full=None):
    """Bound the same full, diagonal and strict-mixed numerical endpoints.

    The coordinate certificate uses exact decoded source actions and exact
    polynomial contraction, then encloses final binary64 conversion only.
    No coordinate contraction midpoint is claimed. Existing physical source
    replays certify the separately reported midpoints when available.
    """
    # For split inverse B, B F_* = (I+R)(I+E). The Frobenius norm bounds
    # E+R+R E by submultiplicativity. For full axes optional source-integrated
    # roots may replace the PSD-only fourth moment caps.
    shared = float(up(eps+rho+eps*rho+16*TINY))
    cone, _, names = model_caps(axes,masses,q,0.,kappa), axes.shape, FAMILIES
    require(cone["family_order"] == list(names), "Frozen family order changed")
    shared_caps = np.asarray(model_caps(axes,masses,q,shared,kappa)["normalized_endpoint_change_upper"])
    eps_caps = np.asarray(model_caps(axes,masses,q,eps,kappa)["normalized_endpoint_change_upper"])
    rho_caps = np.asarray(model_caps(axes,masses,q,rho,kappa)["normalized_endpoint_change_upper"])
    n, dim = axes.shape
    ax2 = up(axes**2+16*TINY)
    trace = up(np.sum(ax2,axis=1)+16*dim*TINY,2*dim+12)
    dist = up(masses @ up(ax2**2+16*TINY)+16*n*TINY,2*n+12)
    model_full = up(masses @ up(trace**2+16*TINY)+16*n*TINY,2*n+12)
    model_diag = up(np.sum(dist,axis=1)+16*dim*TINY,2*dim+12)
    white_power = up((1+shared)**4+16*TINY)
    wave = float(up(.375*(2*kappa)**2*white_power+16*TINY))
    repaired_max = up(np.stack((2*wave*model_full,2*wave*model_diag,
                                  wave*(model_full+model_diag)),axis=1)+16*TINY)
    if limit_full is not None:
        repaired_max[:, 0] = np.minimum(repaired_max[:,0],limit_full)
    # Exact polynomial endpoint is rounded once. This is a conservative
    # enclosure of a correctly rounded final scalar, not of a generic BLAS
    # evaluation. Arithmetic of the directed proof itself is already paid in
    # the proof outward bounds.
    arithmetic = up((16*UNIT*repaired_max+64*TINY)/q[:,(0,2,3)]+16*TINY)
    white_arith = up(shared_caps+arithmetic+16*TINY)
    return {
        "shared_factor_solver_frobenius_upper": shared,
        "whitening_upper": shared_caps.tolist(),
        "factor_only_upper": eps_caps.tolist(),
        "solve_only_upper": rho_caps.tolist(),
        "correctly_rounded_endpoint_arithmetic_upper": arithmetic.tolist(),
        "correctly_rounded_endpoint_white_arithmetic_upper": white_arith.tolist(),
        "repaired_abs_endpoint_upper": repaired_max.tolist(),
    }


def strengthen_with_roots(axes, masses, q, caps, eps, rho, kappa, roots):
    effective = caps["shared_factor_solver_frobenius_upper"]
    for key, e in (("whitening_upper",effective),("factor_only_upper",eps),("solve_only_upper",rho)):
        caps[key] = model_caps(axes,masses,q,e,kappa,base_roots=roots)["normalized_endpoint_change_upper"]
    caps["correctly_rounded_endpoint_white_arithmetic_upper"] = up(
        np.asarray(caps["whitening_upper"])+np.asarray(caps["correctly_rounded_endpoint_arithmetic_upper"])+16*TINY).tolist()
    return caps


def resolve(args):
    protocol = read(args.protocol)
    chart_path = args.chart/"chart.json"
    chart, factor, dominance, inverse = (read(p) for p in (chart_path,args.factor,args.dominance,args.inverse))
    source = args.source/"source-bank.json"
    source_meta = read(source)
    ray = read(args.rays)
    flags = {key: protocol[key] for key in ("formal_52_started","original_sha256_gate_passed",
            "new_observation_draws","held_out_physical_confirmation_opened","sealed_streams","legacy_sampling")}
    fixed = {"total_relative":1e-10,"whitening_relative":2e-11,
             "source_relative_allocation":4e-11,"arithmetic_relative_allocation":4e-11}
    require(protocol["thresholds"] == fixed and all(
        (r.get("center"),r.get("bank")) == (chart["center"],chart["bank"])
        for r in (factor, dominance, inverse, ray)), "Frozen center, bank, or budgets changed")
    require(chart["bank_manifest_sha256"] == digest(source) == dominance["bank_manifest_sha256"]
            and len(source_meta["coefficient_files"]) == 720 and len(source_meta["moments"]) == 7
            and source_meta["source_count"] == 218547
            and inverse["verified_against_two_limb_triangular_factor"] is True
            and inverse["target"] == args.target
            and inverse["factor_sha256"] == dominance["factor_receipt_sha256"] == digest(args.factor)
            and factor["chart_receipt_sha256"] == dominance["chart_receipt_sha256"]
            == inverse["chart_sha256"] == digest(chart_path)
            and ray["protocol_sha256"] == digest(args.protocol)
            and all(r[k] == v for r in (factor,dominance,inverse,ray) for k,v in flags.items()),
            "Changed input lineage, paused flag or source chart")
    pins = {key: chart["array_sha256"][key] for key in ("axes","masses","q")}
    for key, sha in pins.items():
        require(digest(args.chart/f"{key}.npy") == sha, "Frozen endpoint array changed")
    axes,masses,q = (np.load(args.chart/f"{key}.npy",allow_pickle=False) for key in pins)
    eps = factor["targets"][args.target]["factor_refinement"][
        "reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse["left_defect_frobenius_upper"]
    kappa = dominance["certified_foreground_upper_ratio_" +
                      ("rounded" if args.target == "factor_only" else "fine")]
    require((axes.shape,masses.shape,q.shape) == ((256,4740),(6,256),(6,4))
            and all(np.isfinite(x).all() for x in (axes,masses,q)), "Frozen geometry changed")
    files = {"chart":chart_path,"factor":args.factor,"dominance":args.dominance,"inverse":args.inverse,
             "priority":args.rays,"source":source,"protocol":args.protocol,
             "runner":Path(__file__),"geometry":Path(__file__).with_name("tdcii_v193_step065a_full_family_caps.py")}
    registration = {"schema":"tdcii-v193-step065a-repaired-coordinate-proof-freeze-v1",
        "inputs_sha256":{key:digest(value) for key,value in files.items()},"arrays_sha256":pins,
        "center":chart["center"],"bank":chart["bank"],"target":args.target,"thresholds":fixed,
        "factor_error_frobenius_upper":eps,"solve_error_frobenius_upper":rho,
        "source_covariance_ratio_upper":kappa,"models":chart["model_names"],**flags}
    return registration,(axes,masses,q,eps,rho,kappa)


def receipt(registration, state, reg_path):
    axes,masses,q,eps,rho,kappa = state
    caps = certified_basis_bounds(*state)
    result = {}
    for i, model in enumerate(registration["models"]):
        row = {}
        for j, family in enumerate(FAMILIES):
            white = caps["whitening_upper"][i][j]
            arith = caps["correctly_rounded_endpoint_arithmetic_upper"][i][j]
            total = caps["correctly_rounded_endpoint_white_arithmetic_upper"][i][j]
            row[family] = {
                "q_lower":float(q[i,(0,2,3)[j]]),
                "whitening_relative_upper":white,
                "factor_only_relative_upper_diagnostic":caps["factor_only_upper"][i][j],
                "solve_only_relative_upper_diagnostic":caps["solve_only_upper"][i][j],
                "ideal_final_conversion_relative_upper":arith,
                "conditional_exact_contraction_relative_upper":total,
                "whitening_pass": white <= registration["thresholds"]["whitening_relative"],
                "point_contraction_evaluated":False,
            }
        result[model]=row
    return {**registration,"schema":"tdcii-v193-step065a-repaired-coordinate-proof-v1",
            "registration_sha256":digest(reg_path),"family_order":list(FAMILIES),"endpoints":result,
            "role":"All-coordinate Loewner/phase analytical enclosure of exact repaired contractions",
            "contraction_midpoints_evaluated":False,
            "real_dimensions":4740,"coefficient_batches_covered_by_gram":720,"sources_covered_by_gram":218547,
            "phase_rays":4,"family_overlap_with_projected_panel":["full"],
            "caps":caps}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "chart", "source", "factor", "dominance", "inverse", "rays",
                "freeze", "registration", "out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--target",choices=("factor_only","combined"))
    p.add_argument("--known-answer",action="store_true")
    args=p.parse_args()
    if args.known_answer:
        print(json.dumps(known_answer(),indent=2))
        return
    reg,data=resolve(args)
    filename=args.freeze or args.out
    if args.freeze:
        output=reg
    else:
        require(reg == read(args.registration),"Proof registration changed")
        output=receipt(reg,data,args.registration)
    with filename.open("x") as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
