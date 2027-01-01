#!/usr/bin/env python3
"""Recompute C6.2a current-bank gates without running covariance or model code."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

PIN = "f2813ab288a4fe6565139a819e01a1f2161cc7aa622bb8fc60ed35ded9341632"
RESULTS = Path("results/research/route-b")
ORIGINAL = Path("configs/research/route-b/v193-step062/protocol.json")
WITNESS = RESULTS/"v193-step062/solver-witness.npz"
ARCHIVED = RESULTS/"v196-first-parallel/cache/raw/nodes.jsonl"
SOURCE = RESULTS/"v1961-first-parallel/cache/source.json"
R8 = RESULTS/"v1961-d2-round8/cache/receipt.json"
ALGS = {
    "whitening_roundtrip_relative", "whitening_adjoint_relative", "represented_white_congruence_relative",
    "true_white_congruence_relative", "represented_solve_residual_relative", "true_solve_residual_relative",
}
ACTIONS = {f"{solve}_{test}" for solve in ("ordinary", "one_refinement")
           for test in ("white_congruence", "solve_residual")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def finite(value, shape, label):
    result = np.asarray(value, dtype=np.float64)
    require(result.shape == shape and np.isfinite(result).all(), f"Invalid {label}")
    return result


def peak(values):
    return float(np.abs(values).max())


def rmse(values):
    return float(np.sqrt(np.mean(values * values)))


def norm_formula(dim, quadratic, logdet):
    return dim//3 * math.log(6.) - .5 * (dim*math.log(2*math.pi) + logdet + quadratic)


def node(row, prior, r8, theta, context_hash, spec):
    item = row["index"]
    dim, n = (spec["system"][k] for k in ("dimension", "observations"))
    require(row["context_sha256"] == context_hash and prior["index"] == item,
            f"Node {item}: wrong stage context")
    require(np.array_equal(finite(row["theta"], (10,), "parameter point"), theta), f"Node {item}: ordered point changed")
    can, l0, lu, oracle = (row[k] for k in ("candidate", "direct_cholesky", "independent_lu", "independent_candidate"))
    targets = np.empty((4,3,n))
    ratio_arrays = np.empty((4,2,n))
    formula_error = {}
    for index, (name, entry) in enumerate((("candidate", can), ("original", l0), ("lu", lu), ("candidate_oracle", oracle))):
        d, b, rho = (finite(entry[key], shape, f"{item} {name} {key}")
                     for key, shape in (("D", (n,)), ("B", (2,n)), ("ratio", (2,n))))
        require(np.array_equal(d+rho, b), f"Node {item}: inconsistent normalized B")
        targets[index] = np.vstack((d,b))
        ratio_arrays[index] = rho
        if "quad" in entry:
            q = finite(entry["quad"],(n,), "quadratic")
            det = finite(entry["logdet"], (), "logdet")
            require((q >= 0).all(), "Negative quadratic")
            formula_error[name] = peak(d - norm_formula(dim,q,det))
    require(set(formula_error) == {"candidate", "lu"}, "Missing independent quadratic or determinant")
    require(np.array_equal(can["D"], r8["normalized_D"]) and np.array_equal(can["B"], r8["normalized_B"])
            and can["white_sha256"] == r8["white_candidate_sha256"]
            if r8 else not row["r8_normalized_identity"], "R8 unchanged-candidate mismatch")
    require(row["r8_normalized_identity"] is bool(r8), "Missing R8 point identity")
    require(l0["white_sha256"] == prior["reference"]["white_sha256"]
            and np.array_equal(targets[1,0], prior["reference"]["D"]), "Archived dense reference changed")
    archive_ratio = finite(prior["reference"]["rho"], (2,n), "archived reference ratio")
    require(np.array_equal(ratio_arrays[1], ratio_arrays[2]), "LU used a different B head chart")

    coordinate = row["coordinate_rows"]
    white = finite(coordinate["white_relative"], (n,), f"Node {item} whitening")
    projected = finite(coordinate["projection_abs"], (2,n), f"Node {item} head projection")
    zero = finite(coordinate["zero_correction"], (n,), f"Node {item} zero correction")
    for field, expected in (
        ("D", targets[0,0]-targets[1,0]), ("B", targets[0,1:]-targets[1,1:]),
        ("ratio", ratio_arrays[0]-ratio_arrays[1]),
    ):
        require(np.array_equal(coordinate["absolute_same_chart"][field], expected), "Broken stored signed error")
    require((white >= 0).all() and (projected >= 0).all(), "Invalid norm")
    grid = np.arange(1,dim+1,dtype=np.float64)
    probes = {
        "original_sin": np.sin(grid[:,None]/spec["system"]["old_probe_divisors"])/math.sqrt(dim),
        "r7_cos": np.cos(grid[:,None]/spec["system"]["r7_probe_divisors"])/math.sqrt(dim),
    }
    require(set(row["algebra"]) == set(probes), "Incomplete raw algebra suites")
    algebra = dict(native=0., raw_blas=0., raw_compensated=0., raw_blas_vs_compensated=0.)
    for name, p in row["algebra"].items():
        require(p["vectors_sha256"] == array_hash(probes[name]), "Probe order changed")
        require(set(p["native"]) == ALGS and set(p["actions"]) == ACTIONS, "Missing native or raw algebra action")
        values = finite(list(p["native"].values()), (6,), "native residual")
        require((values >= 0.).all(), "Negative residual")
        algebra["native"] = max(algebra["native"], peak(values))
        for action in p["actions"].values():
            for key, column in (("raw_blas","original_blas_relative"),
                                ("raw_compensated","compensated_relative"),
                                ("raw_blas_vs_compensated","action_roundoff_relative")):
                values = finite(action[column], (4,), column)
                require((values >= 0.).all(), "Negative matrix-action residual")
                algebra[key] = max(algebra[key], peak(values))
            require(0 <= float(action["compensated_dot_radius_max"]) < float("inf"), "Invalid dot enclosure")
    require(0 <= float(row["refinement_radius_max"]) < float("inf"), "Invalid factor enclosure")
    limits = spec["limits"]
    maxima = {
        "white_relative": peak(white), "projection_absolute": peak(projected), "algebra": algebra,
        "absolute_current_cholesky_D":peak(targets[0,0]-targets[1,0]),
        "absolute_current_cholesky_B":peak(targets[0,1:]-targets[1,1:]),
        "absolute_current_LU_D":peak(targets[0,0]-targets[2,0]),
        "absolute_current_LU_B":peak(targets[0,1:]-targets[2,1:]),
        "ratio_vs_current_reference":peak(ratio_arrays[0]-ratio_arrays[1]),
        "ratio_vs_independent_same_white":peak(ratio_arrays[0]-ratio_arrays[3]),
        "reference_vs_archived_ratio":peak(ratio_arrays[1]-archive_ratio),
        "absolute_independent_D_B":peak(targets[0]-targets[3]),
        "zero_correction":peak(zero),"explicit_normalization":formula_error,
    }
    checks = {
        "white":maxima["white_relative"] <= limits["per_rhs_white_relative"],
        "projection":maxima["projection_absolute"] <= limits["projection_absolute"],
        "algebra":max(v for k,v in algebra.items() if k != "raw_blas_vs_compensated")
        <= limits["original_algebra_relative"],
        "density":max(v for k,v in maxima.items() if k.startswith("absolute_")) <= limits["density_absolute_nat"],
        "ratio":max(v for k,v in maxima.items()
                    if k.startswith("ratio_") or k == "reference_vs_archived_ratio") <= limits["logratio_absolute_nat"],
        "zero_correction":maxima["zero_correction"] == 0,
        "formula":max(formula_error.values()) <= 1e-9,
    }
    return dict(node=item, maxima=maxima, checks=checks, accepted=all(checks.values())), targets, ratio_arrays


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "runner", "raw", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    require(sha(args.protocol) == PIN, "Altered C6.2a panel protocol")
    spec = read(args.protocol)
    require(all(sha(Path(f)) == pin for f,pin in spec["inputs_sha256"].items()), "A pinned file changed")
    context = args.raw/"context.json"
    ctx = read(context)
    source = read(SOURCE)
    require(ctx["protocol_sha256"] == PIN and ctx["implementation_sha256"] == sha(args.runner),
            "Runner or protocol hash differs")
    require(ctx["rhs_sha256"] == source["rhs"] and ctx["context"]["bank"] == source["bank"],
            "Current bank identity or RHS hash changed")
    require(ctx["blocked_historical_scope"] is True and ctx["sealed"] == spec["sealed"],
            "Prior historical failure or holdout scope changed")
    controls = ctx["numerical_controls"]
    require(ctx["compensated_dot_known_answer"]["passed"], "Failed compensated dot known answers")
    require(abs(controls["gaussian_xyz_integral"]-1.) <= spec["limits"]["projection_absolute"]
            and abs(controls["grouped_xyz_integral"]-1.) <= spec["limits"]["projection_absolute"]
            and all(v <= spec["limits"]["original_algebra_relative"] for k,v in controls.items()
                    if k not in ("one_dimensional_S0","gaussian_xyz_integral","grouped_xyz_integral")),
            "Failed fixed normalization controls")

    original = read(ORIGINAL)["panel"]
    with np.load(WITNESS,allow_pickle=False) as w:
        theta, pairs, is_near, near, steps, old_matched = (
            w[k] for k in ("theta","pair_indices","pair_is_near","near","steps","f395-0__matched__logpdf"))
    require(theta.shape == (30,10) and np.array_equal(theta[:26], original["theta"]), "Node registry changed")
    original_pairs = list(combinations(spec["pair_rules"]["node_ids"],2))
    require(np.array_equal(pairs,original["pairs"]) and np.array_equal(pairs,original_pairs)
            and np.array_equal(is_near,original["pair_is_near"]) and int(is_near.sum()) == spec["pair_rules"]["near"]
            and int((~is_near).sum()) == spec["pair_rules"]["far"], "Incomplete near and far registry")
    require(np.array_equal(near,original["near"]) and np.array_equal(steps,original["steps"])
            and np.array_equal(steps,np.array([1/128,1/256,1/512])), "Direction/step registry changed")
    require(np.allclose((theta[near[:,:,1]]-theta[near[:,:,0]])/(2*steps[None,:,None]),
                        np.broadcast_to(np.asarray(original["directions"])[:,None,:], (3,3,10)),
                        atol=1e-12, rtol=0), "Direction endpoint table inconsistent")
    paths = sorted(args.raw.glob("node-*.json"))
    require([p.name for p in paths] == [f"node-{i:02}.json" for i in spec["system"]["nodes"]],
            "Missing, duplicate or extra panel node")
    prior = list(map(json.loads, ARCHIVED.read_text().splitlines()))
    anchor = {v["node"]:v for v in read(R8)["nodes"]}
    records = []
    full_values, full_ratios = [], []
    for filepath,point,old in zip(paths,theta,prior,strict=True):
        entry = read(filepath)
        require(entry["index"] == len(records), "Node output renamed or reordered")
        result,target,ratios = node(entry,old,anchor.get(entry["index"]),point,sha(context),spec)
        records.append(result)
        full_values.append(target)
        full_ratios.append(ratios)
    full_values = np.array(full_values).transpose(1,2,0,3)
    ratio_production, _, _, ratio_independent = np.array(full_ratios).transpose(1,2,0,3)
    cand, ref, lu, _ = full_values

    # Independently iterate the exact 325 registered pairs and nine stencils.
    # First take signed contrasts and then apply the original additive absolute budget.
    cand_error = cand-ref
    oracle_error = lu-ref
    ratio_bound = np.concatenate((np.zeros((1,30,66)),np.abs(ratio_production-ratio_independent)), axis=0)
    pairs_c = np.stack([cand_error[:,b] - cand_error[:,a] for a,b in pairs], axis=1)
    pairs_lu = np.stack([oracle_error[:,b] - oracle_error[:,a] for a,b in pairs], axis=1)
    pairs_ratio = np.stack([ratio_bound[:,b] + ratio_bound[:,a] for a,b in pairs], axis=1)
    pair_budget = np.abs(pairs_c) + np.abs(pairs_lu) + pairs_ratio

    scores = np.empty((3,3,3,66))
    curves = np.empty_like(scores)
    score_c = np.empty_like(scores)
    curve_c = np.empty_like(scores)
    score_lu = np.empty_like(scores)
    curve_lu = np.empty_like(scores)
    for direction in range(3):
        for k,h in enumerate(steps):
            l,r = near[direction,k]
            difference = lambda x: (x[:,r] - x[:,l])/(2*h)
            symmetric = lambda x: ((x[:,r] - x[:,0]) + (x[:,l] - x[:,0]))/(h*h)
            normalizer = np.maximum(1.,np.abs(symmetric(ref)))
            slot = (slice(None),direction,k)
            score_c[slot], score_lu[slot] = difference(cand_error), difference(oracle_error)
            curve_c[slot], curve_lu[slot] = symmetric(cand_error), symmetric(oracle_error)
            scores[slot] = np.abs(score_c[slot]) + np.abs(score_lu[slot]) + (ratio_bound[:,l]+ratio_bound[:,r])/(2*h)
            curves[slot] = (np.abs(curve_c[slot]) + np.abs(curve_lu[slot])
                            + (ratio_bound[:,l]+ratio_bound[:,r]+2*ratio_bound[:,0])/(h*h))/normalizer
    require(np.isfinite(scores).all() and np.isfinite(curves).all() and np.isfinite(pair_budget).all(),
            "A pair or stencil is nonfinite")

    archived_matched = np.stack([old_matched[b] - old_matched[a] for a,b in pairs])
    reference_gaussian_pairs = np.stack([ref[0,b]-ref[0,a] for a,b in pairs])
    e0 = archived_matched - reference_gaussian_pairs
    far_pair_idx, = np.flatnonzero(np.all(pairs == spec["pair_rules"]["inspection_pair"],axis=1))
    require(not is_near[far_pair_idx] and pair_budget.shape == (3,325,66), "Original pair denominator differs")
    limits = spec["limits"]
    results = []
    for target,name in enumerate(spec["pair_rules"]["targets"]):
        groups = {}
        for group,(a,b) in spec["pair_rules"]["groups"].items():
            columns = slice(a,b)
            baseline = rmse(e0[:,columns])
            require(baseline > 0, "Missing positive original E0")
            thresholds = {
                "pair_rmse":min(limits["pair_rmse_absolute_nat_cap"], limits["pair_rmse_fraction_e0_cap"]*baseline),
                "near_pair":limits["near_and_far_peak_nat"],"far_pair":limits["near_and_far_peak_nat"],
                "dual_reference":limits["dual_reference_nat"],"score":limits["direction_nat"],
                "curvature":limits["curvature"],
            }
            evidence = {
                "pair_rmse":rmse(pair_budget[target,:,columns]),
                "near_pair":peak(pair_budget[target,is_near,columns]),
                "far_pair":peak(pair_budget[target,~is_near,columns]),
                "dual_reference":peak(pairs_lu[target,:,columns]),
                "score":peak(scores[target,:,:,columns]),
                "curvature":peak(curves[target,:,:,columns]),
            }
            checks = {k: evidence[k] <= thresholds[k] for k in thresholds}
            d,k,obs = np.unravel_index(np.argmax(curves[target,:,:,columns]), (3,3,b-a))
            pair,obs_far = np.unravel_index(np.argmax(pair_budget[target,~is_near,columns]), (154,b-a))
            groups[group] = {
                "E0":baseline, "denominator":325*(b-a), "metrics":evidence, "thresholds":thresholds,
                "checks":checks, "passed":all(checks.values()),
                "worst_curvature":[int(d), int(k), int(obs+a)],
                "worst_far_pair":[*pairs[~is_near][pair].tolist(), int(obs_far+a)],
                "registered_far_21_25": max(pair_budget[target,far_pair_idx,columns]).item(),
                "supplemental_nodes_abs_density_difference":peak(cand_error[target,26:,columns]),
            }
        joint = {
            "E0":rmse(e0), "denominator":325*66,
            "pair_rmse":rmse(pair_budget[target]),
            "near_pair":peak(pair_budget[target,is_near]),
            "far_pair":peak(pair_budget[target,~is_near]),
            "dual_reference":peak(pairs_lu[target]),
            "score":peak(scores[target]),"curvature":peak(curves[target]),
        }
        results.append(dict(target=name,groups=groups,combined_66=joint,
                            checks_pass=all(g["passed"] for g in groups.values())))
    nodes_pass = sum(r["accepted"] for r in records)
    checks = Counter(k for r in records for k,status in r["checks"].items() if not status)
    report = {
        "schema":"tdcii-v1961-c62a-current-panel-verification-v1",
        "protocol_sha256":PIN, "runner_sha256":sha(args.runner), "verifier_sha256":sha(Path(__file__)),
        "pinned_input_receipts": {p.name:sha(p) for p in (context,*paths)},
        "current_bank_only":True,"prior_historical_failure_retained":True,
        "denominator":{"nodes":len(records),"registered_nodes":26,"additional_pressure_nodes":4,"observations":66,
                       "total_white_columns":1980,"registered_pair_count":325,"near_pair_count":171,"far_pair_count":154,
                       "paired_differences_each_target":21450,"stencils_each_target":594},
        "five_r8_nodes_exact":sum(a["r8_normalized_identity"] for a in map(read,paths)),
        "nodes_pass":nodes_pass,"node_failure_counts":dict(checks),"nodes":records,"targets":results,
        "current_bank_pairs_and_stencils_pass":all(r["checks_pass"] for r in results),
        "current_bank_pass":nodes_pass == 30 and all(r["checks_pass"] for r in results),
        "historical_acceptance_in_scope":False,"formal_c62a_issued":False,
        "elapsed_node_seconds":sum(sum(read(p)["elapsed_s"].values()) for p in paths),
        "seal":spec["sealed"],
    }
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"contrasts.npz").open("xb") as fp:
        np.savez_compressed(fp, pair_indices=pairs, near_mask=is_near, steps=steps, stencil_nodes=near,
                            signed_candidate_pair_error=pairs_c,signed_dual_reference_pair_error=pairs_lu,
                            ratio_pair_allowance=pairs_ratio,combined_pair_budget=pair_budget,baseline_pair_error=e0,
                            signed_candidate_score=score_c,signed_candidate_curvature=curve_c,
                            signed_dual_reference_score=score_lu,signed_dual_reference_curvature=curve_lu,
                            combined_score_budget=scores,scaled_curvature_budget=curves)
    report["contrasts_sha256"] = sha(args.out/"contrasts.npz")
    with (args.out/"verification.json").open("x") as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
        fp.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("nodes","pinned_input_receipts")},indent=2), flush=True)


if __name__ == "__main__":
    main()
