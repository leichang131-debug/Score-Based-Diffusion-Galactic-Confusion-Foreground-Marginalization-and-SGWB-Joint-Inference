#!/usr/bin/env python3
"""Check the cache audit without importing its cache or likelihood implementation."""

import argparse
import hashlib
from itertools import combinations
import json
from math import log
from pathlib import Path
import runpy
from statistics import median

import numpy as np

CONFIGS = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
C6_PARENT = CONFIGS / "v195-c6-1/protocol.json"
STATIONARY = [0, 1, 6, 7, 8, 9]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def error(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def point_array(records, method, field, shape):
    a = np.asarray([x[method][field] for x in records])
    require(a.shape == shape and np.isfinite(a).all(), f"Invalid {method} {field}")
    return a


def normalized_quadratic_check(data, method):
    d = point_array(data, method, "D", (30,66))
    quad = point_array(data, method, "quad", (30,66))
    det = point_array(data, method, "logdet", (30,))
    direct_formula = 1580 * log(6) - .5 * (4740 * log(2 * np.pi) + quad + det[:, None])
    discrepancy = error(d, direct_formula)
    require(discrepancy <= 1e-9, "Normalized log likelihood formula mismatch")
    return discrepancy


def historical_curvature_rows(candidate, relative, lu_relative, old, near, steps):
    delta = (candidate[:26]-candidate[0]) - relative
    lu = lu_relative - relative
    old = old - old[0] - relative
    lo, hi = near.transpose(2,0,1)
    h = steps[None,:,None]

    def curves(values):
        return (values[hi]+values[lo]-2.*values[0])/h**2

    lhs, reference_lu, previous = curves(delta), curves(lu), curves(old)
    base = np.maximum(1., np.abs(curves(relative)))
    combined = (np.abs(lhs)+np.abs(reference_lu)+np.abs(previous))/base
    label = np.unravel_index(int(np.argmax(combined)), combined.shape)
    at = label[:2]
    return dict(direction_index=int(label[0]), step_index=int(label[1]), step=float(steps[label[1]]),
                historical_G_observation_index=int(label[2]),
                stencil_nodes=[int(lo[at]), 0, int(hi[at])],
                budget=float(combined[label]), cache_vs_historical=float(abs(lhs[label])/base[label]),
                archived_lu=float(abs(reference_lu[label])/base[label]),
                archived_lc54=float(abs(previous[label])/base[label]))


def replay(log, protocol):
    steps = protocol["controls"]["transition_sequence"]
    uninterrupted = read(log/"continuous.json")
    resumed = read(log/"resumed.json")
    n = protocol["controls"]["checkpoint_after_proposal"]
    require(len(uninterrupted) == len(steps)+1 and resumed == uninterrupted[n:len(steps)],
            "Restart mismatch")
    old_key = None
    point = None
    for (name, accept, hit), row in zip(steps, uninterrupted[:len(steps)], strict=True):
        theta = np.asarray(row["value"]["D"])
        require(theta.shape == (2,), "Replay is not on the pinned G/P pair")
        require((row["name"],row["accept"],row["hit"]) == (name,accept,hit),"Replay branch differs")
        if accept:
            point = row["accepted_point"]
            old_key = np.ascontiguousarray(np.asarray(point)[STATIONARY], dtype="<f8").tobytes().hex()
        require(row["accepted_key"] == old_key and row["accepted_point"] == point, "Rollback drift")
    extra = uninterrupted[-1]
    require(extra["name"] == "galactic_only_new_covariance" and extra["hit"] and extra["exact_direct"],
            "Nontrivial fast-block hit missing")
    packet = read(log/"checkpoint.json")
    p = packet["payload"]
    seal = hashlib.sha256(json.dumps(p,sort_keys=True,separators=(",",":"),
                                       allow_nan=False).encode()).hexdigest()
    require(seal == packet["sha256"] and p["position"] == n and
            p["key"] == uninterrupted[n-1]["accepted_key"], "Invalid closed checkpoint")
    refusals = read(log/"refusals.json")
    require(len(refusals)==16, "Unexpected negative-test count")
    return {"replayed_in_new_process":len(resumed),"transitions":len(steps),
            "nontrivial_galactic_move_hit":extra["hit"],"refusals":refusals}


def verify(args):
    inherited = read(C6_PARENT)
    fp = read(CONFIGS/"v195-first-parallel/fp64-protocol.json")
    original = read(Path(fp["reference_protocol"]))
    limits = original["acceptance"]
    require(digest(args.protocol) == "b0b100123233a852439cb4892d5316491a2ff17c73164dda3a116a176f8b3ee4",
            "Protocol differs from pre-run freeze")
    require(digest(args.parent) == "96682c80b036a428efb0a7e82107760a76edc3a586b9f581f1b0ed9421888590",
            "Parent protocol differs from pre-run freeze")
    p = read(args.protocol)
    require(p["parent_protocol_sha256"] == digest(args.parent), "Wrong parent protocol")
    case = p["controls"]
    legacy = read(CONFIGS/"tdcii-p66-lc54.json")["thresholds"]
    require(all(digest(Path(file))==pin for file,pin in p["repo_sha256"].items()),"Changed pinned inputs")
    scope = read(args.raw/"scope.json")
    require(scope["repair_protocol"]==digest(args.protocol) and
            scope["bank"]==inherited["pinned_bank_inputs_sha256"] and
            scope["implementation_sha256"]==digest(args.runner),"Changed numerical context")
    row = [json.loads(line) for line in (args.raw/"nodes.jsonl").read_text().splitlines()]
    require([x["index"] for x in row] == case["panel_node_ids"] == list(range(30)), "Missing node")
    require(all(x["covariance_same_bytes"] and x["cold_equals_hit"] for x in row),"Cold/warm covariance mismatch")
    require(all(x["reference"]["white_sha256"] == x["value"]["white_sha256"] for x in row),
            "Original white bytes differ")
    pair_indices = np.asarray(original["panel"]["pairs"])
    is_near = np.asarray(original["panel"]["pair_is_near"],dtype=bool)
    near = np.asarray(original["panel"]["near"])
    steps = np.asarray(original["panel"]["steps"])
    require(np.array_equal(pair_indices, list(combinations(range(26),2))) and is_near.sum()==171,
            "Point-pair denominator changed")
    old = runpy.run_path("scripts/research/route-b/verify-tdcii-v193-step062.py")
    comparisons = old["comparison"]
    with np.load(fp["solver_witness"],allow_pickle=False) as w:
        reproduced = w["f395-0__dense__logpdf"]
        archived_relative = w["f395-0__dense__relative_cholesky"]
        archived_lu = w["f395-0__dense__relative_lu"]
        matched = w["f395-0__matched__logpdf"]
    with np.load(original["inputs"]["stable_lc54"]["archive"],allow_pickle=False) as w:
        old_lc54 = w["full_stable_reference"]
    g = point_array(row,"value","D",(30,66))
    oracle = point_array(row,"independent_lu","D",(30,66))
    ref = point_array(row,"reference","D",(30,66))
    b = point_array(row,"value","B",(30,2,66))
    rho = point_array(row,"value","rho",(30,2,66))
    b_ref = point_array(row,"reference","B",(30,2,66))
    require(np.array_equal(g,ref) and np.array_equal(b,b_ref),"Candidate density drift")
    formula = {m:normalized_quadratic_check(row,m) for m in ("value","reference","independent_lu")}
    require(error(b,g[:,None,:]+rho)==0,"B log likelihood does not add its normalized residual")
    maxima = {name:max(r["max_errors"][name] for r in row) for name in row[0]["max_errors"]}
    gate = p["limits"]
    require(maxima["white_relative"]<=gate["white_relative_per_rhs"] and
            maxima["projections_abs"]<=gate["projection_column_abs"] and
            maxima["independent_ratio_nat"]<=gate["ratio_absolute_nat_max"] and
            maxima["zero_correction_nat"]<=inherited["acceptance"]["zero_correction_absolute_nat_max"],
            "Frozen same-coordinate or normalization limit failed")
    relative=lambda a:a[:26]-a[0]
    l,r=pair_indices.T
    same_D_references=relative(oracle)-relative(ref)
    pair_disagreement=error(same_D_references[r],same_D_references[l])
    near_results={}
    for obs,sl in old["GROUPS"].items():
        if obs not in ("historical_G64","current_GP2"): continue
        common=(near, steps, pair_indices,is_near,limits,legacy)
        direct = comparisons(g[:,sl],ref[:,sl],relative(ref)[:,sl],relative(oracle)[:,sl],
                           matched[:,sl],None,*common)
        bank = comparisons(g[:,sl],reproduced[:,sl],archived_relative[:,sl],archived_lu[:,sl],
                           matched[:,sl],old_lc54 if obs=="historical_G64" else None,*common)
        near_results[obs]={"same_bank":direct,"historical_budget":bank}
    # This copy predates the cache repair and includes the whole independently factored panel.
    archive_nodes = read(RESULTS / "v195-first-parallel/fp64/nodes.json")
    archived_rebuilt = np.asarray([archive_nodes[str(i)]["original_dense"]["raw_xyz_logpdf"]
                                  for i in range(30)])
    rebuilt_delta = error(g, archived_rebuilt)
    require(rebuilt_delta <= gate["D_B_absolute_nat_max"], "Old same-bank targets disagree")
    cache_archive = RESULTS / "v195-c6-1/continuous"
    manifest = {}
    for line in (cache_archive.parent / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        manifest[name.strip().lstrip("*./")] = pin
    require(all(digest(cache_archive / name) == manifest["continuous/" + name]
                for name in ("run.json","white.npz")), "Changed old cache receipts")
    old_run = read(cache_archive / "run.json")
    old_white = {}
    with np.load(cache_archive / "white.npz", allow_pickle=False) as previous:
        for backend, prior in old_run["tracks"].items():
            diffs = []
            for i, entry in enumerate(prior, 1):
                applied = previous[f"{backend}_{i:02}"]
                wanted = previous["direct_"+entry["tag"]]
                diffs.append(float(np.linalg.norm(applied-wanted)/np.linalg.norm(wanted)))
            old_white[backend] = dict(trials=len(diffs), relative_max=max(diffs),
                                     exceeds_original_limit=max(diffs)>gate["white_relative_per_rhs"])
    history_top = historical_curvature_rows(g[:,:64],archived_relative[:,:64],archived_lu[:,:64],
                                         old_lc54,near,steps)
    require(abs(history_top["budget"]-near_results["historical_G64"]["historical_budget"]
                ["combined_stencil_budget"]["scaled_curvature_max"])<1e-10,"Curvature audit disagrees")
    # Apply conservative oracle perturbation envelopes to each point-pair and stencil.
    point_errors=np.asarray([r["max_errors"]["independent_ratio_nat"] for r in row])
    # Compare B to LU plus independently evaluated residual. For the Gaussian piece
    # use signed error differences before taking absolute values.
    ratio_pair_bound = point_errors[l]+point_errors[r]
    bound_pair = np.abs(same_D_references[r]-same_D_references[l]) + ratio_pair_bound[:,None]
    s0,c0=old["stencils"](same_D_references,near,steps)
    lo,hi=near.transpose(2,0,1)
    s1=(point_errors[lo]+point_errors[hi])/(2*steps[None,:])
    c1=(point_errors[lo]+point_errors[hi]+2*point_errors[0])/steps[None,:]**2
    b_error = {}
    for seed in range(2):
        actual_b=relative(b[:,seed,:])
        _,ref_c=old["stencils"](actual_b,near,steps)
        scale = np.maximum(1,np.abs(ref_c))
        score=float(np.max(np.abs(s0)+s1[:,:,None]))
        curve=float(np.max((np.abs(c0)+c1[:,:,None])/scale))
        paired = old["pair_summary"](bound_pair,is_near)
        rmse_limit=min(near_results[obs]["same_bank"]["pair_rmse_limit_nat"] for obs in near_results)
        b_error[inherited["seeds"][seed]]={"registered_pairs":len(l),"rhs":66,
            "score_bound_nat_per_u":score,"scaled_curvature_bound":curve,"pair_bounds":paired,
            "same_chart_pass":score<=gate["direction_max_nat_per_u"] and
                  curve<=gate["scaled_curvature_max"] and paired["rmse_nat"]<=rmse_limit and
                  paired["near_max_nat"]<=gate["near_max_nat"] and paired["far_max_nat"]<=gate["far_max_nat"]}
    algebra_violations=[dict(index=r["index"],name=k,measured=v) for r in row
                        for k,v in r["original_chart_algebra"].items()
                        if v>gate["algebra_relative_max"]]
    prior_cache=read(RESULTS/"v195-c6-1/verification.json")
    prior_audit=read(RESULTS/"v195-first-parallel/fp64/independent-audit.json")
    timing={}
    for mode in ("first_pass","primed_hit"):
        records=[r["timing"][mode] for r in row if mode!="first_pass" or not r["cold_hit"]]
        timing[mode]={"count":len(records),
                      "component_median_seconds":{k:median(r[k] for r in records) for k in records[0]},
                      "combined_median_seconds":median(sum(r.values()) for r in records)}
    same_coordinate = (
        pair_disagreement <= gate["strict_reference_pair_nat_max"]
        and all(group["same_bank"]["empirical_passed"] for group in near_results.values())
        and all(check["same_chart_pass"] for check in b_error.values())
    )
    return dict(schema="tdcii-v196-c6-1-exact-projection-verification-v1",
        closure_sha256={file.name:digest(file) for file in sorted(args.raw.iterdir()) if file.is_file()},
        protocol_sha256=digest(args.protocol), scope=scope, preserved_D_bank_coverage={
            "registered_plus_additional":30,"registered_pairs":325,"G64_comparisons":20800,
            "GP2_comparisons":650},
        round_trip= replay(args.raw,p), formula_absolute_nat=formula, matched_maxima=maxima,
        strict_direct_LU_max_pair_disagreement_nat=pair_disagreement,
        strict_direct_LU_pass=pair_disagreement<=gate["strict_reference_pair_nat_max"],
        D=near_results, B_conditional_same_bank=b_error, historical_D_curvature_worst=history_top,
        original_rebuilt_panel_D_max_absolute_nat=rebuilt_delta, legacy_cache_independent_white=old_white,
        historical_far_21_25=dict(
            same_matrix_LU_max_nat=error(g[25]-g[21],oracle[25]-oracle[21]),
            archived_dense_difference_max_nat=error(g[25]-g[21],reproduced[25]-reproduced[21])),
        native_algebra_original=algebra_violations,
        earlier_cache_white_relative_max=prior_cache["same_chart_candidate_vs_direct_white_relative_max"],
        earlier_scaled_curvature={method:q["panels"]["historical_G64"]
            ["original_reference_with_uncertainty"]["combined_stencil_budget"]["scaled_curvature_max"]
            for method,q in prior_audit["timings_and_likelihoods"].items() if "panels" in q},
        timing=timing, numerical_cache_coordinate_repair_pass=same_coordinate, c6_2a_admitted=False,
        held_streams_opened=False, chain_started=False, new_A800_timing=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--runner",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=verify(args)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
