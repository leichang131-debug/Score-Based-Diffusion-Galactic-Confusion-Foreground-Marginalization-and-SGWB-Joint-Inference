#!/usr/bin/env python3
"""Independently replay LC5.4 archived gates and verify input fingerprints."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT/"results/research/route-b/p66-tdcii-lc54"
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc54.json"
RUNNER = ROOT/"scripts/research/route-b/audit-tdcii-p66-lc54.py"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def check(condition, why):
    if not condition:
        raise ValueError(why)


def compare(actual, recorded):
    np.testing.assert_allclose(actual,recorded,rtol=2e-10,atol=1e-10)


def finite(values, near, step):
    lower = np.take(values,near[...,0],axis=-2)
    upper = np.take(values,near[...,1],axis=-2)
    center = values[...,0,None,None,:]
    return (upper-lower)/(2*step), ((upper-center)+(lower-center))/step**2


def main():
    cfg = load(CONFIG)
    th = cfg["thresholds"]
    for name,expected in cfg["pinned_inputs"].items():
        check(sha(ROOT/name)==expected,name)
    receipts = {key:load(OUT/f"{key}.json") for key in ("physical","models","migration","verification")}
    for key, record in receipts.items():
        check(record["config_sha256"]==sha(CONFIG) and record["protocol_sha256"]==sha(OUT/"protocol.md"),key)
        # The zero/migration/physical kernels are unchanged by the receipt-only fix.
        receipt_bug_kernel = "9167e1a810768cf0f60aadd6e2522ce3196ac8cd95287175ed1aae0d29832750"
        allowed = {sha(RUNNER)} if key=="verification" else {sha(RUNNER),receipt_bug_kernel}
        check(record["runner_sha256"] in allowed,key+" runner")
        check(record["wall_seconds"]<=cfg["budget"]["seconds_per_stage"] and
              record["rss_bytes"]<=cfg["budget"]["rss_gib"]*1024**3,key+" resource budget")
    source,migration,ref = (receipts[k] for k in ("physical","migration","verification"))
    check(ref["physical_receipt_sha256"]==sha(OUT/"physical.json") and
          ref["migration_receipt_sha256"]==sha(OUT/"migration.json") and
          migration["physical_sha256"]==sha(OUT/"physical.json") and
          migration["projection_receipt_sha256"]==sha(OUT/"models.json"),"receipt bindings")
    check(ref["sampling_paused"] and cfg["p6_long_chains_paused"],"paused scope")
    check(sha(OUT/"known-answer.npz")==ref["archive_sha256"] and
          sha(OUT/"models.npz")==receipts["models"]["archive_sha256"] and
          sha(OUT/"migration.npz")==migration["archive_sha256"],"published archive hashes")
    check(sha(OUT/"generator.json")==source["generator_receipt_sha256"],"native generator")
    data = np.load(OUT/"known-answer.npz",allow_pickle=False)
    model_archive = np.load(OUT/"migration.npz",allow_pickle=False)
    compare(data["theta"],source["theta"])
    compare(data["theta"],model_archive["theta"])
    theta = data["theta"]
    refine = load(OUT/"curvature.json")
    check(refine["script_sha256"]==sha(RUNNER.with_name("verify-lc54-curvature.py")) and
          refine["method_sha256"]==sha(ROOT/"configs/research/route-b/tdcii-p66-lc54-curvature.json") and
          refine["baseline_receipt"]==sha(OUT/"verification.json") and
          refine["archive_sha256"]==sha(OUT/"curvature.npz"),"curvature refinement bindings")
    relative = np.load(OUT/"curvature.npz",allow_pickle=False)
    check(theta.shape==(26,10) and np.unique(theta,axis=0).shape==theta.shape,"registered nodes")
    y = data["G_observations"]
    g_hashes = [hashlib.sha256(obs.tobytes()).hexdigest() for obs in y]
    check(y.shape==(64,4740) and g_hashes==source["g_value_sha256"] and len(set(g_hashes))==len(y),"fresh G draws")
    near, far = data["near"],data["far"]
    h = np.array(cfg["steps"])[None,:,None]
    tested = {}
    for domain,r in ref["scoped_results"].items():
        dense = data[f"{domain}_reference"]
        modes = data[f"{domain}_zero"]
        zero_error = modes-dense[None,:,:modes.shape[-1]]
        compare(np.max(np.abs(zero_error)),r["reference"]["absolute_zero_error_nat"])
        compare(np.ptp(zero_error,axis=1).max(axis=1),r["reference"]["zero_pair_error_span_nat"])
        compare(np.ptp(modes[[0,1,3]]-modes[2],axis=1).max(axis=1),
                r["reference"]["production_strict_terminal_span_nat"])
        s,k = finite(dense,near,h)
        sa,ka = (data[f"{domain}_analytic_{x}"] for x in ("direction","curvature"))
        compare(np.abs(s[:,-1]-sa).max(),r["reference"]["score_analytic_max"])
        compare(np.abs(k[:,-1]-ka).max(),r["reference"]["curvature_analytic_max"])
        compare(np.max(np.abs(k[:,-1]-ka)-th["curvature_identity_relative"]*np.abs(ka)),
                r["reference"]["curvature_analytic_excess_max"])
        compare(np.abs(s[:,:-1]-s[:,-1:]).max(axis=(0,2)),r["reference"]["score_convergence_max_h_and_half"])
        compare((np.abs(k[:,:-1]-k[:,-1:])/np.maximum(1,np.abs(k[:,-1:]))).max(axis=(0,2)),
                r["reference"]["curvature_scaled_convergence_max_h_and_half"])
        zs,zk = finite(modes[2],near,h)
        compare(np.max(np.abs(zs-s[...,:zs.shape[-1]])),r["reference"]["zero_vs_reference_direction_max"])
        compare(np.max(np.abs(zk-k[...,:zk.shape[-1]])),r["reference"]["zero_vs_reference_curvature_max"])
        a,b = np.triu_indices(len(theta),1)
        far_ids = set(far.ravel())|{len(theta)-1}
        remote = np.array([i in far_ids or j in far_ids for i,j in zip(a,b,strict=True)])
        baseline = data[f"{domain}_matched"]-dense
        local = ~remote
        rows = dict(r["candidates"])
        rows.update({f"migration_{seed}":v for seed,v in r["migration"].items()})
        passes = []
        for name,metric in rows.items():
            array = data[f"{domain}_{name}"]
            if name.startswith("migration"):
                i = cfg["seeds"].index(int(name.split("_")[1]))
                np.testing.assert_array_equal(array,model_archive["full" if domain=="full" else "projected"][:,:,i])
                array = array[:,0]
            n = array.shape[-1]
            e = array-dense[:,:n]
            ratios = e[a]-e[b]
            e0 = baseline[:,:n]
            allowed = min(th["correlated_rmse_cap_nat"],th["correlated_fraction_of_a_matched"]*
                          np.sqrt(np.mean((e0[a]-e0[b])**2)))
            score,curvature = finite(array,near,h)
            sd = score[:,-1]-s[:,-1,:n]
            cd = (curvature[:,-1]-k[:,-1,:n])/np.maximum(1,np.abs(k[:,-1,:n]))
            compare(np.sqrt(np.mean(ratios**2)),metric["all_pair_rmse_nat"])
            compare(np.sqrt(np.mean(ratios[local]**2)),metric["local_pair_rmse_nat"])
            compare(np.sqrt(np.mean(ratios[remote]**2)),metric["far_pair_rmse_nat"])
            compare(np.sqrt(np.mean(e**2)),metric["absolute_value_rmse_nat"])
            compare(np.sqrt(np.mean(sd**2,axis=-1)),metric["directional_error_rmse_nat_per_u"])
            compare(np.sqrt(np.mean(cd**2,axis=-1)),metric["curvature_scaled_rmse"])
            flags = dict(related_G_pair_rmse=np.sqrt(np.mean(ratios**2))<=allowed,
                         local_pair_max=np.abs(ratios[local]).max()<=th["near_pair_max_nat"],
                         far_pair_max=np.abs(ratios[remote]).max()<=th["far_pair_max_nat"],
                         directional=np.max(np.sqrt(np.mean(sd**2,axis=-1)))<=th["approx_direction_rmse_nat_per_u"],
                         curvature=np.max(np.sqrt(np.mean(cd**2,axis=-1)))<=th["approx_curvature_scaled_rmse"])
            check(flags==metric["gates"] and all(flags.values())==metric["passed"],name+" gates")
            if all(flags.values()):
                passes.append(name)
        exact = r["reference"]
        ref_curves = relative[f"{domain}_stable_curvature"]
        ref_scores = relative[f"{domain}_stable_score"]
        r_curve = (4*ref_curves[:,-1]-ref_curves[:,-2])/3
        r_score = (4*ref_scores[:,-1]-ref_scores[:,-2])/3
        compare(r_curve,relative[f"{domain}_richardson_curvature"])
        compare(r_score,relative[f"{domain}_richardson_score"])
        c = refine["results"][domain]
        scale = np.maximum(1,np.abs(ref_curves[:,-1]))
        compare(np.max(np.abs(ref_curves[:,0]-ref_curves[:,-1])/scale),c["step_coarse"])
        compare(np.max(np.abs(ref_curves[:,1]-ref_curves[:,-1])/scale),c["step_refined"])
        compare(np.max(np.abs(ref_curves[:,2]-ka)-th["curvature_identity_relative"]*np.abs(ka)),
                c["analytic_refined_excess_max"])
        compare(np.max(np.abs(r_curve-ka)-th["curvature_identity_relative"]*np.abs(ka)),
                c["analytic_richardson_excess_max"])
        compare(np.max(np.abs(r_score-sa)),c["richardson_score_error_max"])
        ok = (c["step_refined"]<=th["curvature_step_scaled_max"] and
              c["analytic_richardson_excess_max"]<=th["curvature_identity_absolute_nat_per_u2"] and
              c["richardson_score_error_max"]<=th["step_score_nat_per_u"] and
              c["stable_loglike_pair"]<th["strict_pair_span_nat"] and
              c["independent_lu_gap"]<=th["reference_factorization_nat"])
        check(ok==c["fine_step_and_richardson_pass"],"refined curvature gate")
        zero_derivative_ok = exact["zero_vs_reference_direction_max"]<=th["ode_score_nat_per_u"]
        zero_curve_ok = exact["zero_vs_reference_curvature_max"]<=th["curvature_identity_absolute_nat_per_u2"]
        check(exact["gates"]["zero_identity"] == (exact["absolute_zero_error_nat"]<=th["zero_absolute_nat"] and
              max(exact[k] for k in ("recorded_max_terminal_state_error","recorded_max_divergence_integral",
                                   "recorded_max_integral_identity_error"))<=th["zero_state_abs"]),"zero gate")
        timings = exact["production_strict_terminal_span_nat"]
        check(exact["gates"]["production_strict_terminal"]==(timings[0]<=th["production_pair_span_nat"] and
              timings[1]<th["strict_pair_span_nat"] and timings[2]<th["terminal_pair_span_nat"]),"terminal gate")
        check(exact["gates"]["score"]==(zero_derivative_ok and
              exact["zero_ode_score_error"]<=th["ode_score_nat_per_u"] and
              max(exact["score_analytic_max"],*exact["score_convergence_max_h_and_half"])<=th["step_score_nat_per_u"]),
              "score gate")
        check(exact["gates"]["curvature"]==(zero_curve_ok and
              max(exact["curvature_scaled_convergence_max_h_and_half"])<=th["curvature_step_scaled_max"] and
              exact["curvature_analytic_excess_max"]<=th["curvature_identity_absolute_nat_per_u2"]),"curvature gate")
        check(all(exact["gates"].values())==exact["passed"],domain+" exact decision")
        stable_curvature_pass = ok and c["original_h_step_pass"] and (
            c["analytic_refined_excess_max"]<=th["curvature_identity_absolute_nat_per_u2"])
        stable_reference = relative[f"{domain}_stable_reference"]
        stable_zero = relative[f"{domain}_stable_zero"]
        offset = stable_zero-stable_reference[None,:,:stable_zero.shape[-1]]
        compare(np.abs(offset).max(),c["zero_vs_stable_abs_nat"])
        compare(np.ptp(stable_reference-dense,axis=0).max(),c["stable_loglike_pair"])
        more_s,more_c = finite(stable_reference,near,h)
        zero_s,zero_c=finite(stable_zero[2],near,h)
        compare(np.max(np.abs(more_s[...,:zero_s.shape[-1]]-zero_s)),c["zero_score_error"])
        compare(np.max(np.abs(more_c[...,:zero_c.shape[-1]]-zero_c)),c["zero_curvature_error"])
        zd = np.ptp(stable_zero[[0,1,3]]-stable_zero[2],axis=1).max(axis=1)
        compare(zd,c["production_strict_terminal_pair_spans"])
        zero_ok = (c["zero_vs_stable_abs_nat"]<=th["zero_absolute_nat"] and
                   c["zero_state_and_identity_max"]<=th["zero_state_abs"] and
                   c["zero_score_error"]<=th["ode_score_nat_per_u"] and
                   c["zero_curvature_error"]<=th["curvature_identity_absolute_nat_per_u2"] and
                   zd[0]<=th["production_pair_span_nat"] and zd[1]<th["strict_pair_span_nat"] and
                   zd[2]<th["terminal_pair_span_nat"])
        check(zero_ok==c["zero_pass"],"stable zero gate")
        others = all(v for k,v in exact["gates"].items() if k not in ("curvature","zero_identity"))
        qualified = bool(others and stable_curvature_pass and zero_ok)
        revised = {}
        for name,metric in rows.items():
            array = data[f"{domain}_{name}"]
            if name.startswith("migration"):
                array = array[:,0]
            n = array.shape[-1]
            err = array-stable_reference[:,:n]
            paired = err[a]-err[b]
            norm = data[f"{domain}_matched"][:,:n]-stable_reference[:,:n]
            e0 = np.sqrt(np.mean((norm[a]-norm[b])**2))
            allowed = min(th["correlated_rmse_cap_nat"],th["correlated_fraction_of_a_matched"]*e0)
            s1,c1 = finite(array,near,h)
            score_rmse = np.sqrt(np.mean((s1[:,-1]-ref_scores[:,-1,:n])**2,axis=-1))
            curvature_rmse = np.sqrt(np.mean(((c1[:,-1]-ref_curves[:,-1,:n])/
                                            np.maximum(1,np.abs(ref_curves[:,-1,:n])))**2,axis=-1))
            total = float(np.sqrt(np.mean(paired**2)))
            local_max = float(np.abs(paired[local]).max())
            far_max = float(np.abs(paired[remote]).max())
            gates = dict(pair_rmse=total<=allowed,near_max=local_max<=th["near_pair_max_nat"],
                         far_max=far_max<=th["far_pair_max_nat"],
                         direction=bool(max(score_rmse)<=th["approx_direction_rmse_nat_per_u"]),
                         curvature=bool(max(curvature_rmse)<=th["approx_curvature_scaled_rmse"]))
            revised[name] = dict(pair_rmse_nat=total,limit_nat=allowed,near_max_nat=local_max,
                                  far_max_nat=far_max,score_rmse=score_rmse.tolist(),
                                  curvature_rmse=curvature_rmse.tolist(),passed=bool(all(gates.values())))
        tested[domain] = dict(reference_passed=exact["passed"],reference_after_stable_curvature=qualified,
                              candidate_passes_initial=passes,
                              candidate_passes_stable=[k for k,v in revised.items() if v["passed"]],
                              stable_candidate_metrics=revised)
    check(ref["exact_passed"]==all(v["reference_passed"] for v in tested.values()),"stage decision")
    print(json.dumps(dict(verified=True, observations=len(y),nodes=len(theta),domains=tested, exact_after_refinement=all(d["reference_after_stable_curvature"] for d in tested.values()),
                          registration_sha256=sha(CONFIG), archive_sha256=sha(OUT/"known-answer.npz")),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()
