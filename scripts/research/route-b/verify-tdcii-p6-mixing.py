#!/usr/bin/env python3
"""Recalculate P6.5 convergence and adaptive-ODE agreement from chain archives."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
METHODS = ("direct_mh", "delayed_acceptance_mh")
LAW = ("G", "P")


def replay_arrays(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in ("draws","actions","z","value","q_logpdf","proxy","rng","identity","calls")}


def audit(law, root):
    cfg = M["read"](M["CONFIG"])
    s = M["S"]
    folder = root/law
    t, identity = M["load_target"](law)
    p = M["Posterior"](t,cfg)
    floors = []
    thresholds = M["read"](s["PLAN"])["acceptance"]["mcmc"]
    rows = {}
    samples = []
    for method in METHODS:
        key = f"{law}-{method}"
        archive = folder/f"{key}.npz"
        report = M["read"](folder/f"{key}.json")
        run = M["read"](folder/f"{key}-run.json")
        proposal_file = folder/f"{method}-proposal.json"
        if not proposal_file.exists():
            proposal_file = folder/"proposal.json"
        fit = M["read"](proposal_file)
        p.base_floor = t.proxy(np.array(fit["mode_code"]))-cfg["strict_fallback_base_drop_nat"]
        floors.append(p.base_floor)
        draws = replay_arrays(archive)
        if s["digest"](archive) != report["sha256"] or any(run[k] != v for k,v in (identity | {"method":method}).items()):
            raise ValueError(f"Hash or run identity mismatch for {key}")
        if run["proposal_sha256"] != s["digest"](proposal_file):
            raise ValueError(f"Proposal hash mismatch for {key}")
        p_counters = json.loads(draws["calls"].item())
        if p_counters != report["cost"]:
            raise ValueError(f"Cost mismatch for {key}")
        checkpoint = json.loads(draws["identity"].item())
        if any(checkpoint[k] != run[k] for k in checkpoint):
            raise ValueError(f"Checkpoint identity mismatch for {key}")
        actions = draws["actions"]
        if not np.isin(actions,[0,1,2,3]).all():
            raise ValueError(f"Unknown transition in {key}")
        expected = np.count_nonzero((actions==1) | (actions==2))+cfg["chains"]
        boundary = int(np.count_nonzero(actions==3))
        if p_counters.get("prior_boundary",0) != boundary or p_counters.get("fallback_failure",0):
            raise ValueError(f"Failure or prior-boundary accounting mismatch for {key}")
        if p_counters["full"] != expected:
            raise ValueError(f"Target call mismatch for {key}")
        if method == "delayed_acceptance_mh":
            if p_counters["screen"] != actions.size-boundary+cfg["chains"]:
                raise ValueError(f"Screen call mismatch for {key}")
        elif p_counters["screen"] or np.any(actions==0):
            raise ValueError(f"Unexpected screen in {key}")
        accepted = (actions == 2).sum(axis=1)
        np.testing.assert_array_equal(accepted,report["accepted"])
        np.testing.assert_array_equal(draws["draws"][:,-1],p.transform(draws["z"]))
        np.testing.assert_allclose(p.evaluate(draws["z"]),draws["value"],rtol=0,atol=1e-8)
        if method == "delayed_acceptance_mh":
            np.testing.assert_allclose(p.evaluate(draws["z"],screen=True),draws["proxy"],rtol=0,atol=1e-8)
        stats = M["diagnose"](draws["draws"],cfg["warmup"],M["REGION"])
        archived = report["diagnostics"]
        for field in ("rhat_rank","ess_bulk","ess_tail","mean_mcse","mean","covariance"):
            np.testing.assert_allclose(np.array(stats[field],dtype=float),
                                       np.array(archived[field],dtype=float),rtol=1e-10,atol=1e-12)
        for field in ("chains","draws_per_chain"):
            if stats[field] != archived[field]:
                raise ValueError(f"Recalculated posterior size differs for {key}")
        observed, registered = stats["region"], archived["region"]
        for field in ("mass","mean_mcse","mass_per_chain","transitions_per_chain"):
            np.testing.assert_allclose(np.array(observed[field],dtype=float),
                                       np.array(registered[field],dtype=float),rtol=1e-10,atol=1e-12)
        final = report["checks"][-1]
        region = stats["region"]
        gates = {
            "rhat": all(x is not None and x <= thresholds["rhat_max"] for x in stats["rhat_rank"]),
            "bulk": all(x is not None and x >= thresholds["bulk_ess_min"] for x in stats["ess_bulk"]),
            "tail": all(x is not None and x >= thresholds["tail_ess_min"] for x in stats["ess_tail"]),
            "crossings": min(region["transitions_per_chain"]) >= cfg["min_crossings_per_chain"],
            "region_mcse": region["mean_mcse"] is not None and region["mean_mcse"] <= cfg["max_region_mcse"],
        }
        if final["n"] != actions.shape[1] or final["gates"] != gates or report["gates"] != gates:
            raise ValueError(f"Convergence gate mismatch for {key}")
        if (report["status"] == "passed") != all(gates.values()):
            raise ValueError(f"Incorrect status for {key}")
        ret = draws["draws"][:,cfg["warmup"]:]
        per_region = ret[...,-1] < cfg["peak_boundary"]
        for i in range(cfg["chains"]):
            for region in (False,True):
                candidates = np.flatnonzero(per_region[i]==region)
                if candidates.size:
                    indices = np.linspace(0,len(candidates)-1,8,dtype=int)
                    samples.extend(ret[i,candidates[indices]])
        rows[method] = report
    p.base_floor = min(floors)
    prior = read_peak_probes(M["PREVIOUS"],law)
    low, high = t.ref.prior_bounds.T
    random = np.random.default_rng([cfg["namespace"],79,LAW.index(law)])
    samples.extend(low+(high-low)*random.random((16,len(low))))
    grid = np.unique(np.vstack([prior,samples]),axis=0)
    normalized = (grid-low)/(high-low)
    interior = (normalized>0).all(axis=1) & (normalized<1).all(axis=1)
    errors, evid = [], []
    run_time = perf_counter()
    # Closed-box pressure points use the original evaluator since the logit is open.
    for theta, use_transform in zip(grid, interior, strict=True):
        adaptive = t.evaluate(theta,t.tight).log_b-t.normalization
        earlier = t.evaluate(theta,t.fast).log_b-t.normalization
        if use_transform:
            unit = np.clip((theta-low)/(high-low),1e-16,1.-1e-16)
            z = M["logit"](unit)[None]
            exact_theta = p.transform(z)[0]
            if not np.array_equal(exact_theta,theta):
                adaptive = t.evaluate(exact_theta,t.tight).log_b-t.normalization
            current = p.evaluate(z)[0]-p.log_jac(z)[0]
            branch = "fixed_mesh" if t.proxy(exact_theta)>=p.base_floor else "adaptive_fallback"
        else:
            current = earlier
            branch = "original_adaptive_boundary"
        errors.append(float(current-adaptive))
        evid.append({"point":theta.tolist(),"branch":branch,"error_nat":errors[-1],
                     "old_fast_minus_original_strict_nat":float(earlier-adaptive)})
    error = float(np.ptp(errors))
    masses = [r["diagnostics"]["region"] for r in rows.values()]
    uncertainty = np.hypot(*(r["mean_mcse"] for r in masses))
    massdiff = abs(masses[0]["mass"]-masses[1]["mass"])
    # Chain-to-chain agreement on code-coordinate means is diagnostic. Report
    # all standardized differences without assigning ten correlated tests a gate.
    d, q = (r["diagnostics"] for r in rows.values())
    mean_mcse = np.hypot(d["mean_mcse"],q["mean_mcse"])
    standardized = abs(np.array(d["mean"])-q["mean"])/mean_mcse
    metrics = {name: {
        "full_ode_calls": r["cost"]["full"], "coarse_screen_calls": r["cost"]["screen"],
        "adaptive_fallback_calls": r["cost"]["strict"], "ode_rhs_calls": r["cost"]["rhs"],
        "wall_seconds": r["wall_seconds"], "acceptance_rate": sum(r["accepted"])/(cfg["chains"]*r["checks"][-1]["n"]),
        "screen_pass_rate": ((r["cost"]["full"]-cfg["chains"])/(r["cost"]["screen"]-cfg["chains"]))
                            if r["cost"]["screen"] else None,
        "min_bulk_ess_per_hour": (
            3600*min(r["diagnostics"]["ess_bulk"])/r["wall_seconds"] if r["status"]=="passed" else None),
        "min_tail_ess_per_hour": (
            3600*min(r["diagnostics"]["ess_tail"])/r["wall_seconds"] if r["status"]=="passed" else None),
        "retained_peak_crossings": r["diagnostics"]["region"]["transitions_per_chain"],
    } for name,r in rows.items()}
    return {"status":"passed" if (error <= cfg["max_fast_strict_pair_error_nat"]
                and all(r["status"] == "passed" for r in rows.values())
                and massdiff <= cfg["max_region_mass_difference_mcse"]*uncertainty) else "unqualified",
            "relative_log_density_error_nat":error,"pole_probes":len(prior),
            "checked_unique_points":len(grid),"wall_seconds":perf_counter()-run_time,
            "region_mass_difference":float(massdiff),"region_mass_combined_mcse":float(uncertainty),
            "mean_difference_combined_mcse":standardized.tolist(),"efficiency":metrics,"ode_points":evid}


def read_peak_probes(previous, law):
    report = M["read"](previous/"physical.json")
    return [x["theta"] for x in report["laws"][law]["tail_gate"]["points"].values()]


def audit_restart(root):
    """Validate both P kernels' continuous and split-process archives."""
    records = {}
    for label, suffix in (("replay.json",""), ("replay-delayed.json","-delayed")):
        receipt = M["read"](root/label)
        method = receipt["method"]
        archives = {}
        for key in ("continuous", "split"):
            directory = key+suffix
            path = root/directory/f"P-{method}.npz"
            if M["S"]["digest"](path) != receipt["sha256"][directory]:
                raise ValueError(f"Restart archive identity mismatch for {method}")
            archives[key] = replay_arrays(path)
        for key in receipt["fields"]:
            np.testing.assert_array_equal(archives["continuous"][key],archives["split"][key])
        records[method] = receipt["transitions"]
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--law",choices=LAW,required=True)
    p.add_argument("--restart",type=Path)
    a = p.parse_args()
    report = audit(a.law,a.input)
    if a.restart is not None:
        report["restart_exact_transitions"] = audit_restart(a.restart)
    M["S"]["write"](a.report,report)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
