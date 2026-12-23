"""Independently replay completed Item 04 gates, including negative results."""
from time import perf_counter
import resource
import sys

import numpy as np

from tdcii_budget_data import archive, read, require, sha
from tdcii_item04_controls import verify_lc2_physical, verify_mixture
from tdcii_item04_grid import audit_lc1_lc4, fixed_probes, independent_density, lc1_nodes
from tdcii_item04_physical import Physical
from tdcii_item04_verify_stats import risk, lc3
from tdcii_risk_physical import atomic_json

STAGES = ("risk", "lc1", "lc2", "lc3", "lc4")


def close(a, b, tolerance, label):
    lhs, rhs = np.asarray(a), np.asarray(b)
    require(lhs.shape == rhs.shape, f"Wrong shape in {label}")
    np.testing.assert_allclose(lhs, rhs, atol=tolerance, rtol=0., err_msg=label)
    return float(np.max(abs(lhs-rhs))) if lhs.size else 0.


def sequence(root, reg, marker):
    stages = {}
    sealed = False
    for stage in STAGES:
        row = marker(root, stage, reg)
        require(not sealed or row is None, f"Unexpected evidence beyond the stop point: {stage}")
        if row is None or not row["passed"]:
            sealed = True
        if row is not None:
            stages[stage] = row
    require(bool(stages), "No completed confirmation stage to verify")
    if not all(row["passed"] for row in stages.values()):
        stop = next(stage for stage, row in stages.items() if not row["passed"])
        later = {"risk":["probe-physical.npz","lc1-values.npz"],
                 "lc1":["lc2-mixture.npz","lc2-physical.npz"],
                 "lc2":["lc3-physical.npz","lc3-scores.npz"],
                 "lc3":["lc4-grids.npz"], "lc4":[]}
        for key in STAGES[STAGES.index(stop):]:
            require(not any((root / x).exists() for x in later[key]),
                    f"A later input exists after {stop} failed")
    return stages


def audit_lc1(output, cfg, observations, model, lc1):
    """Recompute the LC1 normalized production density and every numerical verdict."""
    start = perf_counter()
    grid = cfg["grid"]
    ref = independent_density()
    path = output/lc1["archive"]["path"]
    require(sha(path)==lc1["archive"]["sha256"], "Changed LC1 array archive")
    terms = []
    with np.load(path,allow_pickle=False) as p:
        for k, anchor, y, bounds in fixed_probes(cfg,observations,model):
            prefix = f"center-{k}"
            points = lc1_nodes(grid,anchor,bounds,model.direction)
            np.testing.assert_array_equal(points,p[f"{prefix}/theta"])
            np.testing.assert_array_equal(y,p[f"{prefix}/observations"])
            values = p[f"{prefix}/values"]
            ref_values = np.stack([ref.at(t,y)[:,1:] for t in points])
            require(np.isfinite(values[...,0]).all(), "Missing clean LC1 density")
            gap = float(np.max(abs(ref_values-values[...,0])))
            require(gap <= grid["analytic_replay_abs"],"Independent LC1 density mismatch")
            for i, law in enumerate(("G","P")):
                for j,seed in enumerate(model.seeds):
                    row = next(r for r in lc1["rows"] if (r["center"],r["law"],r["seed"])==(k,law,seed))
                    v=values[:,i,j]
                    finite=np.isfinite(v).all(axis=1)
                    n=int(finite.sum())
                    passed=False
                    if n:
                        a=v[finite]
                        strict_gap=np.abs(a[:,1]-a[:,2]).max()
                        final_gap=np.abs(a[:,2]-a[:,3]).max()
                        clean_gap=np.abs(a[:,0]-a[:,2]).max()
                        e=a[:,0]-a[:,1]
                        limits=(np.abs(a[:,4:6]).max(),strict_gap,final_gap,clean_gap)
                        passed=bool(n==len(a) and n==len(v) and e.max()-e.min() <= grid["lc1_pair_range"]
                                    and max(limits) < grid["refine_terminal"])
                    require(row["passed"]==passed and row["finite_nodes"]==n and row["nodes"]==len(v),
                            "Independent LC1 equivalence decision differs")
                    terms.append(dict(center=k,law=law,seed=int(seed),nodes=len(v),valid=n,passed=passed,
                                      independent_clean_density_max_nat=gap))
    decision=bool(terms and all(row["passed"] for row in terms))
    require(decision==lc1["passed"],"Independent LC1 overall result differs")
    return dict(passed=decision,rows=terms,wall_seconds=perf_counter()-start)


def replay_lc3(root, cfg, panel, oracle, flow_info):
    """Rebuild every fixed-y derivative and the independently selected PF witness."""
    a = archive(root/"lc3-scores.npz")
    model_gradients = np.concatenate((panel["direction_base_score"][...,None,:],
                                      panel["direction_candidate_score"]), axis=-2)
    np.testing.assert_array_equal(model_gradients,a["analytic"])
    flows = archive(root/"lc3-pf-witnesses.npz")
    steps = np.asarray(cfg["lc3"]["steps"])
    fd_gap = pf_gap = 0.
    buffers = []
    terminal_ok = True
    for i,(p,y) in enumerate(zip(panel["theta"],panel["obs"],strict=True)):
        tag = f"center-{i}"
        flat = y.reshape(-1,60)
        witness = flows[f"{tag}/values"]
        ix = flows[f"{tag}/indices"]
        cov = oracle.kernel.evaluate(p)[0]
        z = np.linalg.solve(np.linalg.cholesky(cov),flat.T).T.reshape(y.shape)
        max_index = np.argmax(np.sum(z**2,axis=2),axis=0)
        np.testing.assert_array_equal(ix,np.stack((np.zeros(2,dtype=int),max_index)))
        np.testing.assert_array_equal(flows[f"{tag}/observations"],y[ix,np.arange(2)])
        np.testing.assert_array_equal(flows[f"{tag}/theta"],p)
        for s,h in enumerate(steps):
            for d,axis in enumerate(panel["directions"]):
                vals = [oracle.at(p+sign*h*axis,flat) for sign in (-1,1)]
                expected = ((vals[1]-vals[0])/(2*h)).reshape(*y.shape[:2],3)
                fd_gap = max(fd_gap, close(expected,a["finite"][s,i,...,d],1e-8,"LC3 independent half/full step"))
                for endpoint in range(2):
                    reduced = vals[endpoint].reshape(*y.shape[:2],3)[ix,np.arange(2),1:]
                    pf_gap = max(pf_gap,close(reduced,witness[s,d,endpoint,...,0],1e-9,"LC3 PF witness"))
        differences = (witness[:,:,1,...,:4]-witness[:,:,0,...,:4])/(2*steps[:,None,None,None,None,None])
        buffers.append(np.max(abs(differences[...,1:]-differences[...,:1]),axis=(0,2,5)).transpose(1,2,0))
        terminal_ok &= bool(abs(witness[...,4]).max() < cfg["grid"]["refine_terminal"])
    buffers = np.stack(buffers)
    close(buffers,a["ode_buffer"],1e-10,"LC3 PF derived buffer")
    require((terminal_ok and buffers.max() <= cfg["lc3"]["numerical_budget"]) == flow_info["passed"],
            "LC3 PF witness decision differs")
    score, _ = lc3(cfg,a,buffers)
    score["passed"] &= terminal_ok
    return score, dict(fd_gap=fd_gap, pf_analytic_gap=pf_gap, max_buffer=float(buffers.max()),
                       terminal_passed=terminal_ok)


def verify(root,cfg,reg,histories,digest,marker):
    from tdcii_item04_verify_physical import audit_physical

    tick = perf_counter()
    gates = sequence(root,reg,marker)
    roles = [role for stage,role in (("risk","risk"),("lc1","probe"),("lc3","lc3")) if stage in gates]
    protocol = reg["protocol_sha256"]
    checked = {"physical_panels":audit_physical(root,cfg,protocol,histories,roles)}
    checked["risk_physical"], _ = risk(cfg,archive(root/"risk-physical.npz"))
    close([r["upper"] for r in checked["risk_physical"]["strata"]],
          [r["upper"] for r in gates["risk"]["physical"]["strata"]],1e-9,"risk percentiles")
    checked["risk_mixture"] = verify_mixture(root,cfg,protocol,"risk_mixture")
    outcomes = {"risk": checked["risk_physical"]["passed"] and checked["risk_mixture"]["passed"]}
    if "lc1" in gates:
        probe = archive(root/"probe-physical.npz")
        production = Physical(cfg).model
        checked["lc1"] = audit_lc1(root,cfg,probe,production,gates["lc1"])
        outcomes["lc1"] = checked["lc1"]["passed"]
    if "lc2" in gates:
        oracle = independent_density()
        checked["lc2_gaussian"] = verify_lc2_physical(
            root,cfg,protocol,probe["theta"],probe["obs"][:,:,0,:],probe["directions"],oracle)
        checked["lc2_mixture"] = verify_mixture(root,cfg,protocol,"lc2_mixture")
        outcomes["lc2"] = checked["lc2_gaussian"]["passed"] and checked["lc2_mixture"]["passed"]
    if "lc3" in gates:
        data = archive(root/"lc3-physical.npz")
        checked["lc3"], checked["lc3_fd_pf"] = replay_lc3(root,cfg,data,oracle,gates["lc3"]["pf"])
        _, arrays = lc3(cfg,archive(root/"lc3-scores.npz"),archive(root/"lc3-scores.npz")["ode_buffer"])
        close(arrays["mean"],gates["lc3"]["mean"],1e-12,"LC3 means")
        close(arrays["buffered_halfwidth"],gates["lc3"]["width"],1e-12,"LC3 half widths")
        np.testing.assert_array_equal(arrays["gates"],gates["lc3"]["gate"])
        outcomes["lc3"] = checked["lc3"]["passed"]
    if "lc4" in gates:
        checked["lc4"] = audit_lc1_lc4(root,cfg,probe,production,gates["lc1"],gates["lc4"])
        outcomes["lc4"] = checked["lc4"]["passed"]
    require(outcomes == {name: row["passed"] for name,row in gates.items()}, "Independent gate outcome differs")
    paths = {"registration.json", *(f"{k}-receipt.json" for k in gates)}
    for stage in gates.values():
        paths.update(stage["artifacts"])
    code = [__file__,__file__.replace("tdcii_item04_verify.py","tdcii_item04_verify_physical.py")]
    receipt = dict(verification_completed=True, protocol_sha256=protocol, item_05_started=False,
                   sampling=reg["sampling"], stage_outcomes=outcomes, results=checked,
                   verified_sha256={key:digest(root/key) for key in sorted(paths)},
                   independent_implementation_sha256={f.split("/")[-1]:digest(f) for f in code},
                   elapsed_seconds=perf_counter()-tick, peak_rss_gib=memory_gib())
    atomic_json(root/"independent-verification.json",receipt)
    print(f"Item 04 independent gates: {outcomes}",flush=True)


def memory_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform=="darwin" else 2**20)


def decide(root,cfg,reg,histories,digest,marker):
    checked = read(root/"independent-verification.json")
    primary = sequence(root,reg,marker)
    require(checked["verification_completed"] and checked["protocol_sha256"] == reg["protocol_sha256"]
            and checked["sampling"] == reg["sampling"] and not checked["item_05_started"]
            and checked["stage_outcomes"] == {key:value["passed"] for key,value in primary.items()},
            "Independent acceptance is missing or inconsistent")
    for key,value in checked["verified_sha256"].items():
        require(digest(root / key) == value, f"Evidence altered after independent replay: {key}")
    outcomes = checked["stage_outcomes"]
    full = list(outcomes) == list(STAGES)
    elapsed = sum(x["elapsed_seconds"] for x in primary.values()) + checked["elapsed_seconds"]
    pairs = sum(x["header"]["pairs"] for x in checked["results"]["physical_panels"]["roles"].values())
    scope = cfg["cost"]
    within_budget = (pairs <= scope["physical_pairs_max"] and elapsed <= scope["development_wall_seconds"]
                     and checked["peak_rss_gib"] <= scope["peak_rss_gib"])
    eligible = full and all(outcomes.values()) and within_budget
    result = dict(eligible_for_item_05=eligible, item_05_started=False, item_04_completed=full or not all(outcomes.values()),
                  protocol_commit=reg["protocol_commit"], protocol_sha256=reg["protocol_sha256"],
                  independent_receipt_sha256=digest(root/"independent-verification.json"), stage_outcomes=outcomes,
                  sealed_stages=[stage for stage in STAGES if stage not in outcomes],
                  sampling=reg["sampling"], resource_gate=within_budget, physical_pairs=pairs,
                  elapsed_seconds=elapsed, independent_peak_rss_gib=checked["peak_rss_gib"])
    atomic_json(root/"decision.json",result)
    print(f"Item 04 verification finished. Item 05 eligibility: {eligible}", flush=True)
