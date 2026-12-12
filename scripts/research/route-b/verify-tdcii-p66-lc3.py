#!/usr/bin/env python3
"""Plan the independent confirmation cohort and verify LC3 estimates from archived draws."""
import argparse
from hashlib import file_digest
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal, nct, norm, t

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc3.json"
RESULTS = ROOT/"results/research/route-b"
RUNNER = Path(__file__).with_name("audit-tdcii-p66-lc3.py")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def contract(out, cfg):
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
    order = np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    left = block_diag(XYZ_BASIS,-XYZ_BASIS)
    transform = block_diag(*([left]*10))[:,np.argsort(order)]
    archive = out/"simulator.npz"
    if not archive.is_file():
        archive = out/"simulator-moments.npz"
    with np.load(archive, allow_pickle=False) as f:
        center = transform @ f["center_cov"].sum(axis=1) @ transform.T
        oracle = transform @ f["stencil_cov"] @ transform.T
        stencils = f["stencil"]
    with np.load(out/"models.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["stencil"],stencils)
        means = np.concatenate((np.zeros_like(f["mean"][...,:1,:]),f["mean"]),axis=-2)
        cov = np.concatenate((oracle[...,None,:,:],f["cov"]),axis=-3)
    registry = RESULTS/"p66-tdcii-truth-grid/registry.json"
    if digest(registry)!=cfg["grid_registry_sha256"]:
        raise ValueError("Changed LC2 grid")
    grid=read(registry)
    truth=np.asarray(grid["truth"])
    lc2=read(CONFIG.with_name("tdcii-p66-lc2.json"))
    directions=[]
    for name in cfg["direction_names"]:
        v=np.zeros_like(truth)
        for key,value in lc2["directions"][name].items():
            v[int(key)]=value-truth[int(key)]
        directions.append(v)
    vectors=dict(zip(cfg["direction_names"], directions, strict=True))
    expected_centers=[truth if name is None else truth+frac*vectors[name] for _,name,frac in cfg["centers"]]
    expected=np.asarray(expected_centers)[:,None,None,None,:]+np.asarray(directions)[None,:,None,None,:]*(
        cfg["h"]*np.asarray(cfg["finite_difference_levels"])[:,None]*np.array([-1,1])[None,:])[None,None,:,:,None]
    np.testing.assert_allclose(stencils,expected,rtol=0,atol=1e-15)
    return center, means, cov


def scores(loglike, cfg):
    # direction, level, sign, model, law, realization
    scale = 2*cfg["h"]*np.asarray(cfg["finite_difference_levels"])
    return (loglike[:,:,1]-loglike[:,:,0])/scale[None,:,None,None,None]


def effects(d):
    center = d[..., :4,:,:]
    return np.concatenate((center,center[...,1:4,:,:]-center[...,:1,:,:]),axis=-3)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load(out, stage, cfg):
    inst = read(out/f"{stage}-cohort.json")
    name = out/f"{stage}.npz"
    require(inst["namespace"]==cfg[f"{stage}_namespace"] and inst["component_stream_ids"]==cfg["component_stream_ids"],
            "Random streams differ")
    for key,path in (("config_sha256",CONFIG),("archive_sha256",name),("runner_sha256",RUNNER),
                     ("models_sha256",out/"models.npz")):
        require(inst[key] == digest(path), f"Changed cohort binding: {key}")
    require(inst["simulator_sha256"]==read(out/"simulator.json")["archive_sha256"],
            "Changed cohort simulator provenance")
    with np.load(name, allow_pickle=False) as f:
        cohorts = []
        for ci,n in enumerate(inst["counts"]):
            state, loglike = f[f"states_{ci}"],f[f"loglike_{ci}"]
            require(state.shape==(2,n,60) and loglike.shape==(3,2,2,6,2,n), "Cohort dimension")
            require(np.isfinite(state).all() and np.isfinite(loglike).all(), "Non-finite cohort")
            cohorts.append((state,loglike))
    return inst, cohorts


def count_plan(out,cfg):
    pilot, cohorts = load(out,"pilot",cfg)
    require(pilot["counts"]==[cfg["pilot_n"]]*len(cfg["centers"]),"Pilot counts changed")
    m = len(cfg["centers"])*len(cfg["direction_names"])*2*len(cfg["statistics"])
    critical = float(t.ppf(1-cfg["alpha_family"]/(2*m), cfg["pilot_n"]-1))
    floor, cap, step = (cfg[x] for x in ("confirmation_min_n","confirmation_cap_n","round_confirmation_to"))
    rows = []
    for _,loglike in cohorts:
        s = effects(scores(loglike,cfg)[:,1])
        sd = s.std(axis=-1,ddof=1)
        worst = float(sd.max())
        precision = (critical*worst/cfg["preferred_halfwidth"])**2
        power = ((critical+norm.ppf(cfg["planning_power"]))*worst/cfg["minimum_effect_nat_per_u"])**2
        raw = max(floor,step*ceil(max(precision,power)/step))
        rows.append({"requested_n":raw,"registered_n":min(raw,cap),"cap_reached":raw>cap,
                     "precision_n_unrounded":float(precision),"power_n_unrounded":float(power),
                     "pilot_sd":sd.tolist(),"pilot_mean":s.mean(axis=-1).tolist()})
    return {"config_sha256":digest(CONFIG),"pilot_sha256":digest(out/"pilot.npz"),
            "confirmation_namespace":cfg["confirmation_namespace"],"family_size":m,
            "planning_critical":critical,"counts":[r["registered_n"] for r in rows],"conditions":rows,
            "rule":"Use only pilot SDs for worst-case precision/power planning, then round up and cap once."}


def average_direct_density(covariance, mean, generating_covariance):
    # Scale in fixed coordinates and evaluate expected quadratic terms under zero mean.
    scale = np.sqrt(np.diag(covariance))
    normalized = (covariance+covariance.T)/2 / scale[:,None] / scale[None,:]
    matrix = generating_covariance / scale[:,None] / scale[None,:]
    mean = mean/scale
    quadratic = np.trace(np.linalg.solve(normalized,matrix)) + mean@np.linalg.solve(normalized,mean)
    return -.5*(len(scale)*np.log(2*np.pi)+2*np.log(scale).sum()+np.linalg.slogdet(normalized)[1]+quadratic)


def verify_cohort(cfg, stage, cohorts, means, cov):
    worst = 0.
    for ci,(state,saved) in enumerate(cohorts):
        for address in np.ndindex(saved.shape[:-2]):
            c = cov[(ci,*address)]
            m = means[(ci,*address)]
            scales = np.sqrt(np.diag(c))
            matrix = (c+c.T)/2/scales[:,None]/scales[None,:]
            model = multivariate_normal(mean=m/scales,cov=matrix)
            value = model.logpdf(state/scales)-np.log(scales).sum()
            worst = max(worst,float(np.max(np.abs(value-saved[address]))))
    require(worst <= cfg["oracle_normalization_abs_nat"],f"{stage} independent density error {worst}")
    return worst


def report(out,cfg):
    start=perf_counter()
    require(cfg["pilot_namespace"]!=cfg["confirmation_namespace"],"Dependent confirmation streams")
    plan = read(out/"confirmation-plan.json")
    require(plan==count_plan(out,cfg),"Confirmation plan changed after the pilot")
    pilot, dev = load(out,"pilot",cfg)
    receipt, confirm = load(out,"confirmation",cfg)
    require(plan["counts"]==receipt["counts"],"Confirm N changed")
    moments_path = out/"simulator-moments.npz"
    if moments_path.is_file():
        require(digest(moments_path)==read(out/"simulator.json")["moments_archive_sha256"],"Changed compact oracle")
    for name in ("simulator","models"):
        identity = read(out/f"{name}.json")
        expected_runner = {digest(RUNNER), "7b714b860c0bb0123521ff6728902751ee795e8256e9f31c9a64115ac07eb0ce"}
        require(identity["config_sha256"]==digest(CONFIG) and identity["runner_sha256"] in expected_runner
                and (not (out/f"{name}.npz").exists() and name == "simulator" and moments_path.is_file()
                     or identity["archive_sha256"]==digest(out/f"{name}.npz")),f"Changed {name} archive")
    identity=read(out/"simulator.json")
    require(max([identity["band_covariance_relative_max"],*identity["lc2_overlap_errors"].values()])
            <=cfg["component_moment_relative_max"],"Generator moments inconsistent with LC2")
    registry = read(RESULTS/"p66-tdcii-truth-grid/registry.json")
    models = read(out/"models.json")
    require(models["columns"]==["A_matched","B0_strict","B1_strict","B0_medium","B1_medium"],"Model order")
    for key,target in zip(("G-B-linear","G-B-linear-seed2"),models["targets"],strict=True):
        binding=registry["bindings"][key]
        require(target["weights"]==binding["actual_weights"]
                and target["whitening_sha256"]==binding["contract"]["whitening_sha256"]
                and target["target_receipt_sha256"]==binding["receipt_sha256"],"Frozen B identity")
    center, means, cov = contract(out,cfg)
    recheck={stage:verify_cohort(cfg,stage,cohorts,means,cov) for stage,cohorts in (("pilot",dev),("confirmation",confirm))}
    # Matched G and P have the same first two moments. A normalized Gaussian
    # log density is quadratic, so its expected score is equal under both.
    analytic = np.empty(means.shape[:-1])
    for where in np.ndindex(analytic.shape):
        analytic[where] = average_direct_density(cov[where],means[where],center[where[0]])
    oracle_score = []
    for li,level in enumerate(cfg["finite_difference_levels"]):
        d = (analytic[:,:,li,1]-analytic[:,:,li,0])/(2*cfg["h"]*level)
        oracle_score.append(d)
    analytic = np.stack(oracle_score,axis=2)
    rows = []
    max_ode = max_step = 0.
    for ci, ((_,log_l),(_,pilot_l)) in enumerate(zip(confirm,dev,strict=True)):
        data, pilot_data=scores(log_l,cfg),scores(pilot_l,cfg)
        primary = effects(data[:,1])
        initial = effects(pilot_data[:,1])
        n = primary.shape[-1]
        df = n-1
        critical=float(t.ppf(1-cfg["alpha_family"]/(2*plan["family_size"]),df))
        d_lo = effects(data[:,0])
        fd = np.max(np.abs(primary-d_lo),axis=-1)
        fd_pilot = np.max(np.abs(initial-effects(pilot_data[:,0])),axis=-1)
        ode = np.zeros_like(fd)
        ode_pilot = np.zeros_like(fd)
        ode[:,2:4] = np.max(np.abs(data[:,:,2:4]-data[:,:,4:6]),axis=(1,-1))
        ode_pilot[:,2:4] = np.max(np.abs(pilot_data[:,:,2:4]-pilot_data[:,:,4:6]),axis=(1,-1))
        ode[:,5:7] = ode[:,2:4]
        ode_pilot[:,5:7] = ode_pilot[:,2:4]
        fd=np.maximum(fd,fd_pilot)
        ode=np.maximum(ode,ode_pilot)
        raw = analytic[ci,:,1]
        coarse = analytic[ci,:,0]
        expected = np.concatenate((raw[:,:4],raw[:,1:4]-raw[:,:1]),axis=1)
        expected_coarse = np.concatenate((coarse[:,:4],coarse[:,1:4]-coarse[:,:1]),axis=1)
        fd=np.maximum(fd,np.abs(expected-expected_coarse)[...,None])
        model_ode=np.abs(raw[:,2:4]-raw[:,4:6])
        analytic_ode = np.concatenate((np.zeros((len(raw),2)),model_ode,np.zeros((len(raw),1)),model_ode),axis=1)
        ode=np.maximum(ode,analytic_ode[...,None])
        max_step=max(max_step,float(fd.max()))
        max_ode=max(max_ode,float(ode.max()))
        for di,direction in enumerate(cfg["direction_names"]):
            for mi,method in enumerate(cfg["statistics"]):
                for li,law in enumerate("GP"):
                    sample=primary[di,mi,li]
                    value=float(sample.mean())
                    sd=float(sample.std(ddof=1))
                    se=sd/np.sqrt(n)
                    width=float(critical*se)
                    num_fd,num_ode=float(fd[di,mi,li]),float(ode[di,mi,li])
                    low,high=value-width-num_fd-num_ode,value+width+num_fd+num_ode
                    rate=cfg["minimum_effect_nat_per_u"]
                    if se>0:
                        nc=rate/se
                        power=float(nct.sf(critical,df,nc)+nct.cdf(-critical,df,nc))
                    else:
                        power=1.
                    budget_ok=num_fd<=cfg["max_step_error"] and num_ode<=cfg["max_ode_error"]
                    a=cfg["equivalence_abs"]
                    precision_ok=width+num_fd+num_ode<=cfg["preferred_halfwidth"]
                    enough=power>=cfg["planning_power"] and precision_ok
                    if not budget_ok:
                        status="numerical_budget_failed"
                    elif low>a or high< -a:
                        status="failed_material_shift"
                    elif low>=-a and high<=a and enough:
                        status="passed_equivalent"
                    else:
                        status="insufficient_evidence"
                    pilot_mean=float(initial[di,mi,li].mean())
                    rows.append({"condition":cfg["centers"][ci][0],"direction":direction,"method":method,"law":law,
                        "n":n,"mean":value,"sd":sd,"mcse":float(se),"critical":critical,
                        "simultaneous_ci_with_numerical_buffer":[float(low),float(high)],
                        "halfwidth_without_numerical_buffer":width,"precision_ok":bool(precision_ok),
                        "two_sided_power_at_minimum_effect":power,"max_h_vs_half":num_fd,
                        "max_strict_vs_tighter":num_ode,"status":status,"pilot_mean":pilot_mean,
                        "pilot_confirmation_sign_agreement":bool(pilot_mean*value>0),
                        "analytic_expected_finite_difference":float(expected[di,mi])})
    groups = {}
    for row in rows:
        method = row["method"]
        state = row["status"]
        counts = groups.setdefault(method,{})
        counts[state] = counts.get(state,0)+1
    simulator_data = "simulator-moments.npz" if moments_path.is_file() else "simulator.npz"
    evidence={name:digest(out/name) for name in (
        simulator_data,"simulator.json","models.npz","models.json","pilot.npz","pilot-cohort.json",
        "confirmation-plan.json","confirmation.npz","confirmation-cohort.json")}
    return {"schema":"p66-tdcii-lc3-results-v1","config_sha256":digest(CONFIG),
            "verifier_sha256":digest(Path(__file__)),"evidence_sha256":evidence,
            "family_size":plan["family_size"],"pilot_counts":pilot["counts"],
            "confirmation_counts":receipt["counts"],"numerical_errors":recheck,
            "max_step_difference":max_step,"max_solver_difference":max_ode,"status_counts":groups,
            "rows":rows,
            "analytical_comparison":"Exact expected finite-difference for Gaussian models under shared G/P first two moments, also for P moment comparator",
            "scope":"Projected physical draws, fixed source catalogue, two-day equal-arm TD",
            "wall_seconds":perf_counter()-start,"sampling_paused":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","verify"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    cfg=read(CONFIG)
    if not cfg["sampling_paused"] or cfg["locked_test_access"]:
        raise ValueError("Unexpected LC3 scope")
    if args.stage=="plan":
        plan=count_plan(args.out,cfg)
        write(args.out/"confirmation-plan.json",plan)
        print(plan["counts"],[r["requested_n"] for r in plan["conditions"]])
    else:
        data=report(args.out,cfg)
        write(args.receipt or args.out/"verification.json",data)
        print(json.dumps({k:data[k] for k in (
            "family_size","confirmation_counts","max_step_difference","max_solver_difference","status_counts"
        )},indent=2))


if __name__=="__main__":
    main()
