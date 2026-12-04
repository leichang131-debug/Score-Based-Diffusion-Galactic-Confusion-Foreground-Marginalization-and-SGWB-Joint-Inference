#!/usr/bin/env python3
"""Generate and qualify both split-isolated P6 PN likelihoods."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from sgwb_diffusion.data.tdcii_p6_contract import build_registry, verify_file
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_ensemble import population_ensemble
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PN = runpy.run_path(str(HERE / "run-tdcii-p6-pn.py"))
CFG = ROOT / "configs/research/route-b/tdcii-p6-pn-training.json"
digest = PN["digest"]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checked_config():
    cfg = json.loads(CFG.read_bytes())
    if (digest(PN["PLAN"]) != cfg["p6_1_sha256"] or digest(
            ROOT/"results/research/route-b/p6-tdcii-pn/acceptance.json") != cfg["p6_3_receipt_sha256"]):
        raise ValueError("Changed PN prerequisite")
    return cfg


def cohort_foreground(ctx, draws, theta):
    from Triangle.TDIFly import TDIFlyGB

    _, _, layout, _, driver, orbit, _, rows, _, engine, pilot, _, hubble = ctx
    _, fresh, _, paths, _ = PN["P5"]["inputs"]()
    h = PN["P5"]["FRESH"]
    calibration = h["read"](h["CALIBRATION"], fresh["calibration_sha256"])
    with np.load(paths[2], allow_pickle=False) as cache, np.load(
            ROOT/fresh["convergence_archive_path"], allow_pickle=False) as source:
        edges = cache["band_edges_hz"]
        power = source["recommended_uncut_band_power"]
        ref = cache["reference_frequency_hz"].item()
        band_slots = cache["populated_band_indices"]
    bands = frequency_band_indices(rows[:, 1], edges)
    if not np.array_equal(np.unique(bands), band_slots):
        raise ValueError("Changed source band support")
    weights = np.array([controlled_band_weights(t[2:6], edges, power,
                                                calibration["parameter_box_code"], hubble, ref)[bands]
                        for t in theta])
    basis = np.equal(band_slots[:, None], bands[None]).astype(float)
    weights = np.concatenate((weights, basis))
    keys = [[(r["stream_keys"]["foreground_phase"], r["stream_keys"]["foreground_gaussian"])]
            for r in draws]
    # Basis rows retain moments only. Their random waveform draws are discarded.
    keys += [[([2606491, 21, int(b), 0], [2606492, 22, int(b), 0])] for b in band_slots]
    links = xyz2_p_strings()
    def make(grid, sparse):
        return TDIFlyGB(orbit, links, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])
    values, csd, moments = population_ensemble(make, rows, weights, layout, driver.time_tcb_s,
        engine, keys, np.empty(0, dtype=int), full_pseudo=True)
    wp = np.array([item["pseudo_blocks"] for item in moments])
    blocks = PN["real_from_complex"](csd, wp)
    basis_blocks = blocks[len(draws):]
    reconstructed = np.einsum("ab,bdfij->adfij", np.array([
        controlled_band_weights(t[2:6],edges,power,calibration["parameter_box_code"],hubble,ref)[band_slots]**2
        for t in theta]), basis_blocks)
    err = np.max(np.abs(reconstructed-blocks[:len(theta)]))/np.max(np.abs(blocks[:len(theta)]))
    if err > 1e-10:
        raise ValueError(f"Band basis did not reproduce physical foreground covariances: {err}")
    return values[1, :len(draws), 0], dict(edges=edges, catalogue_band_power=power, band_slots=band_slots,
        band_real_blocks=basis_blocks, hubble=hubble, foreground_reference_hz=ref), float(err)


def stationary_tables(ctx):
    _, _, _, _, driver, orbit, _, _, _, _, _, pair, _ = ctx
    n = len(driver.time_tcb_s)
    dt = driver.cadence_s
    f = np.fft.rfftfreq(n, dt)[1:-1]
    nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    nlon = pair["sky_quadrature"]["longitude_nodes"]
    sky = [(2*np.pi*i/nlon, np.arcsin(x), w/(2*nlon))
           for i in range(nlon) for x,w in zip(nodes,weights)]
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit, driver.time_tcb_s[0], n*dt), f, sky)
    return f, tables["response"], tables["acc_transfer"]


def generate(output, cfg):
    start = perf_counter()
    ctx = PN["load_context"]()
    _, plan, layout, frequency, driver, _, _, _, _, _, _, _, hubble = ctx
    draws = [r for r in build_registry(plan)["observations"] if r["role"] in ("pn_train", "pn_validation")]
    train_count = cfg["train_count"]
    if (sum(r["role"]=="pn_train" for r in draws)!=train_count
            or len(draws)-train_count!=cfg["validation_count"]):
        raise ValueError("Wrong frozen PN cohorts")
    bounds = np.asarray(plan["prior"]["bounds_code"])
    theta = np.stack([np.random.default_rng(np.random.SeedSequence(r["stream_keys"]["theta"]))
                      .uniform(*bounds.T) for r in draws])
    fg, basis, source_error = cohort_foreground(ctx, draws, theta)
    f, response, acc = stationary_tables(ctx)
    dt, nt = driver.cadence_s, len(driver.time_tcb_s)
    shape = (2, layout["raw_samples_per_segment"],3)
    fixed, random, heldout, closure = [], [], [], 0.
    scenarios = plan["modulation"]["scenarios"]
    for i, (row, t) in enumerate(zip(draws,theta)):
        keys = row["stream_keys"]
        _, ast, sw = spectrum_components(f,t)
        psds = {"ACC":acc*(t[0]*1e-15)**2, "AST":sgwb_xyz_psd(f,ast,response,hubble),
                "SW":sgwb_xyz_psd(f,sw,response,hubble)}
        common = fg[i] + sum(tdcii_spectra(draw_stationary_xyz(
            np.random.default_rng(np.random.SeedSequence(keys[key])), psd, nt, dt).reshape(shape),layout).fft_xyz
            for key,psd in psds.items())
        oms, _, _, _ = PN["sample_oms"](row,driver,t,scenarios,layout)
        fixed.append(common+oms["fixed"])
        random.append(common+oms["random"])
        if row["role"]=="pn_validation":
            heldout.append(common+oms["heldout"])
        gap = (random[-1]-fixed[-1])-(oms["random"]-oms["fixed"])
        closure = max(closure, float(np.max(np.abs(gap))/np.max(np.abs(random[-1]))))
        if (i+1)%16==0:
            print(f"PN cohorts {i+1}/{len(draws)} realized",flush=True)
    if closure > plan["acceptance"]["component_closure_relative_max"]:
        raise ValueError("PN cohort component closure failed")
    output.mkdir(parents=True,exist_ok=False)
    for split, sl in (("train",slice(None,train_count)),("validation",slice(train_count,None))):
        subset = draws[sl]
        ids = np.array([r["id"] for r in subset])
        arrays = {"fixed":np.asarray(fixed)[sl],"random":np.asarray(random)[sl]}
        if split=="validation":
            arrays["heldout"] = np.asarray(heldout)
        for name, arr in arrays.items():
            np.savez_compressed(output/f"{split}-{name}.npz",fft_xyz=arr,frequency_hz=frequency,ids=ids)
        np.savez_compressed(output/f"{split}-conditions.npz",theta=theta[sl],ids=ids)
    np.savez_compressed(output/"reference-inputs.npz",**basis,
                        positive_frequency_hz=f,response=response,acc_transfer=acc)
    receipt = {"status":"generated", "config_sha256":digest(CFG), "p6_1_sha256":cfg["p6_1_sha256"],
               "train_ids":[r["id"] for r in draws[:train_count]],
               "validation_ids":[r["id"] for r in draws[train_count:]],
               "cohort_seed_namespaces":{role:plan["cohorts"][role]["namespace"] for role in ("pn_train","pn_validation")},
               "source_basis_relative_error":source_error,"component_closure_relative":closure,
               "p5_locked_read":False,"outputs":{p.name:digest(p) for p in output.glob("*.npz")},
               "generation_source_sha256":digest(Path(__file__)), "wall_seconds":perf_counter()-start}
    dump(output/"generation.json",receipt)
    print("PN physical cohort archive written",flush=True)


def checked_arrays(cohort, receipt, name, fields):
    path = cohort/name
    with path.open("rb") as stream:
        from hashlib import file_digest
        if file_digest(stream,"sha256").hexdigest()!=receipt["outputs"][name]:
            raise ValueError(f"Changed input file {name}")
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as archive:
            if fields is not None and set(archive.files)!=set(fields):
                raise ValueError(f"Unexpected fields in {name}")
            return {field:archive[field] for field in archive.files}


def observation_only(cohort, receipt, split, law, frequency):
    if split not in ("train","validation") or law not in ("fixed","random","heldout"):
        raise ValueError("Unregistered PN role or law")
    if law=="heldout" and split!="validation":
        raise ValueError("Held-out strength is unavailable to training")
    d = checked_arrays(cohort,receipt,f"{split}-{law}.npz",("fft_xyz","frequency_hz","ids"))
    np.testing.assert_array_equal(d["ids"],receipt[f"{split}_ids"])
    np.testing.assert_array_equal(d["frequency_hz"],frequency)
    shape = (len(d["ids"]),2,len(frequency),3)
    if d["fft_xyz"].shape!=shape or d["fft_xyz"].dtype!=np.complex128 or not np.isfinite(d["fft_xyz"]).all():
        raise ValueError("Invalid observation-only PN coefficients")
    return d["fft_xyz"]


def condition_only(cohort,receipt,split,bounds):
    d = checked_arrays(cohort,receipt,f"{split}-conditions.npz",("theta","ids"))
    np.testing.assert_array_equal(d["ids"],receipt[f"{split}_ids"])
    theta = d["theta"]
    if (theta.shape!=(len(d["ids"]),10) or not np.isfinite(theta).all()
            or np.any(theta<bounds[:,0]) or np.any(theta>bounds[:,1])):
        raise ValueError("Invalid PN condition table")
    return theta


def evaluate_prepared(target, packed, law, theta, white, schedule, params, bind, settings, cache,
                      *, network_theta=None, normalized_check=False):
    from sgwb_diffusion.likelihoods.probability_flow import evaluate_corrected_likelihood, standard_normal_logpdf
    from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore

    key = (law,tuple(theta))
    begin = perf_counter()
    if key not in cache:
        cache[key] = target.prepare(theta,law,white,schedule)
    ref = cache[key]
    q = params.code_to_network(theta if network_theta is None else network_theta)
    result = evaluate_corrected_likelihood(white.apply(packed),ref,CorrectedScore(ref,bind(q)),schedule,
        standard_normal_logpdf,settings,log_abs_det=white.log_abs_det,check_integral_identity=normalized_check)
    return {"log_g":result.log_g,"log_r":result.log_r,"log_b":result.log_b,"nfe":result.flow.nfe,
            "integral_identity_abs_nat":None if not normalized_check else abs(
                result.flow.integral_identity_logpdf-result.flow.model_logpdf),
            "wall_seconds":perf_counter()-begin}


def interval(values):
    from scipy.stats import t
    v = np.asarray(values)
    m = v.mean()
    d = t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return {"n":len(v),"mean":float(m),"interval95":[float(m-d),float(m+d)]}


def qualify(cohort, output, cfg):
    from dataclasses import replace
    from hashlib import sha256
    import jax
    from sgwb_diffusion.data.route_b_features import pack_xyz
    from sgwb_diffusion.data.route_b_whitening import fit_whitening
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
    from sgwb_diffusion.likelihoods.tdcii_pn_reference import PNConditionalReference
    from sgwb_diffusion.models.conditional_affine import (
        VPConditionalAffineResidual, VPLinearControl, VPNonlinearAffineResidual)
    from sgwb_diffusion.models.residual_score import zero_residual
    from sgwb_diffusion.models.residual_training import export_inference, load_inference
    from sgwb_diffusion.models.vp import VPSchedule
    from sgwb_diffusion.physics.parameters import ParameterContract
    from sgwb_diffusion.physics.tdcii_pn import gaussian_logpdf_blocks

    jax.config.update("jax_enable_x64",True)
    pilot = runpy.run_path(str(HERE/"train-tdcii-p5-physical-smoke.py"))
    strict_helpers = runpy.run_path(str(HERE/"verify-tdcii-p5-strict-ode.py"))
    plan,frequency,_ = PN["read_contract"](ROOT,PN["PLAN"])
    receipt = json.loads((cohort/"generation.json").read_bytes())
    if receipt["config_sha256"] != digest(CFG):
        raise ValueError("Changed PN fit cohort")
    for split in ("train","validation"):
        rows = [r["id"] for r in build_registry(plan)["observations"] if r["role"]==f"pn_{split}"]
        if receipt[f"{split}_ids"] != rows:
            raise ValueError("Split integrity failed")
    if set(receipt["train_ids"]) & set(receipt["validation_ids"]):
        raise ValueError("PN training and validation overlap")
    bounds = np.asarray(plan["prior"]["bounds_code"])
    train_theta = condition_only(cohort,receipt,"train",bounds)
    validation_theta = condition_only(cohort,receipt,"validation",bounds)
    layout = tdcii_window(json.loads(verify_file(ROOT,plan["sources"]["windows"]).read_bytes()),
                          plan["observation"]["preset"],3e9,299792458.)
    inputs = checked_arrays(cohort,receipt,"reference-inputs.npz",None)
    anchor_path = verify_file(ROOT,cfg["p6_3_anchor"])
    with np.load(anchor_path,allow_pickle=False) as archive:
        oms = {name:archive[f"unit_oms_{name}"] for name in ("fixed","random","heldout")}
        target = PNConditionalReference(layout,inputs,oms,bounds)
        anchor = archive["theta_anchor"]
        anchor_errors = {}
        for law in oms:
            actual = target.covariance(anchor,law)
            expected = archive[f"total_{law}"]
            anchor_errors[law] = float(np.max(np.abs(actual-expected))/np.max(np.abs(expected)))
        if max(anchor_errors.values())>cfg["scan"]["max_anchor_cov_relative"]:
            raise ValueError(f"Conditional covariance does not recover the archived PN anchor: {anchor_errors}")
    params = replace(ParameterContract.load(ROOT/plan["sources"]["parameters"]["path"]),
                     prior_bounds=tuple(map(tuple,bounds)))
    schedule = VPSchedule(**json.loads(pilot["HANDOFF"].read_bytes())["vp_schedule"])
    solver = plan["solver"]
    fast = FlowSettings(**solver["candidate_fast"])
    strict = FlowSettings(**solver["strict"])
    tight = FlowSettings(**solver["strict_comparison"])
    earlier = replace(tight,terminal_time=solver["terminal_sensitivity_time"])
    output.mkdir(parents=True,exist_ok=False)
    models = {"affine":VPConditionalAffineResidual,"linear":VPLinearControl,
              "hybrid":VPNonlinearAffineResidual}
    report = {"status":"running","config_sha256":digest(CFG),"generation_sha256":digest(cohort/"generation.json"),
              "anchor_covariance_relative_errors":anchor_errors,"p5_locked_read":False,
              "conditioning":"ten code parameters only; physical theta used for reference and score condition",
              "whitening":{},"runs":[],"selected":{},"numeric":{}}
    start = perf_counter()
    for law in cfg["fit_laws"]:
        law_root = output/law
        law_root.mkdir()
        train_x = [pack_xyz(x) for x in observation_only(cohort,receipt,"train",law,frequency)]
        white = fit_whitening(train_x,**cfg["white"])
        white.save(law_root/"whitening.npz")
        independently = fit_whitening(list(reversed(train_x)),**cfg["white"])
        replay_error = max(float(np.max(np.abs(white.apply(x)-independently.apply(x))))
                           for x in train_x)
        if replay_error > 1e-9:
            raise ValueError("Training-only whitening replay mismatch")
        cache = {}
        train = []
        train_inversion = 0.
        for obs,t,oid in zip(train_x,train_theta,receipt["train_ids"]):
            transformed = white.apply(obs)
            inverse = np.linalg.solve(white.matrix,transformed[...,None])[...,0]+white.center
            observed = np.moveaxis(obs,0,-1)
            train_inversion = max(train_inversion,float(np.max(np.abs(inverse-observed))/np.max(np.abs(observed))))
            train.append((oid,{"P":transformed},params.code_to_network(t),target.prepare(t,law,white,schedule)))
        if train_inversion>1e-10:
            raise ValueError("Whitening inverse round trip failed")
        val = [pack_xyz(x) for x in observation_only(cohort,receipt,"validation",law,frequency)]
        heldout = ([pack_xyz(x) for x in observation_only(cohort,receipt,"validation","heldout",frequency)]
                   if law=="random" else None)
        report["whitening"][law] = {"fingerprint":white.fingerprint,
                                    "archive_sha256":digest(law_root/"whitening.npz"),
                                    "fit_ids":receipt["train_ids"],"mode":cfg["white"]["mode"],
                                    "training_inverse_relative_error":train_inversion,
                                    "reverse_order_transformed_absolute_max":replay_error}
        def evaluate(obs,theta,bind,settings=fast,**opts):
            return evaluate_prepared(target,obs,law,theta,white,schedule,params,bind,settings,cache,**opts)
        control = evaluate(val[0],validation_theta[0],lambda _:zero_residual,tight,normalized_check=True)
        direct = gaussian_logpdf_blocks(np.moveaxis(val[0],0,-1),target.covariance(validation_theta[0],law))
        control["direct_logpdf"] = direct
        control["direct_abs_nat"] = abs(control["log_b"]-direct)
        if max(control["direct_abs_nat"],abs(control["log_r"]))>cfg["scan"]["max_zero_residual_absolute_nat"]:
            raise ValueError(f"Normalized zero-residual control failed for {law}: {control}")
        report["numeric"][law] = {"zero_residual":control,"models":{}}
        for name, constructor in models.items():
            for init_seed,data_seed in cfg["train_seed_pairs"]:
                dest = law_root/name/str(init_seed)
                dest.mkdir(parents=True)
                extra = (cfg["rank"],) if name!="affine" else ()
                model = constructor(white.shape,32,schedule.beta_start,schedule.beta_end,*extra)
                identity = {"phase":"P6.4","law":law,"model":name,"seed":init_seed,"data_seed":data_seed,
                            "whitening_sha256":white.fingerprint,"config_sha256":digest(CFG),
                            "generation_sha256":report["generation_sha256"]}
                training = cfg | {"initialization_seed":init_seed,"train_pcg64_seed":data_seed,
                                  "updates":max(cfg["budgets"])}
                stream = sha256()
                now = perf_counter()
                def checkpoint(state):
                    if state.step in cfg["budgets"]:
                        export_inference(dest/f"ema-{state.step}.npz",model,state,identity|{"updates":state.step})
                losses = pilot["train"](train,model,training,schedule,dest,identity,
                                        batch_digest=stream,checkpoint_callback=checkpoint)
                seconds = perf_counter()-now
                for step in cfg["budgets"]:
                    path = dest/f"ema-{step}.npz"
                    ident = identity|{"updates":step}
                    rebuilt,weights = load_inference(path,ident,whitening=white)
                    evaluator = jax.jit(rebuilt.evaluate)
                    def bind(q):
                        return rebuilt.bind(weights,q,evaluator=evaluator)
                    scores = [evaluate(obs,t,bind) for obs,t in zip(val,validation_theta)]
                    report["runs"].append({"law":law,"model":name,"seed":init_seed,"step":step,
                        "identity":ident,"path":str(path.relative_to(output)),"weights_sha256":digest(path),
                        "batch_sha256":stream.hexdigest(),"training_seconds":seconds,"training_windows":losses,
                        "validation":scores,"gain_over_matched":interval([r["log_r"] for r in scores])})
                dump(output/"training.json",report)
                print(f"qualified validation scores {law}/{name}/{init_seed}",flush=True)
        for seed,_ in cfg["train_seed_pairs"]:
            streams = {r["batch_sha256"] for r in report["runs"] if r["law"]==law and r["seed"]==seed}
            if len(streams)!=1:
                raise ValueError("Ablation training streams disagree")
        report["selected"][law] = {}
        for name in models:
            selected = [r for r in report["runs"] if r["law"]==law and r["model"]==name]
            means = {step:float(np.mean([r["gain_over_matched"]["mean"] for r in selected if r["step"]==step]))
                     for step in cfg["budgets"]}
            best = max(means,key=means.get)
            chosen = min((r for r in selected if r["step"]==best),key=lambda r:r["gain_over_matched"]["mean"])
            report["selected"][law][name] = {k:chosen[k] for k in
                                            ("identity","path","weights_sha256","seed","step","gain_over_matched")}
            report["selected"][law][name]["seed_mean_by_budget"] = means
            model,weights = load_inference(output/chosen["path"],chosen["identity"],whitening=white)
            evaluator = jax.jit(model.evaluate)
            def bind(q):
                return model.bind(weights,q,evaluator=evaluator)
            scans = []
            for index in cfg["scan"]["validation_indices"]:
                t = validation_theta[index]
                points = {"injection":t}
                for axis,parameter in enumerate(params.names):
                    lower,upper = bounds[axis]
                    d = cfg["scan"]["delta_fraction"]*(upper-lower)
                    for sign, label in ((-1,"minus"),(1,"plus")):
                        u=t.copy()
                        u[axis]=np.clip(u[axis]+sign*d,lower,upper)
                        points[f"{parameter}_{label}"]=u
                if index!=cfg["scan"]["validation_indices"][0]:
                    points = {name:points[name] for name in cfg["scan"]["second_case_points"]}
                rows = {}
                for label,theta in points.items():
                    results={"theta":theta.tolist(),"fast":evaluate(val[index],theta,bind),
                             "strict":evaluate(val[index],theta,bind,strict),
                             "tight":evaluate(val[index],theta,bind,tight)}
                    if label in ("injection","log_fp_minus","log_fp_plus"):
                        results["earlier_terminal"]=evaluate(val[index],theta,bind,earlier)
                    rows[label]=results
                difference = lambda a,b: float(np.ptp([r[a]["log_r"]-r[b]["log_r"]
                                                        for r in rows.values() if a in r and b in r]))
                wrong = evaluate(val[index],t,bind,network_theta=validation_theta[(index+1)%len(val)])
                scans.append({"id":receipt["validation_ids"][index],"points":rows,
                             "fast_vs_tight_pair_nat":difference("fast","tight"),
                             "strict_vs_tight_pair_nat":difference("strict","tight"),
                             "terminal_pair_nat":difference("earlier_terminal","tight"),
                             "correct_minus_shuffled_condition_nat":rows["injection"]["fast"]["log_b"]-wrong["log_b"]})
            trace = strict_helpers["trace_check"](model,weights,white.apply(val[0]),
                                                params.code_to_network(validation_theta[0]),0.1)
            summary = {"scans":scans,"trace":trace,"heldout":None}
            if heldout is not None:
                transfer = []
                for obs,t in zip(heldout,validation_theta):
                    r = evaluate(obs,t,bind)
                    anchored = gaussian_logpdf_blocks(np.moveaxis(obs,0,-1),target.covariance(t,"heldout"))
                    transfer.append(r|{"heldout_matched_log_g":anchored,"gain_over_heldout_matched":r["log_b"]-anchored})
                summary["heldout"] = {"points":transfer,"gain":interval([r["gain_over_heldout_matched"] for r in transfer])}
            summary["passed"] = bool(trace["absolute_error"]<1e-8 and all(
                x["fast_vs_tight_pair_nat"]<=cfg["scan"]["max_fast_vs_strict_pair_nat"]
                and x["strict_vs_tight_pair_nat"]<=cfg["scan"]["max_strict_repeat_pair_nat"]
                and x["terminal_pair_nat"]<=cfg["scan"]["max_terminal_pair_nat"] for x in scans))
            report["numeric"][law]["models"][name] = summary
            dump(output/"training.json",report)
            print(f"PN numerical checks {law}/{name}: {summary['passed']}",flush=True)
    report["status"] = "passed_engineering_density" if all(
        result["passed"] for law in report["numeric"].values() for result in law["models"].values()) else "numeric_gate_failed"
    report["wall_seconds"]=perf_counter()-start
    dump(output/"training.json",report)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("generate","qualify"))
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    cfg=checked_config()
    if args.mode=="generate":
        generate(args.cohort,cfg)
    else:
        qualify(args.cohort,args.output,cfg)


if __name__=="__main__":
    main()
