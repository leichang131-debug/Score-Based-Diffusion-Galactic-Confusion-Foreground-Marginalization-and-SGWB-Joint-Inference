#!/usr/bin/env python3
"""Audit E1–E6 weighted posterior archives and independent realization contrasts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import runpy
import shutil

import numpy as np

from pilot_inputs import ROOT, digest, read_json, require


HERE = Path(__file__).resolve()
CONFIG = ROOT/"configs/research/route-a/tdcii-p3-diagnostic-fits.json"
RESULTS = ROOT/"results/research/route-a"
EXPERIMENTS = tuple(f"E{i}" for i in range(1,7))


def fft_hash(value):
    return sha256(value.astype("<c16").tobytes()).hexdigest()


def posterior_rows(samples, weights, names, truth, bounds):
    rows = {}
    for i,name in enumerate(names):
        order = np.argsort(samples[:,i],kind="stable")
        positive = weights[order]>0
        x,w = samples[order,i][positive],weights[order][positive]
        q025,q16,q50,q84,q975 = np.interp((.025,.16,.5,.84,.975),(np.cumsum(w)-w/2)/w.sum(),x)
        width = q84-q16
        require(width>0, f"Degenerate {name} posterior interval")
        rows[name] = {
            "q025_q16_q50_q84_q975":[q025,q16,q50,q84,q975],
            "truth_in_equal_tailed_68":bool(q16<=truth[i]<=q84),
            "truth_in_equal_tailed_95":bool(q025<=truth[i]<=q975),
            "median_minus_truth":q50-truth[i],
            "width_68_over_prior_width":width/(bounds[i,1]-bounds[i,0]),
            "truth_on_prior_edge":bool(np.any(truth[i]==bounds[i])),
        }
    return rows


def check_inputs(fixture_path,ensemble_path,config):
    handoff = read_json(RESULTS/"p2-tdcii-handoff/verification.json")
    ensemble_report = read_json(RESULTS/"p2-tdcii-ensemble/verification.json")
    require(digest(fixture_path)==handoff["archive"]["sha256"] and
            digest(ensemble_path)==handoff["parent_input_sha256"]["ensemble"]==
            ensemble_report["artifact"]["sha256"],"Input archive fingerprint mismatch")
    selected = {}
    with np.load(fixture_path,allow_pickle=False) as fixture, np.load(ensemble_path,allow_pickle=False) as ensemble:
        frequencies = fixture["probe_bin_positions"]
        ids = ensemble["realization_id"]
        # All draws share the same RNG contract, with independent tuples of
        # point index, realization ID and component stream.
        points = ensemble_report["points"]
        law_fft = {law:ensemble[law+"_fft_xyz"] for law in ("G","P")}
        common = ensemble["common_component_fft_xyz"]
        foreground = {law:ensemble["foreground_"+law+"_fft_xyz"] for law in ("G","P")}
        for label,config_row in config["runs"].items():
            tag,realization = config_row["point"],config_row["realization_id"]
            i = points.index(tag)
            k = int(np.flatnonzero(ids==realization).item())
            j = int(np.flatnonzero(fixture["realization_ids"]==realization).item())
            at = int(np.flatnonzero(fixture["points"]==tag).item())
            np.testing.assert_array_equal(fixture["theta"][at],ensemble["theta"][i])
            np.testing.assert_array_equal(fixture["controlled_shared_component_fft_xyz"][at,j],common[i,k])
            record = {"point":tag,"realization_id":realization,"rng_point_index":i,
                      "common_components_sha256":fft_hash(common[i,k]),"fft_hashes":{}}
            for l,law in enumerate(("G","P")):
                obs = law_fft[law][i,k]
                np.testing.assert_array_equal(obs,fixture["controlled_fft_xyz"][at,j,l])
                np.testing.assert_array_equal(obs,foreground[law][i,k]+common[i,k].sum(axis=0))
                record["fft_hashes"][law] = {"full":fft_hash(obs),"probe":fft_hash(obs[:,frequencies,:])}
            selected[label] = record
    require(selected["primary"]==selected["repeat"],"Repeat input differs from primary")
    require(len({x["common_components_sha256"] for k,x in selected.items() if k!="repeat"})==3,
            "Distinct injected realizations must have distinct common draws")
    return selected


def run(args):
    config = read_json(CONFIG)
    inputs = check_inputs(args.fixture,args.ensemble,config)
    expected_shape = {"E1":[2,395,3],"E2":[2,395,3],"E3":[2,395,3],"E4":[2,395,3],
                      "E5":[2,5,3],"E6":[2,5,3]}
    matrix = read_json(ROOT/config["matrix"])
    definitions = {x["id"]:x for x in matrix["experiments"]}
    historical = runpy.run_path(str(HERE.with_name("run-p3-5-diagnostic-fits.py")))
    summaries = {}
    for run,selection in config["runs"].items():
        summaries[run] = {}
        for eid in EXPERIMENTS:
            job = args.input/run/eid
            report = read_json(job/"summary.json")
            archive = job/"samples.npz"
            size = "probe" if eid in ("E5","E6") else "full"
            definition = definitions[eid]
            require(report["run"]==run and report["id"]==eid and report["law"]==definition["law"]
                    and report["likelihood"]==definition["likelihood"] and report["seed"]==selection["seed"]
                    and report["observation"]=={k:selection[k] for k in ("point","realization_id")}
                    and report["observation_sha256"]==inputs[run]["fft_hashes"][report["law"]][size]
                    and report["coordinate_shape"]==expected_shape[eid] and report["config_sha256"]==digest(CONFIG)
                    and report["runner_sha256"]==digest(HERE.with_name("run-tdcii-p3-diagnostic-fit.py"))
                    and report["artifacts"]["samples.npz"]["sha256"]==digest(archive)
                    and report["added_live_points"] and report["pre_live_delta_logz"]<=config["sampler"]["dlogz"],
                    f"{run}/{eid} provenance or termination failed")
            with np.load(archive,allow_pickle=False) as data:
                names,truth,bounds,samples,weights = (data[k] for k in (
                    "parameter_names","injection_code","prior_bounds_code","samples","weights"))
                np.testing.assert_array_equal(truth,report["truth_code"])
                np.testing.assert_array_equal(bounds,report["prior_bounds_code"])
                np.testing.assert_array_equal(names,report["parameter_names"])
                np.testing.assert_allclose(weights.sum(),1,atol=1e-8,rtol=0)
                np.testing.assert_allclose(1/np.sum(weights**2),report["weighted_posterior_ess"],rtol=1e-14)
                require(np.isfinite(samples).all() and np.isfinite(data["log_likelihood"]).all(),"Nonfinite result")
                report["posterior_diagnostics"] = posterior_rows(samples,weights,names,truth,bounds)
            summaries[run][eid] = report

    compare_seeds = historical["compare_seeds"]
    raw_stability = {eid:compare_seeds(summaries["primary"][eid],summaries["repeat"][eid],config["repeat_gate"])
                     for eid in EXPERIMENTS}
    args.output.mkdir(parents=True,exist_ok=False)
    accepted = {k:v.copy() for k,v in summaries.items()}
    refined = {}
    if args.refinement is not None:
        merger = runpy.run_path(str(HERE.with_name("merge-tdcii-p3-diagnostic-refinement.py")))["merge"]
        for eid, gate in raw_stability.items():
            if not gate["pass"] and (args.refinement/f"primary-{eid}-0/summary.json").exists():
                refined[eid] = {}
                for run in ("primary","repeat"):
                    refined[eid][run] = merger(args.refinement,args.output/"refinements"/run/eid,
                                                run,eid,summaries[run][eid],config,posterior_rows)
                    accepted[run][eid] = refined[eid][run]
    stratified_stability = {eid:compare_seeds(accepted["primary"][eid],accepted["repeat"][eid],config["repeat_gate"])
                            for eid in EXPERIMENTS}
    importance = {}
    if args.e1_importance is not None:
        for run in ("primary","repeat"):
            folder = args.e1_importance/run
            row = read_json(folder/"summary.json")
            path = folder/"samples.npz"
            base = accepted[run]["E1"]
            require(row["id"]=="E1" and row["run"]==run and row["proposal_support_pass"]
                    and row["observation_sha256"]==base["observation_sha256"]
                    and row["prior_bounds_code"]==base["prior_bounds_code"]
                    and row["code_sha256"]==digest(HERE.with_name("reweight-tdcii-p3-e1-partitions.py"))
                    and row["samples_sha256"]==digest(path),"E1 importance provenance or overlap failed")
            with np.load(path,allow_pickle=False) as a:
                theta, weights, names, truth, bounds = (a[k] for k in (
                    "samples","weights","parameter_names","injection_code","prior_bounds_code"))
                np.testing.assert_allclose(weights.sum(),1,atol=1e-12,rtol=0)
                np.testing.assert_allclose(1/np.sum(weights**2),row["weighted_posterior_ess"],rtol=1e-14)
                np.testing.assert_array_equal(names,base["parameter_names"])
                np.testing.assert_array_equal(truth,base["truth_code"])
                require(np.all((theta>=bounds[:,0]) & (theta<=bounds[:,1])),"E1 sample outside prior")
                replay = posterior_rows(theta,weights,names,truth,bounds)
                for name in names:
                    np.testing.assert_array_equal(replay[name]["q025_q16_q50_q84_q975"],
                                                  row["posterior_diagnostics"][name]["q025_q16_q50_q84_q975"])
                count = 8192
                cdf = np.cumsum(weights)
                indices = np.searchsorted(cdf/cdf[-1],(np.arange(count)+.5)/count)
                product = args.output/"e1-importance"/run
                product.mkdir(parents=True)
                portable = product/"systematic-posterior.npz"
                np.savez_compressed(portable,parameter_names=names,posterior=theta[indices])
            row["systematic_posterior_sha256"] = digest(portable)
            row["systematic_posterior_rows"] = count
            (product/"summary.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
            importance[run] = row
            accepted[run]["E1"] = row
    stability = {eid:compare_seeds(accepted["primary"][eid],accepted["repeat"][eid],config["repeat_gate"])
                 for eid in EXPERIMENTS}
    comparisons = {}
    # Compare laws within each likelihood. Full-bin comparisons with A-original
    # and A-matched carry the exact same FFT coordinates and observation law.
    pairs = (("E1","E2"),("E3","E4"),("E5","E6"),("E1","E3"),("E2","E4"))
    for run,group in accepted.items():
        comparisons[run] = {}
        for a,b in pairs:
            require(group[a]["coordinate_shape"]==group[b]["coordinate_shape"], "Comparison coordinate mismatch")
            comparisons[run][a+"_to_"+b] = {
                name:{"median_delta_b_minus_a":float(np.asarray(right["q025_q16_q50_q84_q975"])[2]
                                                      -left["q025_q16_q50_q84_q975"][2]),
                      "interval_width_ratio_b_over_a":float(
                          (right["q025_q16_q50_q84_q975"][3]-right["q025_q16_q50_q84_q975"][1])/
                          (left["q025_q16_q50_q84_q975"][3]-left["q025_q16_q50_q84_q975"][1]))}
                for name,left in group[a]["posterior_diagnostics"].items()
                for right in (group[b]["posterior_diagnostics"][name],)
            }
    minimum = config["repeat_gate"]["minimum_weighted_ess"]
    incomplete = [f"{run}/{eid}" for run,g in accepted.items() for eid,r in g.items()
                  if r["weighted_posterior_ess"]<minimum]
    gate_pass = all(x["pass"] for x in stability.values()) and not incomplete
    independent_contrasts = {}
    for run in ("independent-midpoint","independent-figure8"):
        independent_contrasts[run] = {}
        for eid in EXPERIMENTS:
            obs = accepted[run][eid]["posterior_diagnostics"]
            base = accepted["primary"][eid]["posterior_diagnostics"]
            independent_contrasts[run][eid] = {
                name: {"change_in_median_minus_truth": row["median_minus_truth"]-base[name]["median_minus_truth"],
                       "width_68_over_prior_width_change":row["width_68_over_prior_width"]-base[name]["width_68_over_prior_width"],
                       "independent_truth_on_prior_edge":row["truth_on_prior_edge"]}
                for name,row in obs.items()
            }
    for run,group in summaries.items():
        for eid,report in group.items():
            source,target = args.input/run/eid,args.output/run/eid
            target.mkdir(parents=True)
            shutil.copyfile(source/"samples.npz",target/"samples.npz")
            shutil.copyfile(source/"fit-matrix.json",target/"fit-matrix.json")
            (target/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    event_markers = ("Generating initial points", "Written checkpoint file", "Sampling time:", "PASS ")
    events = []
    for run in config["runs"]:
        for eid in EXPERIMENTS:
            log = args.input/"logs"/f"{run}-{eid}.log"
            lines = log.read_text().splitlines()
            matched = [line.replace(str(ROOT),"<repo>") for line in lines
                       if any(tag in line for tag in event_markers)]
            require(any(x.startswith("PASS ") for x in matched), "Missing sampler completion marker")
            events.extend([f"[{run}/{eid}]",*matched])
    event_path = args.output/"sampling-events.txt"
    event_path.write_text("\n".join(events)+"\n")
    report = {
        "status":"pass_six_diagnostic_fits_and_independent_injection_comparison" if gate_pass
                 else "sampling_stability_followup_required",
        "config_sha256":digest(CONFIG),"checker_sha256":digest(HERE),
        "sampling_events_sha256":digest(event_path),
        "verified_fits":sum(len(g) for g in summaries.values()),"verified_observation_bindings":inputs,
         "initial_repeat_seed_gate":raw_stability,"after_nested_refinement_seed_gate":stratified_stability,
        "repeat_seed_gate":stability,"fits_below_ess":incomplete,
        "e1_importance_used":bool(importance),
        "refinement_experiments":list(refined),"same_coordinate_comparisons":comparisons,
        "independent_minus_primary":independent_contrasts,
        "independent_runs":{"independent-midpoint":"independent realization at the same interior ten-parameter truth",
                            "independent-figure8":"independent realization at the frozen Galactic boundary truth"},
        "coverage_scope":"descriptive interval inclusion for individual fits; boundary truth and small ensemble exclude a calibration claim",
    }
    (args.output/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"],flush=True)
    return 0 if gate_pass else 1


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","ensemble","input","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--refinement",type=Path)
    parser.add_argument("--e1-importance",type=Path)
    raise SystemExit(run(parser.parse_args()))
