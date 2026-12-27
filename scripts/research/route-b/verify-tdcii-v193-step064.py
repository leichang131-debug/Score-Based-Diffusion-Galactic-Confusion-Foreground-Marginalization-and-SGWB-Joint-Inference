#!/usr/bin/env python3
"""Recompute 06.4 grouped model skill and the independently qualified handoff."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


CFG=Path("configs/research/route-b/v193-step064/protocol.json")
RELEASE=Path("results/research/route-b/v193-step064")
S=Path("scripts/research/route-b")
KERNEL=Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py")
PAUSE={"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
ARMS=("E_group","B","B_noDSM","L")
GROUPED=ARMS[:3]


def read(p):
    return json.loads(Path(p).read_text())


def digest(p):
    with Path(p).open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def finite(v,shape,label):
    a=np.asarray(v)
    require(a.shape==shape and np.isfinite(a).all(),f"{label}: invalid numerical shape {a.shape}")
    return a


def close(value,ref,field,atol=2e-10):
    np.testing.assert_allclose(value,ref,rtol=2e-10,atol=atol,err_msg=field)


def manifest(root):
    expected={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name!="SHA256SUMS"}
    seen=set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        checksum,relative=line.split("  ",1)
        file=root/relative
        require(relative in expected and relative not in seen and file.resolve().is_relative_to(root.resolve())
                and digest(file)==checksum,f"Changed release file: {relative}")
        seen.add(relative)
    require(expected==seen,"Incomplete release manifest")


def read_inputs(cfg,protocol,root):
    expected=digest(protocol)
    found=read(root/"input-freeze.json")
    require(found["passed"] and found["protocol_sha256"]==expected,"Missing input freeze")
    for path,signature in cfg["pinned_repository_sha256"].items():
        require(digest(path)==signature,f"Frozen independent input changed: {path}")
    for name in ("covariance-bank.json","grouped-controls.json","actual-frame-controls.json",
                 "projection.json","projection-physical.json","fixed-y-stencil.json",
                 "grouped-fixed-y.json","training-receipt.json"):
        record=read(root/name)
        require(record["protocol_sha256"]==expected and not record["held_out_physical_confirmation_opened"],
                f"Changed protocol or opened validation stream: {name}")
        require(record.get("legacy_sampling",PAUSE)==PAUSE,f"Original long chains not paused: {name}")
    for name in ("grouped-controls.json","actual-frame-controls.json"):
        checks=read(root/name)
        require(checks["passed"] and checks["module_sha256"]==digest(KERNEL),
                f"Normalized density control failed: {name}")
    for name,values in (
        ("projection.json","projection-witness.npz"),("projection-physical.json","projection-physical-witness.npz"),
        ("fixed-y-stencil.json","fixed-y-stencil.npz"),("grouped-fixed-y.json","grouped-fixed-y-witness.npz"),
    ):
        raw=read(root/name)
        require(raw["witness_sha256"]==digest(root/values),f"Changed raw witness {values}")
    projection=read(root/"projection-independent.json")
    require(projection["passed"] and projection["checked_center_count"]==6
            and projection["projection_numerical_sha256"]==digest(root/"projection.json")
            and projection["projection_physical_sha256"]==digest(root/"projection-physical.json"),
            "Projection replayer did not preserve all six frozen rows")
    return expected


def test_banks(cfg,root):
    dense,panel=read(root/"covariance-bank.json"),read(root/"panel-receipt.json")
    training=read(root/"training-receipt.json")
    model=cfg["models"]
    require(dense["passed"] and panel["passed"]
            and dense["source_ids_sha256"]==panel["source_ids_sha256"]==cfg["foreground"]["source_ids_sha256"]
            and panel["source_count"]==dense["source_count"]==cfg["foreground"]["source_ids_count"],
            "D or source roster changed")
    require(panel["dense_bank_sha256"]==digest(root/"covariance-bank.json")
            and panel["source_bank_sha256"]==dense["foreground_moments_receipt_sha256"]
            and training["panel_receipt_sha256"]==digest(root/"panel-receipt.json")
            and training["compact_training_witness_sha256"]==digest(root/"training-witness.npz")
            and training["frame_file_sha256"]==panel["frame_sha256"]==digest(root/"frames.npz")
            and read(root/"actual-frame-controls.json")["frame_sha256"]==panel["frame_sha256"],
            "Derived assets have inconsistent provenance")
    producer={
        "covariance-bank.json":("implementation_sha256","build-tdcii-v193-step064-bank.py"),
        "panel-receipt.json":("runner_sha256","build-tdcii-v193-step064-training.py"),
        "training-receipt.json":("runner_sha256","train-tdcii-v193-step064-grouped.py"),
        "fixed-y-stencil.json":("implementation_sha256","replay-tdcii-v193-step064-covariance-stencils.py"),
        "grouped-fixed-y.json":("implementation_sha256","verify-tdcii-v193-step064-fixed-y.py"),
        "grouped-controls.json":("verifier_sha256","verify-tdcii-v193-step064-grouped.py"),
        "actual-frame-controls.json":("verifier_sha256","verify-tdcii-v193-step064-frames.py"),
        "projection.json":("script_sha256","verify-tdcii-v193-step064-projection.py"),
    }
    for name,(key,tool) in producer.items():
        require(read(root/name)[key]==digest(S/tool),f"Recorded executable changed: {tool}")
    require(len(dense["nodes"])==len(panel["centers"])==len(cfg["centers"]) and
            panel["observation_realizations_per_law"]==10*cfg["training"]["draws_per_center"],
            "Wrong physical center or realization denominator")
    phases=[]
    moment_gate=cfg["acceptance"]["moment_relative_max"]
    for i,(node,member,target) in enumerate(zip(dense["nodes"],panel["centers"],cfg["centers"],strict=True)):
        for item in (node,member):
            require([item[key] for key in ("index","id","role","theta")]==
                    [i,target["id"],target["role"],target["theta"]],"Moved physical fit or validation point")
        require(max(member["foreground_action_relative"],member["stationary_action_relative"])<=moment_gate,
                "P/G physical second-moment mismatch")
        require(set(member["windows"])==set(model["ranks"]),"Missing physical window")
        for moment in member["windows"].values():
            require(max(moment[k] for k in ("fourth_direction_relative","white_energy_relative","double_trace_relative"))<=moment_gate,
                    "All-source tensor closure exceeded the frozen tolerance")
        phases.append(member["phase_sha256"])
    require(phases[0] is None and len(set(phases[1:]))==10,"Phase stream replay overlaps")
    require(training["updates"]==cfg["training"]["updates"] and training["seeds"]==cfg["training"]["seeds"]
            and training["selection_opportunities"]==0,"Registered optimizer budget or seed changed")
    return panel,training


def match_training(cfg,root,training):
    train=cfg["training"]
    models=cfg["models"]
    val_names=[x["id"] for x in cfg["centers"] if x["role"]=="validation"]
    seed_keys={str(s) for s in train["seeds"]}
    pressure=set(val_names)-{"interior-in-band-validation"}
    normalization={}
    progress={}
    with (np.load(root/"frames.npz",allow_pickle=False) as frames,
          np.load(root/"training-witness.npz",allow_pickle=False) as observations):
        np.testing.assert_array_equal(observations["theta"],[x["theta"] for x in cfg["centers"]])
        np.testing.assert_array_equal(observations["fit_ids"],np.arange(1,6))
        np.testing.assert_array_equal(observations["val_ids"],np.arange(6,11))
        for w in cfg["windows"]:
            label=w["id"]
            dimension,rank=w["dimension"],w["rank"]
            wave=training["windows"][label]
            require(wave["dimension"]==dimension and set(wave["runs"])==seed_keys,"Incomplete defined window")
            directions=finite(frames[label+"__axis"],(2,rank,dimension),label+" axes")
            union=finite(frames[label+"__union"],(wave["active_dimensions"],dimension),label+" union")
            overlap=finite(frames[label+"__overlap"],(2,rank,len(union)),label+" active support")
            errs=[
                float(np.max(np.abs(directions@directions.transpose(0,2,1)-np.eye(rank)))),
                float(np.max(np.abs(union@union.T-np.eye(len(union))))),
                float(np.max(np.abs(overlap@union-directions))),
            ]
            require(max(errs)<=cfg["acceptance"]["orthogonality_relative_max"],"Grouped white support failed")
            normalization[label]=max(errs)
            active=finite(observations[label+"__active_GP"],(10,2,train["draws_per_center"],len(union)),label+" data")
            H=finite(observations[label+"__H"],(11,),label+" H")
            b=finite(observations[label+"__b"],(11,2,rank),label+" all-source fourth projections")
            require(np.min(H)>0. and np.min(b)>=0.,"Invalid physical fourth moments")
            trace_path=root/wave["trace_file"]
            require(digest(trace_path)==wave["trace_sha256"],"Optimizer trace fingerprint changed")
            result={}
            for seed,report in wave["runs"].items():
                slots=report["arms"]
                require(report["shared_budget_passed"] and set(slots)==set(ARMS),"Incomplete matched-budget optimizer arms")
                require(all(len({slots[arm][field] for arm in GROUPED})==1 for field in
                            ("initial_state_sha256","shared_batch_sha256","shared_vp_sha256")),
                        "Paired initial states or random inputs do not match")
                with np.load(trace_path,allow_pickle=False) as history:
                    for arm in ARMS:
                        arm_report=slots[arm]
                        cost=arm_report["cost"]
                        require(cost["updates"]==train["updates"] and cost["batch_size"]==train["batch_size"]
                                and cost["matched_optimizer_examples"]==train["updates"]*train["batch_size"]
                                and cost["effective_unique_fit_rows"]<=5*train["draws_per_center"]
                                and cost["wall_seconds"]>0 and arm_report["effective_parameter_update_norm"]>0,
                                "Different update budget or no effective updates")
                        path=root/arm_report["model_file"]
                        require(digest(path)==arm_report["model_sha256"],"Grouped EMA output changed")
                        ncols=3 if arm=="L" else 6
                        trace=finite(history[f"{seed}__{arm}__training_trace"],(train["updates"],ncols),arm+" trace")
                        require(np.min(trace[:,1])>=0,"Invalid gradient norm")
                        if arm in GROUPED:
                            loss=arm_report["loss_coefficients"]
                            expect=np.array([train["loss"][key] for key in ("tensor","double_trace","clean_nll","dsm")])
                            if arm=="E_group":
                                expect[2:]=0.
                            if arm=="B_noDSM":
                                expect[3]=0.
                            close([loss[key] for key in ("tensor","double_trace","clean_nll","dsm")],expect,"optimizer coefficients")
                            close(trace[:,2:]@expect,trace[:,0],"per-step total objective")
                            for diag in arm_report["gradient_diagnostics"].values():
                                cos=diag["base_vs_dsm_gradient_cosine"]
                                require(diag["base_gradient_norm"]>=0 and diag["dsm_gradient_norm"]>=0
                                        and (cos is None or abs(cos)<=1+1e-12),"Invalid gradient decomposition")
                require(all(set(slots[arm]["validation"])==set(val_names) for arm in ARMS),
                        "A development validation observation was dropped")
                for arm in GROUPED:
                    for row in slots[arm]["validation"].values():
                        require(max(row["identity_covariance_of_group_component_max_abs"],
                                    row["identity_mean_of_group_component_max_abs"])
                                <=cfg["acceptance"]["moment_relative_max"],
                                "Fitted group changed the frozen first two moments")
                chosen=slots["B"]["validation"]
                benchmark=slots["B_noDSM"]["validation"]
                val=np.array([chosen[key]["tensor_squared_error_diff_vs_D"] for key in val_names])
                pres=[chosen[key]["tensor_squared_error_diff_vs_D"] for key in val_names if key in pressure]
                b_no=np.array([benchmark[key]["tensor_squared_error_diff_vs_D"] for key in val_names])
                mean=float(val.mean())
                close(mean,slots["B"]["mean_validation_tensor_diff_vs_D"],"B arm mean")
                result[seed]={"B_mean_tensor_square_delta_vs_D":mean,"B_pressure_mean_tensor_square_delta_vs_D":float(np.mean(pres)),
                              "B_validation_worse_count_vs_D":int((val>0).sum()),
                              "B_mean_delta_minus_noDSM":float(np.mean(val-b_no)),
                              "B_noDSM_density_difference_rms_nat":report["B_minus_noDSM_fixed_GP_logratio_rms"],
                              "B_max_abs_relative_H_error":max(x["H_relative_abs_error"] for x in chosen.values()),
                              "B_each_center_tensor_delta_vs_D":dict(zip(val_names,val.tolist(),strict=True)),
                              "passed":bool(mean<0 and np.mean(pres)<0)}
            progress[label]=result
    return normalization,progress


def fixed_y(cfg,root,suffix=""):
    def name(stem,extension):
        return f"{stem}{suffix}.{extension}"
    values=read(root/name("fixed-y-stencil","json"))
    report=read(root/name("grouped-fixed-y","json"))
    require(report["fixed_y_inputs_sha256"]==digest(root/name("fixed-y-stencil","json"))
            and values["derivative_bank_sha256"]==digest(root/name("derivative-bank","json"))
            and values["witness_sha256"]==digest(root/name("fixed-y-stencil","npz"))
            and report["witness_sha256"]==digest(root/name("grouped-fixed-y-witness","npz")),
            "Missing approved Gaussian reference score stencil")
    main=cfg["derivatives"]
    count=len(main["physical_centers"])*len(main["direction_labels"])*len(cfg["windows"])
    require(len(values["records"])==count and report["record_count"]==count*len(GROUPED)*len(cfg["training"]["seeds"]),
            "Fixed-y scope changed")
    limit=cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
    require(report["directional_error_limit_nat_per_u"]==limit,"Directional tolerance changed")
    errors=[]
    with (np.load(root/name("fixed-y-stencil","npz"),allow_pickle=False) as base,
          np.load(root/name("grouped-fixed-y-witness","npz"),allow_pickle=False) as data):
        gaussian=[]
        for row in values["records"]:
            tag=row["label"]+"__"
            u=base[tag+"u"][1:3,None]
            l=base[tag+"gaussian_rel_logpdf"]
            expected=(l[1:3]-l[3:])/(2*u)
            delta=float(np.max(np.abs(expected[-1]-base[tag+"gaussian_score"])))
            close(delta,row["score_max_nat_per_u"],"Gaussian fixed-y analytic discrepancy")
            require(row["passed"]==(delta<=limit and row["relative_reference_max_abs_nat"]<=1e-9),
                    "Gaussian fixed-y verdict changed")
            gaussian.append(delta)
        for row in report["records"]:
            key="__".join(row[k] for k in ("center","window","direction"))+"__"
            tag=key+row["arm"]+"__"+str(row["seed"])+"__"
            model_file=f"model-{row['window']}-{row['arm']}-{row['seed']}.npz"
            require(digest(root/model_file)==row["trained_weights_sha256"],"Fixed-y checkpoint changed")
            u=base[key+"u"][1:3,None]
            correction=data[tag+"group_logratio_at_steps"]
            observed=data[tag+"fixed_y_full_score"]
            dscore=data[tag+"fixed_y_correction_score"]
            gauss=base[key+"gaussian_rel_logpdf"]
            np.testing.assert_allclose(observed,base[key+"gaussian_score"]+dscore,rtol=1e-13,atol=1e-13)
            pars=gauss+correction
            fds=(pars[1:3]-pars[3:])/(2*u)
            cds=(correction[1:3]-correction[3:])/(2*u)
            close(fds,data[tag+"full_stencil_scores"],"combined finite differences")
            close(cds,data[tag+"correction_stencil_scores"],"correction finite differences")
            expect=(
                np.max(np.abs(observed-fds[-1])),np.max(np.abs(dscore-cds[-1])),
                np.max(np.abs(fds[0]-fds[1])),np.max(np.abs(cds[0]-cds[1])),
            )
            close(expect,list(row["errors"].values()),"reported derivative uncertainties")
            require(row["passed"]==(max(expect)<=limit),"Fixed-y verdict changed")
            errors.append(float(max(expect)))
    require(report["passed"]==(max(errors)<=limit),"Global derivative verdict changed")
    require(values["passed"]==all(row["passed"] for row in values["records"])
            and values["passed"]==report["gaussian_reference_passed"],"Gaussian reference global verdict differs")
    return {"checked_grouped_scores":len(errors),"max_error_nat_per_u":max(errors),
            "Gaussian_max_error_nat_per_u":max(gaussian),"Gaussian_passed":values["passed"],
            "passed":bool(report["passed"] and values["passed"])}


def supplemental(cfg,root,progress):
    training=root/"training-receipt.json"
    training_report=read(training)
    independent=read(root/"training-independent.json")
    compared=read(root/"training-comparison.json")
    require(independent["passed"] and independent["training_receipt_sha256"]==digest(training)
            and independent["verifier_sha256"]==digest(S/"verify-tdcii-v193-step064-training-receipt.py"),
            "Independent fixed-G/P density and tensor replay is missing")
    require(compared["all_arrays_equal"] and compared["all_npz_byte_identical"]
            and compared["training_receipt_sha256"]==digest(training)
            and compared["implementation_sha256"]==digest(S/"summarize-tdcii-v193-step064-training.py"),
            "Deterministic optimizer replay is missing")
    close(max(independent["maximum_abs_replay_differences"].values()),0.,"Independent fitted likelihood replay",atol=1e-10)
    for key,rows in progress.items():
        for seed,row in rows.items():
            a=independent["training_comparison"][key][seed]["arms"]["B"]
            close(a["mean_tensor_delta_vs_D"],row["B_mean_tensor_square_delta_vs_D"],"Independent B vs D mean")
            close(a["pressure_four_mean_tensor_delta_vs_D"],row["B_pressure_mean_tensor_square_delta_vs_D"],
                  "Independent B pressure mean")
    old=read(root/"legacy-E.json")
    require(old["passed"] and old["case_count"]==len(cfg["centers"])*len(cfg["windows"])
            and old["panel_sha256"]==digest(root/"panel-receipt.json")
            and old["covariance_bank_sha256"]==digest(root/"covariance-bank.json")
            and old["witness_sha256"]==digest(root/"legacy-E.npz")
            and old["verifier_sha256"]==digest(S/"verify-tdcii-v193-step064-legacy-e.py"),
            "Old full-source E capacity diagnostics are unbound")
    old_counts={row["id"]:0 for row in cfg["windows"]}
    panel=read(root/"panel-receipt.json")
    for row in panel["centers"]:
        result=old["centers"][row["id"]]["windows"]
        require(set(result)==set(old_counts),"Old E dropped a window")
        for window,branch in result.items():
            physical_H=row["windows"][window]["H"]
            close(branch["H"],physical_H,"Old E physical double trace")
            executable=physical_H < old["strict_H_cap"]
            require(branch["E_legacy_executable"]==executable,"Old E capacity verdict changed")
            if executable:
                old_counts[window]+=1
                close(branch["delta"],(physical_H/(2*old["lambda"]))**.25,"Old E matching amplitude")
            else:
                close(branch["delta_required"],(physical_H/(2*old["lambda"]))**.25,"Old E infeasible amplitude")
    require(sum(old_counts.values())==old["executable_case_count"],"Wrong number of old E viable cases")
    info=read(root/"directional-information.json")
    require(info["protocol_sha256"]==training_report["protocol_sha256"] and info["observations_per_law"]==cfg["training"]["draws_per_center"]
            and info["training_receipt_sha256"]==digest(training)
            and info["source_panel_sha256"]==digest(root/"panel-receipt.json")
            and info["derivative_receipt_sha256"]==digest(root/"derivative-bank.json")
            and info["numerical_witness_sha256"]==digest(root/"directional-information.npz")
            and info["verifier_sha256"]==digest(S/"measure-tdcii-v193-step064-directional-information.py"),
            "Restricted spectral direction diagnostic is unbound")
    truncation=read(root/"acc-ast-independent.json")
    require(truncation["protocol_sha256"]==training_report["protocol_sha256"]
            and truncation["derivative_bank_sha256"]==digest(root/"derivative-bank.json")
            and truncation["implementation_sha256"]==digest(S/"replay-tdcii-v193-step064-acc-ast-pressure.py")
            and not truncation["original_criterion_passed"], "Missing independent truncation diagnostic")
    raw=np.asarray(truncation["original_stencils"])
    analytic=np.asarray(truncation["analytic_gaussian"])
    richardson=float(np.max(np.abs((4*raw[1]-raw[0])/3-analytic)))
    close(richardson,truncation["richardson_abs_max_nat_per_u"],"Original two-step extrapolation")
    cost=read(root/"grouped-cost.json")
    require(cost["protocol_sha256"]==training_report["protocol_sha256"]
            and cost["training_sha256"]==digest(training)
            and cost["panel_sha256"]==digest(root/"panel-receipt.json")
            and cost["dense_bank_sha256"]==digest(root/"covariance-bank.json")
            and cost["runner_sha256"]==digest(S/"benchmark-tdcii-v193-step064-grouped.py")
            and cost["observation_batch"]==2 and cost["dimension"]==4740
            and set(cost["groups"])==set(progress["f395-0"]), "Unbound cost result")
    timing=[(cost["D_factor_setup"],4),(cost["prepared_D"],40)]
    for seed,arms in cost["groups"].items():
        require(set(arms)==set(GROUPED),"Incomplete group timings")
        for arm,row in arms.items():
            require(row["model_sha256"]==training_report["windows"]["f395-0"]["runs"][seed]["arms"][arm]["model_sha256"],
                    "Timing uses a different frozen weight")
            timing.extend((row[key],40) for key in ("correction_from_z_with_data_score","prepared_raw_density_and_correction"))
    for row,count in timing:
        seconds=finite(row["raw_seconds"],(count,),"Timings")
        require(np.min(seconds)>0.,"Non-positive wall time")
        close(row["median_seconds"],np.median(seconds),"Timing median")
    return {"independent_tensor_and_dense_replay_passed":True,
            "original_gaussian_richardson_error_nat_per_u":richardson,
            "prepared_full_band_timing_replayed":True,
            "optimizer_npz_byte_identical":compared["all_npz_byte_identical"],
            "legacy_E_executable_by_window":old_counts,
            "directional_score_diagnostic_center":info["center"],
            "directional_score_diagnostic_draws_per_law":info["observations_per_law"]}


def run(protocol,root):
    cfg=read(protocol)
    signature=read_inputs(cfg,protocol,root)
    _,training=test_banks(cfg,root)
    normalize,progress=match_training(cfg,root,training)
    evidence=supplemental(cfg,root,progress)
    base=fixed_y(cfg,root)
    refined=fixed_y(cfg,root,"-refined")
    refinement=Path("configs/research/route-b/v193-step064/stencil-refinement.json")
    refined_protocol=read(refinement)
    refin_signature=digest(refinement)
    require(refined_protocol["protocol_sha256"]==signature
            and refined_protocol["trigger"]["frozen_tolerance_nat_per_u"]==cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
            and read(root/"fixed-y-stencil-refined.json")["refinement_sha256"]==refin_signature
            and read(root/"grouped-fixed-y-refined.json")["refinement_sha256"]==refin_signature
            and read(root/"derivative-bank-refined.json")["relative_step_sizes"]==refined_protocol["refined_two_prior_scaled_steps"],
            "Refined fixed-y scope changed")
    training_pass=all(row["passed"] for window in progress.values() for row in window.values())
    engineering=bool(training_pass and refined["passed"])
    return {
        "stage":"06.4 independent engineering and grouped-density comparison",
        "protocol_sha256":signature,"verifier_sha256":digest(Path(__file__)),
        "projection_passed":True,"normalized_groups_passed":True,
        "group_axis_and_union_max_abs_error":normalize,
        "matched_B_tensor_mean_gate_passed":training_pass,"matched_budget":progress,
        "original_fixed_y":base,"refined_fixed_y":refined,"refinement_sha256":refin_signature,
        "supplemental_controls":evidence,
        "candidate_disposition":{
            "eligible_for_06_5_independent_screen":engineering,
            "qualification":"Two-day equal-arm development only, for B, same-structure B_noDSM and E_group as a matched comparison.",
            "mechanistic_DSM_gain_established":False,
            "complete_tensor_fit_over_all_validation_strata_established":False,
            "full_band_production_admitted":False,
            "followup":"Track the low-ACC negative double trace underfit and tensor regressions in interior and low-slope high-AST centers at both seeds."
        },
        "original_stencil_failure_preserved":not base["passed"],
        "passed":engineering,"legacy_sampling":cfg["legacy_sampling"],
        "held_out_physical_confirmation_opened":False,
    }


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=CFG)
    cli.add_argument("--root",type=Path,default=RELEASE)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--manifest",action="store_true")
    args=cli.parse_args()
    if args.manifest:
        manifest(args.root)
    report=run(args.protocol,args.root)
    archive=args.root/"decision.json"
    if args.manifest and archive.exists():
        require(read(archive)==report,"Archive decision differs from full verification")
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.out is None:
        print(text,end="")
    else:
        with args.out.open("x") as dest:
            dest.write(text)


if __name__=="__main__":
    main()
