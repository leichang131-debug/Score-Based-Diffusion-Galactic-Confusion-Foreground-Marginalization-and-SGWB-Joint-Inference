#!/usr/bin/env python3
"""Replay exported PN likelihoods and archive their validation and identities."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import runpy
import shutil

import jax
import numpy as np

from sgwb_diffusion.data.route_b_features import pack_xyz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
from sgwb_diffusion.likelihoods.tdcii_pn_reference import PNConditionalReference, PNLikelihood
from sgwb_diffusion.models.residual_training import load_inference
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

HERE = Path(__file__).resolve().parent
RUNNER = runpy.run_path(str(HERE / "run-tdcii-p6-pn-training.py"))
ROOT, CFG, PN, digest = (RUNNER[key] for key in ("ROOT","CFG","PN","digest"))
checked_arrays, observation_only, condition_only = (
    RUNNER[key] for key in ("checked_arrays","observation_only","condition_only"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--qualified",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    args=parser.parse_args()
    jax.config.update("jax_enable_x64",True)
    cfg=RUNNER["checked_config"]()
    plan,frequency,_=PN["read_contract"](ROOT,PN["PLAN"])
    generation=json.loads((args.cohort/"generation.json").read_bytes())
    report=json.loads((args.qualified/"training.json").read_bytes())
    if (report["status"]!="passed_engineering_density" or report["config_sha256"]!=digest(CFG)
            or report["generation_sha256"]!=digest(args.cohort/"generation.json")):
        raise ValueError("A complete accepted PN qualification is required")
    bounds=np.asarray(plan["prior"]["bounds_code"])
    params=replace(ParameterContract.load(ROOT/plan["sources"]["parameters"]["path"]),
                   prior_bounds=tuple(map(tuple,bounds)))
    schedule=VPSchedule(**json.loads(
        (ROOT/"results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json").read_bytes())["vp_schedule"])
    layout=tdcii_window(json.loads(PN["verify_file"](ROOT,plan["sources"]["windows"]).read_bytes()),
                        plan["observation"]["preset"],3e9,299792458.)
    inputs=checked_arrays(args.cohort,generation,"reference-inputs.npz",None)
    with np.load(PN["verify_file"](ROOT,cfg["p6_3_anchor"]),allow_pickle=False) as a:
        ref=PNConditionalReference(layout,inputs,{law:a[f"unit_oms_{law}"] for law in cfg["fit_laws"]},bounds)
    fast=FlowSettings(**plan["solver"]["candidate_fast"])
    t=condition_only(args.cohort,generation,"validation",bounds)[0]
    errors={}
    path_identity={}
    tight=FlowSettings(**plan["solver"]["strict_comparison"])
    archived=[]
    args.archive.mkdir(parents=True,exist_ok=False)
    for law in cfg["fit_laws"]:
        white_path=args.qualified/law/"whitening.npz"
        white=FixedWhitening.load(white_path)
        if digest(white_path)!=report["whitening"][law]["archive_sha256"]:
            raise ValueError("Changed trained whitening")
        obs=observation_only(args.cohort,generation,"validation",law,frequency)[0]
        likelihood=PNLikelihood(pack_xyz(obs),law,ref,white,params,schedule)
        dest=args.archive/law
        dest.mkdir()
        shutil.copyfile(white_path,dest/"whitening.npz")
        for name,selected in report["selected"][law].items():
            weights_path=args.qualified/selected["path"]
            if digest(weights_path)!=selected["weights_sha256"]:
                raise ValueError("Changed selected EMA")
            model,weights=load_inference(weights_path,selected["identity"],whitening=white)
            evaluator=jax.jit(model.evaluate)
            result=likelihood.evaluate(t,lambda q:model.bind(weights,q,evaluator=evaluator),fast)
            prior=report["numeric"][law]["models"][name]["scans"][0]["points"]["injection"]["fast"]
            error=abs(result.log_b-prior["log_b"])
            if error>1e-8:
                raise ValueError(f"Independent normalized evaluation differs by {error} nat")
            errors[f"{law}/{name}"]=error
            normalized=likelihood.evaluate(t,lambda q:model.bind(weights,q,evaluator=evaluator),
                                           tight,check_integral_identity=True)
            identity_error=abs(normalized.flow.integral_identity_logpdf-normalized.flow.model_logpdf)
            if identity_error>1e-7:
                raise ValueError(f"Trained probability-flow path identity failed: {identity_error}")
            path_identity[f"{law}/{name}"]=identity_error
            export=dest/f"{name}.npz"
            shutil.copyfile(weights_path,export)
            archived.append({"law":law,"architecture":name,"export":str(export.relative_to(args.archive)),
                             "sha256":digest(export),"identity":selected["identity"]})
        other="random" if law=="fixed" else "fixed"
        wrong=report["selected"][other]["linear"]
        try:
            load_inference(args.qualified/wrong["path"],wrong["identity"],whitening=white)
        except ValueError as error:
            if "whitening" not in str(error):
                raise
        else:
            raise ValueError("A wrong-law whitening map was accepted")
    try:
        observation_only(args.cohort,generation,"train","heldout",frequency)
    except ValueError as error:
        if "unavailable" not in str(error):
            raise
    else:
        raise ValueError("Heldout-strength inference was permitted in the training split")
    shutil.copyfile(args.cohort/"generation.json",args.archive/"generation.json")
    shutil.copyfile(args.cohort/"reference-inputs.npz",args.archive/"reference-inputs.npz")
    shutil.copyfile(args.qualified/"training.json",args.archive/"training.json")
    RUNNER["dump"](args.archive/"acceptance.json",{
        "status":"p6_4_pn_engineering_accepted","law_count":len(cfg["fit_laws"]),
        "train_per_law":cfg["train_count"],"validation_per_law":cfg["validation_count"],
        "run_budget_score_records":len(report["runs"]),"selected_exports":archived,
        "absolute_normalized_replay_error_nat":errors,
        "learned_probability_flow_path_identity_absolute_error_nat":path_identity,
        "heldout_training_rejected":True,
        "wrong_law_whitening_rejected":True,"p5_locked_read":False,
        "config_sha256":digest(CFG),"training_sha256":digest(args.archive/"training.json"),
        "conditional_reference_inputs_sha256":digest(args.archive/"reference-inputs.npz"),
        "scope":"two-day equal-arm PN engineering density; physical posterior calibration pending"})
    print("PN archive replay complete",flush=True)


if __name__=="__main__":
    main()
