#!/usr/bin/env python3
"""Blind G/P likelihood regression and same-target P6.5 chain comparison."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from hashlib import sha256

import jax
import numpy as np
from scipy.optimize import minimize

from sgwb_diffusion.data.route_b_features import pack_xyz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_p6_contract import build_registry, read_contract, read_fft_bundle, verify_file
from sgwb_diffusion.inference.p6_delayed_mh import DelayedMH, Density
from sgwb_diffusion.inference.p6_diagnostics import diagnose
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, evaluate_corrected_likelihood, standard_normal_logpdf
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.likelihoods.tdcii_pn_reference import evaluate_pn_interaction
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import (
    _build_reference, _verify_files, CHANNEL_BASIS, CHANNEL_LOGDET)
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import load_inference
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract
from sgwb_diffusion.physics.tdcii_pn import gaussian_logpdf_blocks

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT/"configs/research/route-b/tdcii-p6-matrix.json"
CFG = PLAN.with_name("tdcii-p6-physical-sampler-smoke.json")
HANDOFF = ROOT/"results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, report):
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def frozen_reference(obs, frequency, plan):
    handoff=json.loads(HANDOFF.read_bytes())
    context=handoff["observation"]
    _, fixture, cache=[ROOT/context["paths"][key] for key in ("matrix","engineering_fixture","band_cache")]
    frozen=plan["reference_context_sha256"]
    _verify_files(((fixture,frozen["expected_fixture_sha256"]),(cache,frozen["expected_cache_sha256"])))
    sc=obs.conj()[..., :, None]*obs[..., None, :]
    with np.load(fixture,allow_pickle=False) as f,np.load(cache,allow_pickle=False) as c:
        np.testing.assert_array_equal(f["frequency"],frequency)
        case={"frequency":f["frequency"]}
        case.update({f"tables/{key}":f[f"table_{key}"] for key in ("response","acc_transfer","oms_transfer")})
        case |= {"data/fft_xyz":obs,"data/obs_csd_star":sc,"fft_psd_factor":f["fft_psd_factor"].item()}
        bounds=np.array(plan["prior"]["bounds_code"])
        return _build_reference(case,bounds,c),VPSchedule(**handoff["vp_schedule"])


class Target:
    def __init__(self,obs,reference,schedule,white,params,model,weights,solver):
        self.ref,self.schedule,self.white,self.params = reference,schedule,white,params
        self.model,self.weights = model,weights
        self.reader=jax.jit(model.evaluate)
        self.packed=pack_xyz(obs)
        self.state=white.apply(self.packed)
        self.raw_conditioned=np.einsum("ij,dfj->dfi",CHANNEL_BASIS,np.moveaxis(self.packed,0,-1))
        self.normalization=float(np.log(np.diff(reference.prior_bounds,axis=1)).sum())
        self.base_jac=np.prod(white.shape[:2])*CHANNEL_LOGDET
        self.fast=FlowSettings(**solver["candidate_fast"])
        self.tight=FlowSettings(**solver["strict_comparison"])

    def inside(self,t):
        return bool(np.all(t>=self.ref.prior_bounds[:,0]) and np.all(t<=self.ref.prior_bounds[:,1]))

    def base(self,t):
        return gaussian_logpdf_blocks(self.raw_conditioned,self.ref.conditioned_covariance(t))+self.base_jac

    def proxy(self,t):
        return self.base(t)-self.normalization

    def evaluate(self,t,settings,*,zero=False,original=False):
        ref=self.ref.prepare(t,self.schedule,whitening=self.white).gaussian
        r=zero_residual if zero else self.model.bind(self.weights,self.params.code_to_network(t),evaluator=self.reader)
        if original:
            return evaluate_corrected_likelihood(self.state,ref,CorrectedScore(ref,r),self.schedule,
                       standard_normal_logpdf,settings,log_abs_det=self.white.log_abs_det).log_b
        return evaluate_pn_interaction(self.state,ref,r,self.schedule,settings,self.base(t))

    def posterior(self,t):
        result=self.evaluate(t,self.fast)
        return Density(result.log_b-self.normalization,result.nfe)


def regression(target,nominal,cfg):
    low,high=target.ref.prior_bounds.T
    points={"bounded_nominal":nominal, "joint_peak_low":nominal.copy(),"joint_peak_high":nominal.copy(),
            "zero_acc_oms":np.r_[low[:2],nominal[2:]],"lower_corner":low,"upper_corner":high,
            "mixed_corner":np.where(np.arange(len(low))%2,high,low)}
    points["joint_peak_low"][-2:]=np.clip([nominal[-2]-.05*(high[-2]-low[-2]),-2.65],low[-2:],high[-2:])
    points["joint_peak_high"][-2:]=np.clip([nominal[-2]+.05*(high[-2]-low[-2]),-2.35],low[-2:],high[-2:])
    if list(points)!=cfg["tail_probes"]:
        raise ValueError("Unexpected G/P regression points")
    rows={}
    for name,t in points.items():
        fast=target.evaluate(t,target.fast)
        strict=target.evaluate(t,target.tight)
        zero=target.evaluate(t,target.tight,zero=True)
        original=target.evaluate(t,target.tight,zero=True,original=True)
        rows[name]={"theta":t.tolist(),"fast_log_b":fast.log_b,"strict_log_b":strict.log_b,
                    "zero_residual_error_nat":zero.log_r,"original_zero_error_nat":original-zero.log_g,
                    "stable_fast_strict_ratio_error_nat":fast.log_r-strict.log_r}
    max_pair=float(np.ptp([r["stable_fast_strict_ratio_error_nat"] for r in rows.values()]))
    zero=float(np.ptp([r["zero_residual_error_nat"] for r in rows.values()]))
    same=abs(target.evaluate(nominal,target.tight,original=True)-rows["bounded_nominal"]["strict_log_b"])
    passed=max_pair<=cfg["max_fast_strict_pair_error_nat"] and zero<=cfg["max_zero_residual_pair_error_nat"] and same<0.01
    return {"passed":bool(passed),"fast_vs_strict_pair_error_nat":max_pair,
            "zero_residual_pair_error_nat":zero,"center_original_vs_stable_nat":same,"points":rows}


def short_chains(target,center,cfg,law,identity,output):
    lo,hi=target.ref.prior_bounds.T
    scale=np.array(cfg["proposal_prior_fractions"])*(hi-lo)
    initials=[]
    for i,fp in enumerate(cfg["peak_starts"]):
        k=np.random.default_rng(np.random.SeedSequence([cfg["new_seed_namespace"],5,i]))
        t=np.clip(center+k.standard_normal(10)*scale,lo+.002*(hi-lo),hi-.002*(hi-lo))
        t[-1]=fp
        initials.append(t)
    runs={}
    for method_index,method in enumerate(cfg["methods"]):
        proxy=target.proxy if method=="delayed_acceptance_mh" else None
        chains,checks,hashes=[],[],[]
        for index,t in enumerate(initials):
            # Both methods share the same starts and seed index, with distinct uniforms after screening.
            seed=np.random.SeedSequence([cfg["new_seed_namespace"],("G","P").index(law),method_index,index])
            ident=identity|{"method":method,"chain":index,"config_sha256":digest(CFG)}
            state=DelayedMH.initialize(t,scale,seed,target.posterior,proxy,inside=target.inside)
            path=output/f"{method}-{index}.npz"
            draws,outcomes=[],[]
            for i in range(cfg["transitions"]):
                value,outcome=state.advance(target.posterior,proxy,inside=target.inside)
                draws.append(value)
                outcomes.append(outcome)
                if i+1==cfg["restart_at"]:
                    state.save(path,ident,np.asarray(draws),np.asarray(outcomes))
                    state, history, decisions=DelayedMH.load(path,ident,scale)
                    draws,outcomes=list(history),list(decisions)
            state.save(path,ident,np.asarray(draws),np.asarray(outcomes))
            replay=target.posterior(state.theta).log_value
            error=abs(replay-state.value)
            if error>1e-8:
                raise ValueError("Physical cached and direct target disagree")
            chains.append(draws)
            checks.append(state.counts|{"terminal_target_recheck_nat":error})
            hashes.append(digest(path))
            print(f"{law}/{method}/{index}: {state.counts['full_target_calls']} full calls",flush=True)
        stats=diagnose(np.array(chains),cfg["warmup"],{"axis":9,"upper_exclusive":-2.5})
        runs[method]={"diagnostics":stats,"chains":checks,"archive_sha256":hashes}
    return runs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gp",type=Path,required=True)
    p.add_argument("--oracle",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--regression-only",action="store_true")
    args=p.parse_args()
    jax.config.update("jax_enable_x64",True)
    oracle=json.loads(args.oracle.read_bytes())
    if oracle["status"]!="passed":
        raise ValueError("P6.5 analytic sampler gate must pass first")
    cfg=json.loads(CFG.read_bytes())
    plan,frequency,_=read_contract(ROOT,PLAN)
    generation=json.loads((args.gp/"generation.json").read_bytes())
    if generation["config_sha256"]!=digest(PLAN) or generation["realization_id"]!=cfg["observation"]:
        raise ValueError("Wrong G/P generation or registry")
    registry=build_registry(plan)["posterior_runs"]
    white=FixedWhitening.load(verify_file(ROOT,plan["sources"]["p5_whitening"]))
    weights_path=verify_file(ROOT,plan["models"][cfg["method"]][0])
    with np.load(weights_path,allow_pickle=False) as archive:
        model_identity=json.loads(archive["identity"].item())
    model,weights=load_inference(weights_path,model_identity,whitening=white)
    params=replace(ParameterContract.load(verify_file(ROOT,plan["sources"]["parameters"])),
                   prior_bounds=tuple(map(tuple,plan["prior"]["bounds_code"])))
    args.output.mkdir(parents=True,exist_ok=False)
    records={}
    for law in cfg["laws"]:
        run,= [r for r in registry if r["id"]==cfg["observation"] and r["cell"]==law and r["method"]==cfg["method"]]
        artifact,= [r for r in generation["bundles"] if r["run"]==run]
        obs=read_fft_bundle(args.gp/artifact["archive"],artifact["sha256"],run,frequency,plan["observation"]["shape"])
        ref,schedule=frozen_reference(obs,frequency,plan)
        target=Target(obs,ref,schedule,white,params,model,weights,plan["solver"])
        # No access to the evaluation-only truth archive.
        origin=np.mean(ref.prior_bounds,axis=1)
        width=np.diff(ref.prior_bounds,axis=1)[:,0]
        origin_score=target.proxy(origin)
        def objective(q):
            return -(target.proxy(origin+width*q/2)-origin_score)
        optimum=minimize(objective,np.zeros(10),method="L-BFGS-B",bounds=[(-.98,.98)]*10,
                         options={"maxiter":35})
        nominal=origin+width*np.asarray(optimum.x)/2
        check=regression(target,nominal,cfg)
        records[law]={"tail_gate":check,"blind_optimizer_success":bool(optimum.success),"runs":None}
        write(args.output/"physical.json",{"status":"regression","laws":records})
        if not check["passed"]:
            raise ValueError(f"{law} tail gate did not pass: {check['fast_vs_strict_pair_error_nat']:.6g}")
        if not args.regression_only:
            dest=args.output/law
            dest.mkdir()
            records[law]["runs"]=short_chains(target,nominal,cfg,law,
                run|{"bundle_sha256":artifact["sha256"],"whitening_sha256":white.fingerprint,
                     "target":"P6.5 stable B-linear fast","solver":plan["solver"]["candidate_fast"]},dest)
    write(args.output/"physical.json",{"phase":"P6.5","status":"short_chain_probe_completed" if not args.regression_only else "regression_only",
          "config_sha256":digest(CFG),"oracle_sha256":digest(args.oracle),"p5_locked_read":False,
          "truth_read":False,"laws":records})


if __name__=="__main__":
    main()
