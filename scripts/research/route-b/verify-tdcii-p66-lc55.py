#!/usr/bin/env python3
"""Independently recalculate the archived LC5.5 error gates and P label statistics."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path.cwd()
OUT=ROOT/"results/research/route-b/p66-tdcii-lc55"
CONFIG=ROOT/"configs/research/route-b/tdcii-p66-lc55.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def check(c,name):
    if not c:
        raise ValueError(name)


def compare(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)


def max_abs(a):
    return float(np.max(np.abs(a)))


def main():
    c=load(CONFIG)
    t=c["tolerances"]
    for name,value in c["artifacts"].items():
        check(sha(ROOT/name)==value,name)
    mixture=load(OUT/"mixture.json")
    phys=load(OUT/"physical.json")
    phase=load(OUT/"phase-isolation.json")
    noise=load(OUT/"noise-action.json")
    check(noise["script_sha256"]==sha(ROOT/"scripts/research/route-b/verify-lc55-noise-action.py") and
          noise["config_sha256"]==sha(CONFIG),"noise operator identity")
    check(noise["passed"] and noise["max_relative_error"]<=t["noise_cov_operator_rel"],"operator gate")
    kernel=sha(ROOT/"src/sgwb_diffusion/likelihoods/joint_score.py")
    run=sha(ROOT/"scripts/research/route-b/audit-tdcii-p66-lc55.py")
    for name,r in (("mixture",mixture),("physical",phys),("phase",phase)):
        check(r["config_sha256"]==sha(CONFIG) and r["protocol_sha256"]==sha(OUT/"protocol.md"),name)
        check(r["label_kernel_sha256"]==kernel and r["runner_sha256"]==run,name+" code")
        check(r["rss_bytes"]<=c["budget"]["rss_gib"]*2**30 and
              r["wall_seconds"]<=c["budget"]["seconds_per_stage"],name+" resources")
    check(phys["mixture_receipt_sha256"]==sha(OUT/"mixture.json") and
          phase["physical_receipt_sha256"]==sha(OUT/"physical.json"),"stage receipts")
    check(mixture["gradient_refinement_sha256"]==sha(OUT/"gradient-refinement.json"),"refinement")
    check(sha(OUT/"mixture.npz")==mixture["archive_sha256"],"mixture archive")
    check(sha(OUT/"mixture-initial.npz")==load(OUT/"mixture-initial.json")["archive_sha256"],"initial archive")
    for k,d in phys["artifact_sha256"].items():
        check(sha(OUT/k)==d,k)
    with np.load(OUT/"mixture.npz",allow_pickle=False) as f:
        for i,r in enumerate(mixture["checks"]):
            p=f[f"posterior_{i}"]
            j=f[f"joint_label_{i}"]
            s=np.sum(p[...,None]*j,axis=1)
            v=np.sum(p[...,None]*(j-s[:,None])**2,axis=1)
            compare(s,f[f"conditional_{i}"])
            compare(v,f[f"conditional_variance_{i}"])
            compare(max_abs(s-f[f"marginal_ad_{i}"]),r["fisher_autodiff_error_max"])
            compare(max_abs(j-f[f"joint_fd_{i}"]),r["joint_component_fd_max"])
            compare(max_abs(s-f[f"marginal_fd_{i}"]),r["mixture_marginal_fd_max"])
            pred=f[f"student_{i}"]
            risk=np.sum(p[...,None]*(j-pred[:,None])**2,axis=1)
            compare(risk,(pred-s)**2+v)
            compare(risk,f[f"conditional_risk_{i}"])
            compare(np.mean(risk@f["weights"]),mixture["loss"][i])
            direct=2*np.mean(np.sum((pred-s)[...,None]*
                       f[f"weight_jacobian_{i}"]*f["weights"][None,:,None],axis=1),axis=0)
            compare(direct,f[f"grad_manual_{i}"])
            rg=(4*f[f"grad_fd_{i}"][1]-f[f"grad_fd_{i}"][0])/3
            compare(max_abs(rg-f[f"grad_ad_{i}"]),r["gradient_richardson_fd_error"])
            check(max_abs(rg-f[f"grad_ad_{i}"])<=t["loss_gradient_abs"],"gradient")
    with np.load(OUT/"observations.npz",allow_pickle=False) as f:
        check(set(f.files)=={"observation"},"inference artifact schema")
        observations=f["observation"]
    with np.load(OUT/"teacher-diagnostic.npz",allow_pickle=False) as f:
        check(set(f.files)=={"directions","observation_sha256","role"} and f["role"].item()=="diagnostic","teacher schema")
        hashes=[hashlib.sha256(np.ascontiguousarray(v,dtype="<f8").tobytes()).hexdigest() for v in observations]
        check(hashes==f["observation_sha256"].tolist() and len(set(hashes))==len(hashes),"ordered join")
        labels=f["directions"]
    with np.load(OUT/"physical-label-audit.npz",allow_pickle=False) as f:
        check(np.array_equal(f["full_scores"],labels),"teacher equality")
        for domain,r in phys["results"].items():
            teacher=f[f"{domain}_scores"]
            pred=f[f"{domain}_G_predictor"]
            expected=f[f"{domain}_expected_fisher"].diagonal()
            cov=np.cov(teacher,rowvar=False)
            compare(cov,f[f"{domain}_empirical_fisher"])
            compare(np.sqrt(np.diag(cov)),r["score_sd"])
            compare(np.sqrt(expected),r["fisher_sd"])
            rel=max_abs((np.diag(cov)-expected)/expected)
            compare(rel,r["empirical_variance_relative_max"])
            errors=(teacher-pred)**2
            compare(errors.mean(axis=0),r["integrated_conditional_variance_upper_estimate"])
            compare(errors.std(axis=0,ddof=1)/np.sqrt(len(errors)),
                    r["integrated_conditional_variance_upper_mcse"])
            fd=f[f"{domain}_finite"]
            n=c["physical"]["nfinite_draws"]
            rich=(4*fd[:,1]-fd[:,0])/3
            score_err=np.max(np.abs(rich-teacher[:n].T),axis=1)
            compare(score_err,[v["error"] for v in r["diff"]])
            check((max(score_err[-3:])<=t["physical_fd_abs_nat_per_u"])==r["gates"]["score_fd"],"direction gate")
            check((domain=="full" or max(score_err[:10])<=t["physical_axis_fd_abs_nat_per_code"])==
                  r["gates"]["coordinate_fd"],"code axes gate")
            snr=max_abs(teacher.mean(axis=0)/(np.sqrt(expected)/np.sqrt(len(teacher))))
            compare(snr,r["score_mean_sigma_max"])
            chi=f[f"{domain}_chi2"].mean()
            compare(chi,r["samples_chi2_mean"])
            check((rel<=t["fisher_empirical_relative_diag"] and snr<=t["score_mean_standard_error_max"] and
                  abs(chi-r["coordinates"])/np.sqrt(2*r["coordinates"]/len(teacher))<=t["chi2_mean_sigmas"])==
                  r["gates"]["sampling_moments"],"moment gates")
    check(mixture["passed"] and all(mixture["gates"].values()),"mixture verdict")
    check(phase["passed"] and all(phase["tests"].values()),"phase verdict")
    check(phys["passed"]==(all(all(v["gates"].values()) for v in phys["results"].values()) and
                          phys["DWD_projection_relative"]<=t["component_overlap_rel"]),"physical verdict")
    print(json.dumps(dict(verified=True,passed=phys["passed"],mixture_cases=len(mixture["checks"]),
                          observation_count=len(observations),full_coordinates=observations.shape[1],
                          phase_checks=len(phase["tests"]),physical_gates={k:v["gates"] for k,v in phys["results"].items()},
                          operator_relative_error=noise["max_relative_error"],
                          sampling_paused=c["sampling_paused"]),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
