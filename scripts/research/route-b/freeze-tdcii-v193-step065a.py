#!/usr/bin/env python3
"""Register the 06.5a plan and generate only its development-A roster."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import numpy as np

CONFIG=Path("configs/research/route-b/v193-step065a/protocol.json")
OLD=Path("configs/research/route-b/v193-step064/protocol.json")
PARENT=Path("results/research/route-b/v193-step064")
STRATA=Path("configs/research/route-b/tdcii-v191-step03.json")

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()

def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")

def make_layers():
    previous={x["name"]: x["physical_bounds"] for x in read(STRATA)["strata"]}
    common=previous["low_sound_peak"]
    designs=[
        ("acc_prior_face",previous["acc_prior_face"],{}),
        ("ast_slope_prior_face",previous["ast_slope_prior_face"],{}),
        ("acc_ast_overlap",previous["acc_ast_overlap"],{}),
        ("low_acc_only",previous["low_acc_only"],{9:[-2.995,-2.965]}),
        ("high_shallow_ast_only",previous["high_shallow_ast_only"],{9:[-1.85,-1.45]}),
        ("high_acc_extreme_low_ast",common,{0:[15.,20.],6:[-14.,-13.25],9:[-2.73,-2.4]}),
        ("extreme_low_ast_only",common,{0:[3.,15.],6:[-14.,-13.25],9:[-2.73,-2.4]}),
        ("interior_control",previous["interior_control"],{9:[-2.7,-2.45]}),
        ("low_sound_peak",common,{}),
        ("sound_peak_neighbor",previous["sound_peak_neighbor"],{}),
        ("in_band_peak",common,{9:[-2.38,-2.255]}),
        ("out_of_band_peak",common,{9:[-1.40,-.90]}),
        ("low_acc_in_band",previous["low_acc_only"],{9:[-2.70,-2.40]}),
    ]
    return [{"id":name,"bounds":[changes.get(i,bound) for i,bound in enumerate(base)]}
            for name,base,changes in designs]

def build():
    old=read(OLD)
    decision=read(PARENT/"decision.json")
    if not decision["candidate_disposition"]["eligible_for_06_5_independent_screen"]:
        raise ValueError("Missing 06.4 admission")
    pinned=[OLD, STRATA, PARENT/"decision.json", PARENT/"frames.npz",
            PARENT/"training-receipt.json", PARENT/"panel-receipt.json",
            Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py"),
            Path("results/research/route-b/v193-step063/source-bank.json"),
            Path("results/research/route-b/v193-step063/covariance-bank.json"),
            Path("results/research/route-b/v193-step0603/spectral-tables.npz"),
            Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz"),
            Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py"),
            Path("docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.tex")]
    grouped=["E_group","B","B_noDSM"]
    seeds=old["training"]["seeds"]
    for window in read(PARENT/"training-receipt.json")["windows"].values():
        for seed in seeds:
            for arm in grouped:
                slot=window["runs"][str(seed)]["arms"][arm]
                path=PARENT/slot["model_file"]
                if digest(path)!=slot["model_sha256"]:
                    raise ValueError(f"Changed frozen weight {path}")
                pinned.append(path)
    layers=make_layers()
    return {
        "schema":"tdcii-v193-step065a-v1",
        "stage":"06.5a independent stratified moments and density checks",
        "scope":"Two-day equal-arm dense D, development-A feasibility before independent design B or physical confirmation.",
        "windows":old["windows"],"layout":old["layout"],"foreground":old["foreground"],
        "prior_bounds":old["prior_bounds"],"center_layers":layers,
        "layer_rule":"First matching closed box in registry order. Draw uniformly within a box and reject any earlier box. Fixed faces are exact. Layers have equal weight and centers within a layer have equal weight.",
        "method_arms":grouped,"seeds":seeds,
        "pinned_sha256":{str(path):digest(path) for path in pinned},
        "physical_runner":{
            "draws_per_center":16,"draw_block_size":8,
            "stream_roots":{"development_a":2612930651,"development_b":2612930652,
                            "confirmation_a":2612930653,"confirmation_b":2612930654},
            "root_roles":{"center":1,"stationary":2,"matched_foreground":3,"random_phase":4,
                          "bootstrap":5,"diagnostic_projection":6,"design_trials":7},
            "tail_projection_count":24,"tail_projection_root":2612930656,
            "tail_probs":[.99,.999],
            "joint_exceedance":"Both absolute standardized projections v0.z and v1.z exceed the Gaussian absolute 99% quantile.",
            "tail_precision":{"minimum_events_for_certification":40,"minimum_centers_with_event":12,
                              "max_probability_halfwidth":{"0.99":.005,"0.999":.0005}},
            "fd_two_prior_scaled_step_sizes":[.000125,.0000625],
            "fd_directions":old["derivatives"]["directions"],"fd_labels":old["derivatives"]["direction_labels"],
            "fd_observations_per_law":2,
            "fd_selection":"First center per layer in development A. Same fixed raw y and all methods. Two central steps in the interior and inward second-order at a face.",
        },
        "statistics":{
            "families":["diagonal","mixed","projection","tensor"],"primary_arm":"B",
            "original_four":["diagonal","mixed"],"confidence_alpha":.05,"bootstrap_draws":262144,
            "multiplicity":"Both endpoint families protect all 13 layers and 3 windows. Reuse whole-center indices for seed, arm and window within layer.",
            "acceptance":{"four_nonpositive":True,"eight_nonpositive":True,"each_tensor_strict_negative":True,
                          "fixed_y_two_step_max_nat_per_u":.001,"numeric_moment_relative_max":1e-10,
                          "minimum_positive_scale":1e-12,"joint_power_min":.8,"false_pass_max":.05,
                          "missing_center_max":0},
            "scale_rule":"Positive independent development-A physical target RMS per window and family with registered floor. When target norms are bounded, carry a certified positive upper scale and report its range. Development-A results are descriptive.",
            "bound_rule":"Every diagonal and upper-triangular mixed term and the complete tensor use exact contraction or a certified full-denominator envelope. Add numerical envelopes before reweight. Projections are separately independent.",
            "tensor_slice_refine_levels":[64,256,1024],"exact_slice_dimensions":[60,192],
            "tensor_truncation_relative_float64_guard":1e-10,"double_trace_low_acc_watch_fraction":.50,
            "trace_rule":"Report physical all-source H, candidate H and normalized error. The 0.50 watch is diagnostic and leaves the phase-4 gates in force.",
        },
        "design":{
            "development_a":{"centers_per_layer":4,"draws_per_center":16,"registered_pair_count":len(layers)*64},
            "design_candidates_centers_per_layer":[32,64,128,256,512],
            "design_candidates_pairs_per_center":[16,32,64],
            "min_meaningful_delta":.05,"planning_mean_improvement":.15,
            "design_inference_scale":"Normalized moment risks. These effects guide the design and do not change the original zero gate.",
            "development_b":"Requires a feasible nomination from A. New physical realizations and calibrated zero, skew, high leverage and joint alternative scenarios. Sample size must be derived anew.",
            "confirmation_a":"Sealed until independent development B passes simultaneous false-approval ≤.05 and joint power ≥.80 and a separate sample-size lock is signed.",
            "confirmation_b":"Reserved for 06.5b LC5.7, conditional on successful formal 06.5a.",
            "development_a_wall_seconds_per_worker_max":3600,"maximum_projected_full_band_cpu_hours":48,
            "signed_confirmation_size":None,
        },
        "legacy_sampling":decision["legacy_sampling"],
    }

def match(theta,bounds):
    a=np.asarray(bounds)
    return np.all((theta>=a[:,0]) & (theta<=a[:,1]))

def generate(protocol,out):
    cfg=read(protocol)
    for path,signature in cfg["pinned_sha256"].items():
        if digest(path)!=signature:
            raise ValueError(f"Changed input {path}")
    if not all(cfg["legacy_sampling"].values()):
        raise ValueError("Original chains must remain paused")
    old=read(OLD)["centers"]
    used=np.asarray([r["theta"] for r in old])
    fit=np.asarray([r["theta"] for r in old if r["role"]=="fit"])
    prior=np.asarray(cfg["prior_bounds"])
    width=np.diff(prior).ravel()
    root=cfg["physical_runner"]["stream_roots"]["development_a"]
    layers=cfg["center_layers"]
    count=cfg["design"]["development_a"]["centers_per_layer"]
    rows=[]
    for li,entry in enumerate(layers):
        box=np.asarray(entry["bounds"],dtype=float)
        if np.any(box[:,0]<prior[:,0]) or np.any(box[:,1]>prior[:,1]) or np.any(box[:,0]>box[:,1]):
            raise ValueError(f"Bad box {entry['id']}")
        for repeat in range(count):
            ordinal=li*count+repeat
            rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([root,1,ordinal])))
            for trial in range(1,1001):
                theta=rng.uniform(box[:,0],box[:,1])
                if not any(match(theta,earlier["bounds"]) for earlier in layers[:li]):
                    break
            else:
                raise ValueError(f"Could not draw from {entry['id']}")
            if np.any(np.all(used==theta,axis=1)):
                raise ValueError("Center collides with physical development history")
            signature=sha256(np.ascontiguousarray(theta,dtype="<f8")).hexdigest()
            rows.append({"id":f"a-{ordinal:03d}","ordinal":ordinal,"layer":entry["id"],
                         "theta":theta.tolist(),"theta_sha256":signature,"box_draw_attempts":trial,
                         "nearest_fit_distance":float(np.min(np.linalg.norm((fit-theta)/width,axis=1))),
                         "fit_box_extrapolation":bool(np.any((theta<fit.min(axis=0)) | (theta>fit.max(axis=0)))),
                         "fixed_y_probe":repeat==0})
    if len({x["theta_sha256"] for x in rows})!=len(rows):
        raise ValueError("Repeated developer center")
    write(out,{"protocol_sha256":digest(protocol),"stream":"development_a","stream_root":root,
               "scope":"independent design feasibility only","centers":rows,
               "registered_centers":len(rows),"draws_per_center":cfg["physical_runner"]["draws_per_center"],
               "sealed":["development_b","confirmation_a","confirmation_b"],"legacy_sampling":cfg["legacy_sampling"]})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=CONFIG)
    p.add_argument("--build",action="store_true")
    p.add_argument("--development-a",type=Path)
    args=p.parse_args()
    if args.build==bool(args.development_a):
        p.error("Choose --build or --development-a")
    if args.build:
        write(args.protocol,build())
    else:
        generate(args.protocol,args.development_a)
if __name__=="__main__":
    main()
