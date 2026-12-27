#!/usr/bin/env python3
"""Register the 06.4 grouped-likelihood design before any physical fitting."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

import numpy as np


C = Path("configs/research/route-b")
R = Path("results/research/route-b")
S = Path("scripts/research/route-b")
P = R/"v193-step063"
PROTOCOL = C/"v193-step064/protocol.json"
FREEZE = R/"v193-step064/input-freeze.json"
PARENT_PROTOCOL = C/"v193-step063/protocol.json"
PARENT_COMMIT = "8908996117216b21fb67d68cb91be5b027bb34dd"
PLAN = Path("docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.tex")
ROOTS = tuple(range(2612930740,2612930746))
PAUSED = {"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
RANKS = {"five-scattered":32, "f16-0":64, "f395-0":128}


def data(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as src:
        return file_digest(src,"sha256").hexdigest()


def identity(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8")).hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as dst:
        json.dump(payload,dst,indent=2,allow_nan=False)
        dst.write("\n")


def new_centers(parent):
    centers = []
    for i,entry in enumerate(parent["centers"]):
        item = dict(entry)
        item["role"] = "basis_anchor" if i==0 else "fit"
        item["parent_index"] = i
        centers.append(item)
    for i,entry in enumerate(parent["centers"][1:]):
        bounds = np.asarray(entry["bounds"])
        key = [ROOTS[0],1,i]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        value = bounds[:,0]+np.ptp(bounds,axis=1)*rng.random(10)
        centers.append({"id":entry["id"]+"-validation","stratum":entry["stratum"],"bounds":entry["bounds"],
                        "theta":value.tolist(),"role":"validation","seed_key":key})
    return centers


def make():
    prev = data(PARENT_PROTOCOL)
    parent = data(P/"independent-verification.json")
    require(parent["eligible_for_06_4_engineering"] and parent["passed"]
            and not parent["B_full_band_production_admitted"],"06.3 D handoff missing")
    refs = {
        w["id"]:w["fft_bins"] for level in prev["ladders"] for w in level["windows"]
    }
    roster = [PARENT_PROTOCOL,PLAN,P/"SHA256SUMS",P/"input-freeze.json",P/"source-bank.json",
              P/"covariance-bank.json",P/"dense-bridge.json",P/"independent-verification.json",
              P/"tensor-receipt.json",P/"tensor-witness.npz",P/"scatter-tensor-norm.json",
              P/"sound-information.json",S/"build-tdcii-v193-step063-bank.py",
              S/"run-tdcii-v193-step063-tensor.py",S/"build-tdcii-v193-step063-source-bank.py",
              S/"measure-tdcii-v193-step063-information.py",S/"tdcii_v193_step062_gaussian.py",
              S/"tdcii_explicit_density.py",S/"tdcii_explicit_tensor.py",
              Path("results/research/route-b/v193-step0603/spectral-tables.npz"),
              Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz"),
              Path(prev["foreground"]["source_ids_archive"]),
              C/"tdcii-v191-step028-redo.json",
              R/"v191-step028-redo/weights/physical-B-2612692931.npz",
              R/"v191-step028-redo/weights/physical-B-2612692932.npz",
              R/"v191-step028-redo/weights/physical-anchor.npz"]
    return {
        "stage":"v1.9.3 06.4 normalized grouped physical development",
        "parent_commit":PARENT_COMMIT,"parent_report":str(P/"independent-verification.json"),
        "pinned_repository_sha256":{str(path):digest(path) for path in roster},
        "geometry":prev["geometry"],"layout":prev["layout"],"foreground":prev["foreground"],
        "prior_bounds":prev["sound"]["prior_bounds"],"centers":new_centers(prev),
        "windows":[{"id":label,"fft_bins":refs[label],"rank":r,"dimension":12*len(refs[label])}
                   for label,r in RANKS.items()],
        "projection":{"selector_id":"five-scattered","parent_id":"f395-0","seed":ROOTS[4],
                      "tail_draws":8192,"physical_tail_draws":256,"tail_probs":[.99,.999],
                      "probe_count":24,"control_delta":.65},
        "derivatives":{
            "seed":ROOTS[5],"fixed_y_observations":2,"relative_step_sizes":[.001,.0005],
            "physical_centers":["historical-anchor","low-acc-low-peak-validation"],
            "direction_labels":["galactic_A2_alpha2","acc_ast","sound_wave"],
            "directions":[[0.,0.,0.,0.,-.21,.29,0.,0.,0.,0.],
                          [1.6,0.,0.,0.,0.,0.,-2.35,0.,0.,0.],
                          [0.,0.,0.,0.,0.,0.,0.,0.,-1.37,-.5]],
            "scope":"Hold observed raw y fixed. Include Gaussian factor, density determinant, trainable head and mixing terms, and test varying group frames and normalizing weights on separate smooth controls."
        },
        "models":{
            "lambda":.5,"delta_cap":.97,"groups":2,"ranks":RANKS,
            "basis_top_atoms":512,"head_hidden_width":16,"initial_delta_clip":[.02,.90],
            "basis_policy":"Historical anchor alone. Pivoted QR and left singular directions from identical frozen whitened phase atoms, with deterministic signs and completion. Freeze signed directions in each native-white chart for all centers and heads.",
            "arm_policy":{
                "D":"Complete finite-window Gaussian in each selected chart.",
                "L":"Shared-frame conditional diagonal Gaussian variance correction trained as a development linear control.",
                "E_legacy":"Single-active physical E capacity counterexample retained from 06.3. Evaluate only feasible domains and label the scope.",
                "E_group":"Same normalized family and matched epochs and seed starts. Source physical fourth projections and exact model Gram only.",
                "B":"Fixed positive conditional density with clean P likelihood, shared physics losses and analytic VP observation-score DSM.",
                "B_noDSM":"Same B including remaining losses, order, init, noise, batches and costs tracked. DSM coefficient exactly zero."
            },
        },
        "training":{
            "seeds":[ROOTS[2],ROOTS[3]],"data_root":ROOTS[1],"center_root":ROOTS[0],
            "updates":192,"batch_size":16,"draws_per_center":16,"noise_replicates_per_update":1,
            "optimizer":{"name":"Adam","lr":.008,"ema_decay":.95,"betas":[.9,.999],"eps":1e-8},
            "loss":{"tensor":1.,"double_trace":.2,"clean_nll":.05,"dsm":1.},
            "vp":{"beta_start":.1,"beta_end":20.,"t_min":.015},
            "loss_scaling":"Normalize source tensor and H losses by positive source statistics at the fit center (with floor 1e-12). Clean likelihood and exact analytic score residual use the union-frame dimension. Frozen data and targets determine common physical per-axis initialization, followed by seed-matched small head starts.",
            "selection":"One preregistered basis/rank per window and final EMA per arm and seed. Zero tuning choices after training.",
            "scope":"One source-roster phase generation per center and realization shared across projected windows. Train only on fit rows. Five new validation centers and independently seeded realizations act as a development gate. Prior LC5.8 and 06.5 confirmation streams stay sealed."
        },
        "acceptance":{
            "orthogonality_relative_max":1e-10,"moment_relative_max":1e-10,
            "whitening_covariance_relative_max":1e-10,"zero_correction_nat_max":1e-7,
            "normalized_small_quadrature_abs_max":1e-8,
            "tensor_contraction_relative_max":1e-10,
            "fixed_y_derivative_abs_nat_per_u_max":.001,"toy_derivative_abs_max":1e-6,
            "frozen_budget_groups":2,"required_new_validation_centers":5,
            "noninferior_condition":"Both B seeds must show strict mean full tensor squared error improvement against D at every registered window, and positive mean improvement on the pressure-window aggregate. Retain every held-out row; separately report H relative error, marginal Fisher and NLL/scores. E_group/B_noDSM are equal-budget mechanistic comparators.",
            "strict_solver_gates":"Density, whitening, determinant, mean/covariance, orthogonal ranks, synthetic matched mixture, fixed-raw-y derivatives, and exact complete tensor Gram contractions checked for every declared domain.",
            "scope":"06.4 development only; independent development holdout and engineering gates. 06.5 confirmation, tail tests, H accuracy under stress and broader production each need their own validation.",
        },
        "legacy_sampling":PAUSED,"held_out_physical_confirmation_opened":False,"production_admitted":False,
    }


def verify(cfg,path):
    require(cfg == make(),"Frozen schedule, input hashes or parameters changed")
    parent = data(P/"independent-verification.json")
    parent_bank = data(P/"covariance-bank.json")
    require(cfg["legacy_sampling"]==parent["legacy_sampling"]==PAUSED and
            not cfg["held_out_physical_confirmation_opened"],"Sampling or blind stream scope changed")
    for root in ROOTS:
        hit = subprocess.run(["git","grep","-l","-w",str(root),PARENT_COMMIT,"--","configs"],
                              check=False,capture_output=True,text=True)
        require(hit.returncode==1,f"Random seed namespace already used: {root}")
    rows = cfg["centers"]
    old = np.array([x["theta"] for x in parent_bank["nodes"]])
    new = np.array([x["theta"] for x in rows[6:]])
    np.testing.assert_array_equal(old,[x["theta"] for x in rows[:6]])
    width = np.ptp(cfg["prior_bounds"],axis=1)
    roster = [old]
    for name in data(PARENT_PROTOCOL)["center_design"]["archived_comparison_paths"]:
        with np.load(name,allow_pickle=False) as archive:
            roster.append(archive["theta"].reshape(-1,10))
    past = np.vstack(roster)
    gap = np.abs((new[:,None]-past[None])/width).max(axis=-1).min(axis=1)
    pair = np.abs((new[:,None]-new[None,:])/width).max(axis=-1)
    require(np.min(gap)>1e-10 and np.min(pair[np.triu_indices(len(new),1)])>1e-10,"Validation draw repeats a registered center")
    require(len(rows)==11 and len(cfg["windows"])==3 and
            all(parent["centers"][rows[0]["id"]]["windows"][w["id"]]["quadrature"]["H_P"] <
                w["rank"]*2*cfg["models"]["lambda"]*cfg["models"]["delta_cap"]**4 for w in cfg["windows"]),
            "Missing denominator or historical rank capacity")
    return {
        "protocol_sha256":digest(path),"parent_receipt_sha256":digest(P/"independent-verification.json"),
        "pinned_repository_count":len(cfg["pinned_repository_sha256"]),
        "theta_sha256":identity([x["theta"] for x in rows]),
        "center_inventory":{"basis_anchor":1,"fit":5,"validation":5},
        "minimum_scaled_validation_distance_each":gap.tolist(),
        "registered_windows":[x["id"] for x in cfg["windows"]],
        "legacy_sampling":PAUSED,"held_out_physical_confirmation_opened":False,
        "production_admitted":False,"passed":True,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--out",type=Path,default=FREEZE)
    parser.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        write(args.protocol,make())
    write(args.out,verify(data(args.protocol),args.protocol))


if __name__=="__main__":
    main()
