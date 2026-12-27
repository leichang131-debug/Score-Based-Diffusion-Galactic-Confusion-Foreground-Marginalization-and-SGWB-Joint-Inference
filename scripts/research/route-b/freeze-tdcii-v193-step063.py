#!/usr/bin/env python3
"""Register the independent 06.3 development centers and numerical gates."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

import numpy as np


CFG = Path("configs/research/route-b")
R = Path("results/research/route-b")
S = Path("scripts/research/route-b")
D = R/"v193-step062"
PLAN = Path("docs/research-plan/route-ab")
PROTOCOL = CFG/"v193-step063/protocol.json"
RECEIPT = R/"v193-step063/input-freeze.json"
PARENT = CFG/"v193-step062/protocol.json"
ITEM03 = CFG/"tdcii-v191-step03.json"
MODEL_B = CFG/"tdcii-v191-step028-redo.json"
MODEL_E = CFG/"tdcii-v191-step025.json"
ANCHOR = R/"v191-step04-confirmation/probe-physical.npz"
ARCHIVED_CENTERS = (D/"solver-witness.npz", R/"v191-step024/pilot.npz", R/"v191-step028-redo/physical.npz",
                    R/"v191-step029-formal/physical.npz", R/"v191-step03-extrapolation/moment-diagnostics.npz", ANCHOR)
WEIGHTS = R/"v191-step028-redo/weights"
ROOTS = (2612930730,2612930731)
PAUSES = {"LC5.9_formal_paused":True, "P6.6.6_original_paused":True}
REVISION = "851814a2b5bedf800f1b380fc54fb35b3766208d"
STRATA = (
    ("interior-in-band", {9: [-2.85,-2.38]}),
    ("low-acc-low-peak", {0: [.5,3.], 9: [-2.995,-2.965]}),
    ("shallow-high-ast-high-peak", {6: [-10.25,-9.1], 7: [-.99,-.4], 9: [-1.85,-1.45]}),
    ("low-acc-high-ast-in-band", {0: [.5,3.], 6: [-10.25,-9.1], 7: [-.99,-.4], 9: [-2.85,-2.38]}),
    ("high-acc-low-ast", {0: [15.,20.], 6: [-14.,-13.25], 9: [-2.73,-2.40]}),
)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def signature(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8")).hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as stream:
        json.dump(obj,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")


def centers(prior, parent):
    midpoint = np.asarray(parent["panel"]["additional_diagnostics"][0]["theta"])
    with np.load(ANCHOR,allow_pickle=False) as f:
        np.testing.assert_array_equal(midpoint,f["theta"][0])
    rows = [{"id":"historical-anchor","stratum":"historical-anchor","theta":midpoint.tolist(),
             "role":"historical_replay","bounds":None}]
    core = prior[:,0,None]+np.ptp(prior,axis=1)[:,None]*np.array([.15,.85])
    for i,(label,changes) in enumerate(STRATA):
        bounds = core.copy()
        for index, interval in changes.items():
            bounds[index] = interval
        require(np.all(bounds[:,0] >= prior[:,0]) and np.all(bounds[:,1] <= prior[:,1]),
                f"Frozen stratum {label} extends outside the physical prior")
        key = [ROOTS[0],1,i]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        theta = bounds[:,0]+np.ptp(bounds,axis=1)*rng.random(len(bounds))
        rows.append({"id":label,"stratum":label,"theta":theta.tolist(),"role":"new_development",
                     "bounds":bounds.tolist(),"seed_key":key})
    return rows


def create_config():
    parent = read(PARENT)
    prior = np.asarray(read(ITEM03)["prior_bounds"])
    b,e = read(MODEL_B)["design"],read(MODEL_E)["design"]
    require(b["lambda_value"] == e["lambda"] == .5 and b["delta_cap"] == e["delta_max"] == .97,
            "Capacity parameters differ from the v1.9.3 contract")
    pin = (
        PARENT, ITEM03, MODEL_B, MODEL_E, PLAN/"route-ab-implementation-plan-v1.9.3.tex",
        PLAN/"v1.9.2-audit/bands.csv",D/"input-freeze.json",D/"independent-verification.json",
        D/"covariance-bank.json",D/"SHA256SUMS",*ARCHIVED_CENTERS,
        WEIGHTS/"physical-anchor.npz",WEIGHTS/"physical-B-2612692931.npz",WEIGHTS/"physical-B-2612692932.npz",
        S/"build-tdcii-v193-step0604-physical.py",S/"run-tdcii-v193-step062.py",
        S/"tdcii_v193_step062_gaussian.py",S/"audit-tdcii-v193-step0602-population.py",
        Path("src/sgwb_diffusion/likelihoods/tdcii_stationary_spectrum.py"),
        R/"v193-step0603/spectral-tables.npz",R/"v193-step0604/window-factors.npz",
        Path(parent["foreground"]["source_ids_archive"]),
    )
    return {
        "stage":"v1.9.3 06.3 independent development capacity and sound-wave information",
        "parent_commit":REVISION,"parent_report":str(D/"independent-verification.json"),
        "pinned_repository_sha256":{str(p):digest(p) for p in dict.fromkeys(pin)},
        "pinned_local_sha256":parent["pinned_local_sha256"],
        "geometry":parent["geometry"],"layout":parent["layout"],"ladders":parent["ladders"],
        "foreground":parent["foreground"],"action_and_whitening_probes":parent["action_and_whitening_probes"],
        "center_design":{
            "primary_root":ROOTS[0],"stream_algorithm":"PCG64/SeedSequence([root,1,stratum_index])",
            "replicates_per_stratum":1,"unselected_interval_in_prior_fraction":[.15,.85],
            "draw_policy":"An unconditional draw in each declared engineering box, with no observation or objective consulted.",
            "archived_center_min_prior_scaled_max_distance":1e-10,
            "historical_anchor_06_2_node":26,"historical_comparison_scope":"Replay separate from independent centers.",
            "archived_comparison_paths":list(map(str,ARCHIVED_CENTERS)),
        },
        "centers":centers(prior,parent),
        "tensor":{
            "projection_rng_root":ROOTS[1],"projection_rng_role":2,"projection_count":24,
            "explicit_subspace_dimension":8,"source_four_phases_rad_over_pi":[0,.25,.5,.75],
            "full_tensor":"Exact four signed source outer powers, full 60D diagonal/mixed and wide-window algebraic Frobenius bounds.",
            "chart":"D Cholesky-whitened real chart, with coherent source IDs across days and bins.",
            "contraction_gates":"Exact H, Jensen and Cauchy certificates, 60D diagonal/mixed terms, independent rays and restrictions in all selectors. Later 06.4/06.5 handles model fitting and compression."
        },
        "capacity":{
            "lambda":b["lambda_value"],"delta_cap":b["delta_cap"],
            "B_single_axis_cap":2*b["lambda_value"]*b["delta_cap"]**4,
            "E_single_axis_cap":2*e["lambda"]*e["delta_max"]**4,
            "B_seed_order":[2612692931,2612692932],
            "grouped_cap_per_active_orthogonal_direction":2*b["lambda_value"]*b["delta_cap"]**4,
            "positive_component_variance_delta_limit":1.0,
            "decision":"If a physical lower bound exceeds the single-axis cap, retire that covariance-matched family as a full tensor match on that panel. Exact H is a stronger mismatch test and necessary grouped-rank bound."
        },
        "sound":{
            "shifted_peak_hz":0.020732,"sound_indices":[8,9],"nuisance_indices":list(range(8)),
            "prior_bounds":prior.tolist(),"fisher_relative_svd_cutoffs":[1e-9,1e-8,1e-7],
            "fisher_main_cutoff":1e-8,"derivative_prior_steps":[.0005,.00025],
            "conditional_alternatives":["no_sound","shift_peak"],
            "conditioning":"Raw and diagonal-equilibrated covariance spectral conditions.",
            "scope":"Fixed nuisance finite Gaussian KL and variance, nuisance-projected local covariance tangent information in prior-width coordinates, cutoff sensitivity, and any separately verified feasible finite endpoint bounds."
        },
        "acceptance":{
            "moment_and_tensor_relative_max":1e-10,"covariance_relative_max":1e-10,
            "same_matrix_density_abs_nat_max":parent["acceptance"]["full_direct_reference_absolute_nat_max"],
            "component_covariance_symmetry_relative_max":1e-10,
            "physical_H_absolute_or_relative_scale_max":1e-8,
            "historical_external_H_abs_or_relative_scale_max":1e-7,
            "historical_external_KL_abs_nat_max":1e-6,
            "sound_KL_oracle_abs_nat_max":1e-6,
            "finite_difference_derivative_relative_max":5e-5,
            "fisher_normalized_psd_absolute_tolerance":1e-10,
            "engineering_scope":"Require six centers by fourteen selectors, exact sub-window D, retained source roster and positive factors, independent tensor closures, capacity classification and local nuisance information. A failed historical family motivates structurally enlarged 06.4 development. Scientific gain needs separate evidence."
        },
        "legacy_sampling":PAUSES,"held_out_physical_confirmation_opened":False,"production_admitted":False,
    }


def verify(config, protocol, verify_local):
    require(config == create_config(),"Freeze content, pinned input or deterministic centers changed")
    if verify_local:
        for name,key in config["pinned_local_sha256"].items():
            require(digest(name)==key,f"Physical input changed: {name}")
    parent = read(PARENT)
    summary = read(D/"independent-verification.json")
    require(summary["eligible_for_06_3_engineering"] and summary["all_exact_hann_panels_passed"]
            and summary["legacy_sampling"] == PAUSES and not summary["full_band_production_admitted"],
            "06.2 has not issued the exact-D development handoff")
    ids = {w["id"] for level in config["ladders"] for w in level["windows"]}
    require(set(summary["windows"]) == ids and len(ids)==14
            and all(w["dense_engineering_reference_passed"] for w in summary["windows"].values()),
            "06.2 did not pass all frozen selectors")
    theta = np.array([r["theta"] for r in config["centers"]])
    prior = np.asarray(config["sound"]["prior_bounds"])
    width = np.ptp(prior,axis=1)
    floor = config["center_design"]["archived_center_min_prior_scaled_max_distance"]
    distances = {}
    for path in ARCHIVED_CENTERS:
        with np.load(path,allow_pickle=False) as f:
            past = f["theta"].reshape(-1,theta.shape[1])
        minima = np.abs((theta[1:,None]-past[None])/width).max(axis=-1).min(axis=-1)
        distances[str(path)] = {"count":len(past),"minimum_prior_scaled_chebyshev":minima.tolist()}
    require(all(min(row["minimum_prior_scaled_chebyshev"])>floor for row in distances.values()),
            "A new center duplicates an archived center")
    pair_distance = np.abs((theta[1:,None]-theta[None,1:])/width).max(axis=-1)
    require(np.min(pair_distance[np.triu_indices(len(theta)-1,k=1)])>floor,
            "A new center duplicates another stratum")
    for seed in ROOTS:
        result = subprocess.run(["git","grep","-l","-w",str(seed),config["parent_commit"],"--","configs"],
                                check=False,capture_output=True,text=True)
        require(result.returncode==1,f"Prior protocol already uses stream namespace {seed}")
    require(config["foreground"] == parent["foreground"],"Foreground custody differs")
    return {
        "passed":True,"protocol_sha256":digest(protocol),
        "parent_report_sha256":digest(D/"independent-verification.json"),
        "centers_sha256":signature(theta),"new_center_count":len(theta)-1,"historical_anchor_count":1,
        "historical_center_comparisons":distances,"selector_count":len(ids),
        "pinned_repository_count":len(config["pinned_repository_sha256"]),
        "verified_local_input_count":len(config["pinned_local_sha256"]) if verify_local else 0,
        "source_count":config["foreground"]["source_ids_count"],
        "source_ids_sha256":config["foreground"]["source_ids_sha256"],
        "legacy_sampling":PAUSES,"held_out_physical_confirmation_opened":False,"production_admitted":False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--out",type=Path,default=RECEIPT)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--verify-local",action="store_true")
    options = parser.parse_args()
    if options.freeze:
        write(options.protocol,create_config())
    write(options.out,verify(read(options.protocol),options.protocol,options.verify_local))


if __name__ == "__main__":
    main()
