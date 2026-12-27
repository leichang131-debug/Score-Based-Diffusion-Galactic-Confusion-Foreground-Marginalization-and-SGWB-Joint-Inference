#!/usr/bin/env python3
"""Verify the frozen development registry and build a fail-closed 06.5a decision."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

CONFIG=Path("configs/research/route-b/v193-step065a/protocol.json")
DEFAULT=Path("results/research/route-b/v193-step065a")

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()

def need(ok,why):
    if not ok:
        raise ValueError(why)

def verify_manifest(root):
    actual={p.relative_to(root).as_posix() for p in root.rglob("*")
            if p.is_file() and p.name!="SHA256SUMS"}
    recorded={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        signature,name=line.split("  ",1)
        need(name in actual and name not in recorded and digest(root/name)==signature,
             f"Invalid release file {name}")
        recorded[name]=signature
    need(actual==recorded.keys(),"Release manifest is incomplete")

def verify_stress(root,cfg,registry):
    cases={x["id"]:x for x in registry["centers"]}
    output={}
    gap=0.
    for path in sorted((root/"controls").glob("independent-[0-9][0-9][0-9].json")):
        row=read(path)
        case=row["center"]
        need(row["registry_sha256"]==digest(root/"development-a-registry.json")
             and row["protocol_sha256"]==digest(CONFIG) and case==cases[case["id"]]
             and row["source_count"]==cfg["foreground"]["source_ids_count"]
             and not row["observation_rng_used"],"Unbound independent Wick contraction")
        main=root/"development-a"/f"center-{case['ordinal']:03d}.json"
        if not main.exists():
            continue
        archive=read(main)
        result={}
        for label,window in row["windows"].items():
            exact=archive["windows"][label]["tensor"]
            np.testing.assert_allclose(window["physical_axis_k4"],exact["physical"]["axis_k4"],
                                       rtol=5e-9,atol=1e-12)
            need(set(window["candidate"])==set(exact["candidates"]),"Independent Wick proof lost models")
            for name,value in window["candidate"].items():
                observed=exact["candidates"][name]["full"]["raw_squared_error_delta"]
                need(observed[0]==observed[1],"Expected exact full tensor numerator")
                np.testing.assert_allclose(value["raw_delta"],observed[0],rtol=5e-9,atol=1e-11)
                gap=max(gap,abs(value["raw_delta"]-observed[0]))
            result[label]={name:val["raw_delta"] for name,val in window["candidate"].items()
                           if name.startswith("B-")}
        output[case["id"]]=result
    need({"a-018","a-021"}<=set(output),"Independent adverse full-band controls missing")
    return {"max_abs_full_delta_replay":gap,"two_B_seeds_full_tensor_delta":output}

def decide(root):
    registry=read(root/"development-a-registry.json")
    audit=read(root/"independent-verification.json")
    capacity=read(root/"grouped-capacity.json")
    cfg=read(CONFIG)
    need(audit["protocol_sha256"]==registry["protocol_sha256"]==digest(CONFIG)
         and audit["registry_sha256"]==capacity["registry_sha256"]==digest(root/"development-a-registry.json")
         and audit["raw_npz_replay_enabled"],"Archive did not replay raw data and registered parameters")
    need(audit["sealed_streams"]==registry["sealed"]==["development_b","confirmation_a","confirmation_b"]
         and audit["legacy_sampling"]==registry["legacy_sampling"]==cfg["legacy_sampling"]
         and all(cfg["legacy_sampling"].values()),"A protected stream or paused chain changed")
    planned=registry["registered_centers"]
    measured=audit["input_center_count"]
    need(planned==audit["frozen_center_count"]
         and measured*registry["draws_per_center"]==audit["realized_pair_count"]
         and planned-measured==len(audit["missing_center_ids"])
         and capacity["measured_centers"]==measured,"Wrong analysis denominator")
    cache_path=root/"controls"/"coefficient-cache-manifest.json"
    source_archive="results/research/route-b/v193-step063/source-bank.json"
    cache=read(cache_path)
    need(cache["source_bank_sha256"]==cfg["pinned_sha256"][source_archive],"Unbound source cache")
    artifacts=sorted((root/"development-a").glob("center-[0-9][0-9][0-9].json"))
    need(len(artifacts)==measured and audit["runner_sources_independently_bound"],
         "Decision does not have complete runner custody")
    cache_hash=digest(cache_path)
    for report_path in artifacts:
        report_row=read(report_path)
        proof=report_row["custody"]["source_and_model_custody"]
        if proof.get("coefficient_cache_manifest_sha256") is not None:
            need(proof["coefficient_cache_manifest_sha256"]==cache_hash,"Changed cache provenance")
    known=read(root/"controls"/"tensor-known-answer.json")
    matched=read(root/"controls"/"shared-path-001.json")
    chosen=read(root/"controls"/"balanced-fd-replay-012.json")
    need(chosen["comparison_passed"] and chosen["direct_passed_original_gate"]
         and chosen["relative_passed_original_gate"]
         and chosen["direct_receipt_sha256"]==digest(root/"shared-balanced-012"/"center-012.json")
         and chosen["relative_receipt_sha256"]==digest(root/"development-a"/"center-012.json"),
         "Alternate derivative chart replay is unbound")
    need(known["verdict"]=="pass" and matched["passed"] and matched["identical_shared_witness_arrays"]==49,
         "Tensor or cache replay known answer missing")
    report=audit["statistical_moment_result"]["status_by_stratum"]
    by_windows={}
    for spec in cfg["windows"]:
        name=spec["id"]
        finished={layer:row["windows"][name] for layer,row in report.items() if row["windows"].get(name)}
        by_windows[name]={
            "complete_layers":len(finished),
            "original_four_pass_layers":sum(x["original_pass"] for x in finished.values()),
            "expanded_eight_pass_layers":sum(x["expanded_pass"] for x in finished.values()),
            "failed_original_four_layers":[l for l,x in finished.items() if not x["original_pass"]],
            "failed_expanded_eight_layers":[l for l,x in finished.items() if not x["expanded_pass"]],
        }
    d=audit["admission"]
    need(not d["authorizes_formal_065a_or_065b"] and not d["independent_design_B_complete"],
         "Expected development-A receipts only")
    blocked=[label for passed,label in (
        (planned==measured,"Scheduled development-A centers are missing."),
        (d["all_moment_families_pass"],"The per-layer moment upper bounds do not all qualify."),
        (d["all_precision_vs_whitening_diagnostics_meet_numeric_moment_tolerance"],
         "The retained full-band precision-to-whitening discrepancy exceeds the numerical tolerance."),
        (d["fixed_y_probes_complete_and_pass"],"Fixed-observation score verification is incomplete or over tolerance."),
        (d["frozen_sample_size_grid_has_desirable_rare_event_power"],
         "The frozen sample-size grid misses the count-power target for the .999 tail."),
        (d["independent_design_B_complete"],"Independent development B remains sealed."),
    ) if not passed]
    return {
        "stage":"06.5a",
        "status":"development_A_complete_formal_qualification_withheld" if planned==measured else
                 "development_A_partial_formal_qualification_withheld",
        "registered_centers":planned,"verified_centers":measured,
        "registered_GP_pairs":audit["frozen_pair_count"],"verified_GP_pairs":audit["realized_pair_count"],
        "developer_moment_results_by_window":by_windows,
        "independent_stress_tensor":verify_stress(root,cfg,registry),
        "precision_guard_diagnostic":audit["retained_covariance_precision_vs_whitening"],
        "blockers":blocked,"eligible_for_06_5b":False,"formal_06_5a_passed":False,
        "held_out_physical_confirmation_opened":False,"sealed_streams":audit["sealed_streams"],
        "legacy_sampling":audit["legacy_sampling"],
        "protocol_sha256":digest(CONFIG),"registry_sha256":digest(root/"development-a-registry.json"),
        "independent_verification_sha256":digest(root/"independent-verification.json"),
        "grouped_capacity_sha256":digest(root/"grouped-capacity.json"),
        "verifier_sha256":digest(Path(__file__)),
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.verify:
        verify_manifest(args.root)
    result=decide(args.root)
    if args.verify:
        need(result==read(args.root/"decision.json"),"Stored decision differs from recomputed decision")
    payload=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(payload)
    else:
        print(payload,end="")

if __name__=="__main__":
    main()
