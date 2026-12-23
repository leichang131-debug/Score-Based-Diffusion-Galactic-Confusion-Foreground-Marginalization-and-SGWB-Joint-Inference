#!/usr/bin/env python3
"""Issue the v1.9.1 02.10 supplemental handoff from independently verified evidence."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

CONFIG = Path("configs/research/route-b/tdcii-v191-step0210-pressure.json")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def decide(root):
    cfg = read(CONFIG)
    root = Path(root)
    handoff_path = Path(cfg["prior_handoff"])/"handoff.json"
    handoff = read(handoff_path)["decision"]
    p = read(root/"physical-receipt.json")
    s = read(root/"screening.json")
    v = read(root/"independent-verification.json")
    reg = read(root/"registration.json")
    protocol = sha(CONFIG)
    require(v["stage"] == p["stage"] == s["stage"] == reg["stage"] == "formal"
            and protocol==reg["protocol_sha256"]==v["protocol_sha256"]==p["protocol_sha256"]==s["protocol_sha256"]
            and reg["protocol_commit"]==p["protocol_commit"]==v["protocol_commit"],
            "Pressure evidence is bound to another registered stage")
    require(v["passed"] and v["verifier_sha256"]==cfg["pressure_code_sha256"]["verify-tdcii-pressure-0210.py"],
            "Independent pressure replay missing")
    needed={"physical.npz","screening.json","screening-statistics.npz","physical-receipt.json",
            "physical-chunk-receipt.json","registration.json"}
    require(needed==set(v["verified_file_sha256"]),"Incomplete independent verification")
    for path,digest in v["verified_file_sha256"].items():
        require(sha(root/path)==digest,f"Evidence changed after independent acceptance: {path}")
    modes=cfg["phase_policy"]["sampling"]
    require(all(modes.values()) and modes==p["sampling"]==v["sampling"]==handoff["sampling"] and
            not any((p["item_03_opened"],p["reserved_streams_opened"],p["formal_029_stress_stream_opened"],
                     v["formal_029_reopened"],v["item_03_opened"],reg["item_03_opened"])),
            "Protected runs remained paused and sealed")
    require(handoff["audit_completed"] and handoff["all_formal_029_gates_passed"] and
            handoff["published_029_admission_preserved"] and not handoff["item_03_opened"] and
            handoff["formal_pressure_layers_absent"]==["low_acc_only","high_shallow_ast_only","overlap"],
            "Earlier 02.10 audit identity")
    lock=cfg["pressure_sample_lock"]
    n,r=lock["selected_centers_per_stratum"],lock["pairs_per_center"]
    require(lock["passed"] and n in (256,512) and r==32
            and p["center_counts"]==[n]*3 and p["pairs_per_center"]==[r]*3
            and s["centers_per_stratum"]==n and s["pairs_per_center"]==r,
            "Formal pressure assigned denominator")
    stat=v["statistics"]
    x=np.asarray(stat["risk_upper_pooled"])
    require(x.shape==(3,3) and np.isfinite(x).all() and len(s["risk_upper_pooled"])==3,
            "Incomplete risk endpoints")
    np.testing.assert_allclose(x,s["risk_upper_pooled"],rtol=0.,atol=2e-11)
    ep = x<=cfg["statistics"]["risk_margins"]
    passed = bool(ep.all())
    require(passed==s["passed_statistical_screen"]==stat["passed"]==v["independent_admission"],
            "Primary and independent gate discrepancy")
    limits=cfg["cost"]
    physical_wall=max(p["run_seconds"],p["library_seconds"]+p["center_compute_seconds"])
    wall=physical_wall+s["wall_seconds"]+v["elapsed_seconds"]
    memory=max(p["peak_rss_gib"],v["peak_rss_gib"])
    resource=(3*n*r<=limits["physical_pairs_max"] and wall<=limits["development_wall_seconds"]
              and memory<=limits["peak_rss_gib"])
    development=Path(cfg["pressure_development"])/"sample-size-lock.json"
    require(read(development)==lock and sha(development)==cfg["pinned_sha256"][str(development)],
            "Sample-size decision changed")
    phase_03_ready=passed and resource
    return dict(
        audit_completed=True, stage="02.10 independent pressure supplement",
        protocol_commit=reg["protocol_commit"],protocol_sha256=protocol,
        prior_0210_handoff_sha256=sha(handoff_path),formal_02_9_decision_preserved=True,
        pressure_statistical_passed=passed, pressure_resource_gate=resource,
        pressure_gates_by_endpoint=ep.tolist(), risk_upper_pooled=x.tolist(),
        denominators=dict(strata=s["strata"],centers_per_stratum=n,pairs_per_center=r,total_centers=3*n,
                          total_G_P_pairs=3*n*r,total_observations=2*3*n*r,resamples_per_stratum=s["bootstrap_draws"]),
        aggregate_wall_seconds=wall,peak_rss_gib=memory,
        step_02_10_handoff_passed=phase_03_ready,eligible_for_item_03_execution=phase_03_ready,
        item_03_opened=False,formal_029_stress_stream_opened=False,sampling=modes,
        limits="Eligibility concerns the future stratified item 03 only. Earlier sixth-order and full-band limitations remain; no change to the ten-parameter posterior or broad 02.9 result.",
        independent_verification_sha256=sha(root/"independent-verification.json"),
        verified_file_sha256=v["verified_file_sha256"],script_sha256=sha(Path(__file__)),
    )


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=decide(args.out)
    path=args.out/"decision.json"
    temp=path.with_name("."+path.name+".tmp")
    temp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    temp.replace(path)
    print(f"Pressure complete. 02.10 handoff passed: {result['step_02_10_handoff_passed']}. Item 03 remains sealed.")


if __name__=="__main__":
    main()
