#!/usr/bin/env python3
"""Recount both Gram walks, four Cholesky centers and the immutable original gate."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


PLAN=Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
PRIOR=Path("results/research/route-b/v193-step065a-precise-delay")
CODES=Path("scripts/research/route-b")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(root, code):
    plan=read(PLAN)
    frozen=digest(PLAN)
    gram=read(root/"gram-registration.json")
    ch=read(root/"chol-registration.json")
    require(frozen==gram["protocol_sha256"]==ch["protocol_sha256"] and
            ch["gram_registration_sha256"]==digest(root/"gram-registration.json"),
            "Covariance implementation binding changed")
    codes={"gram":code/"audit-tdcii-v193-step065a-covariance-rounding.py",
           "chol":code/"audit-tdcii-v193-step065a-cholesky-rounding.py",
           "native":code/"tdcii_cov_eft.c"}
    require(digest(codes["gram"])==gram["runner_sha256"] and
            digest(codes["chol"])==ch["runner_sha256"] and
            digest(codes["native"])==gram["native_sha256"]==ch["native_sha256"],
            "Code differs from preregistration")
    require(digest(root/"chol-known-answer-verified.json")==ch["known_answer_sha256"] and
            digest(root/"gram-known-answer.json")==gram["known_answer_sha256"],
            "Known answer provenance changed")
    paths={}
    covariance={}
    for side in "AB":
        lb=side.lower()
        receipt=root/f"gram-{lb}.json"
        paths[side]=digest(receipt)
        v=read(receipt)
        require(paths[side]==ch["gram_receipt_sha256"][side]
                and v["protocol_sha256"]==frozen and v["label"]==side
                and v["native"]["c_source_sha256"]==ch["native_sha256"]
                and v["batches"]==720 and v["sources"]==218547
                and not v["original_sha256_gate_passed"]
                and not v["held_out_physical_confirmation_opened"]
                and v["new_observation_draws"]==0,
                "Wrong all-source Gram receipt")
        require(v["bank_manifest_sha256"]==digest(PRIOR/"producers"/f"{lb}-source-bank.json")
                and len(v["bands"])==7 and v["historical_sha_matches"]=={"moments":3,"coefficient_files":606},
                "Changed stored bank")
        covariance[side]={"maximum_positive_diag_relative":max(
            item["compensated_vs_stored_maximum_positive_diagonal_relative"] for item in v["bands"]),
            "batches":v["batches"],"sources":v["sources"],
            "bands":[{"band":item["band"],"accumulation_radius_frobenius_upper":
                item["accumulation_radius_frobenius_upper"]} for item in v["bands"]]}
    centers={}
    envelopes=[]
    for center in plan["centers"]:
        d=read(root/f"chol-{center}.json")
        require(d["center"]==center and d["protocol_sha256"]==frozen and
                d["registration_sha256"]==digest(root/"chol-registration.json") and
                d["runner_sha256"]==ch["runner_sha256"] and not d["formal_52_started"]
                and not d["held_out_physical_confirmation_opened"]
                and not d["original_sha256_gate_passed"]
                and d["original_whitening_relative_allocation"]==ch["allocation"]==2e-11 and
                d["original_total_relative_gate"]==ch["total_gate"]==1e-10,"Wrong center or acceptance")
        centers[center]={}
        for side in "AB":
            b=d["banks"][side]
            require(b["compensated_Gram_evidence_sha256"]==paths[side]
                    and b["independent_all_source_H"]["source_actions"]==218547
                    and b["independent_all_source_H"]["four_phase_rays_per_source"]==4
                    and b["bank_manifest_sha256"]==ch["source_bank_sha256"][side],
                    "Wrong all-source chart or active denominator")
            scored={}
            for key,c in b["covariance_and_factor_rounding"].items():
                ep=[e for row in b["all_source_endpoint_whitening_upper"][key].values() for e in row.values()]
                require(len(ep)==24 and all(v["q_model_norm_squared_lower"]>0 for v in ep) and
                        c["forward"]["minimum_relative_covariance_eigenvalue_lower"]>0,
                        "Incomplete endpoints or uncertified positivity")
                m=[item["whitening_relative_upper_over_positive_q"] for item in ep]
                count=sum(x<=2e-11 for x in m)
                require(count==sum(x["within_original_whitening_allocation"] for x in ep),
                        "Endpoint acceptance changed")
                scored[key]={"endpoints":len(m),"passed_2e11_whitening_allocation":count,
                    "largest_whitening_endpoint_upper":max(m),
                    "inverse_scaled_frobenius_upper":c["inverse_scaled_frobenius_upper"],
                    "inverse_scaled_signed_observed_frobenius":c["signed_inverse_scaled_observed_frobenius"],
                    "scaled_signed_residual_frobenius_upper":c["scaled_residual_frobenius_upper"]}
                if key=="full_compensated_foreground_plus_represented_stationary":
                    envelopes.extend(m)
            centers[center][side]=scored
    require(len(centers)==4 and len(envelopes)==192,"Incomplete full endpoint denominators")
    return {"schema":"tdcii-v193-step065a-history-covariance-rounding-verified-summary-v1",
            "protocol_sha256":frozen,"source_covariance":covariance,"conditional_cholesky":centers,
            "endpoints":len(envelopes),"whitening_budget_passes":sum(x<=2e-11 for x in envelopes),
            "maximum_whitening_upper":max(envelopes),"original_sha256_gate_passed":False,
            "whole_forward_bound_certified":False,"formal_52_started":False,
            "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
            "legacy_sampling":plan["legacy_sampling"],"sealed_streams":plan["sealed_streams"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--code",type=Path,default=CODES)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=verify(a.evidence,a.code)
    with a.out.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
