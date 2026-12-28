#!/usr/bin/env python3
"""Run exact necessary interval tests on the committed four canary receipts."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path


FROZEN=Path("configs/research/route-b/v193-step065a/high-precision-recheck.json")
CANARIES=Path("results/research/route-b/v193-step065a-rebuilt-equivalence")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def exact(x):
    return Fraction.from_float(float(x))


def positive_intersection(a,b,eps):
    """Interval for a common positive true value within relative eps of both."""
    require(a>=0 and b>=0 and 0<=eps<1,"Invalid shared-positive interval")
    lo=max(a,b)/(1+eps)
    hi=min(a,b)/(1-eps)
    return lo,hi


def itemcheck(item,eps):
    a_q,a_c,b_q,b_c=(exact(item[k]) for k in ("q","c","independent_q","independent_c"))
    lo_q,hi_q=positive_intersection(a_q,b_q,eps)
    lo_c,hi_c=positive_intersection(a_c,b_c,eps)
    overlap=lo_q<=hi_q and lo_c<=hi_c
    a_delta=a_q-2*a_c
    b_delta=b_q-2*b_c
    common_scale_lower=lo_q+2*lo_c
    common_scale_upper=hi_q+2*hi_c
    # If a common value exists, its positive q + 2c scale cannot exceed this upper bound.
    common_signed_possible=overlap and abs(a_delta-b_delta)<=2*eps*common_scale_upper
    prior_lo,prior_hi=map(exact,item["historical_interval"])
    require(prior_lo<=prior_hi,"Historical signed interval inverted")
    low,high=map(exact,item["guarded_diagnostic_interval"])
    require(low<=high,"Diagnostic signed interval inverted")
    return {"positive_q_and_c_intersections_exist":overlap,
            "relative_signed_common_budget_not_refuted":common_signed_possible,
            "common_reference_positive_scale_bounds_if_compatible":
                [float(common_scale_lower),float(common_scale_upper)] if overlap else None,
            "A_B_signed_delta_disagreement":float(abs(a_delta-b_delta)),
            "A_B_q_positive_separation":float(abs(a_q-b_q)/(a_q+b_q)) if a_q+b_q else 0.,
            "A_B_c_positive_separation":float(abs(a_c-b_c)/(a_c+b_c)) if a_c+b_c else 0.,
            "absolute_forward_bound_certified":False,
            "full_source_diagnostic":item["all_sources_exact"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    frozen=load(FROZEN)
    pins=frozen["pinned_files"]
    for path,expected in pins.items():
        require(digest(Path(path))==expected,"Frozen artifact mismatch: "+path)
    eps=Fraction(str(frozen["propagation"]["total_relative_gate"]))
    require(eps==Fraction(1,10**10),"Numerical gate changed")
    rows=[]
    for center in frozen["centers"]:
        path=CANARIES/f"canary-{center}.json"
        stored=load(path)
        require(stored["source_count"]==218547 and not stored["formal_canary_passed"]
                and stored["center"]==center,"Wrong historical diagnostic")
        checkpoints=stored["candidate_endpoints"]
        require(len(checkpoints)==6,"Original model denominator changed")
        terms={}
        for name,families in checkpoints.items():
            require(set(families)=={"diagonal","mixed","direction","full"},"Original family denominator changed")
            terms[name]={family:itemcheck(item,eps) for family,item in families.items()}
        row={"center":center,"prior_receipt_sha256":pins[path.as_posix()],
             "pointwise_model_contractions":terms}
        for family, coord in stored["observed_all_coordinate_discrepancy"].items():
            metric=exact(coord["maximum_relative_with_nonzero_reference"])
            # Archived metric is relative to B. Direction of difference is immaterial:
            # r/(2+r) is a lower bound on the separation for either sign.
            row[family+"_common_positive_necessary_separation_from_prior_fp64_sheet"]={
                "worst_coordinate":coord["worst_coordinate"],
                "minimum_relative_separation_from_stored_metric":float(metric/(2+metric)),
                "observed_common_gate_refuted":metric/(2+metric)>eps,
                "diagnostic_only_until_triangular_error_is_bounded":True}
        rows.append(row)
    receipt={"schema":"tdcii-v193-step065a-frozen-endpoint-necessary-check-v1",
             "protocol_sha256":digest(FROZEN),"reference_implementation_sha256":digest(Path(__file__)),
             "source":"Committed prior canary receipts; exact rational recalculation from their rounded values.",
             "necessary_checks_are_not_forward_certificates":True,"tolerance":float(eps),
             "centers":rows,"endpoint_total":sum(len(fam) for row in rows
                          for fam in row["pointwise_model_contractions"].values()),
             "receipt_kind":"diagnostic","original_sha256_gate_passed":False,
             "may_start_formal_52":False,"new_observation_draws":0,
             "legacy_sampling":frozen["legacy_sampling"],"sealed_streams":frozen["sealed_streams"]}
    with args.out.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
