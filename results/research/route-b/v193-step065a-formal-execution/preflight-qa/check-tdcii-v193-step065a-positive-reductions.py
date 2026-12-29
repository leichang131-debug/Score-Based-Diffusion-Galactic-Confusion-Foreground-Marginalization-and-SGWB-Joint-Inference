#!/usr/bin/env python3
"""Check directed positive reductions using the existing accepted a-012 sheet."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy

import numpy as np

RECORDS = Path("results/research/route-b/v193-step065a-development-reference")
PARENT = Path("configs/research/route-b/v193-step065a/development-reference.json")
N = 4740


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def exact_fixtures(kernel):
    u = 2.**-53
    tiny = math.ulp(0.)
    cases = {"zeros_and_subnormals": [[0.,tiny]]*8192,
             "wide_magnitudes": [[2.**k, 2.**-1017,tiny] for k in range(-1022,1021,47)],
             "half_ulp": [[math.pi,2.**-52]+[2.**-1000]*37,[1.5,1e-320]]}
    rows = {}
    for name, groups in cases.items():
        exact = sum(sum(Fraction(a) for a in values) for values in groups)
        total = math.fsum(math.fsum(group) for group in groups)
        low, high = kernel["outward_interval"](total,total,u)
        assert Fraction(low)<=exact<=Fraction(high), name
        rows[name] = {"block_count":len(groups),"summand_count":sum(map(len,groups)),
                      "exact_rounded_value":float(exact),"enclosure":[low,high]}
    return rows


def old_padding(cells, axes, mass, denominator):
    axes2 = axes**2
    terms = []
    for start in range(0,N,48):
        row = np.arange(start,min(start+48,N))
        i,j = np.where(row[:,None] < np.arange(N))
        weights = ((axes2.T[row]*mass)@axes2)[i,j]
        vals = weights*cells[row[i],j]
        terms.append(math.fsum(vals)*len(vals)*2**-52)
    return 2.*math.fsum(terms)/denominator


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("kernel","control-runtime","reference-sheets","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    kernel = runpy.run_path(str(args.kernel))
    assert kernel["LIMITS"]["total_relative"]==1e-10
    assert kernel["LIMITS"]["whitening_relative"]==2e-11
    args.center = "a-012"
    parent = read(PARENT)
    cells, sheet_sha = kernel["sheet_for_control"](args,parent)
    chart = args.control_runtime/"charts/a-012/A/chart"
    pins = read(RECORDS/"scale-clarification.json")["array_sha256"][args.center]
    axes,masses,q = (kernel["verify_array"](chart, f"{name}.npy",pins[name])
                     for name in ("axes","masses","q"))
    archive = read(RECORDS/"adjudication.json")["new_control_receipts"][args.center]["models"]
    model = archive[0]["model"]
    assert model == parent["models"][0]
    denominator = float(q[0,3])
    old = old_padding(cells,axes,masses[0],denominator)
    assert old>parent["thresholds"]["total_relative"]
    exact = exact_fixtures(kernel)
    method = kernel["module"]("verify-tdcii-v193-step065a-canonical-cells-tight.py")
    from types import SimpleNamespace
    def products(i,j):
        point=cells[i,j]
        return point, (point*(1.-7e-13),point*(1.+7e-13)), \
            (point*(1.-2e-12),point*(1.+2e-12)), point*1.3e-12
    # This randomized-input-free fixture has real archived positive midpoints
    # and intentionally assigned stress radii. It tests reduction, not solvers.
    trace = read(RECORDS/"adjudication.json")["new_control_receipts"][args.center][
        "coordinates_tight_fallback"]["all_source_double_trace"]["positive_minus_fourth_double_trace_direct_interval"]
    gram=SimpleNamespace(products=products,trace_lower=trace[0],trace_upper=trace[1])
    counts,trace,positive=kernel["close_coordinates"](gram,cells,cells,axes,masses,method)
    rows=[]
    for family in ("diagonal","mixed"):
        for index,row in enumerate([record for record in archive if record["family"]==family]):
            cell_kind = "strict_mixed" if family=="mixed" else "diagonal"
            bounds=positive[cell_kind][index]
            gap=max(abs(row["minus_2c"]+2*c) for c in bounds)/row["q_lower"]
            rows.append({"model":row["model"],"family":family,"native_minus_2c":row["minus_2c"],
                         "q_lower":row["q_lower"],"fixture_positive_interval":bounds,"normalized_gap":gap})
    assert trace["passed"] and all(row["normalized_gap"]<=1e-10 for row in rows)
    assert all(record["checked"]==record["joint_passed"] for record in counts.values())
    result={"scope":"archived a-012 assigned-radius reduction QA",
            "kernel_sha256":digest(args.kernel),"reference_sheet_receipt_sha256":sheet_sha,
            "source_new_draws":0,"not_production_admission":True,"exact_positive_fixtures":exact,
            "limits":parent["thresholds"],"old_padding_only_over_q":old,
            "old_padding_model":model,"old_padding_family":"mixed",
            "new_fixture_max_normalized_gap":max(row["normalized_gap"] for row in rows),
            "trace_closure":trace,"counts":counts,"rows":rows,"passed":True}
    with args.out.open("x") as target:
        json.dump(result,target,indent=2,sort_keys=True,allow_nan=False)
        target.write("\n")


if __name__=="__main__":
    main()
