#!/usr/bin/env python3
"""Compare stable rebuilt planes and exactly sum the preregistered weak variances."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
PARENT = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
ORIGINAL = RESULTS/"v193-step063/source-bank.json"
WEAK = RESULTS/"v193-step065a-high-precision/weak-coordinate-exact.json"
FORWARD = RESULTS/"v193-step0602/population-forward/streamed-actions.npz"
OLD_CHECK = SCRIPTS/"verify-tdcii-v193-step065a-weak-coordinate-exact.py"
COV_CHECK = SCRIPTS/"verify-tdcii-v193-step065a-rebuilt-covariances.py"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check_source(root, covariance, protocol, label):
    manifest = read(root/"source-bank.json")
    pin = digest(protocol)
    cov = read(covariance)
    require(manifest["stable_response_protocol_sha256"] == cov["stable_response_protocol_sha256"] == pin,
            "Wrong bank or covariance stable protocol")
    require(manifest["stable_response_copy"] == cov["stable_response_copy"] == label, "Bank order changed")
    require(manifest["covariance_receipt_sha256"] == digest(covariance)
            and cov["input_coefficient_manifest_sha256"] == digest(root/"coefficient-manifest.json"),
            "Covariance receipt does not bind bank inputs")
    require(not manifest["original_custody_gate_passed"] and manifest["complete_for_diagnostic_replay"],
            "Stable replacements are diagnostic")
    return manifest


def sum_band(left, right, banks, archive, band, targets, reference, history_bins, tol, math):
    roots = (left, right)
    apply = math["variance_units"]
    units = math["stored_units"]
    scale = math["SCALE"]
    request = {int(x): i for i, x in enumerate(targets)}
    rows = [[0]*len(targets) for _ in roots]
    abs_difference = [0]*len(targets)
    touched = [0]*len(targets)
    seen = 0
    equal_payload_sources = 0
    for observed, comp, recorded in zip(banks[0]["coefficient_files"], banks[1]["coefficient_files"],
                                        archive["coefficient_files"], strict=True):
        require(observed["file"] == comp["file"] == recorded["file"], "Original batch order changed")
        if recorded["band_index"] != band:
            continue
        p, q = [root/recorded["file"] for root in roots]
        require(digest(p) == observed["sha256"] and digest(q) == comp["sha256"], "Stable coefficient changed")
        same = observed["sha256"] == comp["sha256"]
        seen += recorded["count"]
        equal_payload_sources += recorded["count"] if same else 0
        with (np.load(p, allow_pickle=False) as left_npz, np.load(q, allow_pickle=False) as right_npz):
            for key in ("columns", "source_rows", "source_ids"):
                require(np.array_equal(left_npz[key], right_npz[key]), "Bank geometry differs")
            columns = left_npz["columns"]
            selected = [(j, request[int(i)]) for j, i in enumerate(columns) if int(i) in request]
            if not selected:
                continue
            indices = np.asarray([x[0] for x in selected])
            active = (left_npz,) if same else (left_npz, right_npz)
            quadratures = [(np.ascontiguousarray(x["cosine"][:,indices].T).view(np.uint64),
                            np.ascontiguousarray(x["sine"][:,indices].T).view(np.uint64)) for x in active]
            for i, (_, selected_coord) in enumerate(selected):
                c, s = quadratures[0]
                touched[selected_coord] += len(c[i])
                if same:
                    tally = sum(apply(*pair) for pair in zip(c[i],s[i],strict=True))
                    rows[0][selected_coord] += tally
                    rows[1][selected_coord] += tally
                    continue
                other_c, other_s = quadratures[1]
                for c1,s1,c2,s2 in zip(c[i],s[i],other_c[i],other_s[i],strict=True):
                    va,vb = apply(c1,s1),apply(c2,s2)
                    rows[0][selected_coord] += va
                    rows[1][selected_coord] += vb
                    abs_difference[selected_coord] += abs(va-vb)
    selected_rows = []
    moments = []
    for root, bank in zip(roots,banks,strict=True):
        record = bank["moments"][band]
        path = root/record["file"]
        require(digest(path) == record["sha256"], "Stored stable plane changed")
        moments.append(np.load(path, mmap_mode="r", allow_pickle=False).diagonal()[targets].copy())
    for i, target in enumerate(targets):
        a, b = map(lambda z:z[i], rows)
        r = units(reference[target])
        require(r > 0 and a > 0 and b > 0 and abs(a-b) <= abs_difference[i],
                "Invalid positive weak variance")
        a_error,b_error = (Fraction(abs(v-r),r) for v in (a,b))
        separation = Fraction(abs(a-b),a+b)
        day, offset = divmod(int(target), 6*len(history_bins))
        selected_rows.append({"packed_coordinate": int(target),
                              "day_zero_based": day, "fft_bin": int(history_bins[offset//6]),
                              "touching_sources": touched[i],
                              "old_06_2_positive_variance": float(reference[target]),
                              "stable_A_exact_variance": float(Fraction(a,scale)),
                              "stable_B_exact_variance": float(Fraction(b,scale)),
                              "stable_A_vs_old_relative": float(a_error),
                              "stable_B_vs_old_relative": float(b_error),
                              "stable_A_vs_old_pass": a_error<=tol,
                              "stable_B_vs_old_pass": b_error<=tol,
                              "stable_A_B_half_relative_separation": float(separation),
                              "common_stable_A_B_necessary_gate_passes": separation<=tol,
                              "sourcewise_absolute_variance_change_bound_on_old_scale":
                                  float(Fraction(abs_difference[i],r)),
                              "A_gram_arithmetic_error_relative":float(Fraction(abs(units(moments[0][i])-a),a)),
                              "B_gram_arithmetic_error_relative":float(Fraction(abs(units(moments[1][i])-b),b))})
    return {
        "band_index":band,"frozen_coordinates":len(targets),"original_sources_walked":seen,
        "identical_payload_sources_walked":equal_payload_sources,
        "stable_A_history_failure_count":sum(not x["stable_A_vs_old_pass"] for x in selected_rows),
        "stable_B_history_failure_count":sum(not x["stable_B_vs_old_pass"] for x in selected_rows),
        "stable_pair_necessary_failures":sum(not x["common_stable_A_B_necessary_gate_passes"] for x in selected_rows),
        "maximum_stable_A_history_relative":max(x["stable_A_vs_old_relative"] for x in selected_rows),
        "maximum_stable_B_history_relative":max(x["stable_B_vs_old_relative"] for x in selected_rows),
        "maximum_stable_pair_necessary_relative":max(x["stable_A_B_half_relative_separation"] for x in selected_rows),
        "maximum_binary64_gram_arithmetic_error_relative":max(max(x["A_gram_arithmetic_error_relative"],
                                                                    x["B_gram_arithmetic_error_relative"])
                                                                for x in selected_rows),
        "rows":selected_rows,
    }


def run(args):
    plan = read(args.protocol)
    require(plan["schema"] == "tdcii-v193-step065a-stable-response-repair-v1"
            and plan["new_observation_draws"]==0, "Wrong or unsealed protocol")
    for path, pin in plan["pinned_files"].items():
        require(digest(Path(path)) == pin, "Frozen artifact changed: "+path)
    require(plan["validation"]["positive_scale_and_fallback"]["relative_gate"]==1e-10, "Changed numerical gate")
    tol = Fraction(1,10**10)
    parent = plan["parent_commit"]
    old_math = runpy.run_path(str(OLD_CHECK))
    old_math["verify_bit_decoder"]()
    archive = read(ORIGINAL)
    old = read(WEAK)
    banks = [check_source(root, rec, args.protocol, label) for root,rec,label in zip(
        (args.left,args.right), (args.left_receipt,args.right_receipt), ("A","B"),strict=True)]
    with np.load(FORWARD,allow_pickle=False) as older:
        old_y, bins, counts = (older[name].copy() for name in ("diagonal_by_band","bins","source_count_per_band"))
    require(len(old["bands"])==3 and sum(len(x["rows"]) for x in old["bands"])==222, "Prior weak selector changed")
    anchor_rows=[]
    for frozen in old["bands"]:
        band = int(frozen["band"])
        targets = np.asarray([item["packed_coordinate"] for item in frozen["rows"]],dtype=np.int64)
        require(len(np.unique(targets)) == len(targets) in (112,108,2), "Changed weak coordinates")
        collected = sum_band(args.left,args.right,banks,archive,band,targets,old_y[band],bins,tol,old_math)
        require(collected["original_sources_walked"]==counts[band], "Incomplete band source walk")
        anchor_rows.append(collected)
    link = runpy.run_path(str(COV_CHECK))
    covariances=link["compare_rebuilt_banks"](args.left,args.right,args.left_receipt,args.right_receipt,PARENT)
    receipt={
        "schema":"tdcii-v193-step065a-stable-weak-covariance-audit-v1",
        "stable_response_protocol_sha256":digest(args.protocol),
        "prior_weak_exact_sha256":digest(WEAK),"historical_06_2_operator_sha256":digest(FORWARD),
        "replayed_weak_positive_coordinates":222,"relative_gate":float(tol),
        "stable_a_bank_sha256":digest(args.left/"source-bank.json"),
        "stable_b_bank_sha256":digest(args.right/"source-bank.json"),
        "left_covariance_receipt_sha256":digest(args.left_receipt),
        "right_covariance_receipt_sha256":digest(args.right_receipt),
        "stable_check_code_sha256":digest(Path(__file__)),
        "historical_parent_commit":parent,
        "all_7_path_covariance_comparison":covariances,
        "weak_coordinates":anchor_rows,
        "scope":"Exact dyadic variance for stored stable coefficients at fixed prior weak coordinate selection. "
                "The arithmetic replay does not certify original historical source coefficients, white coordinates, or all-source fourth-order endpoint bounds.",
        "original_sha256_gate_passed":False,"new_observation_draws":0,
        "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"]}
    with args.out.open("x") as handle:
        json.dump(receipt,handle,indent=2,allow_nan=False)
        handle.write("\n")
    print("Finished all 7 planes and exact 222 weak coordinates",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",required=True,type=Path)
    p.add_argument("--left",required=True,type=Path)
    p.add_argument("--right",required=True,type=Path)
    p.add_argument("--left-receipt",required=True,type=Path)
    p.add_argument("--right-receipt",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    require(not args.out.exists(),"Will not overwrite comparison receipt")
    run(args)
