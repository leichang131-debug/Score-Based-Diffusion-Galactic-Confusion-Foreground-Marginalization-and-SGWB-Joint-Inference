#!/usr/bin/env python3
"""Exactly sum decoded binary64 foreground powers at frozen weak coordinates.

The exact dyadic sums isolate arithmetic from coefficient reconstruction. They
provide no bounds for original coefficients whose archived payload is absent.
"""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


RESULTS = Path("results/research/route-b")
ORIGINAL = RESULTS/"v193-step063/source-bank.json"
EQUIVALENCE = RESULTS/"v193-step065a-rebuilt-equivalence"
FORWARD = RESULTS/"v193-step0602/population-forward/streamed-actions.npz"
FINAL_MANIFESTS = {side:EQUIVALENCE/f"path-{side}-source-bank.json" for side in ("a","b")}
REFERENCE = EQUIVALENCE/"covariance-bands-pair-diagnostics.json"
SCALE = 1 << 2149
MASK = (1 << 52)-1
U64_BITS = (1 << 64)-1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def square_units(raw):
    """Return square times 2^2148 for the exact value of a binary64 bit pattern."""
    raw = int(raw)
    if not 0 <= raw <= U64_BITS:
        raise ValueError("Invalid binary64 bit pattern")
    exponent = (raw >> 52) & 2047
    mantissa = raw & MASK
    if exponent == 2047:
        raise ValueError("Nonfinite coefficient")
    shift = 0
    if exponent:
        mantissa += 1 << 52
        shift = 2*(exponent-1)
    return (mantissa*mantissa) << shift


def variance_units(cosine, sine):
    """Normalizing 2^2149 accounts for the coefficient-pair factor 1/2."""
    return square_units(cosine)+square_units(sine)


def stored_units(value):
    number, denominator = float(value).as_integer_ratio()
    require(number >= 0 and SCALE % denominator == 0,"Stored variance is negative/nonfinite")
    return number*(SCALE//denominator)


def verify_bit_decoder():
    for value in (0., -0., 1., -2., 0.1, -1e-20, 1e-150, 1e150,
                  float.fromhex("0x0.0000000000001p-1022"),
                  float.fromhex("0x1.fffffffffffffp1023")):
        exact = Fraction.from_float(value)**2
        found = Fraction(square_units(np.float64(value).view(np.uint64)),1<<2148)
        require(found==exact,"Unexpected binary64 decode")


def manifest(path, expected):
    require(digest(path/"source-bank.json")==digest(expected),
            f"Changed persisted source-bank manifest for {path.name}")
    return read(expected)


def relative(numerator, reference):
    require(reference>0,"Frozen weak positive variance became zero")
    return float(Fraction(numerator,reference))


def analyze(a_dir,b_dir,protocol,out):
    verify_bit_decoder()
    plan=read(protocol)
    require(plan["schema"]=="tdcii-v193-step065a-rebuilt-high-precision-v1"
            and plan["new_observation_draws"]==0
            and not plan["held_out_physical_confirmation_opened"],"Frozen high-precision scope differs")
    for file,expected in plan["pinned_files"].items():
        require(digest(Path(file))==expected, f"A frozen input changed: {file}")
    original = read(ORIGINAL)
    parents = {a_dir:manifest(a_dir,FINAL_MANIFESTS["a"]),
               b_dir:manifest(b_dir,FINAL_MANIFESTS["b"])}
    a_book,b_book = parents.values()
    historical = read(REFERENCE)
    tol = Fraction(str(plan["propagation"]["total_relative_gate"]))
    require(tol==Fraction(1,10**10) and historical["tolerance"]==float(tol),
            "Relative threshold differs from previous receipt")
    with np.load(FORWARD,allow_pickle=False) as stored:
        expected_diagonals=stored["diagonal_by_band"].copy()
        bins=stored["bins"].copy()
    rows=[]
    for name,total in plan["band_variance_counts_from_prior_receipt"].items():
        band=int(name)
        custody=historical["bands"][band]
        plane_a,plane_b=(x["moments"][band] for x in parents.values())
        old=expected_diagonals[band]
        means=[]
        for side,plane in zip(parents,(plane_a,plane_b),strict=True):
            path=side/plane["file"]
            require(digest(path)==plane["sha256"],f"Changed stored plane {path}")
            means.append(np.load(path,mmap_mode="r",allow_pickle=False).diagonal().copy())
        stored_a,stored_b=means
        indices = np.flatnonzero(
            (old>0.) & (np.abs(stored_b-old)>float(tol)*old))
        require(len(indices)==total==custody["path_b_vs_archive_coordinate_diagnostics"]["count_over_threshold"],
                f"Prior registered failing count changed for band {name}")
        want={int(index):j for j,index in enumerate(indices)}
        sums_a=[0]*total
        sums_b=[0]*total
        absolute_source_delta=[0]*total
        maximum_source_delta=[0]*total
        maximum_source_id=[None]*total
        touching_sources=[0]*total
        affected_batches=[0]*total
        covered=0
        used=0
        for p,q,orig in zip(a_book["coefficient_files"],b_book["coefficient_files"],
                            original["coefficient_files"],strict=True):
            require(p["file"]==q["file"]==orig["file"],"Changed original coefficient order")
            if orig["band_index"]!=band:
                continue
            files=[root/row["file"] for root,row in zip(parents,(p,q),strict=True)]
            require(all(digest(f)==m["sha256"] for f,m in zip(files,(p,q),strict=True)),
                    f"Changed coefficient payload {p['file']}")
            covered+=p["count"]
            used+=1
            with (np.load(files[0],allow_pickle=False) as left,
                  np.load(files[1],allow_pickle=False) as right):
                for key in ("columns","source_rows","source_ids"):
                    require(np.array_equal(left[key],right[key]),f"Changed geometry {p['file']}")
                columns=left["columns"]
                local=np.asarray([j for j,c in enumerate(columns) if int(c) in want],dtype=int)
                if not len(local):
                    continue
                ids=left["source_ids"]
                coeffs=[]
                for data in (left,right):
                    flat=[]
                    for key in ("cosine","sine"):
                        coeff = data[key]
                        require(coeff.dtype==np.float64 and coeff.shape==(p["count"],len(columns)),
                                f"Changed coefficient shape or dtype {p['file']}")
                        flat.append(np.ascontiguousarray(coeff[:,local].T).view(np.uint64))
                    coeffs.extend(flat)
                for k,j in enumerate(local):
                    out_index=want[int(columns[j])]
                    affected_batches[out_index]+=1
                    touching_sources[out_index]+=len(ids)
                    accum_a=accum_b=absolute=0
                    if p["sha256"]==q["sha256"]:
                        for ca,sa in zip(coeffs[0][k],coeffs[1][k],strict=True):
                            accum_a+=variance_units(ca,sa)
                        accum_b=accum_a
                    else:
                        for ca,sa,cb,sb,source in zip(*(v[k] for v in coeffs),ids,strict=True):
                            left_power=variance_units(ca,sa)
                            right_power=variance_units(cb,sb)
                            accum_a+=left_power
                            accum_b+=right_power
                            diff=abs(left_power-right_power)
                            absolute+=diff
                            if diff>maximum_source_delta[out_index]:
                                maximum_source_delta[out_index]=diff
                                maximum_source_id[out_index]=int(source)
                    sums_a[out_index]+=accum_a
                    sums_b[out_index]+=accum_b
                    absolute_source_delta[out_index]+=absolute
        details=[]
        for i,j in enumerate(indices):
            coordinate=int(j)
            ref=stored_units(old[j])
            a,b=sums_a[i],sums_b[i]
            abs_signed=abs(a-b)
            require(abs_signed<=absolute_source_delta[i],"Triangle bound on source powers failed")
            left_rounding=abs(a-stored_units(stored_a[j]))
            right_rounding=abs(b-stored_units(stored_b[j]))
            separation=Fraction(abs_signed,a+b)
            errors={"exact_A_vs_archive_relative":relative(abs(a-ref),ref),
                    "exact_B_vs_archive_relative":relative(abs(b-ref),ref),
                    "exact_A_B_vs_archive_scale_relative":relative(abs_signed,ref),
                    "exact_A_B_same_positive_reference_necessary_relative":float(separation),
                    "same_positive_reference_necessary_gate_passed":separation<=tol,
                    "decoded_A_B_source_abs_variance_change_bound_archive_scale_relative":
                    relative(absolute_source_delta[i],ref),
                    "B_vs_archive_remains_over_threshold":Fraction(abs(b-ref),ref)>tol,
                    "stored_A_assembly_arithmetic_relative":relative(left_rounding,a),
                    "stored_B_assembly_arithmetic_relative":relative(right_rounding,b)}
            day,remainder=divmod(coordinate,len(bins)*6)
            bin_index,component=divmod(remainder,6)
            details.append({"packed_coordinate":coordinate,"day":day,"fft_bin":int(bins[bin_index]),
                            "component":component, "source_rows_touching":touching_sources[i],
                            "batches_touching":affected_batches[i],
                            "dominant_A_B_decoded_source_id":maximum_source_id[i],
                            "historical_archived_variance":float(old[j]),
                            "exact_A_variance":float(Fraction(a,SCALE)),
                            "exact_B_variance":float(Fraction(b,SCALE)),
                            "exact_dyadic_variance_a_numerator_hex":hex(a),
                            "exact_dyadic_variance_b_numerator_hex":hex(b),
                            "exact_dyadic_source_abs_change_numerator_hex":hex(absolute_source_delta[i]),
                            **errors})
        rows.append({"band":band,"evaluated_frozen_failures":len(details),
                     "covered_source_rows":covered,"covered_batches":used,
                     "exact_B_failures_remaining":sum(x["B_vs_archive_remains_over_threshold"] for x in details),
                     "max_B_relative_to_historical":max(x["exact_B_vs_archive_relative"] for x in details),
                     "A_B_same_positive_reference_necessary_failures":sum(
                         not x["same_positive_reference_necessary_gate_passed"] for x in details),
                     "max_A_B_same_positive_reference_necessary_relative":max(
                         x["exact_A_B_same_positive_reference_necessary_relative"] for x in details),
                     "max_absolute_A_B_source_change_relative_to_historical":
                     max(x["decoded_A_B_source_abs_variance_change_bound_archive_scale_relative"] for x in details),
                     "max_stored_A_assembly_arithmetic_relative":max(x["stored_A_assembly_arithmetic_relative"] for x in details),
                     "max_stored_B_assembly_arithmetic_relative":max(x["stored_B_assembly_arithmetic_relative"] for x in details),
                     "rows":details})
        print(f"band {band:02d}: {len(details)} positive coordinates exactly replayed",flush=True)
    report={"schema":"tdcii-v193-step065a-weak-coordinate-exact-audit-v1",
            "protocol_sha256":digest(protocol),"original_archive_sha256":digest(ORIGINAL),
            "previous_coordinate_failure_receipt_sha256":digest(REFERENCE),
            "historical_forward_action_sha256":digest(FORWARD),
            "A_source_manifest_sha256":digest(FINAL_MANIFESTS["a"]),
            "B_source_manifest_sha256":digest(FINAL_MANIFESTS["b"]),
            "reference_implementation_sha256":digest(Path(__file__)),
            "independent_reference":"binary64-bit decode and exact integer square then sum; denominator 2^2149",
            "interpretation":"Exact for decoded banks. Archived variance is the fixed stored binary64 value. The |A-B|/(A+B) diagnostic can rule out both banks satisfying the same positive reference budget. Passing this necessary condition does not certify agreement. No historical source coefficient, whitened covariance matrix, or fourth-order forward bound follows from this diagonal-only audit.",
            "relative_gate":float(tol),"new_observation_draws":0,"original_sha256_gate_passed":False,
            "legacy_sampling":plan["legacy_sampling"],"sealed_streams":plan["sealed_streams"],
            "bands":rows}
    with out.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
        handle.write("\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-a",type=Path,required=True)
    parser.add_argument("--path-b",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    analyze(args.path_a,args.path_b,args.protocol,args.out)


if __name__=="__main__":
    main()
