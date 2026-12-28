#!/usr/bin/env python3
"""Certify arithmetic for blocked two-limb quartic endpoint evaluation.

The algorithm in this proof has a two-limb compensated source dot and, for
full axes, a second compensated dot. It keeps each source's 4740-vector in a
two-limb output until both sets of dots finish. After that it uses a single
rounding of each projected coordinate, nonnegative phase polynomials (the
cross Gram enters only through a square), and pairwise positive reductions.
"""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_v193_step065a_full_family_caps import FAMILIES, TINY, UNIT, model_caps, phase_gap, up
from tdcii_v193_step065a_full_proof import require, read, resolve

SOURCE_TERM_PAD = math.ldexp(float(TINY),220)
OPERAND_ABS_MAX_LIMIT = 1e40
MIN_SCALE_LIMIT = 1e-30
MAX_SCALE_LIMIT = 1e-10
MAX_SUPPORT = 684


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def sum_up(x,axis):
    return up(np.sum(x,axis=axis)+32*x.shape[axis]*TINY,2*x.shape[axis]+12)


def stable_norm_upper(x,axis):
    m=np.max(np.abs(x),axis=axis)
    scaled=x/np.expand_dims(np.where(m>0,m,1.),axis=axis)
    return up(np.sqrt(sum_up(scaled**2,axis))*m+32*TINY,14)


def split_operand_norm_bound(max_support):
    desired = 3*20
    # Leading splits are scaled integer multiples. The max rounded trailing
    # magnitude is <= 2^-51 times each row/column's max decoded magnitude.
    require(max_support*2**(2*20) < 2**53 and desired==60,"Fixed-point support ceiling changed")
    tail_relative = math.ldexp(1.,-desired)
    # A leading/leading product and the accumulation of every one of its
    # nine terms are exact before pair combination. Any terms with a
    # trailing factor in either operand contribute <=2 sqrt(k)*tail times
    # ||a|| ||b||. The fixed 16 pairs use TwoSum and at most 48 accumulation
    # steps per output, so the first discarded tail is second order.
    dot_gamma = up((2*max_support+12)*UNIT)
    return float(up(16*dot_gamma*math.sqrt(max_support)*tail_relative
                    +512*UNIT**2+SOURCE_TERM_PAD,16))


def source_custody(source, source_meta):
    ids_spec=source_meta["source_ids_file"]
    path=source/ids_spec["file"]
    require(digest(path)==ids_spec["sha256"],"Changed full source roster")
    ids=np.load(path,allow_pickle=False)
    seen=np.zeros(len(ids),dtype=bool)
    source_counts=[]
    source_energy=[]
    for entry in source_meta["coefficient_files"]:
        p=source/entry["file"]
        require(digest(p)==entry["sha256"],"Changed coefficient bytes")
        with np.load(p,allow_pickle=False) as f:
            rows,cols,c,s=(f[k] for k in ("source_rows","columns","cosine","sine"))
            require(len(rows)==entry["count"] and len(rows)==len(np.unique(rows))
                    and np.all((rows>=0)&(rows<len(ids))) and not seen[rows].any()
                    and np.array_equal(ids[rows],f["source_ids"])
                    and len(cols)==len(np.unique(cols)) and len(cols)<=MAX_SUPPORT
                    and np.all((cols>=0)&(cols<4740))
                    and c.shape==s.shape==(len(rows),len(cols)) and c.dtype==s.dtype==np.float64
                    and np.isfinite(c).all() and np.isfinite(s).all(),
                    "Changed roster, support, or coefficient precision")
            seen[rows]=True
            source_counts.append((len(rows),int(len(cols)),float(max(np.max(np.abs(c)),np.max(np.abs(s))))))
            source_energy.append(float(up(stable_norm_upper(c.reshape(-1),0)**2+
                                        stable_norm_upper(s.reshape(-1),0)**2+SOURCE_TERM_PAD)))
    require(seen.all() and len(source_counts)==720 and len(ids)==218547,"Incomplete source roster")
    return {"sources": int(seen.sum()),"batches":len(source_counts),
            "max_active_coefficients":max(row[1] for row in source_counts),
            "max_decoded_coefficient":max(row[2] for row in source_counts),
            "all_unweighted_source_values_frobenius_upper":float(up(np.sqrt(up(math.fsum(source_energy)))+SOURCE_TERM_PAD)),
            "mean_active_coefficients":sum(a*b for a,b,_ in source_counts)/len(ids)}


def arithmetic_caps(axes,masses,q,shared,kappa,source_max,source_frob,max_support,inverse_row_norm,weight_max,
                    scale_min,scale_max):
    """Decompose two-limb dot tail, scalar final rounding and phase operations."""
    n,dim=axes.shape
    require(0<scale_min<=scale_max and MIN_SCALE_LIMIT<=scale_min and scale_max<=MAX_SCALE_LIMIT
            and 0<=source_max<=source_frob<=OPERAND_ABS_MAX_LIMIT
            and 0<=inverse_row_norm<=OPERAND_ABS_MAX_LIMIT
            and 0<=weight_max<=OPERAND_ABS_MAX_LIMIT,
            "Overflow/underflow model not certified on these operands")
    ax2=up(axes**2+16*TINY)
    trace=up(np.sum(ax2,axis=1)+16*dim*TINY,2*dim+12)
    top2=up(np.sum(np.partition(ax2,-2,axis=1)[:,-2:],axis=1)+16*TINY)
    linf=up(np.sqrt(np.max(ax2,axis=1))+16*TINY)
    model_col=up(masses @ up(ax2**2+16*TINY)+16*n*TINY,2*n+12)
    mfull=up(masses @ up(trace**2+16*TINY)+16*n*TINY,2*n+12)
    mdiag=up(np.sum(model_col,axis=1)+16*dim*TINY,2*dim+12)
    mmix=up(masses @ up(top2*trace+16*TINY)+16*n*TINY,2*n+12)
    cone=up(2*kappa*(1.+shared)**2+16*TINY)
    phase_fourth=up(.375*cone**2+16*TINY)

    # Multiplication by band weight twice, scaled quartic, pairwise sum over
    # 218,547 sources, contraction basis model weights and final conversion.
    # Mixed phase PSD polynomial pays its pairwise squares; the signed dot
    # c⋅s is squared under a separate bound. 4740 coordinate summation uses
    # a balanced tree. Its maximum tree depth is 13; source depth 18.
    accumulate_ops=112
    relative_final=up(accumulate_ops*UNIT/(1.-accumulate_ops*UNIT))
    base_model=np.stack((2*mfull,2*mdiag,mmix+mdiag),axis=1)
    scalar_ar=up(relative_final*phase_fourth*base_model/q[:,(0,2,3)]+SOURCE_TERM_PAD,16)

    # Exact stored B and decoded stationary Gram define the cone for
    # balanced y. To bound the two-limb dot's surviving absolute error,
    # combine the raw max coefficient bound with an independently computed
    # normalized ||B_i/scale||_2 bound and explain max-source amplification.
    # This is intentionally separate from any binary64 GEMM error.
    # Inverse division into two limbs adds O(u^2)||B/scale|| to the
    # operand. Its existing FMA remainder enclosure is bounded by 512u²
    # times the divided row norm for finite in-range entries.
    relative_dot_tail=up(split_operand_norm_bound(max_support)+512*UNIT**2)
    row_dot_bound=up(relative_dot_tail * math.sqrt(max_support) *
                     source_max * inverse_row_norm+SOURCE_TERM_PAD,16)
    # band weights vary by center. Transport quadrature scale √w before
    # the aggregate ℓ2 bound, while endpoint multiplication still uses w².
    row_global_error=up(relative_dot_tail * source_frob * inverse_row_norm *
                        up(np.sqrt(weight_max)+SOURCE_TERM_PAD)+SOURCE_TERM_PAD,16)
    # Full-axis second compensated dot also uses <=4740 terms, for which
    # the 3×17 leading product sums remain exact. Repaired cone quantifies its
    # ||y_s||_2 norm without using a nominal projected value.
    dot_2_global=up(split_operand_norm_bound(dim)*math.sqrt(cone*dim)+SOURCE_TERM_PAD,12)
    axis_base=up(np.sqrt(cone*trace)+SOURCE_TERM_PAD)
    mixed_base=up(np.sqrt(cone)*np.sqrt(np.sqrt(up(top2*trace)))+SOURCE_TERM_PAD)
    # For an individual coordinate the map tail bound is row_global_error.
    # For an axis or axis-weighted group its Cauchy degraded bound pays all
    # 4740 coordinates, but the two-limb absolute remainder is very small.
    axis_error=up((math.sqrt(dim)*row_global_error+dot_2_global)*np.sqrt(trace)+SOURCE_TERM_PAD)
    coord_error=up(row_global_error+SOURCE_TERM_PAD)
    mix_error=up(row_global_error*np.sqrt(trace)+SOURCE_TERM_PAD)
    full_tail=up(masses @ phase_gap(axis_base,axis_error)+16*n*TINY,2*n+12)
    diag_tail=up(np.sum(model_col,axis=1)*phase_gap(np.sqrt(cone),coord_error)+16*dim*TINY,2*dim+12)
    mixed_tail=up(masses @ phase_gap(mixed_base,mix_error)+16*n*TINY,2*n+12)
    tails=up(np.stack((2*full_tail,2*diag_tail,mixed_tail+diag_tail),axis=1)/q[:,(0,2,3)]+SOURCE_TERM_PAD)
    return {"family_order":list(FAMILIES),"exact_leading_bits_per_limb":20,"exact_leading_limbs":3,
            "compensated_source_dot_relative_row_product_upper":split_operand_norm_bound(max_support),
            "maximum_source_dot_tail_absolute_upper":float(row_dot_bound),
            "max_trailing_summary_source_norm_upper":float(row_global_error),
            "pairwise_projection_operation_upper":accumulate_ops,
            "compensated_projection_tail_relative_upper":tails.tolist(),
            "final_coordinate_polynomial_and_sum_relative_upper":scalar_ar.tolist(),
            "documented_evaluator_arithmetic_relative_upper":up(tails+scalar_ar+SOURCE_TERM_PAD,16).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("protocol","chart","source","factor","dominance","inverse","rays",
                "coordinate-proof","source-audit","freeze","registration","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--target",choices=("factor_only","combined"))
    p.add_argument("--custody-only",action="store_true")
    args=p.parse_args()
    if args.custody_only:
        source=args.source/"source-bank.json"
        state=source_custody(args.source,read(source))
        output={"schema":"tdcii-v193-step065a-arithmetic-source-custody-v1","bank_manifest_sha256":digest(source),
                "arithmetic_runner_sha256":digest(Path(__file__)),**state}
        with args.out.open("x") as stream:
            json.dump(output,stream,indent=2,allow_nan=False)
            stream.write("\n")
        return
    phase,_=resolve(args)
    proof=read(args.coordinate_proof)
    inverse,chart,custody=(read(f) for f in (args.inverse,args.chart/"chart.json",args.source_audit))
    require(proof["schema"]=="tdcii-v193-step065a-repaired-coordinate-proof-v1"
            and (proof["center"],proof["bank"],proof["target"])==(phase["center"],phase["bank"],args.target)
            and all(proof["inputs_sha256"][k]==phase["inputs_sha256"][k]
                    for k in ("chart","source","factor","dominance","inverse","priority","protocol"))
            and custody["bank_manifest_sha256"]==chart["bank_manifest_sha256"]
            and custody["arithmetic_runner_sha256"]==digest(Path(__file__))
            and len(inverse["outputs"])==2 and custody["sources"]==218547 and custody["batches"]==720,
            "Changed proof or arithmetic source custody")
    prereg = {"schema":"tdcii-v193-step065a-document-arithmetic-freeze-v1",
              "proof_sha256":digest(args.coordinate_proof),"charts_and_source_runner":phase,
              "implementation_sha256":digest(Path(__file__)),
              "source_audit_sha256":digest(args.source_audit),"method":"Certified two-limb and pairwise arithmetic"}
    if args.freeze:
        with args.freeze.open("x") as stream:
            json.dump(prereg,stream,indent=2,allow_nan=False)
            stream.write("\n")
        return
    require(prereg == read(args.registration),"Arithmetic proof changed after freeze")
    def arr(key,dir):
        return np.load(dir/key,mmap_mode="r",allow_pickle=False)
    keys=("scale","axes","masses","q","weights")
    for k in keys:
        require(digest(args.chart/f"{k}.npy")==chart["array_sha256"][k],"Changed arithmetic chart")
    scale,axes,masses,q,weights=(arr(f"{k}.npy",args.chart) for k in keys)
    require(all(np.isfinite(x).all() for x in (scale,axes,masses,q,weights))
            and np.all(weights>=0.),"Arithmetic weights must be finite nonnegative")
    inv=tuple(args.inverse.parent/k for k in ("inverse-hi.npy","inverse-lo.npy"))
    require(all(digest(path)==inverse["outputs"][path.name] for path in inv),"Inverse payload changed")
    hi,lo=(arr(path.name,path.parent) for path in inv)
    norms=[]
    for i in range(0,len(hi),96):
        left=up(np.abs(hi[i:i+96])/scale[None,:]+SOURCE_TERM_PAD)
        right=up(np.abs(lo[i:i+96])/scale[None,:]+SOURCE_TERM_PAD)
        norms.append(up(stable_norm_upper(left,1)+stable_norm_upper(right,1)+SOURCE_TERM_PAD))
    max_norm=float(up(max(np.max(r) for r in norms)+SOURCE_TERM_PAD))
    output=arithmetic_caps(axes,masses,q,proof["caps"]["shared_factor_solver_frobenius_upper"],
            phase["source_covariance_ratio_upper"],custody["max_decoded_coefficient"],
            custody["all_unweighted_source_values_frobenius_upper"],custody["max_active_coefficients"],max_norm,float(np.max(weights)),float(np.min(scale)),float(np.max(scale)))
    rows={}
    for i,label in enumerate(phase["models"]):
        row={}
        for j,family in enumerate(FAMILIES):
            a=output["documented_evaluator_arithmetic_relative_upper"][i][j]
            row[family]={"arithmetic_relative_upper":a,
                         "within_original_arithmetic_budget":bool(a<=phase["thresholds"]["arithmetic_relative_allocation"])}
        rows[label]=row
    report={**prereg,"schema":"tdcii-v193-step065a-document-arithmetic-v1",
            "registration_sha256":digest(args.registration),
            "point_contraction_evaluated":False,"standalone_caps":output,"endpoints":rows}
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
